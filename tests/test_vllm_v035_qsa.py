"""Unit & end-to-end mock tests for vLLM v0.35.0 schema compatibility and Qwen4 QSA Mode 1 prefix caching."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from oasiskv.integrations.vllm.oasiskv_connector import (
    KVConnectorRole,
    OasisKVConnector,
)
from oasiskv.prefix_cache import OasisKVSnapshot


# ---------------------------------------------------------------------------
# Faithful vLLM v0.35.0 stand-in dataclasses (no vllm install required)
# ---------------------------------------------------------------------------
class SparseCacheRole(str, enum.Enum):
    SPARSE = "sparse"
    INDEXER = "indexer"


class KVQuantMode(enum.IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    NVFP4 = 5
    CUSTOM = 15


@dataclass(frozen=True)
class ManagerConfig:
    manager_cls: type
    params: Any = None


class FullAttentionManager:
    @dataclass(frozen=True)
    class Params:
        pass


class SlidingWindowManager:
    @dataclass(frozen=True)
    class Params:
        sliding_window: int
        extra_retained_tokens: int = 0
        bounded_replay: bool = False
        rebuilt_by_replay: bool = False


class MambaManager:
    @dataclass(frozen=True)
    class Params:
        enable_prefix_caching: bool = False
        num_speculative_blocks: int = 0


class CircularBufferManager:
    @dataclass(frozen=True)
    class Params:
        pass


class ChunkedLocalAttentionManager:
    @dataclass(frozen=True)
    class Params:
        attention_chunk_size: int = 128


class RSWAManager:
    @dataclass(frozen=True)
    class Params:
        rswa_window: int = 64


class HiSparseHotManager:
    @dataclass(frozen=True)
    class Params:
        pass


class DFlashSlidingWindowManager:
    @dataclass(frozen=True)
    class Params:
        sliding_window: int = 64


@dataclass(frozen=True)
class AttentionSpec:
    block_size: int
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype
    head_size_v: int | None = None
    dcp_sharded: bool = True
    tokens_per_state: int = 1
    cache_role: SparseCacheRole | None = None
    is_index_group_leader: bool = False
    kv_quant_mode: KVQuantMode = KVQuantMode.NONE
    num_head_slots: int | None = None
    state_content_bytes: int | None = None
    kv_head_major_slots: bool = False

    def __post_init__(self) -> None:
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)


@dataclass(frozen=True)
class MLAAttentionSpec(AttentionSpec):
    head_size_v: int = 0


@dataclass(frozen=True)
class HiddenStateCacheSpec(MLAAttentionSpec):
    pass


@dataclass(frozen=True)
class HiSparsePageSpec:
    block_size: int
    page_size: int = 4096


@dataclass(frozen=True)
class MambaSpec:
    block_size: int
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[torch.dtype, ...]
    state_alignment: int = 1
    page_size_padded: int | None = None
    mamba_type: str = "GDN"
    tp_replicated: bool = False
    # Intentionally omits `mamba_cache_mode` to mirror vLLM v0.35.0 (`#63830`).


@dataclass
class KVCacheGroup:
    kv_cache_specs: dict[str, Any]
    manager_config: ManagerConfig
    block_size: int
    dcp_sharded: bool = False
    host_resident: bool = False
    enable_kv_transfer: bool = True
    unprojected_specs: tuple[Any, ...] = field(default=())

    @property
    def layer_names(self) -> list[str]:
        return list(self.kv_cache_specs)

    @property
    def distinct_specs(self) -> tuple[Any, ...]:
        return self.unprojected_specs or tuple(dict.fromkeys(self.kv_cache_specs.values()))

    @property
    def prefix_cacheable(self) -> bool:
        return self.manager_config.manager_cls is not CircularBufferManager


def _make_vllm_config(
    *,
    model: str = "Qwen/Qwen4-35B-A3B",
    block_size: int = 16,
    cache_dtype: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    num_q_heads: int = 16,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    num_layers: int = 4,
    tp_size: int = 1,
    pp_size: int = 1,
    extra_cfg: dict[str, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=model,
            dtype=dtype,
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            hf_config=SimpleNamespace(
                num_hidden_layers=num_layers,
                num_attention_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
            ),
        ),
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype=cache_dtype),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            rank=0,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector_extra_config=dict(extra_cfg or {}),
        ),
    )


def _make_req(req_id: str, token_ids: list[int], block_ids: list[list[int]], num_computed: int = 0) -> Any:
    return SimpleNamespace(
        request_id=req_id,
        req_id=req_id,
        prompt_token_ids=list(token_ids),
        block_ids=block_ids,
        num_computed_tokens=num_computed,
    )


def _make_blocks(block_ids_by_group: list[list[int]]) -> Any:
    return SimpleNamespace(get_block_ids=lambda: block_ids_by_group)


def _make_sched_out(
    new_reqs: list[Any],
    num_scheduled_tokens: dict[str, int],
    finished: list[str] | None = None,
) -> Any:
    return SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=None,
        num_scheduled_tokens=num_scheduled_tokens,
        finished_req_ids=finished or [],
    )


def _make_qwen4_v35_groups(
    *,
    block_size: int = 16,
    compress_ratio: int = 4,
    num_qsa_layers: int = 2,
    num_gdn_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    idx_head_dim: int = 32,
    kv_dtype: torch.dtype = torch.bfloat16,
    idx_dtype: torch.dtype = torch.bfloat16,
    mamba_enable_prefix_caching: bool = False,
    standalone_indexer_group: bool = False,
) -> list[KVCacheGroup]:
    qsa_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        head_size_v=head_dim,
        dtype=kv_dtype,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=idx_head_dim,
        head_size_v=0,
        dtype=idx_dtype,
        tokens_per_state=compress_ratio,
        cache_role=SparseCacheRole.INDEXER,
    )
    ring_spec = AttentionSpec(
        block_size=compress_ratio,
        num_kv_heads=1,
        head_size=idx_head_dim,
        head_size_v=0,
        dtype=idx_dtype,
    )
    gdn_spec = MambaSpec(
        block_size=block_size,
        shapes=((4, 8), (2, 16, 16)),
        dtypes=(torch.bfloat16, torch.float32),
        state_alignment=16,
        mamba_type="GDN",
    )

    if standalone_indexer_group:
        full_grp = KVCacheGroup(
            kv_cache_specs={f"model.layers.{i}.self_attn": qsa_spec for i in range(num_qsa_layers)},
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=block_size,
        )
        idx_grp = KVCacheGroup(
            kv_cache_specs={
                f"model.layers.{i}.self_attn.indexer.compressed": idx_spec for i in range(num_qsa_layers)
            },
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=block_size,
        )
        paged_groups = [full_grp, idx_grp]
    else:
        combined: dict[str, Any] = {}
        for i in range(num_qsa_layers):
            combined[f"model.layers.{i}.self_attn"] = qsa_spec
            combined[f"model.layers.{i}.self_attn.indexer.compressed"] = idx_spec
        paged_groups = [
            KVCacheGroup(
                kv_cache_specs=combined,
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=block_size,
            )
        ]

    gdn_grp = KVCacheGroup(
        kv_cache_specs={f"model.layers.{i}.linear_attn": gdn_spec for i in range(num_gdn_layers)},
        manager_config=ManagerConfig(
            MambaManager, MambaManager.Params(enable_prefix_caching=mamba_enable_prefix_caching)
        ),
        block_size=block_size,
    )
    ring_grp = KVCacheGroup(
        kv_cache_specs={
            f"model.layers.{i}.self_attn.indexer.raw_ring": ring_spec for i in range(num_qsa_layers)
        },
        manager_config=ManagerConfig(CircularBufferManager, CircularBufferManager.Params()),
        block_size=compress_ratio,
    )
    return [*paged_groups, gdn_grp, ring_grp]


# ---------------------------------------------------------------------------
# 1. OKVP1 FP8 dtype roundtrip
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch FP8 unavailable")
def test_okvp1_fp8_tensor_roundtrip(tmp_path: Path) -> None:
    fp8_t = torch.randn(2, 1, 3, 4, 32, dtype=torch.float32).to(torch.float8_e4m3fn)
    snap = OasisKVSnapshot(
        key="fp8_test",
        seq_len=48,
        n_blocks=3,
        config_sig={"model_id": "qwen4", "block_size": 16},
        host_k=torch.empty((0,), dtype=torch.uint8),
        host_v=torch.empty((0,), dtype=torch.uint8),
        index_tensors={"qsa_indexer": fp8_t},
        kind="prefix",
    )
    out_file = tmp_path / "fp8_snap.okvp1"
    snap.save_okvp1(out_file)
    loaded = OasisKVSnapshot.load_okvp1(out_file, verify_crc=True)
    assert loaded.index_tensors["qsa_indexer"].dtype == torch.float8_e4m3fn
    assert torch.equal(
        loaded.index_tensors["qsa_indexer"].view(torch.uint8),
        fp8_t.view(torch.uint8),
    )

    sliced = loaded.slice_blocks(2)
    assert sliced.n_blocks == 2
    assert sliced.seq_len == 32
    assert sliced.host_k.numel() == 0
    assert sliced.index_tensors["qsa_indexer"].shape == (2, 1, 2, 4, 32)
    assert torch.equal(
        sliced.index_tensors["qsa_indexer"].view(torch.uint8),
        fp8_t[:, :, :2].view(torch.uint8),
    )


# ---------------------------------------------------------------------------
# 2. vLLM v0.35.0 dense single-group + SWA + MambaManager compat
# ---------------------------------------------------------------------------
def test_v035_dense_single_group_preserves_v2_sig_and_roundtrips(tmp_path: Path) -> None:
    bs, hkv, hd, nl = 16, 2, 64, 2
    spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16)
    g0 = KVCacheGroup(
        kv_cache_specs={f"layers.{i}": spec for i in range(nl)},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g0])
    extra = {
        "cache_mode": "nvme",
        "pcie_quant": "int8",
        "prefix_cache_dir": str(tmp_path / "cache"),
        "prefix_cache_nvme_gb": 1.0,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="Qwen/Qwen3-8B", block_size=bs, num_q_heads=4, num_kv_heads=hkv, head_dim=hd, num_layers=nl, extra_cfg=extra
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    assert not sched.is_hma
    assert sched.config_sig["vllm_connector"] == "okvp1_kv_v2"

    # vLLM 0.35 4D [B, 2*H, N, D] KV tensor layout
    src_kv = {f"layers.{i}": torch.randn(8, 2 * hkv, bs, hd, dtype=torch.bfloat16) for i in range(nl)}
    worker.register_kv_caches(src_kv)

    toks = list(range(100, 133))  # 33 tokens -> 32 aligned (2 blocks)
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    for lname, t in src_kv.items():
        worker.save_kv_layer(lname, t)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Cold restart
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = {f"layers.{i}": torch.zeros_like(src_kv[f"layers.{i}"]) for i in range(nl)}
    worker2.register_kv_caches(dst_kv)

    req2 = _make_req("r2", toks, [[4, 5, 6]])
    matched, is_async = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32 and not is_async
    sched2.update_state_after_alloc(req2, _make_blocks([[4, 5, 6]]), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r2": 1}, finished=[]))
    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    for i in range(nl):
        torch.testing.assert_close(dst_kv[f"layers.{i}"][[4, 5]], src_kv[f"layers.{i}"][[1, 2]], atol=0.1, rtol=0.05)


def test_v035_hma_full_plus_swa_manager_params_roundtrip(tmp_path: Path) -> None:
    bs = 16
    full_spec = AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    swa_spec = AttentionSpec(block_size=bs, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    g_full = KVCacheGroup(
        kv_cache_specs={"layers.0": full_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    g_swa = KVCacheGroup(
        kv_cache_specs={"layers.1": swa_spec},
        manager_config=ManagerConfig(
            SlidingWindowManager,
            SlidingWindowManager.Params(sliding_window=32, extra_retained_tokens=4),
        ),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g_full, g_swa])
    extra = {
        "cache_mode": "ram",
        "pcie_quant": "none",
        "prefix_cache_ram_gb": 0.25,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="google/gemma-4-26B", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)
    assert sched.is_hma
    assert sched.group_config_sigs[0]["vllm_connector"] == "okvp1_hma_v1"
    assert sched.group_config_sigs[1]["hma_group_kind"] == "swa"
    assert sched.group_config_sigs[1]["sliding_window"] == 32
    assert sched.group_config_sigs[1]["extra_retained_tokens"] == 4

    src_kv = {
        "layers.0": torch.randn(10, 4, bs, 64, dtype=torch.bfloat16),
        "layers.1": torch.randn(10, 4, bs, 32, dtype=torch.bfloat16),
    }
    worker.register_kv_caches(src_kv)
    # 65 tokens -> 4 blocks (64 tokens); SWA window=32, extra=4 -> req_start = 1, so block 0 may be null (0).
    toks = list(range(10, 75))
    blks1 = [[1, 2, 3, 4, 5], [0, 2, 3, 4, 5]]
    req1 = _make_req("r1", toks, blks1)
    sched.update_state_after_alloc(req1, _make_blocks(blks1), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    for ln, t in src_kv.items():
        worker.save_kv_layer(ln, t)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    dst_kv = {k: torch.zeros_like(v) for k, v in src_kv.items()}
    worker.register_kv_caches(dst_kv)
    blks2 = [[6, 7, 8, 9, 5], [0, 7, 8, 9, 5]]
    req2 = _make_req("r2", toks, blks2)
    matched, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == 64
    sched.update_state_after_alloc(req2, _make_blocks(blks2), matched)
    meta2 = sched.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker.bind_connector_metadata(meta2)
    worker.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker.clear_connector_metadata()

    assert torch.equal(dst_kv["layers.0"][[6, 7, 8, 9]], src_kv["layers.0"][[1, 2, 3, 4]])
    assert torch.equal(dst_kv["layers.1"][[7, 8, 9]], src_kv["layers.1"][[2, 3, 4]])
    assert torch.equal(dst_kv["layers.1"][0], torch.zeros_like(dst_kv["layers.1"][0]))


@pytest.mark.parametrize("enable_pc,expected_mode", [(False, "none"), (True, "align")])
def test_v035_mamba_manager_params_infers_cache_mode(enable_pc: bool, expected_mode: str) -> None:
    bs = 16
    g_full = KVCacheGroup(
        kv_cache_specs={"attn.0": AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    g_mamba = KVCacheGroup(
        kv_cache_specs={
            "gdn.0": MambaSpec(
                block_size=bs,
                shapes=((4, 8), (2, 16, 16)),
                dtypes=(torch.bfloat16, torch.float32),
                state_alignment=16,
            )
        },
        manager_config=ManagerConfig(MambaManager, MambaManager.Params(enable_prefix_caching=enable_pc)),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g_full, g_mamba])
    vcfg = _make_vllm_config(
        model="Qwen/Qwen3.6-35B",
        block_size=bs,
        extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.25},
    )
    conn = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    assert conn.has_recurrent_groups
    assert conn.group_config_sigs[0]["vllm_connector"] == "okvp1_hma_v2"
    assert conn.group_config_sigs[1]["mamba_cache_mode"] == expected_mode


# ---------------------------------------------------------------------------
# 3. Qwen4-35B-A3B QSA full end-to-end tests (vLLM v0.35.0)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pcie_quant", ["int8", "wht_int4", "none"])
@pytest.mark.parametrize("idx_dtype_name", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("standalone_indexer", [False, True])
@pytest.mark.parametrize("idx_layout", ["BHNC", "BNHC", "BNC"])
def test_v035_qwen4_qsa_post_forward_save_and_cold_nvme_restore(
    tmp_path: Path,
    pcie_quant: str,
    idx_dtype_name: str,
    standalone_indexer: bool,
    idx_layout: str,
) -> None:
    if idx_dtype_name == "float8_e4m3fn" and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch FP8 unavailable")
    idx_dtype = getattr(torch, idx_dtype_name)
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    states_per_blk = bs // cr
    num_qsa, num_gdn = 2, 2

    groups = _make_qwen4_v35_groups(
        block_size=bs,
        compress_ratio=cr,
        num_qsa_layers=num_qsa,
        num_gdn_layers=num_gdn,
        num_kv_heads=hkv,
        head_dim=hd,
        idx_head_dim=idx_hd,
        kv_dtype=torch.bfloat16,
        idx_dtype=idx_dtype,
        mamba_enable_prefix_caching=False,
        standalone_indexer_group=standalone_indexer,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "nvme",
        "pcie_quant": pcie_quant,
        "prefix_cache_dir": str(tmp_path / "qwen4_nvme"),
        "prefix_cache_nvme_gb": 1.0,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-35B-A3B", block_size=bs, head_dim=hd, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    assert sched.is_hma
    assert sched.has_recurrent_groups
    assert sched.has_qsa_indexer_groups
    assert sched.has_scratch_groups
    assert sched.group_config_sigs[0]["vllm_connector"] == "okvp1_hma_v3"

    # Scratch group (CircularBufferManager, last group) must be excluded from loaded group IDs.
    scratch_gid = len(groups) - 1
    loaded_gids = sched.get_loaded_kv_cache_group_ids(SimpleNamespace(request_id="r1"))
    assert scratch_gid not in loaded_gids
    assert set(loaded_gids) == set(range(scratch_gid))

    def _make_worker_kv_caches(fill_random: bool) -> dict[str, Any]:
        caches: dict[str, Any] = {}
        gen = torch.Generator().manual_seed(42)
        for i in range(num_qsa):
            if fill_random:
                caches[f"model.layers.{i}.self_attn"] = torch.randn(
                    12, 2 * hkv, bs, hd, dtype=torch.bfloat16, generator=gen
                )
                raw_idx = torch.randn(12, 1, states_per_blk, idx_hd, dtype=torch.float32, generator=gen).to(idx_dtype)
            else:
                caches[f"model.layers.{i}.self_attn"] = torch.zeros(12, 2 * hkv, bs, hd, dtype=torch.bfloat16)
                raw_idx = torch.zeros(12, 1, states_per_blk, idx_hd, dtype=idx_dtype)
            if idx_layout == "BHNC":
                caches[f"model.layers.{i}.self_attn.indexer.compressed"] = raw_idx
            elif idx_layout == "BNHC":
                caches[f"model.layers.{i}.self_attn.indexer.compressed"] = raw_idx.transpose(1, 2).contiguous()
            else:
                caches[f"model.layers.{i}.self_attn.indexer.compressed"] = raw_idx.squeeze(1).contiguous()
            # CircularBufferManager scratch ring tensor (should be completely ignored by OasisKVConnector)
            caches[f"model.layers.{i}.self_attn.indexer.raw_ring"] = torch.full(
                (4, 1, cr, idx_hd), 7.0, dtype=torch.float32
            ).to(idx_dtype)
        for i in range(num_gdn):
            if fill_random:
                s0 = torch.randn(6, 4, 8, dtype=torch.bfloat16, generator=gen)
                s1 = torch.randn(6, 2, 16, 16, dtype=torch.float32, generator=gen)
            else:
                s0 = torch.zeros(6, 4, 8, dtype=torch.bfloat16)
                s1 = torch.zeros(6, 2, 16, 16, dtype=torch.float32)
            caches[f"model.layers.{i}.linear_attn"] = (s0, s1)
        return caches

    src_kv = _make_worker_kv_caches(fill_random=True)
    worker.register_kv_caches(src_kv)

    # Exact-aligned prompt of 32 tokens (2 blocks) -> captures recurrent state at L=32.
    # NOTE: Intentionally do NOT call save_kv_layer() at all (mirrors Qwen4ExpQSABackend.supports_kv_connector()==False)!
    toks1 = list(range(1000, 1032))
    if standalone_indexer:
        blks1 = [[1, 2], [3, 4], [2], [1]]
    else:
        blks1 = [[1, 2], [2], [1]]
    req1 = _make_req("r1", toks1, blks1)
    sched.update_state_after_alloc(req1, _make_blocks(blks1), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks1)}))
    assert len(meta1.saves) == 1

    worker.bind_connector_metadata(meta1)
    # Zero save_kv_layer() calls — post-forward wait_for_save() captures QSA main + QSA indexer + GDN!
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Cold restart: new scheduler + new worker loading from NVMe
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = _make_worker_kv_caches(fill_random=False)
    ring_before = [dst_kv[f"model.layers.{i}.self_attn.indexer.raw_ring"].clone() for i in range(num_qsa)]
    worker2.register_kv_caches(dst_kv)

    # Turn 2 extends the 32-token prefix with a new suffix token.
    toks2 = toks1 + [9999]
    if standalone_indexer:
        blks2 = [[5, 6, 7], [8, 9, 10], [4], [2]]
    else:
        blks2 = [[5, 6, 7], [4], [2]]
    req2 = _make_req("r2", toks2, blks2)
    matched, is_async = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32 and not is_async
    sched2.update_state_after_alloc(req2, _make_blocks(blks2), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    assert len(meta2.loads) == 1 and not meta2.loads[0].failed

    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    # Verify QSA main KV (exact for none, quantized close for int8/wht_int4)
    for i in range(num_qsa):
        dst_m = dst_kv[f"model.layers.{i}.self_attn"][[5, 6]]
        src_m = src_kv[f"model.layers.{i}.self_attn"][[1, 2]]
        if pcie_quant == "none":
            assert torch.equal(dst_m, src_m)
        elif pcie_quant == "int8":
            torch.testing.assert_close(dst_m, src_m, atol=0.1, rtol=0.05)
        else:
            cos = torch.nn.functional.cosine_similarity(dst_m.float().reshape(-1), src_m.float().reshape(-1), dim=0)
            assert float(cos) > 0.98

        # QSA compressed indexer keys MUST be bit-exact lossless regardless of pcie_quant!
        idx_dst_blks = [8, 9] if standalone_indexer else [5, 6]
        idx_src_blks = [3, 4] if standalone_indexer else [1, 2]
        assert torch.equal(
            dst_kv[f"model.layers.{i}.self_attn.indexer.compressed"][idx_dst_blks].view(torch.uint8),
            src_kv[f"model.layers.{i}.self_attn.indexer.compressed"][idx_src_blks].view(torch.uint8),
        )
        # CircularBufferManager scratch ring must remain completely untouched
        assert torch.equal(
            dst_kv[f"model.layers.{i}.self_attn.indexer.raw_ring"].view(torch.uint8),
            ring_before[i].view(torch.uint8),
        )

    # GDN recurrent states MUST be bit-exact lossless!
    for i in range(num_gdn):
        for s_idx in range(2):
            assert torch.equal(
                dst_kv[f"model.layers.{i}.linear_attn"][s_idx][4],
                src_kv[f"model.layers.{i}.linear_attn"][s_idx][2],
            )


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch FP8 unavailable")
@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_v035_qwen4_fp8_main_kv_and_subprefix_slice(tmp_path: Path, pcie_quant: str) -> None:
    """Verify FP8 QSA main K/V + FP8 indexer + sub-prefix slicing in single-group QSA (no recurrent)."""
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    qsa_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=bs,
        num_kv_heads=1,
        head_size=idx_hd,
        head_size_v=0,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=cr,
        cache_role=SparseCacheRole.INDEXER,
    )
    g0 = KVCacheGroup(
        kv_cache_specs={"l0.attn": qsa_spec, "l0.idx": idx_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g0])
    extra = {
        "cache_mode": "ram",
        "pcie_quant": pcie_quant,
        "prefix_cache_ram_gb": 0.25,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="Qwen/Qwen4-FP8", block_size=bs, cache_dtype="fp8", head_dim=hd, extra_cfg=extra
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)
    assert sched.is_hma and sched.has_qsa_indexer_groups

    src_kv = {
        "l0.attn": torch.randn(10, 2 * hkv, bs, hd).to(torch.float8_e4m3fn),
        "l0.idx": torch.randn(10, 1, bs // cr, idx_hd).to(torch.float8_e4m3fn),
    }
    worker.register_kv_caches(src_kv)

    # Save 3-block (48-token) prefix
    toks_long = list(range(500, 549))
    req1 = _make_req("r1", toks_long, [[1, 2, 3, 4]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3, 4]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks_long)}))
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Query a 2-block sub-prefix (32 tokens + 1 divergent token -> slices 3-block snapshot to 2 blocks!)
    dst_kv = {
        "l0.attn": torch.zeros_like(src_kv["l0.attn"]),
        "l0.idx": torch.zeros_like(src_kv["l0.idx"]),
    }
    worker.register_kv_caches(dst_kv)
    toks_short = toks_long[:32] + [8888]
    req2 = _make_req("r2", toks_short, [[6, 7, 8]])
    matched, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched.update_state_after_alloc(req2, _make_blocks([[6, 7, 8]]), matched)
    meta2 = sched.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker.bind_connector_metadata(meta2)
    worker.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker.clear_connector_metadata()

    # Indexer sub-prefix slice MUST be bit-exact FP8!
    assert torch.equal(dst_kv["l0.idx"][[6, 7]].view(torch.uint8), src_kv["l0.idx"][[1, 2]].view(torch.uint8))
    if pcie_quant == "none":
        assert torch.equal(dst_kv["l0.attn"][[6, 7]].view(torch.uint8), src_kv["l0.attn"][[1, 2]].view(torch.uint8))


# ---------------------------------------------------------------------------
# 4. Adversarial & rejection tests for vLLM v0.35.0
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_manager,params",
    [
        (ChunkedLocalAttentionManager, ChunkedLocalAttentionManager.Params(128)),
        (RSWAManager, RSWAManager.Params(64)),
        (HiSparseHotManager, HiSparseHotManager.Params()),
        (DFlashSlidingWindowManager, DFlashSlidingWindowManager.Params(64)),
        (SlidingWindowManager, SlidingWindowManager.Params(sliding_window=32, bounded_replay=True)),
        (SlidingWindowManager, SlidingWindowManager.Params(sliding_window=32, rebuilt_by_replay=True)),
    ],
)
def test_v035_rejects_unsupported_managers(bad_manager: type, params: Any) -> None:
    bs = 16
    g_full = KVCacheGroup(
        kv_cache_specs={"l0": AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    g_bad = KVCacheGroup(
        kv_cache_specs={"l1": AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)},
        manager_config=ManagerConfig(bad_manager, params),
        block_size=bs,
    )
    vcfg = _make_vllm_config(extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})
    with pytest.raises(ValueError):
        OasisKVConnector(
            vcfg,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[g_full, g_bad]),
            share_process_cache=False,
        )


@pytest.mark.parametrize(
    "bad_spec",
    [
        MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, cache_role=None),
        MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, cache_role=SparseCacheRole.SPARSE
        ),
        HiddenStateCacheSpec(block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16),
        HiSparsePageSpec(block_size=16),
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, head_size_v=32, dtype=torch.bfloat16),
        AttentionSpec(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16, tokens_per_state=4),
    ],
)
def test_v035_rejects_unsupported_specs(bad_spec: Any) -> None:
    bs = 16
    g_full = KVCacheGroup(
        kv_cache_specs={"l0": AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    g_bad = KVCacheGroup(
        kv_cache_specs={"l1": bad_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    vcfg = _make_vllm_config(extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})
    with pytest.raises(ValueError):
        OasisKVConnector(
            vcfg,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[g_full, g_bad]),
            share_process_cache=False,
        )


def test_v035_rejects_hisparse_flags_and_pp_qsa(tmp_path: Path) -> None:
    bs = 16
    spec = AttentionSpec(block_size=bs, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    vcfg = _make_vllm_config(extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})

    # host_resident=True
    g_host = KVCacheGroup(
        kv_cache_specs={"l0": spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
        host_resident=True,
    )
    with pytest.raises(ValueError, match="host_resident"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g_host]), share_process_cache=False
        )

    # enable_kv_transfer=False
    g_no_xfer = KVCacheGroup(
        kv_cache_specs={"l0": spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
        enable_kv_transfer=False,
    )
    with pytest.raises(ValueError, match="enable_kv_transfer"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g_no_xfer]), share_process_cache=False
        )

    # Single-group CircularBufferManager
    g_ring = KVCacheGroup(
        kv_cache_specs={"l0": AttentionSpec(block_size=4, num_kv_heads=1, head_size=32, head_size_v=0, dtype=torch.bfloat16)},
        manager_config=ManagerConfig(CircularBufferManager, CircularBufferManager.Params()),
        block_size=4,
    )
    with pytest.raises(ValueError, match="CircularBufferManager"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g_ring]), share_process_cache=False
        )

    # QSA indexer + pp_size > 1
    qsa_groups = _make_qwen4_v35_groups(num_gdn_layers=0)
    # Remove empty gdn group so only QSA + ring remain
    qsa_no_rec = [qsa_groups[0], qsa_groups[2]]
    vcfg_pp = _make_vllm_config(
        pp_size=2,
        extra_cfg={"cache_mode": "nvme", "prefix_cache_dir": str(tmp_path / "pp"), "prefix_cache_nvme_gb": 1.0},
    )
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        OasisKVConnector(
            vcfg_pp,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=qsa_no_rec),
            share_process_cache=False,
        )


def test_v035_qsa_indexer_signature_isolates_dtype_and_rejects_mismatched_buffer(tmp_path: Path) -> None:
    g_bf16 = _make_qwen4_v35_groups(idx_dtype=torch.bfloat16)
    g_f16 = _make_qwen4_v35_groups(idx_dtype=torch.float16)
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "iso"),
        "prefix_cache_nvme_gb": 1.0,
    }
    vcfg = _make_vllm_config(extra_cfg=extra)
    c1 = OasisKVConnector(
        vcfg, KVConnectorRole.WORKER, kv_cache_config=SimpleNamespace(kv_cache_groups=g_bf16), share_process_cache=False
    )
    c2 = OasisKVConnector(
        vcfg, KVConnectorRole.WORKER, kv_cache_config=SimpleNamespace(kv_cache_groups=g_f16), share_process_cache=False
    )
    assert c1.group_config_sigs[0]["qsa_indexer_dtype"] == "bfloat16"
    assert c2.group_config_sigs[0]["qsa_indexer_dtype"] == "float16"
    assert c1.group_config_sigs[0] != c2.group_config_sigs[0]

    # Wrong dtype tensor passed to register_kv_caches fails loudly
    with pytest.raises(ValueError, match="dtype"):
        c1.register_kv_caches(
            {"model.layers.0.self_attn.indexer.compressed": torch.zeros(4, 1, 4, 32, dtype=torch.float16)}
        )


# ---------------------------------------------------------------------------
# 5. Codex Sol Round 1 P1 regression tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch FP8 unavailable")
@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_v035_qsa_uint8_fp8_storage_roundtrip(tmp_path: Path, pcie_quant: str) -> None:
    """P1 #1: Live vLLM v0.35.0 QSA FP8 stores K/V as uint8 bytes with KVQuantMode.FP8_PER_TENSOR."""
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    qsa_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=bs,
        num_kv_heads=1,
        head_size=idx_hd,
        head_size_v=0,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=cr,
        cache_role=SparseCacheRole.INDEXER,
    )
    g0 = KVCacheGroup(
        kv_cache_specs={"l0.attn": qsa_spec, "l0.idx": idx_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g0])
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / f"uint8_fp8_{pcie_quant}"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": pcie_quant,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="Qwen/Qwen4-FP8-U8", block_size=bs, cache_dtype="fp8_e4m3", head_dim=hd, extra_cfg=extra
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    assert sched.group_config_sigs[0]["kv_storage_dtype"] == "uint8"
    assert sched.group_config_sigs[0]["kv_quant_mode"] == "FP8_PER_TENSOR"
    assert sched.group_config_sigs[0]["fp8_semantic_dtype"] == "float8_e4m3fn"

    # Build upstream QSA uint8 KV buffer holding concrete E4M3 values including -1.0 (byte 0xb8) and -2.0 (byte 0xc0).
    torch.manual_seed(123)
    raw_fp8 = torch.randn(10, 2 * hkv, bs, hd).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    raw_fp8[1, 0, 0, 0] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn)
    raw_fp8[1, 0, 0, 1] = torch.tensor(0.5, dtype=torch.float8_e4m3fn)
    raw_fp8[1, 0, 0, 2] = torch.tensor(-2.0, dtype=torch.float8_e4m3fn)
    raw_fp8[2, hkv, 3, 7] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn)

    src_kv = {
        "l0.attn": raw_fp8.view(torch.uint8).clone(),
        "l0.idx": torch.randn(10, 1, bs // cr, idx_hd).to(torch.float8_e4m3fn),
    }

    # Passing native float8_e4m3fn when spec expects uint8 storage MUST fail loudly
    with pytest.raises(ValueError, match="dtype"):
        worker.register_kv_caches({"l0.attn": raw_fp8.clone(), "l0.idx": src_kv["l0.idx"]})

    worker.register_kv_caches(src_kv)
    toks = list(range(900, 933))
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Restore via NVMe (fresh connector instances, share_process_cache=False) to exercise full OKVP1 serialization too.
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = {
        "l0.attn": torch.zeros_like(src_kv["l0.attn"]),
        "l0.idx": torch.zeros_like(src_kv["l0.idx"]),
    }
    worker2.register_kv_caches(dst_kv)
    req2 = _make_req("r2", toks, [[5, 6, 7]])
    matched, _ = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched2.update_state_after_alloc(req2, _make_blocks([[5, 6, 7]]), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    assert dst_kv["l0.attn"].dtype == torch.uint8
    assert torch.equal(dst_kv["l0.idx"][[5, 6]].view(torch.uint8), src_kv["l0.idx"][[1, 2]].view(torch.uint8))

    dst_f = dst_kv["l0.attn"][[5, 6]].view(torch.float8_e4m3fn).float()
    src_f = src_kv["l0.attn"][[1, 2]].view(torch.float8_e4m3fn).float()
    if pcie_quant == "none":
        assert torch.equal(dst_kv["l0.attn"][[5, 6]], src_kv["l0.attn"][[1, 2]])
        assert float(dst_f[0, 0, 0, 0]) == -1.0
        assert float(dst_f[0, 0, 0, 1]) == 0.5
        assert float(dst_f[0, 0, 0, 2]) == -2.0
    elif pcie_quant == "int8":
        torch.testing.assert_close(dst_f, src_f, atol=0.15, rtol=0.1)
        assert abs(float(dst_f[0, 0, 0, 0]) - (-1.0)) < 0.15
    else:
        cos = torch.nn.functional.cosine_similarity(dst_f.reshape(-1), src_f.reshape(-1), dim=0)
        assert float(cos) > 0.96
        assert abs(float(dst_f[0, 0, 0, 0]) - (-1.0)) < 0.5


@pytest.mark.parametrize(
    "spec_dtype,qmode,cache_dtype",
    [
        (torch.uint8, KVQuantMode.NVFP4, "fp8"),
        (torch.uint8, KVQuantMode.INT8_PER_TOKEN_HEAD, "int8"),
        (torch.uint8, KVQuantMode.CUSTOM, "fp8"),
        (torch.uint8, KVQuantMode.NONE, "auto"),
    ],
)
def test_v035_rejects_unsupported_kv_quant_mode_and_non_fp8_uint8(
    spec_dtype: torch.dtype, qmode: KVQuantMode, cache_dtype: str
) -> None:
    bs = 16
    bad_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=2,
        head_size=64,
        dtype=spec_dtype,
        kv_quant_mode=qmode,
    )
    g0 = KVCacheGroup(
        kv_cache_specs={"l0": bad_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    vcfg = _make_vllm_config(cache_dtype=cache_dtype, extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})
    with pytest.raises(ValueError):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g0]), share_process_cache=False
        )


def test_v034_pp_stage_empty_layer_names_does_not_claim_remote_layers(tmp_path: Path) -> None:
    """P1 #2: v0.34 PP stage owning 0 layers in a UniformTypeKVCacheSpecs group must NOT claim remote layers."""

    class FullAttentionSpec:
        def __init__(self, bs: int, hkv: int, hd: int, dtype: torch.dtype) -> None:
            self.block_size = bs
            self.num_kv_heads = hkv
            self.head_size = hd
            self.dtype = dtype

    class UniformTypeKVCacheSpecs:
        def __init__(self, kv_cache_specs: dict[str, Any]) -> None:
            self.kv_cache_specs = kv_cache_specs

    bs, hkv, hd = 16, 2, 64
    spec_local = FullAttentionSpec(bs, hkv, hd, torch.bfloat16)
    spec_remote = FullAttentionSpec(bs, hkv, hd, torch.bfloat16)
    wrapped_g0 = UniformTypeKVCacheSpecs({"local.0": spec_local})
    wrapped_g1 = UniformTypeKVCacheSpecs({"remote.0": spec_remote})

    kv_cfg_global = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["local.0"], kv_cache_spec=wrapped_g0),
            SimpleNamespace(layer_names=["remote.0"], kv_cache_spec=wrapped_g1),
        ]
    )
    # Upstream v0.34 PP projection leaves wrapped global specs while projecting layer_names=[] on non-owning stages.
    kv_cfg_stage0 = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["local.0"], kv_cache_spec=wrapped_g0),
            SimpleNamespace(layer_names=[], kv_cache_spec=wrapped_g1),
        ]
    )
    kv_cfg_stage1 = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=[], kv_cache_spec=wrapped_g0),
            SimpleNamespace(layer_names=["remote.0"], kv_cache_spec=wrapped_g1),
        ]
    )
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "pp_v034"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }

    def _pp_vcfg(pp_rank: int) -> Any:
        c = _make_vllm_config(
            model="test/pp-v034", block_size=bs, head_dim=hd, pp_size=2, extra_cfg=extra
        )
        c.parallel_config.pp_rank = pp_rank
        return c

    sched = OasisKVConnector(_pp_vcfg(0), KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_global, share_process_cache=False)
    worker0 = OasisKVConnector(_pp_vcfg(0), KVConnectorRole.WORKER, kv_cache_config=kv_cfg_stage0, share_process_cache=False)
    worker1 = OasisKVConnector(_pp_vcfg(1), KVConnectorRole.WORKER, kv_cache_config=kv_cfg_stage1, share_process_cache=False)

    assert worker0._groups[0].layer_names == ["local.0"]
    assert worker0._groups[0].num_layers == 1
    assert worker0._groups[1].layer_names == []
    assert worker0._groups[1].num_layers == 0
    assert "remote.0" not in worker0._layer_name_to_group_and_idx

    assert worker1._groups[0].layer_names == []
    assert worker1._groups[0].num_layers == 0
    assert worker1._groups[1].layer_names == ["remote.0"]
    assert worker1._groups[1].num_layers == 1
    assert "local.0" not in worker1._layer_name_to_group_and_idx

    # Synchronous save + load on BOTH PP workers with ONLY their stage-owned layer registered must succeed!
    src_kv0 = {"local.0": torch.randn(2, 8, bs, hkv, hd, dtype=torch.bfloat16)}
    src_kv1 = {"remote.0": torch.randn(2, 8, bs, hkv, hd, dtype=torch.bfloat16)}
    worker0.register_kv_caches(src_kv0)
    worker1.register_kv_caches(src_kv1)

    toks = list(range(100, 133))
    req1 = _make_req("r1", toks, [[1, 2, 3], [1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3], [1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))

    worker0.bind_connector_metadata(meta1)
    worker0.save_kv_layer("local.0", src_kv0["local.0"], None)
    worker0.wait_for_save()
    worker0.clear_connector_metadata()

    worker1.bind_connector_metadata(meta1)
    worker1.save_kv_layer("remote.0", src_kv1["remote.0"], None)
    worker1.wait_for_save()
    worker1.clear_connector_metadata()

    dst_kv0 = {"local.0": torch.zeros_like(src_kv0["local.0"])}
    dst_kv1 = {"remote.0": torch.zeros_like(src_kv1["remote.0"])}
    worker0.register_kv_caches(dst_kv0)
    worker1.register_kv_caches(dst_kv1)

    req2 = _make_req("r2", toks, [[4, 5, 6], [4, 5, 6]])
    matched, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched.update_state_after_alloc(req2, _make_blocks([[4, 5, 6], [4, 5, 6]]), matched)
    meta2 = sched.build_connector_meta(_make_sched_out([req2], {"r2": 1}))

    worker0.bind_connector_metadata(meta2)
    worker0.start_load_kv(SimpleNamespace(kv_caches=dst_kv0))
    worker0.wait_for_layer_load("local.0")
    worker0.clear_connector_metadata()

    worker1.bind_connector_metadata(meta2)
    worker1.start_load_kv(SimpleNamespace(kv_caches=dst_kv1))
    worker1.wait_for_layer_load("remote.0")
    worker1.clear_connector_metadata()

    assert torch.equal(dst_kv0["local.0"][:, [4, 5]], src_kv0["local.0"][:, [1, 2]])
    assert torch.equal(dst_kv1["remote.0"][:, [4, 5]], src_kv1["remote.0"][:, [1, 2]])


def test_v035_pp_stage_empty_kv_cache_specs_with_unprojected_specs(tmp_path: Path) -> None:
    """P1 #2: v0.35 PP stage owning 0 layers (`kv_cache_specs={}` + `unprojected_specs`) owns 0 layers cleanly."""
    bs, hkv, hd = 16, 2, 64
    spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16)
    g_local = KVCacheGroup(
        kv_cache_specs={"local.0": spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    g_empty = KVCacheGroup(
        kv_cache_specs={},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
        unprojected_specs=(spec,),
    )
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "pp_v035"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="test/pp-v035", block_size=bs, head_dim=hd, pp_size=2, extra_cfg=extra
    )
    worker = OasisKVConnector(
        vcfg,
        KVConnectorRole.WORKER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=[g_local, g_empty]),
        share_process_cache=False,
    )
    assert worker._groups[0].layer_names == ["local.0"]
    assert worker._groups[1].layer_names == []
    assert worker._groups[1].num_layers == 0


@pytest.mark.parametrize("schema", ["v034", "v035"])
def test_single_group_swa_enforces_window_validity_and_null_block_protection(schema: str) -> None:
    """P1 #3: Single-group SWA (v0.34 or v0.35) MUST use window-aware HMA SWA path, not full attention."""
    bs, hkv, hd, sw = 16, 2, 64, 16
    if schema == "v034":
        class SlidingWindowSpec:
            def __init__(self) -> None:
                self.block_size = bs
                self.num_kv_heads = hkv
                self.head_size = hd
                self.sliding_window = sw
                self.dtype = torch.bfloat16

        g0 = SimpleNamespace(layer_names=["l0"], kv_cache_spec=SlidingWindowSpec())
    else:
        g0 = KVCacheGroup(
            kv_cache_specs={"l0": AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16)},
            manager_config=ManagerConfig(SlidingWindowManager, SlidingWindowManager.Params(sliding_window=sw)),
            block_size=bs,
        )

    kv_cfg = SimpleNamespace(kv_cache_groups=[g0])
    extra = {
        "cache_mode": "ram",
        "pcie_quant": "none",
        "prefix_cache_ram_gb": 0.25,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model=f"test/swa-only-{schema}", block_size=bs, head_dim=hd, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    assert sched.is_hma is True
    assert tuple(g.kind for g in sched._groups) == ("swa",)

    # Save a 48-token prefix where block 0 is evicted null block (0) and live blocks are [2, 3].
    src_kv = {"l0": torch.randn(2, 8, bs, hkv, hd, dtype=torch.bfloat16)}
    src_kv["l0"][:, 0].fill_(77.0)  # sentinel in null block 0
    worker.register_kv_caches(src_kv)
    toks_48 = list(range(400, 449))
    req1 = _make_req("r1", toks_48, [[0, 2, 3, 4]])
    sched.update_state_after_alloc(req1, _make_blocks([[0, 2, 3, 4]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks_48)}))
    worker.bind_connector_metadata(meta1)
    worker.save_kv_layer("l0", src_kv["l0"], None)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Sub-prefix of 16 tokens falls strictly in evicted block 0 -> MUST NOT hit (would serve garbage)!
    req_sub = _make_req("r_sub", toks_48[:16] + [9999], [[5, 6]])
    matched_sub, _ = sched.get_num_new_matched_tokens(req_sub, 0)
    assert matched_sub == 0

    # Exact 48-token hit restores live blocks [5, 6] from [2, 3] and NEVER overwrites null block 0!
    dst_kv = {"l0": torch.zeros_like(src_kv["l0"])}
    dst_kv["l0"][:, 0].fill_(-42.0)
    worker.register_kv_caches(dst_kv)
    req2 = _make_req("r2", toks_48, [[0, 5, 6, 7]])
    matched, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == 48
    sched.update_state_after_alloc(req2, _make_blocks([[0, 5, 6, 7]]), matched)
    meta2 = sched.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker.bind_connector_metadata(meta2)
    worker.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker.wait_for_layer_load("l0")
    worker.clear_connector_metadata()

    assert torch.equal(dst_kv["l0"][:, [5, 6]], src_kv["l0"][:, [2, 3]])
    assert torch.all(dst_kv["l0"][:, 0] == -42.0)


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch FP8 unavailable")
def test_v035_per_layer_precision_and_layer_identity_namespace_isolation(tmp_path: Path) -> None:
    """P1 #4: Per-layer skip-layers precision & layer identity isolate all group namespaces; mixed group rejected."""
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "p4"),
        "prefix_cache_nvme_gb": 1.0,
    }
    # Identical global cache_dtype="fp8" for all runs (mirrors --kv-cache-dtype fp8 + --kv-cache-dtype-skip-layers).
    vcfg = _make_vllm_config(model="Qwen/Qwen4-Skip", block_size=bs, cache_dtype="fp8", head_dim=hd, extra_cfg=extra)

    def _make_pair(qsa_dtype: torch.dtype, qmode: KVQuantMode, qsa_names: list[str]) -> list[KVCacheGroup]:
        qsa_spec = AttentionSpec(
            block_size=bs,
            num_kv_heads=hkv,
            head_size=hd,
            dtype=qsa_dtype,
            kv_quant_mode=qmode,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
        )
        idx_spec = MLAAttentionSpec(
            block_size=bs,
            num_kv_heads=1,
            head_size=idx_hd,
            head_size_v=0,
            dtype=torch.bfloat16,
            tokens_per_state=cr,
            cache_role=SparseCacheRole.INDEXER,
        )
        g_qsa = KVCacheGroup(
            kv_cache_specs={
                **{n: qsa_spec for n in qsa_names},
                **{f"{n}.idx": idx_spec for n in qsa_names},
            },
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=bs,
        )
        g_gdn = KVCacheGroup(
            kv_cache_specs={
                "gdn.0": MambaSpec(
                    block_size=bs,
                    shapes=((3, 16), (4, 8, 8)),
                    dtypes=(torch.bfloat16, torch.float32),
                    mamba_type="GDN",
                )
            },
            manager_config=ManagerConfig(MambaManager, MambaManager.Params(enable_prefix_caching=False)),
            block_size=bs,
        )
        return [g_qsa, g_gdn]

    c_bf16 = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_pair(torch.bfloat16, KVQuantMode.NONE, ["l0", "l1"])),
        share_process_cache=False,
    )
    c_fp8u8 = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_pair(torch.uint8, KVQuantMode.FP8_PER_TENSOR, ["l0", "l1"])),
        share_process_cache=False,
    )
    c_diff_layers = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_pair(torch.bfloat16, KVQuantMode.NONE, ["l0", "l2"])),
        share_process_cache=False,
    )
    c_reordered = OasisKVConnector(
        vcfg,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(kv_cache_groups=_make_pair(torch.bfloat16, KVQuantMode.NONE, ["l1", "l0"])),
        share_process_cache=False,
    )

    # Both QSA group (0) AND companion GDN group (1) namespaces MUST differ across precision and layer-identity changes!
    assert c_bf16._groups[0].namespace != c_fp8u8._groups[0].namespace
    assert c_bf16._groups[1].namespace != c_fp8u8._groups[1].namespace
    assert c_bf16._groups[0].namespace != c_diff_layers._groups[0].namespace
    assert c_bf16._groups[1].namespace != c_diff_layers._groups[1].namespace
    assert c_bf16._groups[0].namespace != c_reordered._groups[0].namespace
    assert c_bf16._groups[1].namespace != c_reordered._groups[1].namespace

    # Non-QSA hybrid with --kv-cache-dtype-skip-layers: same counts per group, different skipped layer names -> distinct!
    bf16_spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16, kv_quant_mode=KVQuantMode.NONE)
    fp8_spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.float8_e4m3fn, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)
    skip_a = [
        KVCacheGroup({"l0": bf16_spec, "l1": bf16_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
        KVCacheGroup({"l2": fp8_spec, "l3": fp8_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
    ]
    skip_b = [
        KVCacheGroup({"l0": bf16_spec, "l2": bf16_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
        KVCacheGroup({"l1": fp8_spec, "l3": fp8_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
    ]
    cs_a = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=skip_a), share_process_cache=False)
    cs_b = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=skip_b), share_process_cache=False)
    assert cs_a._groups[0].namespace != cs_b._groups[0].namespace
    assert cs_a._groups[1].namespace != cs_b._groups[1].namespace

    # Mixing BF16 and uint8/FP8 attention layers inside ONE KVCacheGroup MUST fail loudly!
    g_mixed = KVCacheGroup(
        kv_cache_specs={
            "l0": AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16, kv_quant_mode=KVQuantMode.NONE),
            "l1": AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.uint8, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR),
        },
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    with pytest.raises(ValueError, match="mixed"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g_mixed]), share_process_cache=False
        )


# ---------------------------------------------------------------------------
# 6. Codex Sol Round 2 P1/P2 regression tests
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fnuz"), reason="torch float8_e4m3fnuz unavailable")
@pytest.mark.parametrize("pcie_quant", ["none", "int8", "wht_int4"])
def test_v035_rocm_gfx94_e4m3fnuz_uint8_qsa_roundtrip_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pcie_quant: str
) -> None:
    """Round 2 P1 #1: ROCm gfx94 uint8 FP8 uses float8_e4m3fnuz (not e4m3fn), preserves values, and isolates namespaces."""
    import oasiskv.integrations.vllm.oasiskv_connector as conn_mod

    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    qsa_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=bs,
        num_kv_heads=1,
        head_size=idx_hd,
        head_size_v=0,
        dtype=torch.float8_e4m3fnuz,
        tokens_per_state=cr,
        cache_role=SparseCacheRole.INDEXER,
    )
    g0 = KVCacheGroup(
        kv_cache_specs={"l0.attn": qsa_spec, "l0.idx": idx_spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=[g0])
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / f"rocm_fnuz_{pcie_quant}"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": pcie_quant,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="Qwen/Qwen4-ROCm-FNUZ", block_size=bs, cache_dtype="fp8", head_dim=hd, extra_cfg=extra
    )

    # First check CUDA e4m3fn namespace for isolation comparison.
    monkeypatch.setattr(conn_mod, "_get_platform_fp8_dtype", lambda: torch.float8_e4m3fn)
    sched_cuda = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)

    # Switch platform FP8 dtype to ROCm gfx94 (MI300X) float8_e4m3fnuz.
    monkeypatch.setattr(conn_mod, "_get_platform_fp8_dtype", lambda: torch.float8_e4m3fnuz)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    assert sched.group_config_sigs[0]["fp8_semantic_dtype"] == "float8_e4m3fnuz"
    assert sched._groups[0].namespace != sched_cuda._groups[0].namespace

    # Reproduce Codex Sol's exact [240, 1, 1, 1] + boundary values in float8_e4m3fnuz -> uint8 bytes.
    raw_fnuz = torch.ones(10, 2 * hkv, bs, hd, dtype=torch.float32)
    raw_fnuz[1, 0, 0, 0] = 240.0
    raw_fnuz[1, 0, 0, 1] = 1.0
    raw_fnuz[1, 0, 0, 2] = 1.0
    raw_fnuz[1, 0, 0, 3] = 1.0
    raw_fnuz[1, 0, 1, 0] = -240.0
    raw_fnuz[1, 0, 1, 1] = -1.0
    raw_fnuz[2, hkv, 0, 0] = 240.0
    raw_fnuz_fp8 = raw_fnuz.to(torch.float8_e4m3fnuz)

    src_kv = {
        "l0.attn": raw_fnuz_fp8.view(torch.uint8).clone(),
        "l0.idx": torch.ones(10, 1, bs // cr, idx_hd, dtype=torch.float32).to(torch.float8_e4m3fnuz),
    }
    worker.register_kv_caches(src_kv)

    toks = list(range(1200, 1233))
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    dst_kv = {
        "l0.attn": torch.zeros_like(src_kv["l0.attn"]),
        "l0.idx": torch.zeros_like(src_kv["l0.idx"]),
    }
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2.register_kv_caches(dst_kv)

    req2 = _make_req("r2", toks, [[5, 6, 7]])
    matched, _ = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched2.update_state_after_alloc(req2, _make_blocks([[5, 6, 7]]), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    dst_f = dst_kv["l0.attn"][[5, 6]].view(torch.float8_e4m3fnuz).float()
    assert torch.isfinite(dst_f).all(), "ROCm float8_e4m3fnuz restore produced NaN/Inf!"
    if pcie_quant == "none":
        assert torch.equal(dst_kv["l0.attn"][[5, 6]], src_kv["l0.attn"][[1, 2]])
    elif pcie_quant == "int8":
        assert abs(float(dst_f[0, 0, 0, 0]) - 240.0) <= 16.0
        assert abs(float(dst_f[0, 0, 0, 1]) - 1.0) <= 4.0
        assert abs(float(dst_f[0, 0, 0, 2]) - 1.0) <= 4.0
        assert abs(float(dst_f[0, 0, 0, 3]) - 1.0) <= 4.0
    else:
        assert float(dst_f[0, 0, 0, 0]) > 150.0
        assert abs(float(dst_f[0, 0, 0, 1])) < 50.0
        assert abs(float(dst_f[0, 0, 0, 2])) < 50.0
        assert abs(float(dst_f[0, 0, 0, 3])) < 50.0


def test_v035_rejects_unrecognized_fp8_cache_dtype() -> None:
    """Round 2 P1 #1: Fail closed when uint8 FP8 has an unrecognized/unsupported cache_dtype."""
    bs = 16
    spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    g0 = KVCacheGroup(
        kv_cache_specs={"l0": spec},
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
        block_size=bs,
    )
    vcfg = _make_vllm_config(cache_dtype="fp8_e8m0", extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})
    with pytest.raises(ValueError, match="unsupported FP8 cache_dtype"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g0]), share_process_cache=False
        )


@pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason="torch FP8 unavailable")
def test_v035_dense_single_group_fp8_layer_ordering_and_namespace_isolation(tmp_path: Path) -> None:
    """Round 2 P1 #2: Single-group dense FP8 honors canonical spec order in register_kv_caches and isolates reordered restarts."""
    bs, hkv, hd = 16, 2, 64
    spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    kv_cfg_01 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l0": spec, "l1": spec},
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=bs,
            )
        ]
    )
    kv_cfg_10 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l1": spec, "l0": spec},
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=bs,
            )
        ]
    )
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "dense_fp8_order"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="test/dense-fp8-order", block_size=bs, cache_dtype="fp8", head_dim=hd, num_layers=2, extra_cfg=extra
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_01, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg_01, share_process_cache=False)
    assert not sched.is_hma
    assert sched._config_sig["layer_names"] == ["l0", "l1"]

    # Register in REVERSED dict order {"l1": ..., "l0": ...} — canonical spec order MUST keep l0->0, l1->1!
    src_l0 = torch.full((2, 8, bs, hkv, hd), 1.5, dtype=torch.float32).to(torch.float8_e4m3fn)
    src_l1 = torch.full((2, 8, bs, hkv, hd), -2.0, dtype=torch.float32).to(torch.float8_e4m3fn)
    worker.register_kv_caches({"l1": src_l1, "l0": src_l0})
    assert worker._layer_name_to_idx == {"l0": 0, "l1": 1}

    toks = list(range(2000, 2033))
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    worker.save_kv_layer("l1", src_l1, None)
    worker.save_kv_layer("l0", src_l0, None)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Same spec order [l0, l1] with reversed dict order restores each layer's OWN data cleanly.
    sched_same = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_01, share_process_cache=False)
    worker_same = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg_01, share_process_cache=False)
    dst_l0 = torch.zeros_like(src_l0)
    dst_l1 = torch.zeros_like(src_l1)
    worker_same.register_kv_caches({"l1": dst_l1, "l0": dst_l0})
    req2 = _make_req("r2", toks, [[4, 5, 6]])
    matched_same, _ = sched_same.get_num_new_matched_tokens(req2, 0)
    assert matched_same == 32
    sched_same.update_state_after_alloc(req2, _make_blocks([[4, 5, 6]]), matched_same)
    meta2 = sched_same.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker_same.bind_connector_metadata(meta2)
    worker_same.start_load_kv(SimpleNamespace(kv_caches={"l1": dst_l1, "l0": dst_l0}))
    worker_same.wait_for_layer_load("l0")
    worker_same.wait_for_layer_load("l1")
    worker_same.clear_connector_metadata()
    assert torch.equal(dst_l0[:, [4, 5]].view(torch.uint8), src_l0[:, [1, 2]].view(torch.uint8))
    assert torch.equal(dst_l1[:, [4, 5]].view(torch.uint8), src_l1[:, [1, 2]].view(torch.uint8))

    # Restart with REVERSED spec order [l1, l0] MUST NOT cross-hit!
    sched_rev = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_10, share_process_cache=False)
    assert sched_rev._namespace != sched._namespace
    req3 = _make_req("r3", toks, [[4, 5, 6]])
    matched_rev, _ = sched_rev.get_num_new_matched_tokens(req3, 0)
    assert matched_rev == 0


@pytest.mark.skipif(not hasattr(torch, "float8_e5m2"), reason="torch float8_e5m2 unavailable")
@pytest.mark.parametrize("pcie_quant", ["int8", "wht_int4"])
def test_v035_fp8_e5m2_lossy_restore_clamps_finite_overshoot(tmp_path: Path, pcie_quant: str) -> None:
    """Round 2 P2: WHT-INT4 and INT8 restores clamp finite overshoots to FP8 E5M2 range (zero infinities/NaNs)."""
    bs, hkv, hd = 16, 2, 64
    spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        dtype=torch.float8_e5m2,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l0": spec},
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=bs,
            )
        ]
    )
    extra = {
        "cache_mode": "ram",
        "pcie_quant": pcie_quant,
        "prefix_cache_ram_gb": 0.25,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model=f"test/e5m2-clamp-{pcie_quant}", block_size=bs, cache_dtype="fp8_e5m2", head_dim=hd, num_layers=1, extra_cfg=extra
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    # Extreme finite E5M2 values right at +/-57344.0 that trigger WHT-INT4 / INT8 overshoot without clamping.
    torch.manual_seed(7)
    raw = (torch.randn(2, 8, bs, hkv, hd) * 40000.0).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    raw[:, [1, 2], 0, 0, :8] = torch.tensor(57344.0, dtype=torch.float8_e5m2)
    raw[:, [1, 2], 0, 0, 8:16] = torch.tensor(-57344.0, dtype=torch.float8_e5m2)
    assert torch.isfinite(raw.float()).all()

    worker.register_kv_caches({"l0": raw})
    toks = list(range(3000, 3033))
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker.bind_connector_metadata(meta1)
    worker.save_kv_layer("l0", raw, None)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    dst = torch.zeros_like(raw)
    worker.register_kv_caches({"l0": dst})
    req2 = _make_req("r2", toks, [[4, 5, 6]])
    matched, _ = sched.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched.update_state_after_alloc(req2, _make_blocks([[4, 5, 6]]), matched)
    meta2 = sched.build_connector_meta(_make_sched_out([req2], {"r2": 1}))
    worker.bind_connector_metadata(meta2)
    worker.start_load_kv(SimpleNamespace(kv_caches={"l0": dst}))
    worker.wait_for_layer_load("l0")
    worker.clear_connector_metadata()

    restored_f = dst[:, [4, 5]].float()
    assert torch.isfinite(restored_f).all(), f"Non-finite E5M2 values restored under {pcie_quant}!"


def test_v035_dense_single_group_bf16_layer_ordering_and_namespace_isolation(tmp_path: Path) -> None:
    """Round 3 P1: Single-group dense BF16 (and HMA BF16) isolates opposite spec layer orders in namespace."""
    bs, hkv, hd = 16, 2, 64
    spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16)
    kv_cfg_01 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l0": spec, "l1": spec},
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=bs,
            )
        ]
    )
    kv_cfg_10 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"l1": spec, "l0": spec},
                manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
                block_size=bs,
            )
        ]
    )
    extra = {
        "cache_mode": "ram",
        "pcie_quant": "none",
        "prefix_cache_ram_gb": 0.25,
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="test/dense-bf16-order", block_size=bs, cache_dtype="auto", head_dim=hd, num_layers=2, extra_cfg=extra
    )
    sched_01 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_01, share_process_cache=True)
    worker_01 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg_01, share_process_cache=True)
    assert not sched_01.is_hma
    assert sched_01._config_sig["layer_names"] == ["l0", "l1"]

    src_l0 = torch.full((2, 8, bs, hkv, hd), 3.0, dtype=torch.bfloat16)
    src_l1 = torch.full((2, 8, bs, hkv, hd), -5.0, dtype=torch.bfloat16)
    worker_01.register_kv_caches({"l0": src_l0, "l1": src_l1})

    toks = list(range(4000, 4033))
    req1 = _make_req("r1", toks, [[1, 2, 3]])
    sched_01.update_state_after_alloc(req1, _make_blocks([[1, 2, 3]]), 0)
    meta1 = sched_01.build_connector_meta(_make_sched_out([req1], {"r1": len(toks)}))
    worker_01.bind_connector_metadata(meta1)
    worker_01.save_kv_layer("l0", src_l0, None)
    worker_01.save_kv_layer("l1", src_l1, None)
    worker_01.wait_for_save()
    worker_01.clear_connector_metadata()

    # Opposite BF16 spec order [l1, l0] sharing the exact same RAM cache MUST NOT hit or swap layers!
    sched_10 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg_10, share_process_cache=True)
    assert sched_10._namespace != sched_01._namespace
    req2 = _make_req("r2", toks, [[4, 5, 6]])
    matched, _ = sched_10.get_num_new_matched_tokens(req2, 0)
    assert matched == 0

    # HMA BF16 (Full + SWA) also isolates opposite layer order in namespace!
    swa_spec = AttentionSpec(block_size=bs, num_kv_heads=hkv, head_size=hd, dtype=torch.bfloat16)
    hma_01 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"f0": spec, "f1": spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
            KVCacheGroup({"s0": swa_spec}, ManagerConfig(SlidingWindowManager, SlidingWindowManager.Params(32)), bs),
        ]
    )
    hma_10 = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"f1": spec, "f0": spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs),
            KVCacheGroup({"s0": swa_spec}, ManagerConfig(SlidingWindowManager, SlidingWindowManager.Params(32)), bs),
        ]
    )
    c_h01 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=hma_01, share_process_cache=False)
    c_h10 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=hma_10, share_process_cache=False)
    assert c_h01._groups[0].namespace != c_h10._groups[0].namespace


def test_v035_detached_mamba_prefill_checkpoints_end_to_end(tmp_path: Path) -> None:
    """Post-`v0.35.0` `main` regression: MambaManager exports interior prefill checkpoints into detached
    blocks via `scheduler_output.mamba_prefill_checkpoints` (`group_id -> {req_id: (query_offset, block_id)}`),
    whereas the `v0.35.0` tag uses in-table blocks."""
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    groups = _make_qwen4_v35_groups(
        block_size=bs,
        compress_ratio=cr,
        num_kv_heads=hkv,
        head_dim=hd,
        idx_head_dim=idx_hd,
        num_qsa_layers=1,
        num_gdn_layers=1,
        mamba_enable_prefix_caching=True,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "detached_mpc"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-DetachedMPC", block_size=bs, head_dim=hd, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    # Mirror live vLLM v0.35.0: non-aligned 41-token prompt (2 full blocks = 32 tokens + 9 tail).
    # In group 1 (GDN), req_to_blocks has [0, 0, 7] (null interior blocks + running slot 7), while the
    # detached prefill checkpoint at query_offset=32 lives in block_id=9 outside req_to_blocks!
    torch.manual_seed(99)
    src_kv = {
        "model.layers.0.self_attn": torch.randn(12, 2 * hkv, bs, hd, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.compressed": torch.randn(12, 1, bs // cr, idx_hd, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.raw_ring": torch.randn(12, 1, 4, idx_hd, dtype=torch.bfloat16),
        "model.layers.0.linear_attn": [
            torch.randn(12, 4, 8, dtype=torch.bfloat16),
            torch.randn(12, 2, 16, 16, dtype=torch.float32),
        ],
    }
    worker.register_kv_caches(src_kv)

    toks = list(range(5000, 5041))  # 41 tokens (non-aligned; boundary at 32)
    req1 = _make_req("r_mpc", toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
    sched_out1 = _make_sched_out([req1], {"r_mpc": len(toks)})
    sched_out1.mamba_prefill_checkpoints = {1: {"r_mpc": (32, 9)}}
    meta1 = sched.build_connector_meta(sched_out1)
    assert len(meta1.saves) == 1
    assert meta1.saves[0].recurrent_boundaries == [32]
    assert meta1.saves[0].recurrent_block_ids_by_group[1] == [9]

    worker.bind_connector_metadata(meta1)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Fresh engine restart -> NVMe hit at 32 tokens restores detached block 9's exact GDN state!
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = {
        k: ([torch.zeros_like(t) for t in v] if isinstance(v, list) else torch.zeros_like(v))
        for k, v in src_kv.items()
    }
    worker2.register_kv_caches(dst_kv)
    req2 = _make_req("r_mpc_hit", toks, [[4, 5, 6], [0, 8, 10], [1, 2]])
    matched, _ = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched2.update_state_after_alloc(req2, _make_blocks([[4, 5, 6], [0, 8, 10], [1, 2]]), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r_mpc_hit": len(toks) - matched}))
    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    # Detached block 9's GDN state was restored bit-exact into both slot 8 (checkpoint) and slot 10 (run slot)!
    for s_i in range(2):
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][8], src_kv["model.layers.0.linear_attn"][s_i][9])
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][10], src_kv["model.layers.0.linear_attn"][s_i][9])
    assert torch.equal(dst_kv["model.layers.0.self_attn"][[4, 5]], src_kv["model.layers.0.self_attn"][[1, 2]])
    assert torch.equal(
        dst_kv["model.layers.0.self_attn.indexer.compressed"][[4, 5]],
        src_kv["model.layers.0.self_attn.indexer.compressed"][[1, 2]],
    )


def test_v035_malformed_detached_checkpoint_ignored_and_dynamic_fp8_scales_rejected() -> None:
    """Opus review P2/P3 hardening: malformed mamba_prefill_checkpoints entries (including dicts/strings)
    never crash the scheduler; calculate_kv_scales=True with FP8 KV fails closed."""
    bs = 16
    groups = _make_qwen4_v35_groups(block_size=bs, num_qsa_layers=1, num_gdn_layers=1, mamba_enable_prefix_caching=True)
    vcfg = _make_vllm_config(extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1, "prefix_cache_min_blocks": 1})
    sched = OasisKVConnector(
        vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=groups), share_process_cache=False
    )
    toks = list(range(6000, 6041))
    bad_entries: list[Any] = [
        "not-a-tuple",
        "12",
        b"12",
        {"a": 1},
        {"a": 1, "b": 2},
        (True, 9),
        (32, True),
        (32.0, 9),
        (32,),
        (32, None),
        (32, 9, 10),
        range(2**70),
        memoryview(b"\x01\x02"),
        [True, 9],
    ]
    for i, bad in enumerate(bad_entries):
        rid = f"r_bad_mpc_{i}"
        req = _make_req(rid, toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
        sched.update_state_after_alloc(req, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
        sched_out = _make_sched_out([req], {rid: len(toks)})
        sched_out.mamba_prefill_checkpoints = {1: {rid: bad}}
        meta = sched.build_connector_meta(sched_out)
        assert meta.saves == [], f"bad entry {bad!r} should be ignored"

        # Intermediate chunk path must also ignore malformed entries cleanly without staging.
        rid_mid = f"r_bad_mid_{i}"
        req_mid = _make_req(rid_mid, toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
        sched.update_state_after_alloc(req_mid, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
        sched_out_mid = _make_sched_out([req_mid], {rid_mid: 36})
        sched_out_mid.mamba_prefill_checkpoints = {1: {rid_mid: bad}}
        meta_mid = sched.build_connector_meta(sched_out_mid)
        assert meta_mid.recurrent_stages == [], f"bad intermediate entry {bad!r} should be ignored"

    # calculate_kv_scales=True with FP8 KV must fail loudly at init.
    if hasattr(torch, "float8_e4m3fn"):
        vcfg_dyn = _make_vllm_config(cache_dtype="fp8", extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1})
        vcfg_dyn.cache_config.calculate_kv_scales = True
        g_fp8 = KVCacheGroup(
            kv_cache_specs={"l0": AttentionSpec(bs, 2, 64, torch.float8_e4m3fn, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)},
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=bs,
        )
        with pytest.raises(ValueError, match="calculate_kv_scales"):
            OasisKVConnector(
                vcfg_dyn,
                KVConnectorRole.SCHEDULER,
                kv_cache_config=SimpleNamespace(kv_cache_groups=[g_fp8]),
                share_process_cache=False,
            )


# ---------------------------------------------------------------------------
# 7. Track 2 hardening: multi-chunk detached Mamba staging + lossless NVFP4
# ---------------------------------------------------------------------------
def _make_cached_req_data(
    req_ids: list[str],
    num_computed: list[int],
    new_block_ids: list[Any],
    *,
    resumed_from_preemption: list[bool] | None = None,
) -> Any:
    return SimpleNamespace(
        req_ids=req_ids,
        num_computed_tokens=num_computed,
        new_block_ids=new_block_ids,
        resumed_from_preemption=resumed_from_preemption,
        resumed_req_ids=None,
    )


def test_post_v035_multichunk_detached_mamba_staging_36_plus_5_and_16_plus_25(tmp_path: Path) -> None:
    """Split-prefill regression for post-`v0.35.0` `main` `mamba_prefill_checkpoints`:
    - `36 + 5`: chunk 1 exports detached block 9 at 32; block 9 is poisoned before chunk 2;
      chunk 2 crosses no boundary -> commits exact CPU-staged block 9 state at 32.
    - `16 + 25`: chunk 1 exports nothing; chunk 2 exports detached block 11 at 32 -> commits block 11.
    """
    bs, cr, hkv, hd, idx_hd = 16, 4, 2, 64, 32
    groups = _make_qwen4_v35_groups(
        block_size=bs,
        compress_ratio=cr,
        num_kv_heads=hkv,
        head_dim=hd,
        idx_head_dim=idx_hd,
        num_qsa_layers=1,
        num_gdn_layers=1,
        mamba_enable_prefix_caching=True,
    )
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "split_mpc"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-SplitMPC", block_size=bs, head_dim=hd, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    torch.manual_seed(17)
    src_kv = {
        "model.layers.0.self_attn": torch.randn(14, 2 * hkv, bs, hd, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.compressed": torch.randn(14, 1, bs // cr, idx_hd, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.raw_ring": torch.randn(14, 1, 4, idx_hd, dtype=torch.bfloat16),
        "model.layers.0.linear_attn": [
            torch.randn(14, 4, 8, dtype=torch.bfloat16),
            torch.randn(14, 2, 16, 16, dtype=torch.float32),
        ],
    }
    saved_blk9 = [t[9].clone() for t in src_kv["model.layers.0.linear_attn"]]
    worker.register_kv_caches(src_kv)

    # Case A: 36 + 5 (first-chunk detached export, second-chunk no-export)
    toks_a = list(range(7000, 7041))
    blks_a = [[1, 2, 3], [0, 0, 7], [1, 2]]
    req_a = _make_req("r_36_5", toks_a, blks_a)
    sched.update_state_after_alloc(req_a, _make_blocks(blks_a), 0)
    so_a1 = _make_sched_out([req_a], {"r_36_5": 36})
    so_a1.mamba_prefill_checkpoints = {1: {"r_36_5": (32, 9)}}
    meta_a1 = sched.build_connector_meta(so_a1)
    assert meta_a1.saves == []
    assert len(meta_a1.recurrent_stages) == 1
    assert meta_a1.recurrent_stages[0].boundary_tokens == 32
    assert meta_a1.recurrent_stages[0].block_ids_by_group == [0, 9, 0]

    worker.bind_connector_metadata(meta_a1)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_36_5" in worker._staged_recurrent_states

    # Poison detached GPU block 9 after chunk 1 completes (mirrors vLLM freeing/reusing it on step N+1).
    for t in src_kv["model.layers.0.linear_attn"]:
        t[9].fill_(-999.0)

    so_a2 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_36_5"], [36], [None]),
        num_scheduled_tokens={"r_36_5": 5},
        finished_req_ids=[],
    )
    meta_a2 = sched.build_connector_meta(so_a2)
    assert len(meta_a2.saves) == 1
    assert meta_a2.saves[0].recurrent_boundaries == [32]
    assert meta_a2.saves[0].use_staged_recurrent_boundary == 32
    assert meta_a2.recurrent_stages == []

    worker.bind_connector_metadata(meta_a2)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states
    assert not sched._staged_recurrent_req_ids

    # Case B: 16 + 25 (first-chunk no-export, second-chunk detached export at q_off=16 -> pos=32)
    toks_b = list(range(8000, 8041))
    blks_b = [[4, 5, 6], [0, 0, 8], [1, 2]]
    req_b = _make_req("r_16_25", toks_b, blks_b)
    sched.update_state_after_alloc(req_b, _make_blocks(blks_b), 0)
    so_b1 = _make_sched_out([req_b], {"r_16_25": 16})
    meta_b1 = sched.build_connector_meta(so_b1)
    assert meta_b1.saves == [] and meta_b1.recurrent_stages == []

    so_b2 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_16_25"], [16], [None]),
        num_scheduled_tokens={"r_16_25": 25},
        finished_req_ids=[],
        mamba_prefill_checkpoints={1: {"r_16_25": (16, 11)}},
    )
    meta_b2 = sched.build_connector_meta(so_b2)
    assert len(meta_b2.saves) == 1
    assert meta_b2.saves[0].recurrent_boundaries == [32]
    assert meta_b2.saves[0].recurrent_block_ids_by_group[1] == [11]
    assert meta_b2.saves[0].use_staged_recurrent_boundary is None

    worker.bind_connector_metadata(meta_b2)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Cold restart verifies both Case A (from poisoned block 9's CPU copy!) and Case B (block 11).
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = {
        k: ([torch.zeros_like(t) for t in v] if isinstance(v, list) else torch.zeros_like(v))
        for k, v in src_kv.items()
    }
    worker2.register_kv_caches(dst_kv)

    req_hit_a = _make_req("hit_a", toks_a, [[7, 8, 9], [0, 10, 12], [1, 2]])
    matched_a, _ = sched2.get_num_new_matched_tokens(req_hit_a, 0)
    assert matched_a == 32
    sched2.update_state_after_alloc(req_hit_a, _make_blocks([[7, 8, 9], [0, 10, 12], [1, 2]]), matched_a)
    meta_ha = sched2.build_connector_meta(_make_sched_out([req_hit_a], {"hit_a": 9}))
    worker2.bind_connector_metadata(meta_ha)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    for s_i in range(2):
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][10], saved_blk9[s_i])
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][12], saved_blk9[s_i])
    assert torch.equal(dst_kv["model.layers.0.self_attn"][[7, 8]], src_kv["model.layers.0.self_attn"][[1, 2]])
    assert torch.equal(
        dst_kv["model.layers.0.self_attn.indexer.compressed"][[7, 8]],
        src_kv["model.layers.0.self_attn.indexer.compressed"][[1, 2]],
    )

    req_hit_b = _make_req("hit_b", toks_b, [[10, 11, 12], [0, 6, 13], [1, 2]])
    matched_b, _ = sched2.get_num_new_matched_tokens(req_hit_b, 0)
    assert matched_b == 32
    sched2.update_state_after_alloc(req_hit_b, _make_blocks([[10, 11, 12], [0, 6, 13], [1, 2]]), matched_b)
    meta_hb = sched2.build_connector_meta(_make_sched_out([req_hit_b], {"hit_b": 9}))
    worker2.bind_connector_metadata(meta_hb)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker2.clear_connector_metadata()

    for s_i in range(2):
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][6], src_kv["model.layers.0.linear_attn"][s_i][11])
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][13], src_kv["model.layers.0.linear_attn"][s_i][11])


def test_post_v035_staged_mamba_final_wins_and_bounds_memory(tmp_path: Path) -> None:
    """Progressive staging keeps only the latest boundary per req_id, and final chunk >= staged always wins."""
    bs = 16
    groups = _make_qwen4_v35_groups(block_size=bs, num_qsa_layers=1, num_gdn_layers=1, mamba_enable_prefix_caching=True)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "ram",
        "prefix_cache_ram_gb": 0.25,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-FinalWins", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    src_kv = {
        "model.layers.0.self_attn": torch.randn(14, 4, bs, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.compressed": torch.randn(14, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.raw_ring": torch.zeros(4, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.linear_attn": [
            torch.randn(14, 4, 8, dtype=torch.bfloat16),
            torch.randn(14, 2, 16, 16, dtype=torch.float32),
        ],
    }
    worker.register_kv_caches(src_kv)

    # Chunk 1 (0..36 of 73) stages 32 -> Chunk 2 (36..68) stages 64 (evicts 32!) -> Chunk 3 (68..73) commits 64.
    toks1 = list(range(9000, 9073))
    blks1 = [[1, 2, 3, 4, 5], [0, 0, 0, 0, 7], [1, 2]]
    r1 = _make_req("r_prog", toks1, blks1)
    sched.update_state_after_alloc(r1, _make_blocks(blks1), 0)
    so1 = _make_sched_out([r1], {"r_prog": 36})
    so1.mamba_prefill_checkpoints = {1: {"r_prog": (32, 9)}}
    m1 = sched.build_connector_meta(so1)
    worker.bind_connector_metadata(m1)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert list(worker._staged_recurrent_states.keys()) == ["r_prog"]
    assert worker._staged_recurrent_states["r_prog"][0] == 32

    so2 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_prog"], [36], [None]),
        num_scheduled_tokens={"r_prog": 32},
        finished_req_ids=[],
        mamba_prefill_checkpoints={1: {"r_prog": (28, 10)}},  # 36 + 28 = 64
    )
    m2 = sched.build_connector_meta(so2)
    worker.bind_connector_metadata(m2)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert list(worker._staged_recurrent_states.keys()) == ["r_prog"]
    assert worker._staged_recurrent_states["r_prog"][0] == 64

    so3 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_prog"], [68], [None]),
        num_scheduled_tokens={"r_prog": 5},
        finished_req_ids=[],
    )
    m3 = sched.build_connector_meta(so3)
    assert len(m3.saves) == 1 and m3.saves[0].use_staged_recurrent_boundary == 64
    worker.bind_connector_metadata(m3)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states

    # Final chunk wins when final_boundary (64) >= staged_boundary (32).
    toks2 = list(range(9200, 9264))
    blks2 = [[6, 7, 8, 9], [0, 0, 0, 12], [1, 2]]
    r2 = _make_req("r_win", toks2, blks2)
    sched.update_state_after_alloc(r2, _make_blocks(blks2), 0)
    so_w1 = _make_sched_out([r2], {"r_win": 36})
    so_w1.mamba_prefill_checkpoints = {1: {"r_win": (32, 9)}}
    mw1 = sched.build_connector_meta(so_w1)
    worker.bind_connector_metadata(mw1)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert worker._staged_recurrent_states["r_win"][0] == 32

    so_w2 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_win"], [36], [None]),
        num_scheduled_tokens={"r_win": 28},  # exact aligned prompt end 64 in block 12
        finished_req_ids=[],
    )
    mw2 = sched.build_connector_meta(so_w2)
    assert len(mw2.saves) == 1
    assert mw2.saves[0].recurrent_boundaries == [64]
    assert mw2.saves[0].recurrent_block_ids_by_group[1] == [12]
    assert mw2.saves[0].use_staged_recurrent_boundary is None
    worker.bind_connector_metadata(mw2)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states
    assert not sched._staged_recurrent_req_ids

    # Exact hit at 64 (query with >= 65 tokens so vLLM keeps at least 1 uncomputed token) restores block 12 (not staged block 9).
    dst_kv = {
        k: ([torch.zeros_like(t) for t in v] if isinstance(v, list) else torch.zeros_like(v))
        for k, v in src_kv.items()
    }
    worker.register_kv_caches(dst_kv)
    rh = _make_req("r_win_hit", toks2 + [9999], [[1, 2, 3, 4, 5], [0, 0, 0, 13], [1, 2]])
    matched, _ = sched.get_num_new_matched_tokens(rh, 0)
    assert matched == 64
    sched.update_state_after_alloc(rh, _make_blocks([[1, 2, 3, 4, 5], [0, 0, 0, 13], [1, 2]]), matched)
    mh = sched.build_connector_meta(_make_sched_out([rh], {"r_win_hit": 1}))
    worker.bind_connector_metadata(mh)
    worker.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    worker.clear_connector_metadata()
    for s_i in range(2):
        assert torch.equal(dst_kv["model.layers.0.linear_attn"][s_i][13], src_kv["model.layers.0.linear_attn"][s_i][12])

    # Deeper detached final-chunk checkpoint (32 > staged 16) also wins over the staged copy.
    toks3 = list(range(9400, 9441))
    blks3 = [[1, 2, 3], [0, 0, 7], [1, 2]]
    r3 = _make_req("r_eq_win", toks3, blks3)
    sched.update_state_after_alloc(r3, _make_blocks(blks3), 0)
    so_e1 = _make_sched_out([r3], {"r_eq_win": 20})
    so_e1.mamba_prefill_checkpoints = {1: {"r_eq_win": (16, 9)}}  # boundary 16
    me1 = sched.build_connector_meta(so_e1)
    worker.bind_connector_metadata(me1)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert worker._staged_recurrent_states["r_eq_win"][0] == 16
    so_e2 = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(["r_eq_win"], [20], [None]),
        num_scheduled_tokens={"r_eq_win": 21},
        finished_req_ids=[],
        mamba_prefill_checkpoints={1: {"r_eq_win": (12, 11)}},  # 20 + 12 = 32 > 16
    )
    me2 = sched.build_connector_meta(so_e2)
    assert len(me2.saves) == 1
    assert me2.saves[0].recurrent_boundaries == [32]
    assert me2.saves[0].recurrent_block_ids_by_group[1] == [11]
    assert me2.saves[0].use_staged_recurrent_boundary is None
    worker.bind_connector_metadata(me2)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states


def test_post_v035_staged_mamba_cleanup_on_preempt_finish_cancel_and_same_step_restage() -> None:
    """Staged recurrent checkpoints never leak or get reused across preemption, cancellation, finish, or failed load."""
    bs = 16
    groups = _make_qwen4_v35_groups(block_size=bs, num_qsa_layers=1, num_gdn_layers=1, mamba_enable_prefix_caching=True)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "ram",
        "prefix_cache_ram_gb": 0.25,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-Cleanup", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    src_kv = {
        "model.layers.0.self_attn": torch.randn(14, 4, bs, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.compressed": torch.randn(14, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.raw_ring": torch.zeros(4, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.linear_attn": [
            torch.randn(14, 4, 8, dtype=torch.bfloat16),
            torch.randn(14, 2, 16, 16, dtype=torch.float32),
        ],
    }
    worker.register_kv_caches(src_kv)
    toks = list(range(9500, 9541))

    def _stage(rid: str, blk_id: int = 9) -> None:
        r = _make_req(rid, toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
        sched.update_state_after_alloc(r, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
        so = _make_sched_out([r], {rid: 36})
        so.mamba_prefill_checkpoints = {1: {rid: (32, blk_id)}}
        m = sched.build_connector_meta(so)
        worker.bind_connector_metadata(m)
        worker.wait_for_save()
        worker.clear_connector_metadata()
        assert rid in worker._staged_recurrent_states

    # 1. Preemption/resume without re-export drops staged state and never commits stale state on completion.
    _stage("r_preempt", blk_id=9)
    so_res = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(
            ["r_preempt"], [0], [[[4, 5, 6], [0, 0, 8], [1, 2]]], resumed_from_preemption=[True]
        ),
        num_scheduled_tokens={"r_preempt": 41},
        finished_req_ids=[],
    )
    m_res = sched.build_connector_meta(so_res)
    assert m_res.saves == []
    assert "r_preempt" in m_res.discard_staged_recurrent_req_ids
    worker.bind_connector_metadata(m_res)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_preempt" not in worker._staged_recurrent_states

    # 2. Same-step preemption/resume + fresh chunk-1 re-stage keeps the NEW staged checkpoint (not old block 9).
    _stage("r_restage", blk_id=9)
    so_rs = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=_make_cached_req_data(
            ["r_restage"], [0], [[[4, 5, 6], [0, 0, 8], [1, 2]]], resumed_from_preemption=[True]
        ),
        num_scheduled_tokens={"r_restage": 36},
        finished_req_ids=[],
        mamba_prefill_checkpoints={1: {"r_restage": (32, 11)}},
    )
    m_rs = sched.build_connector_meta(so_rs)
    assert len(m_rs.recurrent_stages) == 1 and m_rs.recurrent_stages[0].block_ids_by_group[1] == 11
    worker.bind_connector_metadata(m_rs)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert torch.equal(
        worker._staged_recurrent_states["r_restage"][1][1]["state0"][0],
        src_kv["model.layers.0.linear_attn"][0][11],
    )

    # 3. request_finished_all_groups clears scheduler + queues worker discard.
    sched.request_finished_all_groups(SimpleNamespace(request_id="r_restage"), ([], [], []))
    m_fin = sched.build_connector_meta(_make_sched_out([], {}))
    assert "r_restage" in m_fin.discard_staged_recurrent_req_ids
    worker.bind_connector_metadata(m_fin)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_restage" not in worker._staged_recurrent_states

    # 4. request_finished + worker get_finished clears immediately.
    _stage("r_fin_hook", blk_id=9)
    sched.request_finished(SimpleNamespace(request_id="r_fin_hook"), [])
    worker.get_finished({"r_fin_hook"})
    assert "r_fin_hook" not in worker._staged_recurrent_states
    assert "r_fin_hook" not in sched._staged_recurrent_req_ids
    sched.build_connector_meta(_make_sched_out([], {}))  # drain discard

    # 5. Same-step stage + finished_req_ids suppresses staging completely (zero leak).
    r_same = _make_req("r_same_fin", toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
    sched.update_state_after_alloc(r_same, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
    so_sf = _make_sched_out([r_same], {"r_same_fin": 36}, finished=["r_same_fin"])
    so_sf.mamba_prefill_checkpoints = {1: {"r_same_fin": (32, 9)}}
    m_sf = sched.build_connector_meta(so_sf)
    assert m_sf.recurrent_stages == []
    worker.bind_connector_metadata(m_sf)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states
    assert not sched._staged_recurrent_req_ids
    assert not sched._pending_discard_staged_reqs


@pytest.mark.parametrize("layout", ["QSA_PACKED_C_HND", "QSA_PACKED_C_NHD", "FI_PACKED_H_HND", "FI_PACKED_H_NHD"])
@pytest.mark.parametrize("nvfp4_dtype_str", ["nvfp4", "nvfp4_4over6"])
def test_vllm_nvfp4_lossless_passthrough_ram_and_nvme_roundtrip(
    tmp_path: Path, layout: str, nvfp4_dtype_str: str
) -> None:
    """Lossless NVFP4 (`KVQuantMode.NVFP4`, `pcie_quant='none'`) preserves raw packed uint8 FP4+scale bytes
    bit-exact across RAM, NVMe OKVP1, and sub-prefix slicing, and isolates namespaces from FP8 uint8 / BF16."""
    bs, hkv = 16, 2
    is_qsa = layout.startswith("QSA_")
    hd = 256 if is_qsa else 64
    c_bytes = hd // 2 + hd // 16  # upstream nvfp4_kv_cache_full_dim(head_size)

    nvfp4_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        cache_role=SparseCacheRole.SPARSE if is_qsa else None,
        is_index_group_leader=is_qsa,
        num_head_slots=None if is_qsa else 2 * hkv,
        state_content_bytes=2 * c_bytes if is_qsa else c_bytes,
    )
    if is_qsa:
        idx_spec = MLAAttentionSpec(
            block_size=bs,
            num_kv_heads=1,
            head_size=32,
            head_size_v=0,
            dtype=torch.bfloat16,
            tokens_per_state=4,
            cache_role=SparseCacheRole.INDEXER,
        )
        grp = KVCacheGroup(
            kv_cache_specs={"l0.attn": nvfp4_spec, "l0.idx": idx_spec},
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=bs,
        )
    else:
        grp = KVCacheGroup(
            kv_cache_specs={"l0.attn": nvfp4_spec},
            manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
            block_size=bs,
        )
    kv_cfg = SimpleNamespace(kv_cache_groups=[grp])
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / f"nvfp4_{layout}_{nvfp4_dtype_str}"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(
        model="Qwen/Qwen4-NVFP4",
        block_size=bs,
        cache_dtype=nvfp4_dtype_str,
        head_dim=hd,
        num_kv_heads=hkv,
        num_layers=1,
        extra_cfg=extra,
    )
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)

    sig = sched.group_config_sigs[0]
    assert sig["kv_dtype"] == "uint8"
    assert sig["kv_storage_dtype"] == "uint8"
    assert sig["kv_quant_mode"] == "NVFP4"
    assert sig["kv_state_content_bytes"] == c_bytes
    assert sig["kv_format_variant"] == nvfp4_dtype_str

    if layout == "QSA_PACKED_C_HND":
        shape = (10, hkv, bs, 2 * c_bytes)
    elif layout == "QSA_PACKED_C_NHD":
        shape = (10, bs, hkv, 2 * c_bytes)
    elif layout == "FI_PACKED_H_HND":
        shape = (10, 2 * hkv, bs, c_bytes)
    else:
        shape = (10, bs, 2 * hkv, c_bytes)

    torch.manual_seed(2026)
    src_t = torch.randint(0, 256, shape, dtype=torch.uint8)
    src_kv: dict[str, Any] = {"l0.attn": src_t}
    if is_qsa:
        src_kv["l0.idx"] = torch.randn(10, 1, bs // 4, 32, dtype=torch.bfloat16)
    worker.register_kv_caches(src_kv)

    # Save 3 full blocks (48 tokens + 1 tail token).
    toks_long = list(range(3100, 3149))
    req1 = _make_req("r_nvfp4_save", toks_long, [[1, 2, 3, 4]])
    sched.update_state_after_alloc(req1, _make_blocks([[1, 2, 3, 4]]), 0)
    meta1 = sched.build_connector_meta(_make_sched_out([req1], {"r_nvfp4_save": len(toks_long)}))
    worker.bind_connector_metadata(meta1)
    if not is_qsa:
        worker.save_kv_layer("l0.attn", src_kv["l0.attn"], None)
    worker.wait_for_save()
    worker.clear_connector_metadata()

    # Cold restart + sub-prefix slice (2 blocks = 32 tokens) must restore raw bytes bit-exact!
    sched2 = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker2 = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_kv = {k: torch.zeros_like(v) for k, v in src_kv.items()}
    worker2.register_kv_caches(dst_kv)

    toks_short = toks_long[:32] + [7777]
    req2 = _make_req("r_nvfp4_hit", toks_short, [[6, 7, 8]])
    matched, _ = sched2.get_num_new_matched_tokens(req2, 0)
    assert matched == 32
    sched2.update_state_after_alloc(req2, _make_blocks([[6, 7, 8]]), matched)
    meta2 = sched2.build_connector_meta(_make_sched_out([req2], {"r_nvfp4_hit": 1}))
    worker2.bind_connector_metadata(meta2)
    worker2.start_load_kv(SimpleNamespace(kv_caches=dst_kv))
    if not is_qsa:
        worker2.wait_for_layer_load("l0.attn")
    worker2.clear_connector_metadata()

    assert dst_kv["l0.attn"].dtype == torch.uint8
    assert torch.equal(dst_kv["l0.attn"][[6, 7]], src_kv["l0.attn"][[1, 2]])
    if is_qsa:
        assert torch.equal(dst_kv["l0.idx"][[6, 7]], src_kv["l0.idx"][[1, 2]])

    # Namespace isolation: nvfp4 vs nvfp4_4over6 vs FP8 uint8 vs BF16 must all be disjoint.
    other_variant = "nvfp4_4over6" if nvfp4_dtype_str == "nvfp4" else "nvfp4"
    vcfg_other = _make_vllm_config(
        model="Qwen/Qwen4-NVFP4",
        block_size=bs,
        cache_dtype=other_variant,
        head_dim=hd,
        num_kv_heads=hkv,
        num_layers=1,
        extra_cfg=extra,
    )
    sched_other = OasisKVConnector(
        vcfg_other, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False
    )
    assert sched_other._groups[0].namespace != sched._groups[0].namespace
    assert sched_other.get_num_new_matched_tokens(req2, 0)[0] == 0

    if hasattr(torch, "float8_e4m3fn"):
        fp8_spec = AttentionSpec(
            block_size=bs,
            num_kv_heads=hkv,
            head_size=hd,
            head_size_v=hd,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            cache_role=SparseCacheRole.SPARSE if is_qsa else None,
            is_index_group_leader=is_qsa,
        )
        fp8_specs = {"l0.attn": fp8_spec, "l0.idx": idx_spec} if is_qsa else {"l0.attn": fp8_spec}
        fp8_grp = KVCacheGroup(fp8_specs, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)
        vcfg_fp8 = _make_vllm_config(
            model="Qwen/Qwen4-NVFP4",
            block_size=bs,
            cache_dtype="fp8",
            head_dim=hd,
            num_kv_heads=hkv,
            num_layers=1,
            extra_cfg=extra,
        )
        sched_fp8 = OasisKVConnector(
            vcfg_fp8,
            KVConnectorRole.SCHEDULER,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[fp8_grp]),
            share_process_cache=False,
        )
        assert sched_fp8._groups[0].namespace != sched._groups[0].namespace


@pytest.mark.parametrize("bad_pcie_quant", ["int8", "wht_int4"])
def test_vllm_nvfp4_rejects_lossy_pcie_quant(bad_pcie_quant: str) -> None:
    """Lossy re-quantization of packed NVFP4 nibbles and FP8 block scales must fail loudly at init."""
    bs, hkv, hd = 16, 2, 256
    c_bytes = hd // 2 + hd // 16
    spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        state_content_bytes=2 * c_bytes,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    g0 = KVCacheGroup({"l0": spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)
    vcfg = _make_vllm_config(
        cache_dtype="nvfp4",
        head_dim=hd,
        num_kv_heads=hkv,
        extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1, "pcie_quant": bad_pcie_quant},
    )
    with pytest.raises(ValueError, match="pcie_quant"):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g0]), share_process_cache=False
        )


@pytest.mark.parametrize(
    "bad_kwargs,cache_dtype",
    [
        ({"dtype": torch.bfloat16, "state_content_bytes": 2 * 144}, "nvfp4"),
        ({"dtype": torch.uint8, "state_content_bytes": None}, "nvfp4"),
        ({"dtype": torch.uint8, "state_content_bytes": 128}, "nvfp4"),  # missing inline FP8 scales (separate buffer)
        ({"dtype": torch.uint8, "head_size": 72, "head_size_v": 72, "state_content_bytes": 80}, "nvfp4"),
        ({"dtype": torch.uint8, "head_size_v": 128, "state_content_bytes": 2 * 144}, "nvfp4"),
        ({"dtype": torch.uint8, "state_content_bytes": 2 * 144, "kv_head_major_slots": True}, "nvfp4"),
        ({"dtype": torch.uint8, "state_content_bytes": 2 * 144}, "nvfp4_ds_mla"),
        ({"dtype": torch.uint8, "state_content_bytes": 2 * 144}, "fp8"),
    ],
)
def test_vllm_nvfp4_rejects_invalid_layouts_and_separate_scale_buffers(
    bad_kwargs: dict[str, Any], cache_dtype: str
) -> None:
    """Fail closed for invalid NVFP4 dtypes, shapes, variants, and non-inline/separate scale layouts."""
    params: dict[str, Any] = {
        "block_size": 16,
        "num_kv_heads": 2,
        "head_size": 256,
        "head_size_v": 256,
        "dtype": torch.uint8,
        "kv_quant_mode": KVQuantMode.NVFP4,
    }
    params.update(bad_kwargs)
    spec = AttentionSpec(**params)
    g0 = KVCacheGroup({"l0": spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), 16)
    vcfg = _make_vllm_config(
        cache_dtype=cache_dtype,
        head_dim=params["head_size"],
        num_kv_heads=params["num_kv_heads"],
        extra_cfg={"cache_mode": "ram", "prefix_cache_ram_gb": 0.1, "pcie_quant": "none"},
    )
    with pytest.raises(ValueError):
        OasisKVConnector(
            vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=SimpleNamespace(kv_cache_groups=[g0]), share_process_cache=False
        )


def test_nvfp4_cross_layout_packing_stride_swizzle_and_ambiguous_5d_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra P1 #1 regression:
    - packed_c vs packed_h have distinct namespaces.
    - HND vs NHD explicit layouts are isolated; HND rejects transposed physical NHD strides.
    - Under kv_layout='auto', HND -> physical NHD (contiguous OR transposed) fails closed with 0 bytes written.
    - Transposed physical NHD -> transposed physical NHD round-trips bit-exact.
    - SM100 V-scale swizzle tag isolates SM100 from SM90 / SM120 / CPU.
    - Ambiguous 5D (2, 2, ...) tensors and 5D NVFP4 tensors are rejected loudly.
    """
    from oasiskv.integrations.vllm.oasiskv_connector import _split_and_detect_kv_layer

    bs, hkv, hd = 16, 2, 64
    c_bytes = hd // 2 + hd // 16
    extra_base = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "nvfp4_iso"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    fi_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        num_head_slots=2 * hkv,
        state_content_bytes=c_bytes,
    )
    qsa_spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        num_head_slots=None,
        state_content_bytes=2 * c_bytes,
    )
    fi_cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"l0": fi_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)
        ]
    )
    qsa_cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"l0": qsa_spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)
        ]
    )
    vcfg_auto = _make_vllm_config(
        model="Qwen/NVFP4-Iso", block_size=bs, cache_dtype="nvfp4", head_dim=hd, num_kv_heads=hkv, num_layers=1, extra_cfg=extra_base
    )
    c_fi = OasisKVConnector(vcfg_auto, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
    c_qsa = OasisKVConnector(vcfg_auto, KVConnectorRole.SCHEDULER, kv_cache_config=qsa_cfg, share_process_cache=False)
    assert c_fi.config_sig["kv_packing"] == "packed_h"
    assert c_qsa.config_sig["kv_packing"] == "packed_c"
    assert c_fi._namespace != c_qsa._namespace

    # Explicit HND vs NHD namespaces are disjoint.
    vcfg_hnd = _make_vllm_config(
        model="Qwen/NVFP4-Iso",
        block_size=bs,
        cache_dtype="nvfp4",
        head_dim=hd,
        num_kv_heads=hkv,
        num_layers=1,
        extra_cfg={**extra_base, "kv_layout": "HND"},
    )
    vcfg_nhd = _make_vllm_config(
        model="Qwen/NVFP4-Iso",
        block_size=bs,
        cache_dtype="nvfp4",
        head_dim=hd,
        num_kv_heads=hkv,
        num_layers=1,
        extra_cfg={**extra_base, "kv_layout": "NHD"},
    )
    c_hnd = OasisKVConnector(vcfg_hnd, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
    c_nhd = OasisKVConnector(vcfg_nhd, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
    assert c_hnd.config_sig["kv_layout"] == "HND"
    assert c_nhd.config_sig["kv_layout"] == "NHD"
    assert c_hnd._namespace != c_nhd._namespace

    # Worker configured for HND MUST reject a transposed physical NHD view at register_kv_caches.
    w_hnd = OasisKVConnector(vcfg_hnd, KVConnectorRole.WORKER, kv_cache_config=fi_cfg, share_process_cache=False)
    raw_nhd = torch.randint(0, 256, (6, bs, 2 * hkv, c_bytes), dtype=torch.uint8)
    transposed_nhd = raw_nhd.transpose(1, 2)  # logical HND (6, 2*H, B, C), physical NHD stride!
    with pytest.raises(ValueError, match="physical layout 'NHD'"):
        w_hnd.register_kv_caches({"l0": transposed_nhd})

    # Under kv_layout='auto', save HND then try restoring into contiguous NHD & transposed physical NHD:
    # BOTH fail closed with zero bytes written into destination tensors!
    torch.manual_seed(123)
    src_hnd = torch.randint(1, 256, (8, 2 * hkv, bs, c_bytes), dtype=torch.uint8)
    w_save = OasisKVConnector(vcfg_auto, KVConnectorRole.WORKER, kv_cache_config=fi_cfg, share_process_cache=False)
    w_save.register_kv_caches({"l0": src_hnd})
    toks = list(range(12000, 12033))
    r1 = _make_req("r_hnd_save", toks, [[1, 2, 3]])
    c_fi.update_state_after_alloc(r1, _make_blocks([[1, 2, 3]]), 0)
    m1 = c_fi.build_connector_meta(_make_sched_out([r1], {"r_hnd_save": len(toks)}))
    w_save.bind_connector_metadata(m1)
    w_save.save_kv_layer("l0", src_hnd, None)
    w_save.wait_for_save()
    w_save.clear_connector_metadata()

    for kind in ("contig_nhd", "transposed_nhd"):
        c_ld = OasisKVConnector(vcfg_auto, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
        w_ld = OasisKVConnector(vcfg_auto, KVConnectorRole.WORKER, kv_cache_config=fi_cfg, share_process_cache=False)
        if kind == "contig_nhd":
            dst_backing = torch.zeros((8, bs, 2 * hkv, c_bytes), dtype=torch.uint8)
            dst_view = dst_backing
        else:
            dst_backing = torch.zeros((8, bs, 2 * hkv, c_bytes), dtype=torch.uint8)
            dst_view = dst_backing.transpose(1, 2)
        w_ld.register_kv_caches({"l0": dst_view})
        r2 = _make_req(f"r_bad_{kind}", toks, [[4, 5, 6]])
        matched, _ = c_ld.get_num_new_matched_tokens(r2, 0)
        assert matched == 32
        c_ld.update_state_after_alloc(r2, _make_blocks([[4, 5, 6]]), matched)
        m2 = c_ld.build_connector_meta(_make_sched_out([r2], {f"r_bad_{kind}": 1}))
        w_ld.bind_connector_metadata(m2)
        w_ld.start_load_kv(SimpleNamespace(kv_caches={"l0": dst_view}))
        w_ld.clear_connector_metadata()
        assert torch.count_nonzero(dst_backing).item() == 0, f"{kind} must not corrupt destination"
        assert w_ld.get_block_ids_with_load_errors() == {4, 5}

    # Same transposed physical NHD -> transposed physical NHD round-trips bit-exact.
    extra_trans = {**extra_base, "prefix_cache_dir": str(tmp_path / "nvfp4_trans_ok")}
    vcfg_trans = _make_vllm_config(
        model="Qwen/NVFP4-Iso", block_size=bs, cache_dtype="nvfp4", head_dim=hd, num_kv_heads=hkv, num_layers=1, extra_cfg=extra_trans
    )
    c_t1 = OasisKVConnector(vcfg_trans, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
    w_t1 = OasisKVConnector(vcfg_trans, KVConnectorRole.WORKER, kv_cache_config=fi_cfg, share_process_cache=False)
    src_tr = torch.randint(0, 256, (8, bs, 2 * hkv, c_bytes), dtype=torch.uint8).transpose(1, 2)
    w_t1.register_kv_caches({"l0": src_tr})
    rt1 = _make_req("rt1", toks, [[1, 2, 3]])
    c_t1.update_state_after_alloc(rt1, _make_blocks([[1, 2, 3]]), 0)
    mt1 = c_t1.build_connector_meta(_make_sched_out([rt1], {"rt1": len(toks)}))
    w_t1.bind_connector_metadata(mt1)
    w_t1.save_kv_layer("l0", src_tr, None)
    w_t1.wait_for_save()
    w_t1.clear_connector_metadata()

    c_t2 = OasisKVConnector(vcfg_trans, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
    w_t2 = OasisKVConnector(vcfg_trans, KVConnectorRole.WORKER, kv_cache_config=fi_cfg, share_process_cache=False)
    dst_tr = torch.zeros((8, bs, 2 * hkv, c_bytes), dtype=torch.uint8).transpose(1, 2)
    w_t2.register_kv_caches({"l0": dst_tr})
    rt2 = _make_req("rt2", toks, [[4, 5, 6]])
    assert c_t2.get_num_new_matched_tokens(rt2, 0)[0] == 32
    c_t2.update_state_after_alloc(rt2, _make_blocks([[4, 5, 6]]), 32)
    mt2 = c_t2.build_connector_meta(_make_sched_out([rt2], {"rt2": 1}))
    w_t2.bind_connector_metadata(mt2)
    w_t2.start_load_kv(SimpleNamespace(kv_caches={"l0": dst_tr}))
    w_t2.clear_connector_metadata()
    assert torch.equal(dst_tr[[4, 5]], src_tr[[1, 2]])

    # Non-dense strides rejected loudly.
    non_dense = torch.zeros((6, 2 * hkv, bs, c_bytes + 4), dtype=torch.uint8)[:, :, :, :c_bytes]
    with pytest.raises(ValueError, match="dense"):
        w_save.register_kv_caches({"l0": non_dense})

    # SM100 V-scale swizzle tag isolates SM100 from SM90 / SM120 / CPU.
    ns_by_cap: dict[tuple[int, int], str] = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cap in ((10, 0), (9, 0), (12, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0, _c=cap: _c)
        c_arch = OasisKVConnector(vcfg_auto, KVConnectorRole.SCHEDULER, kv_cache_config=fi_cfg, share_process_cache=False)
        ns_by_cap[cap] = c_arch._namespace
        if cap == (10, 0):
            assert c_arch.config_sig["nvfp4_v_scale_swizzle"] == "sm100_vscale_swizzle"
        else:
            assert c_arch.config_sig["nvfp4_v_scale_swizzle"] == f"sm{cap[0]}{cap[1]}_linear"
    assert len(set(ns_by_cap.values())) == 3
    assert c_fi._namespace not in ns_by_cap.values()

    # Ambiguous 4D NVFP4 (num_slots == block_size) rejected under auto, accepted with explicit kv_layout.
    ambig_4d = torch.zeros((4, 2 * hkv, 2 * hkv, c_bytes), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Ambiguous NVFP4 4D"):
        _split_and_detect_kv_layer(
            ambig_4d,
            block_size=2 * hkv,
            num_kv_heads=hkv,
            head_dim=hd,
            layout_hint="auto",
            content_dim=c_bytes,
            expected_packing="packed_h",
        )
    _kb, _vb, lay_ok = _split_and_detect_kv_layer(
        ambig_4d,
        block_size=2 * hkv,
        num_kv_heads=hkv,
        head_dim=hd,
        layout_hint="HND",
        content_dim=c_bytes,
        expected_packing="packed_h",
    )
    assert lay_ok == "HND"

    # Explicit spec.nvfp4_v_scale_swizzle override isolates namespaces even on CPU.
    @dataclass(frozen=True)
    class _SwizzleAttentionSpec(AttentionSpec):
        nvfp4_v_scale_swizzle: str = ""

    sw_spec_a = _SwizzleAttentionSpec(**{**fi_spec.__dict__, "nvfp4_v_scale_swizzle": "sm100_vscale_swizzle"})
    sw_spec_b = _SwizzleAttentionSpec(**{**fi_spec.__dict__, "nvfp4_v_scale_swizzle": "linear"})
    c_swa = OasisKVConnector(
        vcfg_auto,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[KVCacheGroup({"l0": sw_spec_a}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)]
        ),
        share_process_cache=False,
    )
    c_swb = OasisKVConnector(
        vcfg_auto,
        KVConnectorRole.SCHEDULER,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[KVCacheGroup({"l0": sw_spec_b}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)]
        ),
        share_process_cache=False,
    )
    assert c_swa._namespace != c_swb._namespace

    # Ambiguous 5D (2, 2, ...) rejected unconditionally; 5D NVFP4 rejected loudly.
    ambig_5d = torch.zeros((2, 2, bs, hkv, hd), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Ambiguous 5D"):
        _split_and_detect_kv_layer(
            ambig_5d, block_size=bs, num_kv_heads=hkv, head_dim=hd, layout_hint="auto"
        )
    with pytest.raises(ValueError, match="dense 4D"):
        _split_and_detect_kv_layer(
            torch.zeros((2, 2, bs, hkv, c_bytes), dtype=torch.uint8),
            block_size=bs,
            num_kv_heads=hkv,
            head_dim=hd,
            layout_hint="auto",
            content_dim=c_bytes,
            expected_packing="packed_h",
        )


def test_nvfp4_rejects_calculate_kv_scales_and_isolates_revision_and_layer_scales(tmp_path: Path) -> None:
    """Astra P1 #2 regression:
    - calculate_kv_scales=True fails closed at init for NVFP4.
    - Changing model_config.revision, code_revision, quantization, or quantization_config isolates NVFP4 namespaces.
    - Worker static per-layer k_scale/v_scale mismatch fails closed even with identical model_id and revision.
    """
    bs, hkv, hd = 16, 2, 64
    c_bytes = hd // 2 + hd // 16
    spec = AttentionSpec(
        block_size=bs,
        num_kv_heads=hkv,
        head_size=hd,
        head_size_v=hd,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        num_head_slots=2 * hkv,
        state_content_bytes=c_bytes,
    )
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup({"l0": spec}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), bs)
        ]
    )
    extra = {
        "cache_mode": "nvme",
        "prefix_cache_dir": str(tmp_path / "nvfp4_scales"),
        "prefix_cache_nvme_gb": 1.0,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg_dyn = _make_vllm_config(
        model="Qwen/NVFP4-Scales", block_size=bs, cache_dtype="nvfp4", head_dim=hd, num_kv_heads=hkv, num_layers=1, extra_cfg=extra
    )
    vcfg_dyn.cache_config.calculate_kv_scales = True
    with pytest.raises(ValueError, match="calculate_kv_scales"):
        OasisKVConnector(vcfg_dyn, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)

    def _make_rev_cfg(rev: str | None, code_rev: str | None = None, quant: str | None = None, qc: dict[str, Any] | None = None) -> Any:
        vc = _make_vllm_config(
            model="Qwen/NVFP4-Scales", block_size=bs, cache_dtype="nvfp4", head_dim=hd, num_kv_heads=hkv, num_layers=1, extra_cfg=extra
        )
        vc.model_config.revision = rev
        vc.model_config.code_revision = code_rev
        vc.model_config.quantization = quant
        vc.model_config.quantization_config = qc
        return vc

    vc_a = _make_rev_cfg("rev-1", "code-1", "modelopt", {"kv_cache_scheme": "nvfp4", "s": 1.0})
    vc_b = _make_rev_cfg("rev-2", "code-1", "modelopt", {"kv_cache_scheme": "nvfp4", "s": 1.0})
    vc_c = _make_rev_cfg("rev-1", "code-2", "modelopt", {"kv_cache_scheme": "nvfp4", "s": 1.0})
    vc_d = _make_rev_cfg("rev-1", "code-1", "fp4_alt", {"kv_cache_scheme": "nvfp4", "s": 1.0})
    vc_e = _make_rev_cfg("rev-1", "code-1", "modelopt", {"kv_cache_scheme": "nvfp4", "s": 2.0})
    conns = [
        OasisKVConnector(vc, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
        for vc in (vc_a, vc_b, vc_c, vc_d, vc_e)
    ]
    assert len({c._namespace for c in conns}) == 5

    # Save under rev-1 with static k_scale=1.0, v_scale=2.0.
    sched_a = conns[0]
    worker_a = OasisKVConnector(vc_a, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    src = torch.randint(1, 256, (8, 2 * hkv, bs, c_bytes), dtype=torch.uint8)
    worker_a.register_kv_caches({"l0": src})
    toks = list(range(13000, 13033))
    r1 = _make_req("r_rev1", toks, [[1, 2, 3]])
    sched_a.update_state_after_alloc(r1, _make_blocks([[1, 2, 3]]), 0)
    m1 = sched_a.build_connector_meta(_make_sched_out([r1], {"r_rev1": len(toks)}))
    fc_s1 = SimpleNamespace(
        no_compile_layers={
            "l0": SimpleNamespace(
                kv_cache=src,
                k_scale=torch.tensor(1.0, dtype=torch.float32),
                v_scale=torch.tensor(2.0, dtype=torch.float32),
            )
        }
    )
    worker_a.bind_connector_metadata(m1)
    worker_a.start_load_kv(fc_s1)  # save-only step captures static layer scales from forward_context
    assert "l0" in worker_a._nvfp4_layer_scales
    worker_a.save_kv_layer("l0", src, None)
    worker_a.wait_for_save()
    worker_a.clear_connector_metadata()

    # Cross-revision scheduler query MUST miss (0 tokens).
    assert conns[1].get_num_new_matched_tokens(_make_req("r_rev2", toks, [[4, 5, 6]]), 0)[0] == 0

    # Same revision with DIFFERENT runtime k_scale/v_scale MUST fail closed with 0 bytes written.
    sched_mut = OasisKVConnector(vc_a, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker_mut = OasisKVConnector(vc_a, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_mut = torch.zeros_like(src)
    worker_mut.register_kv_caches({"l0": dst_mut})
    r_mut = _make_req("r_mut", toks, [[4, 5, 6]])
    assert sched_mut.get_num_new_matched_tokens(r_mut, 0)[0] == 32
    sched_mut.update_state_after_alloc(r_mut, _make_blocks([[4, 5, 6]]), 32)
    m_mut = sched_mut.build_connector_meta(_make_sched_out([r_mut], {"r_mut": 1}))
    fc_bad = SimpleNamespace(
        no_compile_layers={
            "l0": SimpleNamespace(
                kv_cache=dst_mut,
                k_scale=torch.tensor(1.5, dtype=torch.float32),
                v_scale=torch.tensor(2.0, dtype=torch.float32),
            )
        }
    )
    worker_mut.bind_connector_metadata(m_mut)
    worker_mut.start_load_kv(fc_bad)
    worker_mut.clear_connector_metadata()
    assert torch.count_nonzero(dst_mut).item() == 0
    assert worker_mut.get_block_ids_with_load_errors() == {4, 5}

    # Same revision with MATCHING runtime k_scale/v_scale succeeds bit-exact.
    sched_ok = OasisKVConnector(vc_a, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=False)
    worker_ok = OasisKVConnector(vc_a, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=False)
    dst_ok = torch.zeros_like(src)
    worker_ok.register_kv_caches({"l0": dst_ok})
    r_ok = _make_req("r_ok", toks, [[4, 5, 6]])
    assert sched_ok.get_num_new_matched_tokens(r_ok, 0)[0] == 32
    sched_ok.update_state_after_alloc(r_ok, _make_blocks([[4, 5, 6]]), 32)
    m_ok = sched_ok.build_connector_meta(_make_sched_out([r_ok], {"r_ok": 1}))
    fc_ok = SimpleNamespace(
        no_compile_layers={
            "l0": SimpleNamespace(
                kv_cache=dst_ok,
                k_scale=torch.tensor(1.0, dtype=torch.float32),
                v_scale=torch.tensor(2.0, dtype=torch.float32),
            )
        }
    )
    worker_ok.bind_connector_metadata(m_ok)
    worker_ok.start_load_kv(fc_ok)
    worker_ok.wait_for_layer_load("l0")
    worker_ok.clear_connector_metadata()
    assert torch.equal(dst_ok[[4, 5]], src[[1, 2]])


def test_post_v035_preempted_req_ids_and_new_req_resend_discard_staged_mamba() -> None:
    """Astra P1 #3 regression (upstream vLLM scheduler.py reports `preempted_req_ids` and resends
    preempted requests via `scheduled_new_reqs`):
    - 6 staged -> preempted requests via `preempted_req_ids` release all 6 worker CPU snapshots immediately.
    - Preempted request resent in `scheduled_new_reqs` without a checkpoint discards stale state and never commits it.
    - Same-step preempt + re-schedule in `scheduled_new_reqs` + re-stage preserves ONLY the new snapshot.
    """
    bs = 16
    groups = _make_qwen4_v35_groups(block_size=bs, num_qsa_layers=1, num_gdn_layers=1, mamba_enable_prefix_caching=True)
    kv_cfg = SimpleNamespace(kv_cache_groups=groups)
    extra = {
        "cache_mode": "ram",
        "prefix_cache_ram_gb": 0.25,
        "pcie_quant": "none",
        "prefix_cache_min_blocks": 1,
        "async_load": False,
    }
    vcfg = _make_vllm_config(model="Qwen/Qwen4-PreemptIds", block_size=bs, extra_cfg=extra)
    sched = OasisKVConnector(vcfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg, share_process_cache=True)
    worker = OasisKVConnector(vcfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg, share_process_cache=True)

    src_kv = {
        "model.layers.0.self_attn": torch.randn(14, 4, bs, 64, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.compressed": torch.randn(14, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.self_attn.indexer.raw_ring": torch.zeros(4, 1, 4, 32, dtype=torch.bfloat16),
        "model.layers.0.linear_attn": [
            torch.randn(14, 4, 8, dtype=torch.bfloat16),
            torch.randn(14, 2, 16, 16, dtype=torch.float32),
        ],
    }
    worker.register_kv_caches(src_kv)
    toks = list(range(14000, 14041))

    def _stage(rid: str, blk_id: int) -> None:
        r = _make_req(rid, toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
        sched.update_state_after_alloc(r, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
        so = _make_sched_out([r], {rid: 36})
        so.mamba_prefill_checkpoints = {1: {rid: (32, blk_id)}}
        m = sched.build_connector_meta(so)
        worker.bind_connector_metadata(m)
        worker.wait_for_save()
        worker.clear_connector_metadata()

    # (a) 6 staged -> preempted via preempted_req_ids releases all 6 worker CPU snapshots immediately.
    six_ids = [f"r_pre_{i}" for i in range(6)]
    for rid in six_ids:
        _stage(rid, blk_id=9)
    assert set(worker._staged_recurrent_states) == set(six_ids)
    so_drop = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={},
        finished_req_ids=[],
        preempted_req_ids=set(six_ids),
    )
    m_drop = sched.build_connector_meta(so_drop)
    assert set(m_drop.discard_staged_recurrent_req_ids) == set(six_ids)
    assert not sched._staged_recurrent_req_ids
    worker.bind_connector_metadata(m_drop)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert not worker._staged_recurrent_states

    # (b) Preempted request resent in scheduled_new_reqs WITHOUT preempted_req_ids & WITHOUT checkpoint
    #     must NOT retain or commit its stale staged snapshot!
    _stage("r_resend_no_ckpt", blk_id=9)
    r_new = _make_req("r_resend_no_ckpt", toks, [[4, 5, 6], [0, 0, 8], [1, 2]])
    sched.update_state_after_alloc(r_new, _make_blocks([[4, 5, 6], [0, 0, 8], [1, 2]]), 0)
    so_resend = _make_sched_out([r_new], {"r_resend_no_ckpt": len(toks)})
    m_resend = sched.build_connector_meta(so_resend)
    assert m_resend.saves == []
    assert "r_resend_no_ckpt" in m_resend.discard_staged_recurrent_req_ids
    worker.bind_connector_metadata(m_resend)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_resend_no_ckpt" not in worker._staged_recurrent_states

    # (c) Same-step preempted_req_ids + scheduled_new_reqs + fresh re-stage drops old block 9 and keeps block 11.
    _stage("r_same_pre_rs", blk_id=9)
    r_rs = _make_req("r_same_pre_rs", toks, [[4, 5, 6], [0, 0, 8], [1, 2]])
    sched.update_state_after_alloc(r_rs, _make_blocks([[4, 5, 6], [0, 0, 8], [1, 2]]), 0)
    so_same = SimpleNamespace(
        scheduled_new_reqs=[r_rs],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={"r_same_pre_rs": 36},
        finished_req_ids=[],
        preempted_req_ids={"r_same_pre_rs"},
        mamba_prefill_checkpoints={1: {"r_same_pre_rs": (32, 11)}},
    )
    m_same = sched.build_connector_meta(so_same)
    assert "r_same_pre_rs" in m_same.discard_staged_recurrent_req_ids
    assert len(m_same.recurrent_stages) == 1
    assert m_same.recurrent_stages[0].block_ids_by_group[1] == 11
    worker.bind_connector_metadata(m_same)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert torch.equal(
        worker._staged_recurrent_states["r_same_pre_rs"][1][1]["state0"][0],
        src_kv["model.layers.0.linear_attn"][0][11],
    )

    # (d) Uncacheable request re-appearing in scheduled_new_reqs also discards any prior staged snapshot.
    _stage("r_uncacheable_new", blk_id=9)
    r_unc = SimpleNamespace(
        request_id="r_uncacheable_new",
        req_id="r_uncacheable_new",
        prompt_token_ids=list(toks),
        block_ids=[[4, 5, 6], [0, 0, 8], [1, 2]],
        num_computed_tokens=0,
        cache_salt="salt-1",
    )
    m_unc = sched.build_connector_meta(_make_sched_out([r_unc], {"r_uncacheable_new": len(toks)}))
    assert "r_uncacheable_new" in m_unc.discard_staged_recurrent_req_ids
    worker.bind_connector_metadata(m_unc)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_uncacheable_new" not in worker._staged_recurrent_states

    # (e) Opus P2-A regression: preempted via preempted_req_ids then resumed via scheduled_cached_reqs
    #     must keep tracking state so prompt completion still saves!
    r_res = _make_req("r_preempt_cached_resume", toks, [[1, 2, 3], [0, 0, 7], [1, 2]])
    sched.update_state_after_alloc(r_res, _make_blocks([[1, 2, 3], [0, 0, 7], [1, 2]]), 0)
    so_chunk1 = _make_sched_out([r_res], {"r_preempt_cached_resume": 36})
    so_chunk1.mamba_prefill_checkpoints = {1: {"r_preempt_cached_resume": (32, 9)}}
    m_c1 = sched.build_connector_meta(so_chunk1)
    worker.bind_connector_metadata(m_c1)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_preempt_cached_resume" in worker._staged_recurrent_states

    # Preempt on a step where the request is neither in new nor cached lists.
    so_pre = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=None,
        num_scheduled_tokens={},
        finished_req_ids=[],
        preempted_req_ids={"r_preempt_cached_resume"},
    )
    m_pre = sched.build_connector_meta(so_pre)
    assert "r_preempt_cached_resume" in m_pre.discard_staged_recurrent_req_ids
    worker.bind_connector_metadata(m_pre)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    assert "r_preempt_cached_resume" not in worker._staged_recurrent_states

    # Resume via scheduled_cached_reqs with resumed_from_preemption=True and fresh blocks -> must save!
    cached_resume = SimpleNamespace(
        req_ids=["r_preempt_cached_resume"],
        resumed_from_preemption=[True],
        new_block_ids=[([4, 5, 6], [0, 0, 10], [1, 2])],
        num_computed_tokens=[0],
    )
    so_res = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_resume,
        num_scheduled_tokens={"r_preempt_cached_resume": len(toks)},
        finished_req_ids=[],
        mamba_prefill_checkpoints={1: {"r_preempt_cached_resume": (32, 11)}},
    )
    m_res = sched.build_connector_meta(so_res)
    assert len(m_res.saves) == 1
    assert m_res.saves[0].req_id == "r_preempt_cached_resume"
    assert m_res.saves[0].use_staged_recurrent_boundary is None
    assert m_res.saves[0].recurrent_boundaries == [32]
    assert m_res.saves[0].recurrent_block_ids_by_group == [[], [11], []]
