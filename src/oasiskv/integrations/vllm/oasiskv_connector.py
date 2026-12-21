"""Zero-fork vLLM V1 `KVConnectorBase_V1` backed by OasisKV's compressed `OKVP1` cache.

Allows ANY unmodified vLLM V1 server (v0.19.1 through v0.34.0) to use OasisKV's Tier-2 (DDR5 RAM LRU)
and Tier-3 (4 KB-aligned NVMe `OKVP1` with CRC32) compressed prefix cache using `WHT-INT4`
(~4x smaller than BF16, ~2x smaller than INT8), `INT8`, or lossless (`none`) compression.
After `pip install basinkv`, the `vllm.general_plugins` entry point registers the connector by
name, so no `kv_connector_module_path` or `PYTHONPATH` is needed:

    vllm serve <MODEL> \
      --kv-transfer-config '{
        "kv_connector": "OasisKVConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "cache_mode": "mixed",
          "pcie_quant": "wht_int4",
          "prefix_cache_dir": "/nvme/oasiskv_cache",
          "prefix_cache_ram_gb": 16,
          "prefix_cache_nvme_gb": 256
        }
      }'

From an uninstalled source checkout, add
`"kv_connector_module_path": "oasiskv.integrations.vllm.oasiskv_connector"` and put `src/` on
`PYTHONPATH` (the legacy `integrations.vllm.oasiskv_connector` path still resolves via a repo shim).

Implements vLLM V1 `SupportsHMA` for multi-group hybrid SWA + Full attention models (such as
Gemma 3, Gemma 4, and gpt-oss with heterogeneous per-group head dims, KV head counts, and
sliding windows), while preserving 100% bit-exact backward compatibility (`okvp1_kv_v2`) for
single-group models and (`okvp1_hma_v1`) for Full + SWA hybrids.

Recurrent hybrids (`MambaSpec` groups: Qwen3.5/3.6/3.8 Gated DeltaNet, Granite-4.0-H Mamba2, ...)
use the `okvp1_hma_v2` layout: attention groups keep their (optionally WHT-INT4 / INT8) block KV,
while each recurrent group stores its conv/SSM state LOSSLESSLY (exact dtype bytes, CRC32) as an
exact-boundary `kind="recurrent"` snapshot. A recurrent state is a running summary valid only at the
exact token count where it was captured, so a hybrid hit of `L` tokens requires every attention
group to cover exactly `L` AND every recurrent group to hold a snapshot saved at exactly `L`
(never a sub-prefix of a longer snapshot). `mamba_cache_mode="none"` captures only the prompt-end
state (only when the prompt length is block aligned); `"align"` captures every non-null aligned
checkpoint block. MLA, chunked-local, and unknown non-attention specs are still rejected at init.

Inherits the real `vllm.distributed.kv_transfer.kv_connector.v1.base.{KVConnectorBase_V1,
SupportsHMA}` when `vllm` is installed, and falls back to faithful standalone shim base
classes when running unit tests without `vllm` installed.
"""

from __future__ import annotations

import abc
from collections import OrderedDict
from dataclasses import dataclass, field
import enum
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal, Mapping, Sequence

import torch

from oasiskv.config import OasisConfig
from oasiskv.pool import _dequantize_int8_per_token, _quantize_int8_per_token
from oasiskv.prefix_cache import (
    _DTYPE_TO_NAME,
    _NAME_TO_DTYPE,
    CacheTier,
    OasisKVSnapshot,
    OasisPrefixCache,
    PrefixCacheConfig,
    PrefixCacheStats,
    _safe_filename,
    build_config_sig,
    chain_block_hashes,
    config_sig_namespace,
)
from oasiskv.wht_int4_kv import (
    dequantize_wht_int4_per_token,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
)

from .oasiskv_config import OasisVllmConfig

logger = logging.getLogger(__name__)

_NEG_CACHE_MAX_ENTRIES = 4096
# Max candidate recurrent boundary hashes stat'ed per group on an NVMe discovery miss.
_NVME_PROBE_MAX = 32
_DEFAULT_NVME_RESCAN_COOLDOWN_S = 1.0
_HMA_V1_TAG = "okvp1_hma_v1"  # Full + SWA hybrids (unchanged, bit-exact backward compatible)
_HMA_V2_TAG = "okvp1_hma_v2"  # hybrids containing lossless exact-boundary recurrent (MambaSpec) groups
_HMA_V3_TAG = "okvp1_hma_v3"  # vLLM 0.35+ hybrids containing QSA compressed indexer / scratch groups
_RECURRENT_FORMAT_TAG = "okvp1_rec_v1"
_QSA_INDEXER_FORMAT_TAG = "okvp1_qsa_idx_v1"
_MAMBA_CACHE_MODES = ("none", "align")
# deliberate: RAM/NVMe budget split heuristic for recurrent hybrids weighs one recurrent checkpoint
# against this many tokens of attention KV; tune if checkpoints dominate eviction on long prompts.
_RECURRENT_BUDGET_TOKENS = 1024

_UNSUPPORTED_SPEC_KEYWORDS = (
    "mamba",
    "recurrent",
    "ssm",
    "gdn",
    "linear",
    "mla",
    "chunkedlocal",
    "chunked_local",
    "crossattention",
    "encoderonly",
    "hisparse",
    "hiddenstate",
    "hidden_state",
    "rswa",
)

_UNSUPPORTED_MANAGER_NAMES = frozenset(
    {
        "ChunkedLocalAttentionManager",
        "RSWAManager",
        "CrossAttentionManager",
        "EncoderOnlyAttentionManager",
        "HiSparseHotManager",
        "HiSparseResidentManager",
        "DFlashSlidingWindowManager",
    }
)

try:  # pragma: no cover - inherit real vLLM V1 classes when vllm is installed
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1 as _KVConnectorBase,
        KVConnectorMetadata as _KVConnectorMetadataBase,
        KVConnectorRole as KVConnectorRole,
    )

    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            SupportsHMA as SupportsHMA,
        )
    except ImportError:

        class SupportsHMA(abc.ABC):  # type: ignore[no-redef]
            """Fallback shim matching vLLM V1 `SupportsHMA` ABC when installed vLLM predates it."""

            @abc.abstractmethod
            def request_finished_all_groups(
                self,
                request: Any,
                block_ids: tuple[list[int], ...],
            ) -> tuple[bool, dict[str, Any] | None]:
                raise NotImplementedError

    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorTransferResults as KVConnectorTransferResults,
        )
    except ImportError:

        @dataclass
        class KVConnectorTransferResults:  # type: ignore[no-redef]
            """Fallback shim matching vLLM `0.34.0` `KVConnectorTransferResults`."""

            finished_sending: set[str] = field(default_factory=set)
            finished_recving: set[str] = field(default_factory=set)
            failed_recving: set[str] = field(default_factory=set)

    try:
        from vllm.v1.metrics.cache_hit_source import CacheHitSource as _CacheHitSource
    except ImportError:
        _CacheHitSource = None

    try:
        from vllm.v1.kv_cache_interface import MambaSpec as _VllmMambaSpec
    except ImportError:
        _VllmMambaSpec = None

    VLLM_KV_CONNECTOR_AVAILABLE = True
except ImportError:  # standalone mode (no vllm installed)
    VLLM_KV_CONNECTOR_AVAILABLE = False
    _CacheHitSource = None
    _VllmMambaSpec = None

    @dataclass
    class KVConnectorTransferResults:  # type: ignore[no-redef]
        """Standalone shim matching vLLM `0.34.0` `KVConnectorTransferResults`."""

        finished_sending: set[str] = field(default_factory=set)
        finished_recving: set[str] = field(default_factory=set)
        failed_recving: set[str] = field(default_factory=set)

    class SupportsHMA(abc.ABC):  # type: ignore[no-redef]
        """Standalone shim matching vLLM V1 `SupportsHMA` ABC contract."""

        @abc.abstractmethod
        def request_finished_all_groups(
            self,
            request: Any,
            block_ids: tuple[list[int], ...],
        ) -> tuple[bool, dict[str, Any] | None]:
            raise NotImplementedError

    class KVConnectorRole(enum.Enum):  # type: ignore[no-redef]
        SCHEDULER = 0
        WORKER = 1

    class _KVConnectorMetadataBase:  # type: ignore[no-redef]
        pass

    class _KVConnectorBase:  # type: ignore[no-redef]
        """Minimal standalone stand-in for `vllm...KVConnectorBase_V1`."""

        def __init__(
            self,
            vllm_config: Any,
            role: KVConnectorRole,
            kv_cache_config: Any = None,
        ) -> None:
            self._connector_metadata: _KVConnectorMetadataBase | None = None
            self._vllm_config = vllm_config
            self._kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
            self._kv_cache_config = kv_cache_config
            self._kv_cache_manager = None
            self._role = role

        @property
        def role(self) -> KVConnectorRole:
            return self._role

        def bind_connector_metadata(self, connector_metadata: _KVConnectorMetadataBase) -> None:
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

        def _get_connector_metadata(self) -> _KVConnectorMetadataBase:
            assert self._connector_metadata is not None, "connector_metadata is not bound"
            return self._connector_metadata

        def has_connector_metadata(self) -> bool:
            return self._connector_metadata is not None


# Process-local registry so an in-process SCHEDULER + WORKER pair sharing the same
# configuration automatically shares the exact same `OasisPrefixCache` RAM LRU & NVMe index.
_SHARED_CACHE_LOCK = threading.Lock()
_SHARED_CACHES: dict[tuple[Any, ...], OasisPrefixCache] = {}


def _cache_registry_key(pc_cfg: PrefixCacheConfig, rank_key: tuple[int, ...]) -> tuple[Any, ...]:
    nvme_resolved = str(Path(pc_cfg.nvme_dir).resolve()) if pc_cfg.nvme_dir is not None else None
    return (
        pc_cfg.cache_mode,
        nvme_resolved,
        int(pc_cfg.ram_budget_bytes),
        int(pc_cfg.nvme_budget_bytes),
        bool(pc_cfg.verify_crc),
        bool(pc_cfg.fsync_nvme),
        rank_key,
    )


def _get_or_create_shared_cache(
    pc_cfg: PrefixCacheConfig, rank_key: tuple[int, ...]
) -> OasisPrefixCache:
    key = _cache_registry_key(pc_cfg, rank_key)
    with _SHARED_CACHE_LOCK:
        cache = _SHARED_CACHES.get(key)
        if cache is None:
            cache = OasisPrefixCache(pc_cfg)
            _SHARED_CACHES[key] = cache
        return cache


def clear_shared_connector_caches() -> None:
    """Clear the process-local shared `OasisPrefixCache` registry (useful in tests / restart simulation)."""
    with _SHARED_CACHE_LOCK:
        _SHARED_CACHES.clear()


@dataclass
class OasisLoadReqMeta:
    """Scheduler -> Worker instruction to restore `matched_tokens` into `block_ids`."""

    req_id: str
    cache_key: str
    matched_tokens: int
    matched_blocks: int
    block_ids: list[int]
    tier: CacheTier = "ram"
    start_block_idx: int = 0
    is_async: bool = False
    token_ids: list[int] = field(default_factory=list)
    failed: bool = False
    # Multi-group HMA fields (populated when num_groups > 1; None for single-group).
    cache_keys_by_group: list[str] | None = None
    matched_blocks_by_group: list[int] | None = None
    start_block_idx_by_group: list[int] | None = None
    block_ids_by_group: list[list[int]] | None = None
    tiers_by_group: list[CacheTier] | None = None
    # Recurrent (`MambaSpec`) groups: `block_ids_by_group[g] == [state_block]` receives the exact
    # lossless state saved at `matched_tokens`; `start_block_idx_by_group[g] == 0`.


@dataclass
class OasisRecurrentStageMeta:
    """Scheduler -> Worker instruction to copy detached prefill checkpoints into owned CPU memory.

    Detached `scheduler_output.mamba_prefill_checkpoints` blocks (vLLM post-`v0.35.0` `main`) are
    retained only for the duration of the step that exported them, so the worker copies them during
    that same step's `wait_for_save()` instead of retaining unowned GPU block IDs across steps.
    """

    req_id: str
    boundary_tokens: int
    block_ids_by_group: list[int]  # length == num_groups; 0 for non-recurrent / empty groups


@dataclass
class OasisSaveReqMeta:
    """Scheduler -> Worker instruction to compress and persist `[0, num_blocks_to_save)`."""

    req_id: str
    token_ids: list[int]  # length == num_blocks_to_save * block_size
    block_ids: list[int]  # length >= num_blocks_to_save
    num_blocks_to_save: int
    persist_nvme: bool = False
    # Multi-group HMA fields (populated when num_groups > 1; None for single-group).
    block_ids_by_group: list[list[int]] | None = None
    num_blocks_to_save_by_group: list[int] | None = None
    # Recurrent hybrids: exact token boundaries (ascending) to checkpoint losslessly, and for each
    # recurrent group the physical state block holding the state at each boundary (`[]` for attention).
    recurrent_boundaries: list[int] | None = None
    recurrent_block_ids_by_group: list[list[int]] | None = None
    # When set, commit the worker's previously staged CPU recurrent checkpoint at this exact boundary
    # instead of reading a physical GPU state block from the current step.
    use_staged_recurrent_boundary: int | None = None


@dataclass
class OasisKVConnectorMetadata(_KVConnectorMetadataBase):
    """Per-step metadata broadcast from Scheduler `OasisKVConnector` to Worker `OasisKVConnector`."""

    loads: list[OasisLoadReqMeta] = field(default_factory=list)
    saves: list[OasisSaveReqMeta] = field(default_factory=list)
    recurrent_stages: list[OasisRecurrentStageMeta] = field(default_factory=list)
    discard_staged_recurrent_req_ids: list[str] = field(default_factory=list)


@dataclass
class _PendingSchedulerLoad:
    req_id: str
    cache_key: str
    matched_tokens: int
    num_computed_tokens: int
    tier: CacheTier
    is_async: bool
    token_ids: list[int] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    cache_keys_by_group: list[str] = field(default_factory=list)
    tiers_by_group: list[CacheTier] = field(default_factory=list)
    block_ids_by_group: list[list[int]] = field(default_factory=list)
    failed: bool = False
    # Recurrent hybrids: the exact boundary the recurrent snapshots were matched at (0 otherwise).
    recurrent_exact_tokens: int = 0


@dataclass
class _TrackedRequest:
    req_id: str
    token_ids: list[int]
    block_ids: list[int]
    num_computed_tokens: int = 0
    saved_blocks: int = 0
    block_ids_by_group: list[list[int]] = field(default_factory=list)
    saved_tokens: int = 0
    # Computed tokens at the START of the most recently scheduled step (num_computed_tokens is the end).
    step_start_tokens: int = 0
    # Deepest detached recurrent checkpoint staged in worker-owned CPU memory on an earlier chunk.
    staged_recurrent_boundary: int | None = None


@dataclass(frozen=True)
class _RecurrentGeom:
    """Lossless geometry of one vLLM `MambaSpec` recurrent group (Mamba1/2, GDN, short-conv, ...)."""

    mamba_type: str
    shapes: tuple[tuple[int, ...], ...]
    dtype_names: tuple[str, ...]
    state_alignment: int
    page_size_bytes: int
    mamba_block_size: int
    mamba_cache_mode: str
    tp_replicated: bool

    @property
    def num_states(self) -> int:
        return len(self.shapes)

    @property
    def dtypes(self) -> tuple[torch.dtype, ...]:
        return tuple(_NAME_TO_DTYPE[n] for n in self.dtype_names)

    @property
    def state_nbytes(self) -> tuple[int, ...]:
        return tuple(
            math.prod(shape) * torch.empty((), dtype=dt).element_size()
            for shape, dt in zip(self.shapes, self.dtypes)
        )

    @property
    def state_offsets(self) -> tuple[int, ...]:
        """Byte offset of each state inside one packed page (matches vLLM `MambaSpec` page packing)."""
        offs: list[int] = []
        cursor = 0
        for nb in self.state_nbytes:
            offs.append(cursor)
            cursor += -(-nb // self.state_alignment) * self.state_alignment
        return tuple(offs)

    @property
    def content_size_bytes(self) -> int:
        return sum(-(-nb // self.state_alignment) * self.state_alignment for nb in self.state_nbytes)

    def boundary_step(self, hash_block_size: int) -> int:
        """Token granularity at which this group can hold exact checkpoints."""
        if self.mamba_cache_mode == "align":
            return math.lcm(int(hash_block_size), self.mamba_block_size)
        return int(hash_block_size)

    def state_block_index(self, num_tokens: int) -> int | None:
        """LOAD-side block-table index vLLM reads the initial state from after `num_tokens` computed tokens.

        `"none"`: the single per-request state slot (index 0). `"align"`: the column of the last computed
        token, `num_tokens // mamba_block_size - 1` for aligned `num_tokens` (None otherwise). This is where a
        restored state must be written; it says nothing about which state an existing column holds (see
        `_recurrent_save_checkpoints` for the save side).
        """
        if num_tokens <= 0:
            return None
        if self.mamba_cache_mode == "none":
            return 0
        if num_tokens % self.mamba_block_size != 0:
            return None
        return num_tokens // self.mamba_block_size - 1


@dataclass(frozen=True)
class _QsaIndexerGeom:
    """Lossless geometry of QSA compressed indexer layers (`QSACompressedKeyCache`, vLLM 0.35+)."""

    num_kv_heads: int
    head_size: int
    states_per_block: int
    tokens_per_state: int
    dtype_name: str

    @property
    def dtype(self) -> torch.dtype:
        return _NAME_TO_DTYPE[self.dtype_name]

    @property
    def bytes_per_block(self) -> int:
        esize = torch.empty((), dtype=self.dtype).element_size()
        return self.num_kv_heads * self.states_per_block * self.head_size * esize


@dataclass
class _KVGroupSpecInfo:
    group_idx: int
    kind: Literal["full", "swa", "mamba", "qsa_indexer", "scratch"]
    sliding_window: int | None
    layer_names: list[str]
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    extra_retained_tokens: int = 0
    recurrent: _RecurrentGeom | None = None
    indexer_layer_names: list[str] = field(default_factory=list)
    qsa_indexer: _QsaIndexerGeom | None = None
    no_layer_hooks: bool = False
    storage_dtype_name: str | None = None
    kv_quant_mode_name: str | None = None
    fp8_semantic_dtype_name: str | None = None
    storage_content_dim: int | None = None
    kv_format_variant: str | None = None
    nvfp4_packing: str | None = None
    nvfp4_kv_layout: str | None = None
    nvfp4_v_scale_swizzle: str | None = None
    nvfp4_ckpt_identity: dict[str, Any] | None = None


@dataclass
class _KVGroupState:
    group_idx: int
    kind: Literal["full", "swa", "mamba", "qsa_indexer", "scratch"]
    sliding_window: int | None
    layer_names: list[str]
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    # For recurrent groups this is the attention hash block size (lcm of attention block sizes) used to
    # key exact-boundary snapshots; the vLLM Mamba block size lives in `recurrent.mamba_block_size`.
    block_size: int
    core_cfg: OasisConfig | None
    config_sig: dict[str, Any]
    namespace: str
    prefix_cache: OasisPrefixCache | None
    layer_name_to_local_idx: dict[str, int]
    extra_retained_tokens: int = 0
    last_nvme_rescan_ts: float = 0.0
    last_nvme_dir_mtime_ns: int = -1
    neg_hash_cache: OrderedDict[str, int] = field(default_factory=OrderedDict)
    swa_meta_cache: dict[tuple[str, int], tuple[int, list[bool] | None, int]] = field(default_factory=dict)
    recurrent: _RecurrentGeom | None = None
    indexer_layer_names: list[str] = field(default_factory=list)
    indexer_layer_name_to_local_idx: dict[str, int] = field(default_factory=dict)
    qsa_indexer: _QsaIndexerGeom | None = None
    no_layer_hooks: bool = False
    storage_dtype_name: str | None = None
    kv_quant_mode_name: str | None = None
    fp8_semantic_dtype_name: str | None = None
    storage_content_dim: int | None = None
    kv_format_variant: str | None = None
    nvfp4_packing: str | None = None
    nvfp4_kv_layout: str | None = None
    nvfp4_v_scale_swizzle: str | None = None
    nvfp4_ckpt_identity: dict[str, Any] | None = None

    @property
    def num_indexer_layers(self) -> int:
        return len(self.indexer_layer_names)

    @property
    def is_cacheable(self) -> bool:
        return self.kind != "scratch" and (self.num_layers > 0 or self.num_indexer_layers > 0)

    @property
    def is_paged_kv(self) -> bool:
        return self.kind in ("full", "swa", "qsa_indexer")

    @property
    def storage_dtype(self) -> torch.dtype | None:
        return _NAME_TO_DTYPE[self.storage_dtype_name] if self.storage_dtype_name is not None else None

    @property
    def fp8_reinterpret_dtype(self) -> torch.dtype | None:
        return _NAME_TO_DTYPE[self.fp8_semantic_dtype_name] if self.fp8_semantic_dtype_name is not None else None


_FP8_DTYPE_NAMES: tuple[str, ...] = (
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
)


def _is_fp8_dtype(dt: torch.dtype) -> bool:
    return dt in tuple(
        d
        for name in _FP8_DTYPE_NAMES
        if isinstance((d := getattr(torch, name, None)), torch.dtype)
    )


def _get_platform_fp8_dtype() -> torch.dtype:
    """Resolve the active platform's default FP8 E4M3 dtype (e.g. `float8_e4m3fnuz` on ROCm gfx94, `float8_e4m3fn` on CUDA/gfx950)."""
    try:
        from vllm.platforms import current_platform  # type: ignore[import-not-found]

        fp8_fn = getattr(current_platform, "fp8_dtype", None)
        if callable(fp8_fn):
            plat_dt = fp8_fn()
            if not isinstance(plat_dt, torch.dtype) or not _is_fp8_dtype(plat_dt) or plat_dt not in _DTYPE_TO_NAME:
                raise ValueError(
                    f"OasisKVConnector does not support platform FP8 dtype {plat_dt!r}."
                )
            return plat_dt
    except ImportError:
        pass

    if getattr(torch.version, "hip", None) is not None:
        if torch.cuda.is_available():
            arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "").lower()
            if "gfx94" in arch:
                dt = getattr(torch, "float8_e4m3fnuz", None)
                if isinstance(dt, torch.dtype) and dt in _DTYPE_TO_NAME:
                    return dt
                raise ValueError("OasisKVConnector requires torch.float8_e4m3fnuz on ROCm gfx94.")
            if "gfx95" in arch or "gfx12" in arch:
                dt = getattr(torch, "float8_e4m3fn", None)
                if isinstance(dt, torch.dtype) and dt in _DTYPE_TO_NAME:
                    return dt
                raise ValueError("OasisKVConnector requires torch.float8_e4m3fn on ROCm gfx95/gfx12.")
            raise ValueError(
                f"OasisKVConnector cannot infer ROCm FP8 semantic dtype for unrecognized gcnArchName={arch!r} "
                "without vllm.platforms.current_platform."
            )
        raise ValueError(
            "OasisKVConnector cannot infer ROCm FP8 semantic dtype on a HIP build without "
            "vllm.platforms.current_platform or an active ROCm device."
        )

    dt = getattr(torch, "float8_e4m3fn", None)
    if not isinstance(dt, torch.dtype) or dt not in _DTYPE_TO_NAME:
        raise ValueError("OasisKVConnector requires torch.float8_e4m3fn support for FP8 KV caches.")
    return dt


def _resolve_fp8_semantic_dtype_name(cache_dtype_raw: Any, *, group_idx: int) -> str:
    """Resolve canonical OKVP1 FP8 dtype name for `uint8`-backed FP8 KV storage, failing closed on unknown formats."""
    cd_low = str(cache_dtype_raw or "").strip().lower().removeprefix("torch.")
    explicit_map: dict[str, str] = {
        "float8_e4m3fn": "float8_e4m3fn",
        "float8_e4m3fnuz": "float8_e4m3fnuz",
        "fp8_e4m3fnuz": "float8_e4m3fnuz",
        "float8_e5m2": "float8_e5m2",
        "fp8_e5m2": "float8_e5m2",
        "float8_e5m2fnuz": "float8_e5m2fnuz",
        "fp8_e5m2fnuz": "float8_e5m2fnuz",
    }
    if cd_low in explicit_map:
        sem_name = explicit_map[cd_low]
        if sem_name not in _NAME_TO_DTYPE:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} requires torch.{sem_name} support for FP8 KV."
            )
        return sem_name
    if cd_low in ("", "auto", "fp8", "fp8_e4m3"):
        plat_dt = _get_platform_fp8_dtype()
        sem_name = _DTYPE_TO_NAME.get(plat_dt, "")
        if not sem_name or sem_name not in _NAME_TO_DTYPE or not _is_fp8_dtype(plat_dt):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} resolved unsupported platform FP8 dtype {plat_dt!r}."
            )
        return sem_name
    raise ValueError(
        f"OasisKVConnector HMA group {group_idx} uses unsupported FP8 cache_dtype={cache_dtype_raw!r} "
        "for uint8 FP8 KV storage."
    )


def _cast_clamped_fp8(t: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Cast a floating-point reconstruction to FP8 `target_dtype`, clamping finite overshoots to `[min, max]`."""
    finfo = torch.finfo(target_dtype)
    clamped = torch.where(torch.isfinite(t), t.clamp(min=finfo.min, max=finfo.max), t)
    return clamped.to(target_dtype)


def _extract_dtype(vllm_config: Any) -> torch.dtype:
    cache_cfg = getattr(vllm_config, "cache_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    raw = getattr(cache_cfg, "cache_dtype", None)
    if raw in (None, "auto"):
        raw = getattr(model_cfg, "dtype", None)
    if isinstance(raw, torch.dtype):
        return raw
    if isinstance(raw, str):
        raw_low = raw.strip().lower().removeprefix("torch.")
        mapping: dict[str, torch.dtype] = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        for fp8_name in _FP8_DTYPE_NAMES:
            fp8_dt = getattr(torch, fp8_name, None)
            if isinstance(fp8_dt, torch.dtype):
                mapping[fp8_name] = fp8_dt
        if "float8_e4m3fnuz" in mapping:
            mapping["fp8_e4m3fnuz"] = mapping["float8_e4m3fnuz"]
        if "float8_e5m2" in mapping:
            mapping["fp8_e5m2"] = mapping["float8_e5m2"]
        if "float8_e5m2fnuz" in mapping:
            mapping["fp8_e5m2fnuz"] = mapping["float8_e5m2fnuz"]
        if raw_low in ("fp8", "fp8_e4m3"):
            return _get_platform_fp8_dtype()
        if raw_low in mapping:
            return mapping[raw_low]
    return torch.bfloat16


def _extract_parallel_topology(vllm_config: Any, role: KVConnectorRole) -> tuple[int, int, int, int]:
    """Return `(tp_rank, tp_size, pp_rank, pp_size)`.

    The scheduler process always operates in rank-0 `(tp_rank=0, pp_rank=0)` namespace so it
    can query rank-0's NVMe index; each worker resolves its own TP/PP rank so multi-rank
    workers never collide or overwrite each other's `.okvp1` files.
    """
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    tp_size = max(1, int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1))
    pp_size = max(1, int(getattr(parallel_cfg, "pipeline_parallel_size", 1) or 1))
    if role == KVConnectorRole.SCHEDULER:
        return 0, tp_size, 0, pp_size

    tp_rank = getattr(parallel_cfg, "tp_rank", None)
    pp_rank = getattr(parallel_cfg, "pp_rank", None)
    if tp_rank is None or pp_rank is None:
        try:  # pragma: no cover - live distributed vLLM worker
            from vllm.distributed.parallel_state import (
                get_pp_group,
                get_tensor_model_parallel_rank,
            )

            if tp_rank is None:
                tp_rank = int(get_tensor_model_parallel_rank())
            if pp_rank is None:
                pp_rank = int(get_pp_group().rank_in_group)
        except Exception:
            pass

    if tp_rank is None:
        rank_fallback = getattr(parallel_cfg, "rank", 0)
        tp_rank = int(rank_fallback or 0) % tp_size
    if pp_rank is None:
        rank_fallback = getattr(parallel_cfg, "rank", 0)
        pp_rank = (int(rank_fallback or 0) // tp_size) % pp_size
    return int(tp_rank), tp_size, int(pp_rank), pp_size


def _spec_cache_role(spec: Any) -> str | None:
    """Return lowercased `SparseCacheRole` (`'sparse'`, `'indexer'`) if set on `spec`, else `None`."""
    role = getattr(spec, "cache_role", None)
    if role is None:
        return None
    if isinstance(role, enum.Enum):
        return str(role.value).lower()
    return str(role).lower()


def _is_qsa_indexer_spec(spec: Any) -> bool:
    """True for vLLM 0.35+ QSA compressed key caches (`MLAAttentionSpec` with `cache_role=INDEXER`, `head_size_v=0`)."""
    if spec is None or _is_mamba_spec(spec):
        return False
    return _spec_cache_role(spec) == "indexer" and getattr(spec, "head_size_v", None) == 0


def _manager_cls_name(grp: Any) -> str:
    """Return the vLLM 0.35+ `SingleTypeKVCacheManager` class name for `grp`, or `''` on legacy vLLM."""
    mc = getattr(grp, "manager_config", None)
    cls = getattr(mc, "manager_cls", None) if mc is not None else getattr(grp, "manager_cls", None)
    if cls is None:
        return ""
    if isinstance(cls, str):
        return cls
    return str(getattr(cls, "__name__", ""))


def _manager_params(grp: Any) -> Any:
    mc = getattr(grp, "manager_config", None)
    return getattr(mc, "params", None) if mc is not None else None


def _validate_v35_group_flags(grp: Any, *, group_idx: int) -> str:
    """Validate vLLM 0.35+ group-level flags and return the manager class name (or `''` on legacy groups)."""
    if bool(getattr(grp, "host_resident", False)):
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} is marked host_resident=True (e.g. HiSparse host pool); "
            "stacking HiSparse host offloading with OasisKVConnector is not supported."
        )
    if getattr(grp, "enable_kv_transfer", True) is False:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} has enable_kv_transfer=False (ephemeral replica group); "
            "this group configuration is not supported."
        )
    mc_name = _manager_cls_name(grp)
    if mc_name in _UNSUPPORTED_MANAGER_NAMES:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} uses unsupported manager {mc_name!r}; "
            "this KV cache policy is not supported yet."
        )
    return mc_name


def _group_spec_items(grp: Any, *, group_idx: int) -> tuple[list[tuple[str, Any]], list[Any], bool]:
    """Return `(owned_named_specs, geometry_specs, is_v35_group)` for v0.34 or v0.35 groups.

    On PP worker stages that own 0 layers in a group, `owned_named_specs` MUST remain empty while
    `geometry_specs` carries the group's unprojected / wrapped specs for geometry validation.
    """
    raw_specs = getattr(grp, "kv_cache_specs", None)
    if isinstance(raw_specs, Mapping):
        items = [(str(k), v) for k, v in raw_specs.items()]
        distinct = list(
            getattr(grp, "distinct_specs", None)
            or getattr(grp, "unprojected_specs", None)
            or ()
        )
        return items, distinct, True

    spec = getattr(grp, "kv_cache_spec", None)
    raw_layer_names = getattr(grp, "layer_names", None)
    has_explicit_layer_names = raw_layer_names is not None
    layer_names = [str(ln) for ln in (raw_layer_names or ())]
    if spec is None:
        return [], [], False
    inner = getattr(spec, "kv_cache_specs", None)
    if isinstance(inner, Mapping):
        if not inner:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} ({type(spec).__name__!r}) has empty kv_cache_specs."
            )
        geom_specs = list(inner.values())
        if has_explicit_layer_names:
            # Honor projected `layer_names` strictly (including `[]` on PP stages that own 0 layers).
            if not layer_names:
                return [], geom_specs, False
            if all(ln in inner for ln in layer_names):
                return [(ln, inner[ln]) for ln in layer_names], geom_specs, False
            # Fallback if synthetic test layer_names don't match inner keys: pair against first spec,
            # while still keeping full `geom_specs` for mixed-inner homogeneity validation.
            first_spec = geom_specs[0]
            return [(ln, first_spec) for ln in layer_names], geom_specs, False
        return [(str(k), v) for k, v in inner.items()], geom_specs, False
    return [(ln, spec) for ln in layer_names], [spec], False


def _normalize_layout_token(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().upper()
    if s in ("HND", "NHD"):
        return s
    return None


def _resolve_expected_kv_layout(
    oasis_layout_hint: str | None,
    *,
    cache_cfg: Any = None,
    spec: Any = None,
    group_idx: int = 0,
) -> str:
    """Resolve deterministic `HND`/`NHD`/`auto` KV layout identically on scheduler and worker.

    Fails closed when an explicit connector `kv_layout` conflicts with vLLM's own layout metadata.
    """
    hint = _normalize_layout_token(oasis_layout_hint)
    reported: list[tuple[str, str]] = []
    for src_name, raw_val in (
        ("spec.kv_layout", getattr(spec, "kv_layout", None)),
        ("cache_config.kv_layout", getattr(cache_cfg, "kv_layout", None)),
        ("cache_config.kv_cache_layout", getattr(cache_cfg, "kv_cache_layout", None)),
    ):
        norm = _normalize_layout_token(raw_val)
        if norm is not None:
            reported.append((src_name, norm))
    if not reported and VLLM_KV_CONNECTOR_AVAILABLE:  # pragma: no cover - live vLLM
        try:
            from vllm.v1.attention.backends.utils import get_kv_cache_layout  # type: ignore[import-not-found]

            norm = _normalize_layout_token(get_kv_cache_layout())
            if norm is not None:
                reported.append(("vllm.get_kv_cache_layout", norm))
        except Exception:
            pass
    distinct_reported = {val for _, val in reported}
    if len(distinct_reported) > 1:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} sees conflicting KV layouts: {reported!r}"
        )
    vllm_layout = next(iter(distinct_reported), None)
    if hint is not None and vllm_layout is not None and hint != vllm_layout:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} kv_layout={hint!r} conflicts with "
            f"runtime layout {vllm_layout!r} ({reported!r})."
        )
    return hint or vllm_layout or "auto"


def _resolve_nvfp4_swizzle_tag(
    packing: str,
    *,
    spec: Any = None,
    cache_cfg: Any = None,
    device: torch.device | None = None,
) -> str:
    """Resolve deterministic NVFP4 V-scale swizzle / GPU arch identity.

    Matches upstream vLLM FlashInfer (`trtllm-gen` MHA swizzles V scales on SM100 family GPUs).
    Explicit `nvfp4_v_scale_swizzle` on `spec` or `cache_config` overrides device probing so tests
    and future vLLM metadata can bind swizzle conventions explicitly.
    """
    for raw_tag in (
        getattr(spec, "nvfp4_v_scale_swizzle", None),
        getattr(cache_cfg, "nvfp4_v_scale_swizzle", None),
    ):
        if raw_tag is None:
            continue
        if isinstance(raw_tag, bool):
            return "swizzled" if raw_tag else "linear"
        tag = str(raw_tag).strip()
        if not tag:
            raise ValueError("nvfp4_v_scale_swizzle must not be empty.")
        return tag

    cap: tuple[int, int] | None = None
    if device is not None and device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        cap = (int(major), int(minor))
    else:
        if VLLM_KV_CONNECTOR_AVAILABLE:  # pragma: no cover - live vLLM
            try:
                from vllm.platforms import current_platform  # type: ignore[import-not-found]

                cap_fn = getattr(current_platform, "get_device_capability", None)
                raw_cap = cap_fn() if callable(cap_fn) else None
                if raw_cap is not None and len(raw_cap) >= 2:
                    cap = (int(raw_cap[0]), int(raw_cap[1]))
            except Exception:
                pass
        if cap is None and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            cap = (int(major), int(minor))
    if cap is None:
        return "cpu"
    major, minor = cap
    if packing == "packed_h" and major == 10:
        return f"sm{major}{minor}_vscale_swizzle"
    return f"sm{major}{minor}_linear"


def _extract_nvfp4_checkpoint_identity(vllm_config: Any) -> dict[str, Any]:
    """Extract deterministic JSON-native checkpoint & quantization identity for NVFP4 namespaces."""
    model_cfg = getattr(vllm_config, "model_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)
    rev = getattr(model_cfg, "revision", None)
    code_rev = getattr(model_cfg, "code_revision", None)
    quant = getattr(model_cfg, "quantization", None)
    raw_qc = getattr(model_cfg, "quantization_config", None)
    if raw_qc is None:
        raw_qc = getattr(hf_cfg, "quantization_config", None)
    qc_digest: str | None = None
    if isinstance(raw_qc, Mapping):
        try:
            canon = json.dumps(raw_qc, sort_keys=True, separators=(",", ":")).encode("utf-8")
            qc_digest = hashlib.sha256(canon).hexdigest()[:16]
        except (TypeError, ValueError):
            qc_digest = None
    return {
        "model_revision": None if rev is None else str(rev),
        "model_code_revision": None if code_rev is None else str(code_rev),
        "model_quantization": None if quant is None else str(quant),
        "quantization_config_digest": qc_digest,
    }


def _extract_layer_kv_scale_fingerprint(layer: Any) -> tuple[str, str] | None:
    """Return canonical `(k_scale_fp, v_scale_fp)` for an attention layer exposing static KV scales."""

    def _fmt(names: tuple[str, ...]) -> str | None:
        for name in names:
            val = getattr(layer, name, None)
            if val is None:
                continue
            if isinstance(val, torch.Tensor):
                if val.numel() == 0:
                    continue
                t_cpu = val.detach().to("cpu").contiguous()
                if t_cpu.dtype.is_floating_point and not bool(torch.isfinite(t_cpu).all()):
                    raise ValueError(f"Non-finite NVFP4 scale tensor {name!r}")
                dt_name = _DTYPE_TO_NAME.get(t_cpu.dtype, str(t_cpu.dtype))
                raw_hex = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes().hex()
                return f"t:{dt_name}:{list(t_cpu.shape)}:{raw_hex}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                f = float(val)
                if not math.isfinite(f):
                    raise ValueError(f"Non-finite NVFP4 scale scalar {name!r}={val!r}")
                return f"f:{f.hex()}"
        return None

    ks = _fmt(("_k_scale", "k_scale", "_k_scale_float"))
    vs = _fmt(("_v_scale", "v_scale", "_v_scale_float"))
    if ks is None and vs is None:
        return None
    if ks is None or vs is None:
        raise ValueError("NVFP4 attention layer exposes only one of k_scale/v_scale.")
    return (ks, vs)


def _extract_attn_kv_format(
    spec: Any,
    *,
    group_idx: int,
    cache_dtype_raw: Any = None,
    pcie_quant: str | None = None,
    cache_cfg: Any = None,
    kv_layout_hint: str | None = None,
) -> tuple[str | None, str | None, str | None, int | None, str | None, str | None, str | None, str | None]:
    """Return `(storage_dtype_name, kv_quant_mode_name, fp8_semantic_dtype_name, storage_content_dim,
    kv_format_variant, nvfp4_packing, nvfp4_kv_layout, nvfp4_v_scale_swizzle)`.

    Handles vLLM 0.35's `KVQuantMode` for:
      - `NONE` (BF16/FP16/FP32)
      - `FP8_PER_TENSOR` (native FP8 or `uint8`-backed FP8 storage)
      - `NVFP4` (vLLM `main` packed `uint8` E2M1 + inline E4M3 block scales, `head_size // 2 + head_size // 16`
        bytes per K/V vector, `pcie_quant="none"` lossless raw-byte pass-through ONLY)
    while rejecting unsupported packed quantization formats (TurboQuant, Octave, NVFP4_DS_MLA,
    UltraQuant, INT8/INT4/FP8 per-head, and NVFP4 without inline packed `state_content_bytes`).
    """
    raw_qm = getattr(spec, "kv_quant_mode", None)
    qm_name: str | None = None
    if raw_qm is not None:
        if isinstance(raw_qm, enum.Enum):
            qm_val = raw_qm.value
            qm_str = str(raw_qm.name).upper()
        elif _is_exact_int(raw_qm):
            qm_val = int(raw_qm)
            qm_str = {0: "NONE", 1: "FP8_PER_TENSOR", 5: "NVFP4"}.get(qm_val, f"UNKNOWN_{qm_val}")
        else:
            qm_str = str(raw_qm).upper()
            qm_val = {"NONE": 0, "FP8_PER_TENSOR": 1, "NVFP4": 5}.get(qm_str, -1)
        if qm_val not in (0, 1, 5) and qm_str not in ("NONE", "FP8_PER_TENSOR", "NVFP4"):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} uses unsupported kv_quant_mode={raw_qm!r}; "
                "only NONE, FP8_PER_TENSOR, and lossless NVFP4 attention KV layouts are supported."
            )
        if qm_val == 5 or qm_str == "NVFP4":
            qm_name = "NVFP4"
        elif qm_val == 1 or qm_str == "FP8_PER_TENSOR":
            qm_name = "FP8_PER_TENSOR"
        else:
            qm_name = "NONE"

    raw_dt = getattr(spec, "dtype", None)
    if raw_dt is None:
        if qm_name in ("FP8_PER_TENSOR", "NVFP4"):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} specifies {qm_name} without a spec dtype."
            )
        return None, qm_name, None, None, None, None, None, None

    dt_name: str | None = None
    if isinstance(raw_dt, torch.dtype):
        dt_name = _DTYPE_TO_NAME.get(raw_dt)
    elif isinstance(raw_dt, str):
        cand = raw_dt.lower().removeprefix("torch.")
        dt_name = cand if cand in _NAME_TO_DTYPE else None
    if dt_name is None:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} attention spec dtype {raw_dt!r} has no supported OKVP1 encoding."
        )

    cd_low = str(cache_dtype_raw or "").strip().lower().removeprefix("torch.")
    if qm_name == "NVFP4":
        if pcie_quant is not None and pcie_quant != "none":
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} does not support pcie_quant={pcie_quant!r} with "
                "KVQuantMode.NVFP4 KV caches (lossy re-quantization of packed NVFP4 nibbles and FP8 "
                "block scales is unsupported). Set pcie_quant='none' for lossless raw-byte pass-through."
            )
        if dt_name != "uint8":
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} KVQuantMode.NVFP4 requires uint8 packed storage, "
                f"got dtype={dt_name!r}."
            )
        if cd_low == "nvfp4_ds_mla" or (cd_low not in ("", "auto") and not cd_low.startswith("nvfp4")):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} KVQuantMode.NVFP4 incompatible with "
                f"cache_dtype={cache_dtype_raw!r}."
            )
        raw_hd = getattr(spec, "head_size", None)
        if raw_hd is None:
            raw_hd = getattr(spec, "head_dim", None)
        raw_hv = getattr(spec, "head_size_v", None)
        if raw_hd is None or int(raw_hd) <= 0 or int(raw_hd) % 16 != 0:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} NVFP4 requires head_size to be a positive "
                f"multiple of 16, got {raw_hd!r}."
            )
        head_dim = int(raw_hd)
        if raw_hv is not None and int(raw_hv) != head_dim:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} NVFP4 requires symmetric head_size_v == head_size, "
                f"got head_size_v={raw_hv!r} != head_size={head_dim}."
            )
        if bool(getattr(spec, "kv_head_major_slots", False)):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} NVFP4 with kv_head_major_slots=True is unsupported."
            )
        # Upstream vLLM `nvfp4_kv_cache_full_dim(head_size)`: packed E2M1 data + inline E4M3 block scales.
        nvfp4_content_dim = head_dim // 2 + head_dim // 16
        raw_scb = getattr(spec, "state_content_bytes", None)
        raw_nhs = getattr(spec, "num_head_slots", None)
        hkv = int(getattr(spec, "num_kv_heads", 0) or 0)
        is_qsa_packed_c = raw_scb == 2 * nvfp4_content_dim and raw_nhs in (None, hkv)
        is_fi_packed_h = raw_scb == nvfp4_content_dim and hkv > 0 and raw_nhs == 2 * hkv
        if not (is_qsa_packed_c or is_fi_packed_h):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} NVFP4 requires inline packed FP4+FP8-scale "
                f"kv_caches (state_content_bytes={2 * nvfp4_content_dim} with num_head_slots in (None, {hkv}), "
                f"or state_content_bytes={nvfp4_content_dim} with num_head_slots={2 * hkv}); "
                f"got state_content_bytes={raw_scb!r}, num_head_slots={raw_nhs!r}. "
                "Separate non-contiguous NVFP4 scale buffers are not supported."
            )
        nvfp4_variant = "nvfp4" if cd_low in ("", "auto") else cd_low
        nvfp4_packing = "packed_c" if is_qsa_packed_c else "packed_h"
        nvfp4_kv_layout = _resolve_expected_kv_layout(
            kv_layout_hint, cache_cfg=cache_cfg, spec=spec, group_idx=group_idx
        )
        nvfp4_swizzle = _resolve_nvfp4_swizzle_tag(nvfp4_packing, spec=spec, cache_cfg=cache_cfg)
        return (
            "uint8",
            "NVFP4",
            None,
            nvfp4_content_dim,
            nvfp4_variant,
            nvfp4_packing,
            nvfp4_kv_layout,
            nvfp4_swizzle,
        )

    if dt_name == "uint8":
        is_fp8_cfg = qm_name == "FP8_PER_TENSOR" or cd_low in (
            "fp8",
            "fp8_e4m3",
            "fp8_e5m2",
            "fp8_e4m3fnuz",
            "fp8_e5m2fnuz",
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
        )
        if not is_fp8_cfg:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} uses uint8 KV storage without FP8_PER_TENSOR "
                f"or NVFP4 (kv_quant_mode={qm_name!r}, cache_dtype={cache_dtype_raw!r}); "
                "unsupported packed KV layout."
            )
        fp8_sem = _resolve_fp8_semantic_dtype_name(cache_dtype_raw, group_idx=group_idx)
        return "uint8", qm_name or "FP8_PER_TENSOR", fp8_sem, None, None, None, None, None

    if dt_name in _FP8_DTYPE_NAMES:
        return dt_name, qm_name or "FP8_PER_TENSOR", dt_name, None, None, None, None, None

    if dt_name in ("bfloat16", "float16", "float32"):
        if qm_name not in (None, "NONE"):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} non-FP8 dtype {dt_name!r} incompatible with kv_quant_mode={qm_name!r}."
            )
        return dt_name, qm_name or "NONE", None, None, None, None, None, None

    raise ValueError(
        f"OasisKVConnector HMA group {group_idx} unsupported attention KV dtype {dt_name!r}."
    )


def _group_requires_hma_path(grp: Any, *, default_block_size: int = 16) -> bool:
    """True when a single `KVCacheGroup` must use the HMA path (QSA indexer, SWA, or no-layer-hook sparse)."""
    mc_name = _manager_cls_name(grp)
    if mc_name == "SlidingWindowManager":
        return True
    items, distinct, _ = _group_spec_items(grp, group_idx=0)
    specs = distinct if distinct else [s for _, s in items]
    for s in specs:
        if _is_qsa_indexer_spec(s) or _spec_cache_role(s) == "sparse":
            return True
        cls_low = type(s).__name__.lower()
        if "slidingwindow" in cls_low or "sliding_window" in cls_low:
            return True
        raw_sw = getattr(s, "sliding_window", None)
        if isinstance(raw_sw, (tuple, list)):
            if len(raw_sw) > 0 and raw_sw[0] is not None and int(raw_sw[0]) > 0:
                return True
        elif raw_sw is not None and int(raw_sw) > 0:
            return True
    return False


def _extract_qsa_indexer_geom(
    spec: Any,
    *,
    group_idx: int,
    fallback_block_size: int | None = None,
) -> _QsaIndexerGeom:
    """Validate and extract lossless geometry for a vLLM 0.35+ `QSACompressedKeyCache` spec."""
    cls_name = type(spec).__name__

    def _bad(why: str) -> ValueError:
        return ValueError(
            f"OasisKVConnector HMA group {group_idx} QSA indexer ({cls_name!r}) {why}; "
            "this QSA indexer layout is not supported yet."
        )

    raw_hkv = getattr(spec, "num_kv_heads", None)
    raw_hd = getattr(spec, "head_size", None)
    raw_hv = getattr(spec, "head_size_v", None)
    raw_bs = getattr(spec, "block_size", fallback_block_size)
    raw_tps = getattr(spec, "tokens_per_state", 1)
    if not (_is_exact_int(raw_hkv) and raw_hkv > 0):
        raise _bad(f"has invalid num_kv_heads={raw_hkv!r}")
    if not (_is_exact_int(raw_hd) and raw_hd > 0):
        raise _bad(f"has invalid head_size={raw_hd!r}")
    if raw_hv != 0:
        raise _bad(f"expects head_size_v=0, got {raw_hv!r}")
    if not (_is_exact_int(raw_bs) and raw_bs > 0):
        raise _bad(f"has invalid block_size={raw_bs!r}")
    if not (_is_exact_int(raw_tps) and raw_tps > 0) or (raw_bs % raw_tps != 0):
        raise _bad(f"requires positive integer tokens_per_state dividing block_size={raw_bs}, got {raw_tps!r}")
    raw_dt = getattr(spec, "dtype", None)
    dtype_name = _recurrent_dtype_name(raw_dt, group_idx=group_idx, cls_name=cls_name)
    return _QsaIndexerGeom(
        num_kv_heads=int(raw_hkv),
        head_size=int(raw_hd),
        states_per_block=int(raw_bs) // int(raw_tps),
        tokens_per_state=int(raw_tps),
        dtype_name=dtype_name,
    )


def _detect_qsa_indexer_layer_layout(
    kv_layer: Any,
    geom: _QsaIndexerGeom,
    *,
    layer_name: str,
) -> tuple[str, int]:
    """Validate a QSA compressed indexer cache tensor and return `(layout, num_blocks)`.

    Supported layouts (vLLM 0.35 `QSACompressedKeyCache`):
      - `"BHNC"`: `[num_blocks, H, states_per_block, head_size]` (vLLM unified view)
      - `"BNHC"`: `[num_blocks, states_per_block, H, head_size]` (transposed bound view)
      - `"BNC"`:  `[num_blocks, states_per_block, head_size]` (when `H == 1`)
    """
    if not isinstance(kv_layer, torch.Tensor):
        raise TypeError(
            f"QSA indexer layer {layer_name!r} expects a torch.Tensor, got {type(kv_layer).__name__}"
        )
    if kv_layer.dtype != geom.dtype:
        raise ValueError(
            f"QSA indexer layer {layer_name!r} dtype {kv_layer.dtype} != expected {geom.dtype}"
        )
    H, S, D = geom.num_kv_heads, geom.states_per_block, geom.head_size
    if kv_layer.ndim == 4:
        if kv_layer.shape[1] == H and kv_layer.shape[2] == S and kv_layer.shape[3] == D:
            return "BHNC", int(kv_layer.shape[0])
        if kv_layer.shape[1] == S and kv_layer.shape[2] == H and kv_layer.shape[3] == D:
            return "BNHC", int(kv_layer.shape[0])
    elif kv_layer.ndim == 3 and H == 1:
        if kv_layer.shape[1] == S and kv_layer.shape[2] == D:
            return "BNC", int(kv_layer.shape[0])
    raise ValueError(
        f"QSA indexer layer {layer_name!r} shape {tuple(kv_layer.shape)} does not match "
        f"expected H={H}, states_per_block={S}, head_size={D}"
    )


def _read_qsa_indexer_blocks(
    kv_layer: torch.Tensor,
    blk_ids: Sequence[int],
    geom: _QsaIndexerGeom,
    layout: str,
) -> torch.Tensor:
    """Gather `blk_ids` from `kv_layer` into canonical `(H, nb, states_per_block, head_size)` tensor."""
    dev = kv_layer.device
    blk_t = torch.tensor(list(blk_ids), dtype=torch.int64, device=dev)
    sel = kv_layer[blk_t]
    null_positions = [i for i, b in enumerate(blk_ids) if b == 0]
    if null_positions:
        sel = sel.clone()
        null_t = torch.tensor(null_positions, dtype=torch.int64, device=dev)
        sel[null_t] = 0
    if layout == "BHNC":
        return sel.permute(1, 0, 2, 3).contiguous()
    if layout == "BNHC":
        return sel.permute(2, 0, 1, 3).contiguous()
    # "BNC" with H == 1
    assert geom.num_kv_heads == 1
    return sel.unsqueeze(0).contiguous()


def _write_qsa_indexer_blocks(
    kv_layer: torch.Tensor,
    blk_t: torch.Tensor,
    src_hbsd: torch.Tensor,
    layout: str,
) -> None:
    """Write canonical `(H, nb, states_per_block, head_size)` indexer blocks into `kv_layer[blk_t]`."""
    src_dev = src_hbsd.to(device=kv_layer.device, non_blocking=True)
    if layout == "BHNC":
        kv_layer[blk_t] = src_dev.permute(1, 0, 2, 3)
    elif layout == "BNHC":
        kv_layer[blk_t] = src_dev.permute(1, 2, 0, 3)
    else:
        kv_layer[blk_t] = src_dev.squeeze(0)


def _classify_kv_cache_spec(
    spec: Any,
    *,
    group_idx: int,
    fallback_block_size: int | None = None,
    manager_cls_name: str = "",
    manager_params: Any = None,
) -> tuple[Literal["full", "swa"], int | None, int, int, int]:
    """Validate and classify a vLLM `KVCacheSpec` for HMA support.

    Returns `(kind, sliding_window, num_kv_heads, head_dim, block_size)` where `kind` is
    `"full"` or `"swa"`. Raises `ValueError` for non-KV recurrent/MLA/chunked-local specs.
    """
    if spec is None:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} has kv_cache_spec=None; "
            "non-KV recurrent/MLA HMA groups are not supported yet."
        )
    # vLLM 0.34.0 wraps homogeneous multi-layer specs in UniformTypeKVCacheSpecs(kv_cache_specs={...}).
    inner_specs = getattr(spec, "kv_cache_specs", None)
    if isinstance(inner_specs, dict):
        if not inner_specs:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} ({type(spec).__name__!r}) has empty kv_cache_specs."
            )
        classified = [
            _classify_kv_cache_spec(
                s,
                group_idx=group_idx,
                fallback_block_size=fallback_block_size,
                manager_cls_name=manager_cls_name,
                manager_params=manager_params,
            )
            for s in inner_specs.values()
        ]
        first = classified[0]
        for other in classified[1:]:
            if other != first:
                raise ValueError(
                    f"OasisKVConnector HMA group {group_idx} ({type(spec).__name__!r}) has mixed inner "
                    f"kv_cache_specs: {first!r} != {other!r}"
                )
        return first
    cls_name = type(spec).__name__
    cls_low = cls_name.lower()

    for kw in _UNSUPPORTED_SPEC_KEYWORDS:
        if kw in cls_low:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} uses unsupported spec {cls_name!r}; "
                "non-KV recurrent/MLA/chunked-local HMA groups are not supported yet."
            )
    if (
        bool(getattr(spec, "use_mla", False))
        or bool(getattr(spec, "mla", False))
        or bool(getattr(spec, "is_recurrent", False))
        or getattr(spec, "state_shape", None) is not None
        or getattr(spec, "conv_state_shape", None) is not None
        or getattr(spec, "ssm_state_shape", None) is not None
        or getattr(spec, "attention_chunk_size", None) is not None
        or getattr(spec, "head_size_v", None) == 0
    ):
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) is marked as recurrent/MLA/chunked-local; "
            "non-KV recurrent/MLA HMA groups are not supported yet."
        )
    raw_hv = getattr(spec, "head_size_v", None)
    raw_hd = getattr(spec, "head_size", None)
    if raw_hd is None:
        raw_hd = getattr(spec, "head_dim", None)
    if raw_hv is not None and raw_hd is not None and int(raw_hv) != int(raw_hd):
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) has asymmetric head_size_v={raw_hv} != "
            f"head_size={raw_hd}; asymmetric K/V head dims are not supported yet."
        )
    raw_tps = getattr(spec, "tokens_per_state", 1)
    if raw_tps not in (None, 1):
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) has tokens_per_state={raw_tps!r} != 1; "
            "compressed non-indexer attention specs are not supported yet."
        )

    raw_hkv = getattr(spec, "num_kv_heads", None)
    raw_bs = getattr(spec, "block_size", fallback_block_size)
    if raw_hkv is None or raw_hd is None or raw_bs is None:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) lacks standard KV geometry "
            f"(num_kv_heads={raw_hkv!r}, head_size={raw_hd!r}, block_size={raw_bs!r}); "
            "non-KV recurrent/MLA HMA groups are not supported yet."
        )
    num_kv_heads = int(raw_hkv)
    head_dim = int(raw_hd)
    block_size = int(raw_bs)
    if num_kv_heads <= 0 or head_dim <= 0 or block_size <= 0:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) has non-positive KV geometry "
            f"(num_kv_heads={num_kv_heads}, head_size={head_dim}, block_size={block_size})."
        )

    raw_sw = getattr(spec, "sliding_window", None)
    if raw_sw is None and manager_params is not None:
        raw_sw = getattr(manager_params, "sliding_window", None)
    sw_val: int | None = None
    if isinstance(raw_sw, (tuple, list)):
        if len(raw_sw) > 0 and raw_sw[0] is not None:
            sw_val = int(raw_sw[0])
    elif raw_sw is not None:
        sw_val = int(raw_sw)

    is_swa_mgr = manager_cls_name == "SlidingWindowManager"
    if is_swa_mgr and manager_params is not None:
        if bool(getattr(manager_params, "bounded_replay", False)) or bool(
            getattr(manager_params, "rebuilt_by_replay", False)
        ):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} uses replay-only SlidingWindowManager "
                "(bounded_replay/rebuilt_by_replay); this SWA mode is not supported yet."
            )
    is_swa_cls = is_swa_mgr or ("slidingwindow" in cls_low) or ("sliding_window" in cls_low)
    if is_swa_cls:
        if sw_val is None or sw_val <= 0:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) requires positive sliding_window, got {raw_sw!r}"
            )
        return "swa", sw_val, num_kv_heads, head_dim, block_size
    if sw_val is not None and sw_val > 0:
        return "swa", sw_val, num_kv_heads, head_dim, block_size
    return "full", None, num_kv_heads, head_dim, block_size


def _is_mamba_spec(spec: Any) -> bool:
    """True for vLLM `MambaSpec` (or a subclass / faithful stand-in named `MambaSpec`)."""
    if _VllmMambaSpec is not None and isinstance(spec, _VllmMambaSpec):
        return True
    return any(c.__name__ == "MambaSpec" for c in type(spec).__mro__)


def _recurrent_dtype_name(raw: Any, *, group_idx: int, cls_name: str) -> str:
    name: str | None = None
    if isinstance(raw, torch.dtype):
        name = _DTYPE_TO_NAME.get(raw)
    elif isinstance(raw, str):
        cand = raw.lower().removeprefix("torch.")
        name = cand if cand in _NAME_TO_DTYPE else None
    if name is None:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) recurrent state dtype {raw!r} has no lossless "
            "OKVP1 encoding; this recurrent group layout is not supported yet."
        )
    return name


def _extract_recurrent_geom(
    spec: Any,
    *,
    group_idx: int,
    manager_params: Any = None,
) -> _RecurrentGeom | None:
    """Return lossless geometry for a vLLM `MambaSpec` group, `None` for non-recurrent specs.

    Raises `ValueError` for malformed or unsupported recurrent specs (missing `shapes`/`dtypes`, unknown
    `mamba_cache_mode`, dtypes without an exact OKVP1 encoding, heterogeneous wrapped inner specs).
    """
    inner_specs = getattr(spec, "kv_cache_specs", None)
    if isinstance(inner_specs, dict) and inner_specs:
        flags = [_is_mamba_spec(s) for s in inner_specs.values()]
        if not any(flags):
            return None
        if not all(flags):
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} ({type(spec).__name__!r}) mixes recurrent and "
                "attention inner kv_cache_specs; this recurrent group layout is not supported yet."
            )
        geoms = [
            _extract_recurrent_geom(s, group_idx=group_idx, manager_params=manager_params)
            for s in inner_specs.values()
        ]
        first = geoms[0]
        for other in geoms[1:]:
            if other != first:
                raise ValueError(
                    f"OasisKVConnector HMA group {group_idx} ({type(spec).__name__!r}) has heterogeneous inner "
                    f"MambaSpec geometry ({first!r} != {other!r}); this recurrent group layout is not supported yet."
                )
        return first
    if not _is_mamba_spec(spec):
        return None

    cls_name = type(spec).__name__

    def _bad(why: str) -> ValueError:
        return ValueError(
            f"OasisKVConnector HMA group {group_idx} ({cls_name!r}) {why}; this recurrent group layout is "
            "not supported yet."
        )

    if bool(getattr(spec, "use_mla", False)) or bool(getattr(spec, "mla", False)):
        raise _bad("is marked as MLA")
    raw_shapes = getattr(spec, "shapes", None)
    raw_dtypes = getattr(spec, "dtypes", None)
    if not isinstance(raw_shapes, (tuple, list)) or len(raw_shapes) == 0:
        raise _bad(f"lacks recurrent state `shapes` (got {raw_shapes!r})")
    if not isinstance(raw_dtypes, (tuple, list)) or len(raw_dtypes) != len(raw_shapes):
        raise _bad(f"has `dtypes` {raw_dtypes!r} not matching {len(raw_shapes)} state shapes")
    shapes: list[tuple[int, ...]] = []
    for sh in raw_shapes:
        if not isinstance(sh, (tuple, list)) or len(sh) == 0 or not all(_is_exact_int(d) and d > 0 for d in sh):
            raise _bad(f"has invalid recurrent state shape {sh!r}")
        shapes.append(tuple(int(d) for d in sh))
    dtype_names = tuple(_recurrent_dtype_name(d, group_idx=group_idx, cls_name=cls_name) for d in raw_dtypes)

    raw_bs = getattr(spec, "block_size", None)
    if not (_is_exact_int(raw_bs) and raw_bs > 0):
        raise _bad(f"has invalid block_size {raw_bs!r}")
    raw_align = getattr(spec, "state_alignment", 1)
    if raw_align is None:
        raw_align = 1
    if not (_is_exact_int(raw_align) and raw_align > 0):
        raise _bad(f"has invalid state_alignment {raw_align!r}")
    raw_mode = getattr(spec, "mamba_cache_mode", None)
    if raw_mode is None:
        # vLLM 0.35.0 moved mamba prefix-caching mode from MambaSpec to MambaManager.Params.
        if manager_params is not None and hasattr(manager_params, "enable_prefix_caching"):
            mode = "align" if bool(getattr(manager_params, "enable_prefix_caching", False)) else "none"
        else:
            mode = "none"
    else:
        mode = raw_mode or "none"
    if mode not in _MAMBA_CACHE_MODES:
        raise _bad(f"uses mamba_cache_mode={mode!r} (supported: {_MAMBA_CACHE_MODES})")
    raw_type = getattr(spec, "mamba_type", None)
    if isinstance(raw_type, enum.Enum):
        mamba_type = str(raw_type.name)
    elif raw_type is None:
        raise _bad("lacks mamba_type")
    else:
        mamba_type = str(raw_type)
    tp_replicated = getattr(spec, "tp_replicated", False)
    if not isinstance(tp_replicated, bool):
        raise _bad(f"has non-bool tp_replicated={tp_replicated!r}")

    geom_wo_page = _RecurrentGeom(
        mamba_type=mamba_type,
        shapes=tuple(shapes),
        dtype_names=dtype_names,
        state_alignment=int(raw_align),
        page_size_bytes=0,
        mamba_block_size=int(raw_bs),
        mamba_cache_mode=str(mode),
        tp_replicated=tp_replicated,
    )
    content = geom_wo_page.content_size_bytes
    raw_page = getattr(spec, "page_size_bytes", None)
    if raw_page is None:
        raw_page = getattr(spec, "page_size_padded", None) or content
    if not (_is_exact_int(raw_page) and raw_page >= content):
        raise _bad(f"has page_size_bytes={raw_page!r} smaller than its {content}-byte recurrent state")
    return _RecurrentGeom(
        mamba_type=mamba_type,
        shapes=tuple(shapes),
        dtype_names=dtype_names,
        state_alignment=int(raw_align),
        page_size_bytes=int(raw_page),
        mamba_block_size=int(raw_bs),
        mamba_cache_mode=str(mode),
        tp_replicated=tp_replicated,
    )


def _is_packed_byte_shape(t: torch.Tensor) -> bool:
    """True for 2D/3D/4D+ raw byte page tensors (`[nb, P]`, `[nb, 1, P]`, or vLLM 0.34 `LBNHC` `[nb, 1, 1, P]`)."""
    return t.dtype in (torch.uint8, torch.int8) and t.ndim >= 2 and all(int(d) == 1 for d in t.shape[1:-1])


def _detect_recurrent_layer_layout(kv_layer: Any, geom: _RecurrentGeom, *, layer_name: str) -> tuple[str, int]:
    """Validate one recurrent layer's vLLM cache and return `(layout, num_blocks)`.

    Layouts:
      - `"tuple"`: tuple/list of per-state tensors `(conv_state, ssm_state, ...)`, each `(num_blocks, *shape)`
        with the exact spec dtype (a bare tensor is accepted for single-state specs).
      - `"packed"`: vLLM 0.34.0 unified raw page tensor `uint8/int8` of shape `[num_blocks, P]` or
        `[num_blocks, 1, ..., P]` (including 4-D `LBNHC` `[num_blocks, 1, 1, state_content_size_bytes]`
        with `stride[0] == page_size_bytes`) holding the states back to back at `state_alignment`-rounded
        byte offsets.

    A bare tensor that exactly matches a single-state spec (`(num_blocks, *shapes[0])`, spec dtype) is the
    tuple layout even when that dtype is `uint8`/`int8`; it is checked before the packed interpretation.
    """
    if isinstance(kv_layer, torch.Tensor):
        if (
            geom.num_states == 1
            and kv_layer.dtype == geom.dtypes[0]
            and tuple(int(d) for d in kv_layer.shape[1:]) == geom.shapes[0]
        ):
            return "tuple", int(kv_layer.shape[0])
        if _is_packed_byte_shape(kv_layer):
            last_dim = int(kv_layer.shape[-1])
            if last_dim not in (geom.content_size_bytes, geom.page_size_bytes):
                raise ValueError(
                    f"Recurrent layer {layer_name!r} packed page tensor has {last_dim} bytes/page, "
                    f"expected content_size_bytes={geom.content_size_bytes} or page_size_bytes={geom.page_size_bytes}"
                )
            if int(kv_layer.shape[0]) > 0 and not kv_layer[0].is_contiguous():
                raise ValueError(
                    f"Recurrent layer {layer_name!r} packed page slice is non-contiguous "
                    f"(shape={tuple(kv_layer.shape)}, stride={tuple(kv_layer.stride())})"
                )
            return "packed", int(kv_layer.shape[0])
    if isinstance(kv_layer, torch.Tensor):
        tensors: Sequence[Any] = (kv_layer,)
    elif isinstance(kv_layer, (tuple, list)):
        tensors = kv_layer
    else:
        raise TypeError(f"Unsupported recurrent layer cache type {type(kv_layer).__name__} for {layer_name!r}")
    if len(tensors) != geom.num_states or not all(isinstance(t, torch.Tensor) for t in tensors):
        raise ValueError(
            f"Recurrent layer {layer_name!r} expects {geom.num_states} state tensors, got "
            f"{[type(t).__name__ for t in tensors]}"
        )
    num_blocks: int | None = None
    for i, (t, shape, dt) in enumerate(zip(tensors, geom.shapes, geom.dtypes)):
        if t.ndim != len(shape) + 1 or tuple(int(d) for d in t.shape[1:]) != shape or t.dtype != dt:
            raise ValueError(
                f"Recurrent layer {layer_name!r} state {i} is {t.dtype}{tuple(t.shape)}, "
                f"expected {dt}(num_blocks, *{shape})"
            )
        nb = int(t.shape[0])
        if num_blocks is not None and nb != num_blocks:
            raise ValueError(f"Recurrent layer {layer_name!r} state tensors disagree on num_blocks")
        num_blocks = nb
    assert num_blocks is not None
    return "tuple", num_blocks


def _recurrent_state_tensors(kv_layer: Any) -> Sequence[torch.Tensor]:
    return (kv_layer,) if isinstance(kv_layer, torch.Tensor) else kv_layer


def _packed_page_view(kv_layer: torch.Tensor, block_id: int) -> torch.Tensor:
    """1-D byte view of one packed page (`[nb, P]` or `[nb, 1, P]`); `.view` raises rather than silently copying."""
    return kv_layer[block_id].view(-1)


def _unwrap_recurrent_layer_cache(kv: Any, geom: _RecurrentGeom) -> Any:
    """Strip a 1-element virtual-engine wrapper from a recurrent layer's `forward_context` cache.

    Only unwraps when the sole element is itself a tuple/list of state tensors or a packed byte page
    tensor; a multi-state list such as `[conv_state, ssm_state]` is the cache itself and is returned
    unchanged (never indexed as `kv[virtual_engine]`).
    """
    if not isinstance(kv, (list, tuple)) or len(kv) != 1:
        return kv
    inner = kv[0]
    if isinstance(inner, (list, tuple)):
        return inner
    if (
        isinstance(inner, torch.Tensor)
        and _is_packed_byte_shape(inner)
        and int(inner.shape[-1]) in (geom.content_size_bytes, geom.page_size_bytes)
    ):
        return inner
    return kv


def _read_recurrent_block(
    kv_layer: Any, geom: _RecurrentGeom, block_id: int, *, layer_name: str
) -> list[torch.Tensor]:
    """Copy the exact recurrent states held in physical block `block_id` to fresh CPU tensors (bit-exact)."""
    layout, num_blocks = _detect_recurrent_layer_layout(kv_layer, geom, layer_name=layer_name)
    if not (0 < int(block_id) < num_blocks):
        raise IndexError(f"Recurrent layer {layer_name!r} state block {block_id} outside (0, {num_blocks})")
    if layout == "tuple":
        return [t[block_id].detach().to("cpu", copy=True).contiguous() for t in _recurrent_state_tensors(kv_layer)]
    page = _packed_page_view(kv_layer, block_id)
    out: list[torch.Tensor] = []
    for off, nbytes, shape, dt in zip(geom.state_offsets, geom.state_nbytes, geom.shapes, geom.dtypes):
        raw = page[off : off + nbytes].detach().to("cpu", copy=True).contiguous()
        if raw.dtype != torch.uint8:
            raw = raw.view(torch.uint8)
        out.append(raw.view(dt).reshape(shape).clone())
    return out


def _write_recurrent_block(
    kv_layer: Any,
    geom: _RecurrentGeom,
    block_id: int,
    states: Sequence[torch.Tensor],
    *,
    layer_name: str,
) -> None:
    """Write exact recurrent states into physical block `block_id` (never the shared null block 0)."""
    layout, num_blocks = _detect_recurrent_layer_layout(kv_layer, geom, layer_name=layer_name)
    if not (0 < int(block_id) < num_blocks):
        raise IndexError(f"Recurrent layer {layer_name!r} state block {block_id} outside (0, {num_blocks})")
    if len(states) != geom.num_states:
        raise ValueError(f"Recurrent layer {layer_name!r} expects {geom.num_states} states, got {len(states)}")
    for i, (src, shape, dt) in enumerate(zip(states, geom.shapes, geom.dtypes)):
        if tuple(src.shape) != shape or src.dtype != dt:
            raise ValueError(
                f"Recurrent layer {layer_name!r} state {i} source is {src.dtype}{tuple(src.shape)}, expected {dt}{shape}"
            )
    if layout == "tuple":
        for t, src in zip(_recurrent_state_tensors(kv_layer), states):
            t[block_id].copy_(src.to(device=t.device))
        return
    page = _packed_page_view(kv_layer, block_id)
    for off, nbytes, src in zip(geom.state_offsets, geom.state_nbytes, states):
        raw = src.contiguous().view(torch.uint8).reshape(-1)
        if page.dtype != torch.uint8:
            raw = raw.view(page.dtype)
        page[off : off + nbytes].copy_(raw.to(device=page.device))


def _extract_model_geometry(
    vllm_config: Any,
    kv_cache_config: Any = None,
    *,
    pcie_quant: str | None = None,
    kv_layout_hint: str | None = None,
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    str,
    str | None,
    str | None,
    str | None,
    int | None,
    str | None,
    str | None,
    str | None,
    str | None,
    dict[str, Any] | None,
]:
    """Extract `(num_layers, num_q_heads, num_kv_heads, head_dim, block_size, model_id,
    storage_dtype_name, kv_quant_mode_name, fp8_semantic_dtype_name, storage_content_dim,
    kv_format_variant, nvfp4_packing, nvfp4_kv_layout, nvfp4_v_scale_swizzle, nvfp4_ckpt_identity)`
    for single-group models."""
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)

    block_size = int(getattr(cache_cfg, "block_size", 16) or 16)
    cache_dtype_raw = getattr(cache_cfg, "cache_dtype", None)
    tp_size = max(1, int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1))
    model_id = str(getattr(model_cfg, "model", "") or "")

    num_layers: int | None = None
    num_kv_heads: int | None = None
    num_q_heads: int | None = None
    head_dim: int | None = None
    storage_dtype_name: str | None = None
    kv_quant_mode_name: str | None = None
    fp8_semantic_dtype_name: str | None = None
    storage_content_dim: int | None = None
    kv_format_variant: str | None = None
    nvfp4_packing: str | None = None
    nvfp4_kv_layout: str | None = None
    nvfp4_v_scale_swizzle: str | None = None
    nvfp4_ckpt_identity: dict[str, Any] | None = None

    if model_cfg is not None:
        if callable(getattr(model_cfg, "get_num_layers", None)) and parallel_cfg is not None:
            try:
                num_layers = int(model_cfg.get_num_layers(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_num_kv_heads", None)) and parallel_cfg is not None:
            try:
                num_kv_heads = int(model_cfg.get_num_kv_heads(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_num_attention_heads", None)) and parallel_cfg is not None:
            try:
                num_q_heads = int(model_cfg.get_num_attention_heads(parallel_cfg))
            except Exception:
                pass
        if callable(getattr(model_cfg, "get_head_size", None)):
            try:
                head_dim = int(model_cfg.get_head_size())
            except Exception:
                pass

    if kv_cache_config is not None and hasattr(kv_cache_config, "kv_cache_groups"):
        groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
        if groups:
            g0 = groups[0]
            mc_name = _validate_v35_group_flags(g0, group_idx=0)
            if mc_name == "CircularBufferManager":
                raise ValueError(
                    "OasisKVConnector single-group CircularBufferManager scratch model is not supported."
                )
            mc_params = _manager_params(g0)
            spec_items, distinct_specs, is_v35 = _group_spec_items(g0, group_idx=0)
            layer_names = [ln for ln, _ in spec_items] if is_v35 else getattr(g0, "layer_names", None)
            if num_layers is None and layer_names:
                num_layers = len(layer_names)
            specs_to_check = list(distinct_specs)
            if spec_items:
                specs_to_check.extend(s for _, s in spec_items)
            if specs_to_check:
                # Reject non-KV recurrent/MLA specs even on single-group configs (supports v0.34 & v0.35).
                classified = [
                    _classify_kv_cache_spec(
                        s,
                        group_idx=0,
                        fallback_block_size=block_size,
                        manager_cls_name=mc_name,
                        manager_params=mc_params,
                    )
                    for s in specs_to_check
                ]
                first = classified[0]
                for other in classified[1:]:
                    if other != first:
                        raise ValueError(
                            f"OasisKVConnector single group 0 has mixed inner kv_cache_specs: {first!r} != {other!r}"
                        )
                fmts = [
                    _extract_attn_kv_format(
                        s,
                        group_idx=0,
                        cache_dtype_raw=cache_dtype_raw,
                        pcie_quant=pcie_quant,
                        cache_cfg=cache_cfg,
                        kv_layout_hint=kv_layout_hint,
                    )
                    for s in specs_to_check
                ]
                first_fmt = fmts[0]
                for other_fmt in fmts[1:]:
                    if other_fmt != first_fmt:
                        raise ValueError(
                            f"OasisKVConnector single group 0 has mixed inner KV precision formats: "
                            f"{first_fmt!r} != {other_fmt!r}"
                        )
                (
                    storage_dtype_name,
                    kv_quant_mode_name,
                    fp8_semantic_dtype_name,
                    storage_content_dim,
                    kv_format_variant,
                    nvfp4_packing,
                    nvfp4_kv_layout,
                    nvfp4_v_scale_swizzle,
                ) = first_fmt
                if kv_quant_mode_name == "NVFP4":
                    nvfp4_ckpt_identity = _extract_nvfp4_checkpoint_identity(vllm_config)
                _k, _sw, spec_hkv, spec_hd, spec_bs = first
                if num_kv_heads is None:
                    num_kv_heads = spec_hkv
                if head_dim is None:
                    head_dim = spec_hd
                block_size = spec_bs

    if num_layers is None:
        num_layers = int(
            getattr(model_cfg, "num_layers", None)
            or getattr(hf_cfg, "num_hidden_layers", None)
            or 1
        )
    if num_kv_heads is None:
        raw_hkv = (
            getattr(model_cfg, "num_kv_heads", None)
            or getattr(hf_cfg, "num_key_value_heads", None)
            or getattr(hf_cfg, "num_attention_heads", None)
            or 1
        )
        num_kv_heads = max(1, int(raw_hkv) // tp_size) if int(raw_hkv) >= tp_size else int(raw_hkv)
    if num_q_heads is None:
        raw_hq = (
            getattr(model_cfg, "num_q_heads", None)
            or getattr(hf_cfg, "num_attention_heads", None)
            or num_kv_heads
        )
        num_q_heads = max(num_kv_heads, int(raw_hq) // tp_size) if int(raw_hq) >= tp_size else int(raw_hq)
    if head_dim is None:
        head_dim = int(
            getattr(model_cfg, "head_size", None)
            or getattr(model_cfg, "head_dim", None)
            or getattr(hf_cfg, "head_dim", None)
            or 128
        )

    return (
        num_layers,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_size,
        model_id,
        storage_dtype_name,
        kv_quant_mode_name,
        fp8_semantic_dtype_name,
        storage_content_dim,
        kv_format_variant,
        nvfp4_packing,
        nvfp4_kv_layout,
        nvfp4_v_scale_swizzle,
        nvfp4_ckpt_identity,
    )


def _extract_spec_extra_retained_tokens(
    spec: Any,
    *,
    group_idx: int,
    manager_params: Any = None,
) -> int:
    """Extract `extra_retained_tokens` (>= 0) from vLLM `SlidingWindowSpec` or `SlidingWindowManager.Params`."""
    if manager_params is not None and hasattr(manager_params, "extra_retained_tokens"):
        val = int(getattr(manager_params, "extra_retained_tokens", 0) or 0)
        if val < 0:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} has negative extra_retained_tokens={val}"
            )
        return val
    inner_specs = getattr(spec, "kv_cache_specs", None)
    if isinstance(inner_specs, dict) and inner_specs:
        vals = {
            _extract_spec_extra_retained_tokens(s, group_idx=group_idx)
            for s in inner_specs.values()
        }
        if len(vals) > 1:
            raise ValueError(
                f"OasisKVConnector HMA group {group_idx} has mixed extra_retained_tokens: {sorted(vals)}"
            )
        return next(iter(vals))
    raw = getattr(spec, "extra_retained_tokens", 0) or 0
    val = int(raw)
    if val < 0:
        raise ValueError(
            f"OasisKVConnector HMA group {group_idx} has negative extra_retained_tokens={val}"
        )
    return val


def _extract_hma_group_specs(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    pcie_quant: str | None = None,
    kv_layout_hint: str | None = None,
) -> tuple[list[_KVGroupSpecInfo], str]:
    """Discover and validate all KV cache groups for multi-group HMA / QSA models (v0.34 & v0.35+)."""
    model_cfg = getattr(vllm_config, "model_config", None)
    cache_cfg = getattr(vllm_config, "cache_config", None)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    hf_cfg = getattr(model_cfg, "hf_config", None)

    default_block_size = int(getattr(cache_cfg, "block_size", 16) or 16)
    cache_dtype_raw = getattr(cache_cfg, "cache_dtype", None)
    tp_size = max(1, int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1))
    model_id = str(getattr(model_cfg, "model", "") or "")

    raw_hq: int | None = None
    if model_cfg is not None and callable(getattr(model_cfg, "get_num_attention_heads", None)) and parallel_cfg is not None:
        try:
            raw_hq = int(model_cfg.get_num_attention_heads(parallel_cfg))
        except Exception:
            pass
    if raw_hq is None:
        base_hq = getattr(model_cfg, "num_q_heads", None) or getattr(hf_cfg, "num_attention_heads", None)
        if base_hq is not None:
            raw_hq = max(1, int(base_hq) // tp_size) if int(base_hq) >= tp_size else int(base_hq)

    groups = list(getattr(kv_cache_config, "kv_cache_groups", None) or ())
    infos: list[_KVGroupSpecInfo] = []
    seen_layers: set[str] = set()
    for g_idx, grp in enumerate(groups):
        mc_name = _validate_v35_group_flags(grp, group_idx=g_idx)
        mc_params = _manager_params(grp)
        spec_items, geom_specs, is_v35 = _group_spec_items(grp, group_idx=g_idx)
        raw_layer_names = getattr(grp, "layer_names", None)
        if raw_layer_names is not None:
            # Honor projected `layer_names` strictly (including `[]` on PP stages owning 0 layers).
            layer_names = [str(ln) for ln in raw_layer_names]
        else:
            layer_names = [ln for ln, _ in spec_items]
        # In vLLM V1 pipeline parallelism (`_project_kv_cache_groups_to_worker`), stages that hold
        # no layers for a given HMA group still preserve the global group slot with `layer_names=[]`.
        for ln in layer_names:
            if ln in seen_layers:
                raise ValueError(
                    f"OasisKVConnector HMA duplicate layer_name {ln!r} across KV cache groups."
                )
            seen_layers.add(ln)

        # Always validate geometry against both `geom_specs` (full wrapped/unprojected specs) and stage-owned
        # `spec_items`, while using `spec_items` strictly for stage-owned layer names.
        all_specs = list(geom_specs)
        if spec_items:
            all_specs.extend(s for _, s in spec_items)
        if not all_specs:
            raise ValueError(
                f"OasisKVConnector HMA group {g_idx} has kv_cache_spec=None; "
                "non-KV recurrent/MLA HMA groups are not supported yet."
            )

        # vLLM 0.35+ CircularBufferManager (e.g. QSARawKeyCache): ephemeral per-request scratch ring
        # covering 0 tokens across block-aligned prefix boundaries (`prefix_cacheable=False`).
        if mc_name == "CircularBufferManager":
            if bool(getattr(grp, "prefix_cacheable", False)):
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} CircularBufferManager unexpectedly marked prefix_cacheable=True."
                )
            for s in all_specs:
                if _is_mamba_spec(s) or "hisparse" in type(s).__name__.lower():
                    raise ValueError(
                        f"OasisKVConnector HMA group {g_idx} CircularBufferManager contains unsupported spec {type(s).__name__!r}."
                    )
            grp_bs = int(getattr(grp, "block_size", getattr(all_specs[0], "block_size", default_block_size)) or default_block_size)
            infos.append(
                _KVGroupSpecInfo(
                    group_idx=g_idx,
                    kind="scratch",
                    sliding_window=None,
                    layer_names=layer_names,
                    num_layers=len(layer_names),
                    num_q_heads=0,
                    num_kv_heads=0,
                    head_dim=0,
                    block_size=grp_bs,
                    no_layer_hooks=True,
                )
            )
            continue

        # Recurrent MambaSpec groups (v0.34 `MambaSpec` or v0.35 `MambaManager` + `MambaSpec`).
        mamba_flags = [_is_mamba_spec(s) for s in all_specs]
        if any(mamba_flags):
            if not all(mamba_flags):
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} mixes recurrent and attention kv_cache_specs; "
                    "this recurrent group layout is not supported yet."
                )
            geoms = [
                _extract_recurrent_geom(s, group_idx=g_idx, manager_params=mc_params)
                for s in all_specs
            ]
            geom = geoms[0]
            assert geom is not None
            for other in geoms[1:]:
                if other != geom:
                    raise ValueError(
                        f"OasisKVConnector HMA group {g_idx} has heterogeneous MambaSpec geometry "
                        f"({geom!r} != {other!r}); this recurrent group layout is not supported yet."
                    )
            infos.append(
                _KVGroupSpecInfo(
                    group_idx=g_idx,
                    kind="mamba",
                    sliding_window=None,
                    layer_names=layer_names,
                    num_layers=len(layer_names),
                    num_q_heads=0,
                    num_kv_heads=0,
                    head_dim=0,
                    block_size=geom.mamba_block_size,
                    recurrent=geom,
                )
            )
            continue

        # Partition attention vs QSA compressed indexer specs (vLLM 0.35 `FullAttentionManager` can bucket
        # `Qwen4ExpQSA` `AttentionSpec(SPARSE)` and `QSACompressedKeyCache` `MLAAttentionSpec(INDEXER)` together).
        attn_specs = [s for s in all_specs if not _is_qsa_indexer_spec(s)]
        idx_specs = [s for s in all_specs if _is_qsa_indexer_spec(s)]
        if spec_items:
            attn_layer_names = [ln for ln, s in spec_items if not _is_qsa_indexer_spec(s)]
            idx_layer_names = [ln for ln, s in spec_items if _is_qsa_indexer_spec(s)]
        else:
            attn_layer_names = []
            idx_layer_names = []

        qsa_idx_geom: _QsaIndexerGeom | None = None
        if idx_specs:
            if mc_name == "SlidingWindowManager":
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} mixes QSA indexer specs with SlidingWindowManager."
                )
            idx_geoms = [
                _extract_qsa_indexer_geom(s, group_idx=g_idx, fallback_block_size=default_block_size)
                for s in idx_specs
            ]
            qsa_idx_geom = idx_geoms[0]
            for other_ig in idx_geoms[1:]:
                if other_ig != qsa_idx_geom:
                    raise ValueError(
                        f"OasisKVConnector HMA group {g_idx} has heterogeneous QSA indexer geometry "
                        f"({qsa_idx_geom!r} != {other_ig!r})."
                    )

        # Standalone QSA compressed indexer group (no standard K/V attention layers in this group).
        if not attn_specs:
            assert qsa_idx_geom is not None
            idx_bs = int(getattr(idx_specs[0], "block_size", getattr(grp, "block_size", default_block_size)))
            infos.append(
                _KVGroupSpecInfo(
                    group_idx=g_idx,
                    kind="qsa_indexer",
                    sliding_window=None,
                    layer_names=[],
                    num_layers=0,
                    num_q_heads=0,
                    num_kv_heads=0,
                    head_dim=0,
                    block_size=idx_bs,
                    indexer_layer_names=idx_layer_names,
                    qsa_indexer=qsa_idx_geom,
                    no_layer_hooks=True,
                )
            )
            continue

        classified = [
            _classify_kv_cache_spec(
                s,
                group_idx=g_idx,
                fallback_block_size=default_block_size,
                manager_cls_name=mc_name,
                manager_params=mc_params,
            )
            for s in attn_specs
        ]
        first_c = classified[0]
        for other_c in classified[1:]:
            if other_c != first_c:
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} has mixed inner kv_cache_specs: "
                    f"{first_c!r} != {other_c!r}"
                )
        attn_fmts = [
            _extract_attn_kv_format(
                s,
                group_idx=g_idx,
                cache_dtype_raw=cache_dtype_raw,
                pcie_quant=pcie_quant,
                cache_cfg=cache_cfg,
                kv_layout_hint=kv_layout_hint,
            )
            for s in attn_specs
        ]
        first_fmt = attn_fmts[0]
        for other_fmt in attn_fmts[1:]:
            if other_fmt != first_fmt:
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} has mixed inner KV precision formats "
                    f"(e.g. via --kv-cache-dtype-skip-layers): {first_fmt!r} != {other_fmt!r}"
                )
        (
            storage_dtype_name,
            kv_quant_mode_name,
            fp8_semantic_dtype_name,
            storage_content_dim,
            kv_format_variant,
            nvfp4_packing,
            nvfp4_kv_layout,
            nvfp4_v_scale_swizzle,
        ) = first_fmt
        nvfp4_ckpt_identity = (
            _extract_nvfp4_checkpoint_identity(vllm_config) if kv_quant_mode_name == "NVFP4" else None
        )
        kind, sw, hkv, hd, bs = first_c
        if qsa_idx_geom is not None:
            if kind != "full":
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} co-locates QSA indexer layers with non-full kind={kind!r}."
                )
            idx_bs = int(getattr(idx_specs[0], "block_size", bs))
            if idx_bs != bs:
                raise ValueError(
                    f"OasisKVConnector HMA group {g_idx} QSA indexer block_size={idx_bs} != attention block_size={bs}."
                )
        extra_retained = (
            _extract_spec_extra_retained_tokens(
                attn_specs[0], group_idx=g_idx, manager_params=mc_params
            )
            if kind == "swa"
            else 0
        )
        no_layer_hooks = (qsa_idx_geom is not None) or any(
            _spec_cache_role(s) == "sparse" for s in attn_specs
        )
        if raw_hq is not None and raw_hq >= hkv and raw_hq % hkv == 0:
            hq_g = raw_hq
        else:
            hq_g = hkv
        infos.append(
            _KVGroupSpecInfo(
                group_idx=g_idx,
                kind=kind,
                sliding_window=sw,
                layer_names=attn_layer_names,
                num_layers=len(attn_layer_names),
                num_q_heads=hq_g,
                num_kv_heads=hkv,
                head_dim=hd,
                block_size=bs,
                extra_retained_tokens=extra_retained,
                indexer_layer_names=idx_layer_names,
                qsa_indexer=qsa_idx_geom,
                no_layer_hooks=no_layer_hooks,
                storage_dtype_name=storage_dtype_name,
                kv_quant_mode_name=kv_quant_mode_name,
                fp8_semantic_dtype_name=fp8_semantic_dtype_name,
                storage_content_dim=storage_content_dim,
                kv_format_variant=kv_format_variant,
                nvfp4_packing=nvfp4_packing,
                nvfp4_kv_layout=nvfp4_kv_layout,
                nvfp4_v_scale_swizzle=nvfp4_v_scale_swizzle,
                nvfp4_ckpt_identity=nvfp4_ckpt_identity,
            )
        )
    return infos, model_id


def _normalize_block_ids(blocks: Any) -> list[int]:
    """Extract flat `list[int]` block IDs for single-group callers (preserves L1 rejection)."""
    return _normalize_block_ids_by_group(blocks, expected_groups=1)[0]


def _normalize_block_ids_by_group(blocks: Any, *, expected_groups: int) -> list[list[int]]:
    """Extract per-group `list[list[int]]` block IDs from vLLM `KVCacheBlocks` or nested sequences.

    Validates exact group count so groups are never silently dropped.
    """
    if blocks is None:
        return [[] for _ in range(expected_groups)]
    if hasattr(blocks, "get_block_ids"):
        raw = blocks.get_block_ids()
    else:
        raw = blocks

    if expected_groups == 1:
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
            if len(raw) > 1:
                raise ValueError(
                    f"OasisKVConnector supports single-group KV caches only when configured with 1 group "
                    f"(got {len(raw)} KV cache groups)."
                )
            return [[int(b) for b in raw[0]]]
        return [[int(b) for b in raw]]

    if isinstance(raw, (list, tuple)) and len(raw) == 0:
        return [[] for _ in range(expected_groups)]
    if not isinstance(raw, (list, tuple)) or not isinstance(raw[0], (list, tuple)):
        raise ValueError(
            f"OasisKVConnector HMA expects {expected_groups} KV cache block groups, got flat block_ids."
        )
    if len(raw) != expected_groups:
        raise ValueError(
            f"OasisKVConnector HMA expects {expected_groups} KV cache block groups, got {len(raw)}."
        )
    return [[int(b) for b in g_blks] for g_blks in raw]


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _swa_required_start_block(
    matched_tokens: int,
    sliding_window: int,
    block_size: int,
    extra_retained_tokens: int = 0,
) -> int:
    """First logical block index whose KV must be live for a prefix of `matched_tokens`.

    Matches vLLM 0.34.0 `SlidingWindowManager.get_num_skipped_tokens`:
    `skipped_tokens = max(0, num_computed_tokens - sliding_window + 1 - extra_retained_tokens)`,
    `num_skipped_blocks = skipped_tokens // block_size`.
    """
    if matched_tokens <= 0 or sliding_window <= 0 or block_size <= 0:
        return 0
    skipped_tokens = max(
        0, int(matched_tokens) - int(sliding_window) + 1 - max(0, int(extra_retained_tokens))
    )
    return skipped_tokens // int(block_size)


def _compute_live_start_block(valid_mask: Sequence[bool]) -> int:
    """Smallest block index `i` such that all blocks `[i, len(valid_mask))` are live/non-null."""
    n = len(valid_mask)
    i = n
    while i > 0 and valid_mask[i - 1]:
        i -= 1
    return i


def _inspect_nvfp4_tensor_layout(
    kv_layer: Any,
    *,
    block_size: int,
    num_kv_heads: int,
    content_dim: int,
    expected_packing: str,
    expected_kv_layout: str | None,
    layout_hint: str,
    expected_swizzle_tag: str | None = None,
    spec: Any = None,
    cache_cfg: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, str, dict[str, Any]]:
    """Strictly validate an NVFP4 4D paged KV tensor's packing, dense strides, physical layout, and swizzle.

    Matches upstream vLLM `vllm/v1/attention/backends/flashinfer.py:_nvfp4_kv_views` where a logical
    HND view `(P, 2*H, B, C)` can back physically NHD memory via `stride()[1:] == (C, 2*H*C, 1)`.
    Returns `(k_buf, v_buf, logical_layout, nvfp4_layout_meta)`.
    """
    if not isinstance(kv_layer, torch.Tensor) or kv_layer.ndim != 4:
        got = f"{type(kv_layer).__name__} ndim={getattr(kv_layer, 'ndim', None)}"
        raise ValueError(
            f"OasisKVConnector NVFP4 requires a dense 4D packed KV tensor matching {expected_packing!r}, got {got}."
        )
    if kv_layer.dtype != torch.uint8:
        raise ValueError(f"OasisKVConnector NVFP4 requires uint8 KV tensor, got {kv_layer.dtype}.")
    p, s1, s2, s3 = (int(x) for x in kv_layer.shape)
    st0, st1, st2, st3 = (int(x) for x in kv_layer.stride())
    if expected_packing == "packed_c":
        if s3 != 2 * content_dim:
            raise ValueError(
                f"NVFP4 packed_c tensor expects last dim {2 * content_dim}, got shape {tuple(kv_layer.shape)}."
            )
        num_slots = int(num_kv_heads)
        full_dim = 2 * int(content_dim)
    elif expected_packing == "packed_h":
        if s3 != content_dim:
            raise ValueError(
                f"NVFP4 packed_h tensor expects last dim {content_dim}, got shape {tuple(kv_layer.shape)}."
            )
        num_slots = 2 * int(num_kv_heads)
        full_dim = int(content_dim)
    else:
        raise ValueError(f"Unsupported NVFP4 packing mode: {expected_packing!r}")

    if p > 1 and st0 < num_slots * block_size * full_dim:
        raise ValueError(
            f"NVFP4 KV pages overlap or are non-dense: shape={tuple(kv_layer.shape)}, stride={kv_layer.stride()}."
        )

    can_hnd_shape = (s1 == num_slots and s2 == block_size)
    can_nhd_shape = (s1 == block_size and s2 == num_slots)
    if not (can_hnd_shape or can_nhd_shape):
        raise ValueError(
            f"NVFP4 {expected_packing} tensor shape {tuple(kv_layer.shape)} does not match "
            f"num_slots={num_slots}, block_size={block_size}, full_dim={full_dim}."
        )

    st = (st1, st2, st3)
    st_hnd_contig = (block_size * full_dim, full_dim, 1)
    st_nhd_contig = (num_slots * full_dim, full_dim, 1)
    st_nhd_trans = (full_dim, num_slots * full_dim, 1)
    st_hnd_trans = (full_dim, block_size * full_dim, 1)

    eff_hint = _normalize_layout_token(expected_kv_layout) or _normalize_layout_token(layout_hint) or "auto"
    if can_hnd_shape and can_nhd_shape:
        if st == st_hnd_contig:
            if eff_hint == "auto":
                raise ValueError(
                    f"Ambiguous NVFP4 4D tensor shape {tuple(kv_layer.shape)} (num_slots == block_size "
                    "with contiguous strides); set explicit kv_layout='HND' or 'NHD'."
                )
            logical = eff_hint
            physical = eff_hint
        elif st == st_nhd_trans:
            if eff_hint == "auto":
                raise ValueError(
                    f"Ambiguous NVFP4 transposed 4D tensor shape {tuple(kv_layer.shape)} "
                    "(num_slots == block_size); set explicit kv_layout='HND' or 'NHD'."
                )
            logical = "HND" if eff_hint == "NHD" else "NHD"
            physical = eff_hint
        else:
            raise ValueError(
                f"NVFP4 KV pages must be dense, got shape={tuple(kv_layer.shape)} stride={kv_layer.stride()}."
            )
    elif can_hnd_shape:
        logical = "HND"
        if st == st_hnd_contig:
            physical = "HND"
        elif st == st_nhd_trans:
            physical = "NHD"
        else:
            raise ValueError(
                f"NVFP4 KV pages must be dense, got shape={tuple(kv_layer.shape)} stride={kv_layer.stride()}."
            )
    else:
        logical = "NHD"
        if st == st_nhd_contig:
            physical = "NHD"
        elif st == st_hnd_trans:
            physical = "HND"
        else:
            raise ValueError(
                f"NVFP4 KV pages must be dense, got shape={tuple(kv_layer.shape)} stride={kv_layer.stride()}."
            )

    if eff_hint in ("HND", "NHD") and physical != eff_hint:
        raise ValueError(
            f"NVFP4 KV tensor physical layout {physical!r} (shape={tuple(kv_layer.shape)}, "
            f"stride={kv_layer.stride()}) does not match expected kv_layout={eff_hint!r}."
        )

    dev = kv_layer.device if kv_layer.device.type == "cuda" else None
    swizzle_tag = _resolve_nvfp4_swizzle_tag(expected_packing, spec=spec, cache_cfg=cache_cfg, device=dev)
    if expected_swizzle_tag is not None and swizzle_tag != expected_swizzle_tag:
        raise ValueError(
            f"NVFP4 KV tensor swizzle/arch tag {swizzle_tag!r} does not match expected "
            f"{expected_swizzle_tag!r}."
        )

    if expected_packing == "packed_c":
        k_buf, v_buf = kv_layer.split(content_dim, dim=-1)
    elif logical == "HND":
        k_buf, v_buf = kv_layer.split(num_kv_heads, dim=1)
    else:
        k_buf, v_buf = kv_layer.split(num_kv_heads, dim=2)

    layout_meta: dict[str, Any] = {
        "packing": str(expected_packing),
        "logical_layout": logical,
        "physical_layout": physical,
        "stride_order": [int(x) for x in st],
        "v_scale_swizzle": swizzle_tag,
    }
    return k_buf, v_buf, logical, layout_meta


def _split_and_detect_kv_layer(
    kv_layer: Any,
    *,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    layout_hint: str,
    content_dim: int | None = None,
    expected_packing: str | None = None,
    expected_kv_layout: str | None = None,
    expected_swizzle_tag: str | None = None,
    cache_cfg: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Return `(k_buf, v_buf, layout)` where `layout` is `'NHD'` `(P, B, H, C)` or `'HND'` `(P, H, B, C)`.

    `C` defaults to `head_dim`; for packed raw-byte formats such as NVFP4, pass `content_dim`
    (`head_dim // 2 + head_dim // 16`) and `expected_packing` (`'packed_c'` or `'packed_h'`).

    Supports both:
      - 5D vLLM KV tensors: `(2, P, ...)` or `(P, 2, ...)` (rejects ambiguous `(2, 2, ...)`) and
        `(k_cache, v_cache)` 2-tuples.
      - 4D vLLM 0.34.0+ `create_kv_cache_views` tensors (returning storage-sharing views):
        * FlashAttn / QSA / default packed-C HND: `(P, H, B, 2*C)` -> `split(C, dim=-1)`
        * Packed-C NHD: `(P, B, H, 2*C)` -> `split(C, dim=-1)`
        * FlashInfer packed-H HND: `(P, 2*H, B, C)` -> `split(H, dim=1)`
        * Packed-H NHD: `(P, B, 2*H, C)` -> `split(H, dim=2)`
    """
    eff_dim = head_dim if content_dim is None else int(content_dim)
    if expected_packing is not None:
        k_buf, v_buf, logical, _meta = _inspect_nvfp4_tensor_layout(
            kv_layer,
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            content_dim=eff_dim,
            expected_packing=expected_packing,
            expected_kv_layout=expected_kv_layout,
            layout_hint=layout_hint,
            expected_swizzle_tag=expected_swizzle_tag,
            cache_cfg=cache_cfg,
        )
        return k_buf, v_buf, logical
    prefer_hnd_on_tie = False
    if isinstance(kv_layer, (tuple, list)):
        if len(kv_layer) != 2:
            raise ValueError(f"Expected (k_cache, v_cache) tuple of length 2, got len={len(kv_layer)}")
        k_buf, v_buf = kv_layer[0], kv_layer[1]
    elif isinstance(kv_layer, torch.Tensor):
        if kv_layer.ndim == 5:
            if kv_layer.shape[0] == 2 and kv_layer.shape[1] == 2:
                raise ValueError(
                    f"Ambiguous 5D kv_layer shape {tuple(kv_layer.shape)}: cannot distinguish "
                    "(2, num_blocks, ...) from (num_blocks, 2, ...); pass a (k_cache, v_cache) "
                    "2-tuple or allocate num_blocks != 2."
                )
            if kv_layer.shape[0] == 2:
                k_buf, v_buf = kv_layer[0], kv_layer[1]
            elif kv_layer.shape[1] == 2:
                k_buf, v_buf = kv_layer[:, 0], kv_layer[:, 1]
            else:
                raise ValueError(
                    f"5D kv_layer must have K/V axis of size 2 at dim 0 or 1, got shape {tuple(kv_layer.shape)}"
                )
        elif kv_layer.ndim == 4:
            _, s1, s2, s3 = kv_layer.shape
            if s3 == 2 * eff_dim:
                # vLLM 0.34.0+ FlashAttn / QSA / default 4D view: (P, H, B, 2*C) [HND] or (P, B, H, 2*C) [NHD].
                k_buf, v_buf = kv_layer.split(eff_dim, dim=-1)
                prefer_hnd_on_tie = True
            elif s3 == eff_dim:
                # vLLM 0.34.0+ FlashInfer 4D packed-H view: (P, 2*H, B, C) [HND] or (P, B, 2*H, C) [NHD].
                can_hnd = (s1 == 2 * num_kv_heads and s2 == block_size)
                can_nhd = (s1 == block_size and s2 == 2 * num_kv_heads)
                if layout_hint == "NHD":
                    if not can_nhd:
                        raise ValueError(
                            f"4D kv_layout='NHD' expects (*, {block_size}, {2 * num_kv_heads}, {eff_dim}) "
                            f"or (*, {block_size}, {num_kv_heads}, {2 * eff_dim}), got {tuple(kv_layer.shape)}"
                        )
                    k_buf, v_buf = kv_layer.split(num_kv_heads, dim=2)
                    return k_buf, v_buf, "NHD"
                if layout_hint == "HND":
                    if not can_hnd:
                        raise ValueError(
                            f"4D kv_layout='HND' expects (*, {2 * num_kv_heads}, {block_size}, {eff_dim}) "
                            f"or (*, {num_kv_heads}, {block_size}, {2 * eff_dim}), got {tuple(kv_layer.shape)}"
                        )
                    k_buf, v_buf = kv_layer.split(num_kv_heads, dim=1)
                    return k_buf, v_buf, "HND"
                if can_hnd:
                    k_buf, v_buf = kv_layer.split(num_kv_heads, dim=1)
                    return k_buf, v_buf, "HND"
                if can_nhd:
                    k_buf, v_buf = kv_layer.split(num_kv_heads, dim=2)
                    return k_buf, v_buf, "NHD"
                raise ValueError(
                    f"Unsupported 4D paged KV cache tensor shape {tuple(kv_layer.shape)} "
                    f"(expected block_size={block_size}, num_kv_heads={num_kv_heads}, content_dim={eff_dim})"
                )
            else:
                raise ValueError(
                    f"Unsupported 4D paged KV cache tensor shape {tuple(kv_layer.shape)} "
                    f"(expected last dim {eff_dim} or {2 * eff_dim})"
                )
        else:
            raise ValueError(f"Expected 4D or 5D paged KV cache tensor, got shape {tuple(kv_layer.shape)}")
    else:
        raise TypeError(f"Unsupported kv_layer type: {type(kv_layer).__name__}")

    if k_buf.ndim != 4 or v_buf.shape != k_buf.shape:
        raise ValueError(f"Expected matching 4D K/V caches, got K={tuple(k_buf.shape)}, V={tuple(v_buf.shape)}")
    if k_buf.shape[-1] != eff_dim:
        raise ValueError(f"kv_layer last dim ({k_buf.shape[-1]}) != configured content_dim ({eff_dim})")

    d1, d2 = int(k_buf.shape[1]), int(k_buf.shape[2])
    if layout_hint == "NHD":
        if d1 != block_size or d2 != num_kv_heads:
            raise ValueError(
                f"kv_layout='NHD' expects (*, {block_size}, {num_kv_heads}, {eff_dim}), got {tuple(k_buf.shape)}"
            )
        return k_buf, v_buf, "NHD"
    if layout_hint == "HND":
        if d1 != num_kv_heads or d2 != block_size:
            raise ValueError(
                f"kv_layout='HND' expects (*, {num_kv_heads}, {block_size}, {eff_dim}), got {tuple(k_buf.shape)}"
            )
        return k_buf, v_buf, "HND"

    if prefer_hnd_on_tie:
        if d1 == num_kv_heads and d2 == block_size:
            return k_buf, v_buf, "HND"
        if d1 == block_size and d2 == num_kv_heads:
            return k_buf, v_buf, "NHD"
    else:
        if d1 == block_size and d2 == num_kv_heads:
            return k_buf, v_buf, "NHD"
        if d1 == num_kv_heads and d2 == block_size:
            return k_buf, v_buf, "HND"
    raise ValueError(
        f"Cannot infer NHD/HND layout from kv_layer shape {tuple(k_buf.shape)} "
        f"(expected block_size={block_size}, num_kv_heads={num_kv_heads})"
    )


class OasisKVConnector(_KVConnectorBase, SupportsHMA):
    """vLLM V1 `KVConnectorBase_V1` + `SupportsHMA` backed by `OasisPrefixCache` (`OKVP1`) + `WHT-INT4`/`INT8`.

    - **Single-group models (`len(kv_cache_groups) <= 1`):** 100% backward compatible with
      `vllm_connector = "okvp1_kv_v2"`.
    - **Multi-group HMA models (`len(kv_cache_groups) > 1`):** supports heterogeneous
      `FullAttentionSpec` + `SlidingWindowSpec` hybrids (e.g., Gemma 3, Gemma 4, gpt-oss) with
      per-group geometry, per-group `OasisPrefixCache` (`okvp1_hma_v1`), null-block (`block_id == 0`)
      protection, SWA sub-prefix validity enforcement, and atomic all-group matching/loading/rollback.
    - **Recurrent hybrids (`MambaSpec` groups, `okvp1_hma_v2`):** GDN / Mamba2 conv + SSM states are
      stored losslessly per exact token boundary (`kind="recurrent"`, exact-key only); a hit of `L`
      tokens requires exact recurrent snapshots at `L` in every recurrent group plus attention KV
      covering exactly `L`, otherwise `L` shrinks to the deepest boundary satisfying both (or 0).
    """

    def __init__(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any = None,
        *,
        prefix_cache: OasisPrefixCache | Sequence[OasisPrefixCache] | None = None,
        oasis_vllm_config: OasisVllmConfig | None = None,
        share_process_cache: bool = True,
        nvme_rescan_cooldown_s: float = _DEFAULT_NVME_RESCAN_COOLDOWN_S,
    ) -> None:
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)

        kv_xfer = getattr(vllm_config, "kv_transfer_config", None)
        extra_cfg = getattr(kv_xfer, "kv_connector_extra_config", None) or {}
        if oasis_vllm_config is not None:
            self.oasis_cfg = oasis_vllm_config
        else:
            self.oasis_cfg = OasisVllmConfig.from_sources(extra_cfg)

        self._kv_role = str(getattr(kv_xfer, "kv_role", "kv_both") or "kv_both")
        self._can_read = self._kv_role in ("kv_both", "kv_consumer")
        self._can_write = self._kv_role in ("kv_both", "kv_producer")

        self._tp_rank, self._tp_size, self._pp_rank, self._pp_size = _extract_parallel_topology(
            vllm_config, role
        )
        self._world_size = self._tp_size * self._pp_size
        self._share_process_cache = bool(share_process_cache)

        # Reject RAM-only caching when multi-process workers cannot share RAM with the scheduler.
        multiproc_v1 = (
            VLLM_KV_CONNECTOR_AVAILABLE
            and os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1").strip() != "0"
        )
        if self.oasis_cfg.cache_mode == "ram" and (self._world_size > 1 or (multiproc_v1 and not share_process_cache)):
            raise ValueError(
                "OasisKVConnector cache_mode='ram' cannot share worker-local RAM across multi-process "
                f"TP/PP ranks (tp_size={self._tp_size}, pp_size={self._pp_size}) or separate scheduler/worker "
                "processes. Use cache_mode='nvme' or 'mixed' with a shared prefix_cache_dir, or run "
                "single-rank with VLLM_ENABLE_V1_MULTIPROCESSING=0."
            )

        self._kv_dtype = _extract_dtype(vllm_config)
        self._nvme_rescan_cooldown_s = max(0.0, float(nvme_rescan_cooldown_s))

        raw_groups = (
            list(getattr(kv_cache_config, "kv_cache_groups", None) or ())
            if kv_cache_config is not None and hasattr(kv_cache_config, "kv_cache_groups")
            else []
        )
        self._is_hma: bool = len(raw_groups) > 1 or (
            len(raw_groups) == 1 and _group_requires_hma_path(raw_groups[0])
        )
        self._has_recurrent: bool = False
        self._has_qsa_indexer: bool = False
        self._has_scratch: bool = False
        self._groups: list[_KVGroupState] = []
        self._layer_name_to_group_and_idx: dict[str, tuple[int, int]] = {}
        self._indexer_layer_name_to_group_and_idx: dict[str, tuple[int, int]] = {}
        self._scratch_layer_names: set[str] = set()
        self._layer_name_to_idx: dict[str, int] = {}
        self._base_pc_cfg: PrefixCacheConfig | None = None
        self._base_nvme_dir: Path | None = None
        self._pp_remote_groups_cache: dict[tuple[int, int], tuple[int, str, _KVGroupState]] = {}

        if not self._is_hma:
            (
                self._num_layers,
                self._num_q_heads,
                self._num_kv_heads,
                self._head_dim,
                self._block_size,
                model_id,
                g0_storage_dt,
                g0_kv_qm,
                g0_fp8_sem,
                g0_content_dim,
                g0_fmt_variant,
                g0_nvfp4_packing,
                g0_nvfp4_kv_layout,
                g0_nvfp4_swizzle,
                g0_nvfp4_ckpt,
            ) = _extract_model_geometry(
                vllm_config,
                kv_cache_config,
                pcie_quant=self.oasis_cfg.pcie_quant,
                kv_layout_hint=self.oasis_cfg.kv_layout,
            )
            self._model_id = self.oasis_cfg.prefix_cache_model_id or model_id

            g0_eff_kv_dtype = (
                torch.uint8
                if g0_kv_qm == "NVFP4"
                else (
                    _NAME_TO_DTYPE[g0_storage_dt]
                    if (g0_storage_dt is not None and g0_storage_dt != "uint8")
                    else (
                        _NAME_TO_DTYPE[g0_fp8_sem]
                        if g0_fp8_sem is not None
                        else self._kv_dtype
                    )
                )
            )
            seed_layers: list[str] = []
            if raw_groups:
                spec_items_0, _, is_v35_0 = _group_spec_items(raw_groups[0], group_idx=0)
                if is_v35_0:
                    seed_layers = [ln for ln, _ in spec_items_0]
                else:
                    seed_layers = [str(ln) for ln in (getattr(raw_groups[0], "layer_names", None) or ())]

            # Preserve 100% bit-exact backward-compatible config_sig (`okvp1_kv_v2`) for standard single-group models.
            self._core_cfg = self.oasis_cfg.to_oasis_config(
                num_layers=self._num_layers,
                num_q_heads=self._num_q_heads,
                num_kv_heads=self._num_kv_heads,
                head_dim=self._head_dim,
                kv_dtype=g0_eff_kv_dtype,
                batch_size=1,
                block_size=self._block_size,
                index_quant_override="none",
            )
            self._config_sig = build_config_sig(self._core_cfg, model_id=self._model_id)
            self._config_sig["vllm_connector"] = "okvp1_kv_v2"
            self._config_sig["tp_rank"] = self._tp_rank
            self._config_sig["tp_size"] = self._tp_size
            self._config_sig["pp_rank"] = self._pp_rank
            self._config_sig["pp_size"] = self._pp_size
            g0_has_explicit_kv_fmt = (
                g0_storage_dt == "uint8"
                or g0_fp8_sem is not None
                or g0_kv_qm in ("FP8_PER_TENSOR", "NVFP4")
                or (
                    g0_storage_dt is not None
                    and _NAME_TO_DTYPE[g0_storage_dt] != self._kv_dtype
                )
            )
            if g0_has_explicit_kv_fmt:
                self._config_sig["kv_storage_dtype"] = g0_storage_dt
                self._config_sig["kv_quant_mode"] = g0_kv_qm
                if g0_fp8_sem is not None:
                    self._config_sig["fp8_semantic_dtype"] = g0_fp8_sem
                if g0_kv_qm == "NVFP4":
                    self._config_sig["kv_state_content_bytes"] = g0_content_dim
                    self._config_sig["kv_format_variant"] = g0_fmt_variant
                    self._config_sig["kv_packing"] = g0_nvfp4_packing
                    self._config_sig["kv_layout"] = g0_nvfp4_kv_layout
                    self._config_sig["nvfp4_v_scale_swizzle"] = g0_nvfp4_swizzle
                    if g0_nvfp4_ckpt is not None:
                        self._config_sig.update(g0_nvfp4_ckpt)
            if seed_layers:
                # Lock ordered layer identities into every spec-ordered single-group namespace so
                # reversed spec order on restart can never cross-hit and swap layers (BF16 or FP8).
                self._config_sig["layer_names"] = list(seed_layers)
            self._namespace = config_sig_namespace(self._config_sig)

            if prefix_cache is not None:
                if isinstance(prefix_cache, Sequence):
                    self.prefix_cache: OasisPrefixCache | None = prefix_cache[0]
                else:
                    self.prefix_cache = prefix_cache
            else:
                pc_cfg = self.oasis_cfg.to_prefix_cache_config()
                if pc_cfg is None:
                    self.prefix_cache = None
                else:
                    if pc_cfg.nvme_dir is not None and self._world_size > 1:
                        pc_cfg = PrefixCacheConfig(
                            ram_budget_bytes=pc_cfg.ram_budget_bytes,
                            nvme_dir=Path(pc_cfg.nvme_dir) / f"tp{self._tp_rank}_pp{self._pp_rank}",
                            nvme_budget_bytes=pc_cfg.nvme_budget_bytes,
                            cache_mode=pc_cfg.cache_mode,
                            verify_crc=pc_cfg.verify_crc,
                            fsync_nvme=pc_cfg.fsync_nvme,
                        )
                    rank_key = (self._tp_rank, self._tp_size, self._pp_rank, self._pp_size)
                    if share_process_cache:
                        self.prefix_cache = _get_or_create_shared_cache(pc_cfg, rank_key)
                    else:
                        self.prefix_cache = OasisPrefixCache(pc_cfg)

            local_map: dict[str, int] = {}
            for idx, lname in enumerate(seed_layers):
                if lname not in local_map:
                    local_map[lname] = idx
                    self._layer_name_to_idx[lname] = idx
                    self._layer_name_to_group_and_idx[lname] = (0, idx)

            g0 = _KVGroupState(
                group_idx=0,
                kind="full",
                sliding_window=None,
                layer_names=list(seed_layers),
                num_layers=self._num_layers,
                num_q_heads=self._num_q_heads,
                num_kv_heads=self._num_kv_heads,
                head_dim=self._head_dim,
                block_size=self._block_size,
                core_cfg=self._core_cfg,
                config_sig=self._config_sig,
                namespace=self._namespace,
                prefix_cache=self.prefix_cache,
                layer_name_to_local_idx=local_map,
                storage_dtype_name=g0_storage_dt,
                kv_quant_mode_name=g0_kv_qm,
                fp8_semantic_dtype_name=g0_fp8_sem,
                storage_content_dim=g0_content_dim,
                kv_format_variant=g0_fmt_variant,
                nvfp4_packing=g0_nvfp4_packing,
                nvfp4_kv_layout=g0_nvfp4_kv_layout,
                nvfp4_v_scale_swizzle=g0_nvfp4_swizzle,
                nvfp4_ckpt_identity=g0_nvfp4_ckpt,
            )
            g0.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g0)
            self._groups = [g0]
            self._block_alignment = self._block_size
        else:
            group_specs, model_id = _extract_hma_group_specs(
                vllm_config,
                kv_cache_config,
                pcie_quant=self.oasis_cfg.pcie_quant,
                kv_layout_hint=self.oasis_cfg.kv_layout,
            )
            self._model_id = self.oasis_cfg.prefix_cache_model_id or model_id

            paged_specs = [gs for gs in group_specs if gs.kind in ("full", "swa", "qsa_indexer")]
            self._has_recurrent = any(gs.kind == "mamba" for gs in group_specs)
            self._has_qsa_indexer = any(gs.qsa_indexer is not None for gs in group_specs)
            self._has_scratch = any(gs.kind == "scratch" for gs in group_specs)
            if not paged_specs:
                raise ValueError(
                    "OasisKVConnector requires at least one paged attention or QSA indexer KV cache group "
                    "(recurrent-only or scratch-only models are not supported yet)."
                )
            if self._has_recurrent and self._pp_size > 1:
                raise ValueError(
                    "OasisKVConnector recurrent (MambaSpec) HMA groups with pipeline_parallel_size > 1 "
                    f"(got {self._pp_size}) are not supported yet."
                )
            if (self._has_qsa_indexer or self._has_scratch) and self._pp_size > 1:
                raise ValueError(
                    "OasisKVConnector QSA indexer / scratch HMA groups with pipeline_parallel_size > 1 "
                    f"(got {self._pp_size}) are not supported yet."
                )
            # Recurrent snapshots are keyed by the attention hash grid (lcm of paged block sizes).
            attn_align = math.lcm(*(int(gs.block_size) for gs in paged_specs))
            hma_tag = (
                _HMA_V3_TAG
                if (self._has_qsa_indexer or self._has_scratch)
                else (_HMA_V2_TAG if self._has_recurrent else _HMA_V1_TAG)
            )

            def _topology_entry(gs: _KVGroupSpecInfo) -> list[Any]:
                if gs.kind == "scratch":
                    return ["scratch", int(gs.num_layers), int(gs.block_size), list(gs.layer_names)]
                if gs.kind == "mamba":
                    rg = gs.recurrent
                    assert rg is not None
                    entry: list[Any] = [
                        "mamba",
                        rg.mamba_type,
                        int(gs.num_layers),
                        [list(sh) for sh in rg.shapes],
                        list(rg.dtype_names),
                        rg.state_alignment,
                        rg.mamba_block_size,
                        rg.mamba_cache_mode,
                        rg.tp_replicated,
                    ]
                    if hma_tag == _HMA_V3_TAG:
                        entry.append(list(gs.layer_names))
                    return entry
                if gs.kind == "qsa_indexer":
                    qg = gs.qsa_indexer
                    assert qg is not None
                    return [
                        "qsa_indexer",
                        len(gs.indexer_layer_names),
                        qg.num_kv_heads,
                        qg.head_size,
                        qg.states_per_block,
                        qg.tokens_per_state,
                        qg.dtype_name,
                        int(gs.block_size),
                        list(gs.indexer_layer_names),
                    ]
                base: list[Any] = [
                    gs.kind,
                    gs.sliding_window,
                    int(gs.num_layers),
                    int(gs.num_kv_heads),
                    int(gs.head_dim),
                    int(gs.block_size),
                ]
                has_explicit_kv_fmt = (
                    hma_tag == _HMA_V3_TAG
                    or gs.storage_dtype_name == "uint8"
                    or gs.fp8_semantic_dtype_name is not None
                    or gs.kv_quant_mode_name in ("FP8_PER_TENSOR", "NVFP4")
                    or (
                        gs.storage_dtype_name is not None
                        and _NAME_TO_DTYPE[gs.storage_dtype_name] != self._kv_dtype
                    )
                )
                if has_explicit_kv_fmt:
                    fmt_entry: list[Any] = [
                        gs.storage_dtype_name,
                        gs.kv_quant_mode_name,
                        gs.fp8_semantic_dtype_name,
                    ]
                    if gs.kv_quant_mode_name == "NVFP4":
                        ckpt = gs.nvfp4_ckpt_identity or {}
                        fmt_entry.extend(
                            [
                                gs.storage_content_dim,
                                gs.kv_format_variant,
                                gs.nvfp4_packing,
                                gs.nvfp4_kv_layout,
                                gs.nvfp4_v_scale_swizzle,
                                ckpt.get("model_revision"),
                                ckpt.get("model_code_revision"),
                                ckpt.get("model_quantization"),
                                ckpt.get("quantization_config_digest"),
                            ]
                        )
                    base.append(fmt_entry)
                    base.append(list(gs.layer_names))
                if gs.qsa_indexer is not None:
                    qg = gs.qsa_indexer
                    base.append(
                        [
                            len(gs.indexer_layer_names),
                            qg.num_kv_heads,
                            qg.head_size,
                            qg.states_per_block,
                            qg.tokens_per_state,
                            qg.dtype_name,
                            list(gs.indexer_layer_names),
                        ]
                    )
                return base

            # JSON-native canonical group topology list so OKVP1 JSON round-trip preserves exact equality.
            group_topology = [_topology_entry(gs) for gs in group_specs]

            base_pc_cfg = self.oasis_cfg.to_prefix_cache_config() if prefix_cache is None else None
            self._base_pc_cfg = base_pc_cfg
            self._base_nvme_dir = (
                Path(base_pc_cfg.nvme_dir)
                if (base_pc_cfg is not None and base_pc_cfg.nvme_dir is not None)
                else None
            )
            if self._has_recurrent or self._has_qsa_indexer or self._has_scratch:
                # Bytes per `_RECURRENT_BUDGET_TOKENS` tokens of attention/indexer KV vs bytes per recurrent checkpoint.
                kv_esize = torch.empty((), dtype=self._kv_dtype).element_size()
                weights = []
                for gs in group_specs:
                    if gs.kind == "scratch":
                        weights.append(0)
                    elif gs.recurrent is not None:
                        weights.append(gs.num_layers * gs.recurrent.content_size_bytes)
                    else:
                        g_esize = (
                            torch.empty((), dtype=_NAME_TO_DTYPE[gs.storage_dtype_name]).element_size()
                            if gs.storage_dtype_name is not None
                            else kv_esize
                        )
                        w_attn = (
                            gs.num_layers
                            * 2
                            * gs.num_kv_heads
                            * (gs.storage_content_dim if gs.storage_content_dim is not None else gs.head_dim)
                            * g_esize
                            * _RECURRENT_BUDGET_TOKENS
                        )
                        w_idx = (
                            len(gs.indexer_layer_names)
                            * gs.qsa_indexer.bytes_per_block
                            * max(1, _RECURRENT_BUDGET_TOKENS // max(1, gs.block_size))
                            if gs.qsa_indexer is not None
                            else 0
                        )
                        weights.append(w_attn + w_idx)
            else:
                weights = [gs.num_layers * gs.num_kv_heads * gs.head_dim for gs in group_specs]
            total_weight = sum(weights)

            if isinstance(prefix_cache, Sequence) and len(prefix_cache) != len(group_specs):
                raise ValueError(
                    f"prefix_cache sequence length ({len(prefix_cache)}) != num HMA groups ({len(group_specs)})"
                )

            for g_idx, gs in enumerate(group_specs):
                g_core_cfg: OasisConfig | None
                if gs.kind == "scratch":
                    g_core_cfg = None
                    g_block_size = gs.block_size
                    g_sig = {
                        "model_id": str(self._model_id),
                        "vllm_connector": hma_tag,
                        "hma_group_idx": g_idx,
                        "hma_num_groups": len(group_specs),
                        "hma_group_kind": "scratch",
                        "hma_group_topology": group_topology,
                        "block_size": g_block_size,
                        "num_layers": int(gs.num_layers),
                    }
                elif gs.recurrent is not None:
                    rg = gs.recurrent
                    g_core_cfg = None
                    g_block_size = attn_align
                    # Lossless exact-boundary recurrent entry: geometry, TP/PP rank, and layout all enter the
                    # namespace so mismatched models, ranks, or state layouts can never cross-hit.
                    g_sig = {
                        "model_id": str(self._model_id),
                        "byteorder": sys.byteorder,
                        "vllm_connector": hma_tag,
                        "recurrent_format": _RECURRENT_FORMAT_TAG,
                        "tp_rank": self._tp_rank,
                        "tp_size": self._tp_size,
                        "pp_rank": self._pp_rank,
                        "pp_size": self._pp_size,
                        "hma_group_idx": g_idx,
                        "hma_num_groups": len(group_specs),
                        "hma_group_kind": "mamba",
                        "hma_group_topology": group_topology,
                        "block_size": g_block_size,
                        "num_layers": int(gs.num_layers),
                        "mamba_type": rg.mamba_type,
                        "state_shapes": [list(sh) for sh in rg.shapes],
                        "state_dtypes": list(rg.dtype_names),
                        "state_alignment": rg.state_alignment,
                        "mamba_block_size": rg.mamba_block_size,
                        "mamba_cache_mode": rg.mamba_cache_mode,
                        "tp_replicated": rg.tp_replicated,
                        "pcie_quant": "none",
                        "lossless": True,
                    }
                    if gs.layer_names:
                        g_sig["layer_names"] = list(gs.layer_names)
                elif gs.kind == "qsa_indexer":
                    qg = gs.qsa_indexer
                    assert qg is not None
                    g_core_cfg = None
                    g_block_size = gs.block_size
                    g_sig = {
                        "model_id": str(self._model_id),
                        "byteorder": sys.byteorder,
                        "vllm_connector": hma_tag,
                        "qsa_indexer_format": _QSA_INDEXER_FORMAT_TAG,
                        "tp_rank": self._tp_rank,
                        "tp_size": self._tp_size,
                        "pp_rank": self._pp_rank,
                        "pp_size": self._pp_size,
                        "hma_group_idx": g_idx,
                        "hma_num_groups": len(group_specs),
                        "hma_group_kind": "qsa_indexer",
                        "hma_group_topology": group_topology,
                        "block_size": g_block_size,
                        "num_layers": 0,
                        "qsa_indexer_num_layers": len(gs.indexer_layer_names),
                        "qsa_indexer_num_kv_heads": qg.num_kv_heads,
                        "qsa_indexer_head_size": qg.head_size,
                        "qsa_indexer_states_per_block": qg.states_per_block,
                        "qsa_indexer_tokens_per_state": qg.tokens_per_state,
                        "qsa_indexer_dtype": qg.dtype_name,
                        "qsa_indexer_layer_names": list(gs.indexer_layer_names),
                        "pcie_quant": "none",
                        "lossless": True,
                    }
                else:
                    g_block_size = gs.block_size
                    g_eff_kv_dtype = (
                        torch.uint8
                        if gs.kv_quant_mode_name == "NVFP4"
                        else (
                            _NAME_TO_DTYPE[gs.storage_dtype_name]
                            if (gs.storage_dtype_name is not None and gs.storage_dtype_name != "uint8")
                            else (
                                _NAME_TO_DTYPE[gs.fp8_semantic_dtype_name]
                                if gs.fp8_semantic_dtype_name is not None
                                else self._kv_dtype
                            )
                        )
                    )
                    g_core_cfg = self.oasis_cfg.to_oasis_config(
                        num_layers=gs.num_layers,
                        num_q_heads=gs.num_q_heads,
                        num_kv_heads=gs.num_kv_heads,
                        head_dim=gs.head_dim,
                        kv_dtype=g_eff_kv_dtype,
                        batch_size=1,
                        block_size=gs.block_size,
                        index_quant_override="none",
                    )
                    g_sig = build_config_sig(g_core_cfg, model_id=self._model_id)
                    g_sig["vllm_connector"] = hma_tag
                    g_sig["tp_rank"] = self._tp_rank
                    g_sig["tp_size"] = self._tp_size
                    g_sig["pp_rank"] = self._pp_rank
                    g_sig["pp_size"] = self._pp_size
                    g_sig["hma_group_idx"] = g_idx
                    g_sig["hma_num_groups"] = len(group_specs)
                    g_sig["hma_group_kind"] = gs.kind
                    g_sig["sliding_window"] = gs.sliding_window
                    if gs.extra_retained_tokens > 0:
                        g_sig["extra_retained_tokens"] = gs.extra_retained_tokens
                    if (
                        hma_tag == _HMA_V3_TAG
                        or gs.storage_dtype_name == "uint8"
                        or gs.fp8_semantic_dtype_name is not None
                        or gs.kv_quant_mode_name in ("FP8_PER_TENSOR", "NVFP4")
                        or (
                            gs.storage_dtype_name is not None
                            and _NAME_TO_DTYPE[gs.storage_dtype_name] != self._kv_dtype
                        )
                    ):
                        g_sig["kv_storage_dtype"] = gs.storage_dtype_name
                        g_sig["kv_quant_mode"] = gs.kv_quant_mode_name
                        if gs.fp8_semantic_dtype_name is not None:
                            g_sig["fp8_semantic_dtype"] = gs.fp8_semantic_dtype_name
                        if gs.kv_quant_mode_name == "NVFP4":
                            g_sig["kv_state_content_bytes"] = gs.storage_content_dim
                            g_sig["kv_format_variant"] = gs.kv_format_variant
                            g_sig["kv_packing"] = gs.nvfp4_packing
                            g_sig["kv_layout"] = gs.nvfp4_kv_layout
                            g_sig["nvfp4_v_scale_swizzle"] = gs.nvfp4_v_scale_swizzle
                            if gs.nvfp4_ckpt_identity is not None:
                                g_sig.update(gs.nvfp4_ckpt_identity)
                    if gs.layer_names:
                        g_sig["layer_names"] = list(gs.layer_names)
                    if gs.qsa_indexer is not None:
                        qg = gs.qsa_indexer
                        g_sig["qsa_indexer_format"] = _QSA_INDEXER_FORMAT_TAG
                        g_sig["qsa_indexer_num_layers"] = len(gs.indexer_layer_names)
                        g_sig["qsa_indexer_num_kv_heads"] = qg.num_kv_heads
                        g_sig["qsa_indexer_head_size"] = qg.head_size
                        g_sig["qsa_indexer_states_per_block"] = qg.states_per_block
                        g_sig["qsa_indexer_tokens_per_state"] = qg.tokens_per_state
                        g_sig["qsa_indexer_dtype"] = qg.dtype_name
                        g_sig["qsa_indexer_layer_names"] = list(gs.indexer_layer_names)
                    g_sig["hma_group_topology"] = group_topology
                g_ns = config_sig_namespace(g_sig)

                group_has_cacheable_layers = gs.kind != "scratch" and (
                    gs.num_layers > 0 or len(gs.indexer_layer_names) > 0
                )
                if not group_has_cacheable_layers:
                    # Scratch group (CircularBufferManager) or PP stage owning 0 layers in this group: clean no-op.
                    g_pc: OasisPrefixCache | None = None
                elif prefix_cache is not None:
                    g_pc = (
                        prefix_cache[g_idx] if isinstance(prefix_cache, Sequence) else prefix_cache
                    )
                elif base_pc_cfg is None or total_weight <= 0:
                    g_pc = None
                else:
                    g_ram = (
                        max(1, (base_pc_cfg.ram_budget_bytes * weights[g_idx]) // total_weight)
                        if base_pc_cfg.ram_budget_bytes > 0
                        else 0
                    )
                    g_nvme = (
                        max(1, (base_pc_cfg.nvme_budget_bytes * weights[g_idx]) // total_weight)
                        if base_pc_cfg.nvme_budget_bytes > 0
                        else 0
                    )
                    g_nvme_dir: Path | None = None
                    if base_pc_cfg.nvme_dir is not None:
                        root = Path(base_pc_cfg.nvme_dir)
                        if self._world_size > 1:
                            root = root / f"tp{self._tp_rank}_pp{self._pp_rank}"
                        g_nvme_dir = root / f"g{g_idx}"
                    g_pc_cfg = PrefixCacheConfig(
                        ram_budget_bytes=g_ram,
                        nvme_dir=g_nvme_dir,
                        nvme_budget_bytes=g_nvme,
                        cache_mode=base_pc_cfg.cache_mode,
                        verify_crc=base_pc_cfg.verify_crc,
                        fsync_nvme=base_pc_cfg.fsync_nvme,
                    )
                    rank_key = (self._tp_rank, self._tp_size, self._pp_rank, self._pp_size, g_idx)
                    if share_process_cache:
                        g_pc = _get_or_create_shared_cache(g_pc_cfg, rank_key)
                    else:
                        g_pc = OasisPrefixCache(g_pc_cfg)

                local_map: dict[str, int] = {}
                idx_local_map: dict[str, int] = {}
                if gs.kind == "scratch":
                    for lname in gs.layer_names:
                        self._scratch_layer_names.add(lname)
                else:
                    for local_idx, lname in enumerate(gs.layer_names):
                        local_map[lname] = local_idx
                        self._layer_name_to_group_and_idx[lname] = (g_idx, local_idx)
                        self._layer_name_to_idx[lname] = len(self._layer_name_to_idx)
                    for idx_local, lname in enumerate(gs.indexer_layer_names):
                        idx_local_map[lname] = idx_local
                        self._indexer_layer_name_to_group_and_idx[lname] = (g_idx, idx_local)

                g_state = _KVGroupState(
                    group_idx=g_idx,
                    kind=gs.kind,
                    sliding_window=gs.sliding_window,
                    layer_names=list(gs.layer_names),
                    num_layers=gs.num_layers,
                    num_q_heads=gs.num_q_heads,
                    num_kv_heads=gs.num_kv_heads,
                    head_dim=gs.head_dim,
                    block_size=g_block_size,
                    core_cfg=g_core_cfg,
                    config_sig=g_sig,
                    namespace=g_ns,
                    prefix_cache=g_pc,
                    layer_name_to_local_idx=local_map,
                    extra_retained_tokens=gs.extra_retained_tokens,
                    recurrent=gs.recurrent,
                    indexer_layer_names=list(gs.indexer_layer_names),
                    indexer_layer_name_to_local_idx=idx_local_map,
                    qsa_indexer=gs.qsa_indexer,
                    no_layer_hooks=gs.no_layer_hooks,
                    storage_dtype_name=gs.storage_dtype_name,
                    kv_quant_mode_name=gs.kv_quant_mode_name,
                    fp8_semantic_dtype_name=gs.fp8_semantic_dtype_name,
                    storage_content_dim=gs.storage_content_dim,
                    kv_format_variant=gs.kv_format_variant,
                    nvfp4_packing=gs.nvfp4_packing,
                    nvfp4_kv_layout=gs.nvfp4_kv_layout,
                    nvfp4_v_scale_swizzle=gs.nvfp4_v_scale_swizzle,
                    nvfp4_ckpt_identity=gs.nvfp4_ckpt_identity,
                )
                g_state.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g_state)
                self._groups.append(g_state)

            paged_groups = [g for g in self._groups if g.is_paged_kv]
            g_primary = next(
                (g for g in paged_groups if g.num_layers > 0),
                next((g for g in paged_groups if g.is_cacheable), paged_groups[0]),
            )
            self._num_layers = sum(
                g.num_layers + g.num_indexer_layers for g in self._groups if g.kind != "scratch"
            )
            self._num_q_heads = g_primary.num_q_heads
            self._num_kv_heads = g_primary.num_kv_heads
            self._head_dim = g_primary.head_dim
            self._block_size = g_primary.block_size
            self._core_cfg = g_primary.core_cfg
            self._config_sig = g_primary.config_sig
            self._namespace = g_primary.namespace
            self.prefix_cache = g_primary.prefix_cache
            self._block_alignment = math.lcm(*(g.block_size for g in paged_groups))

        self._num_groups = len(self._groups)

        # Cached WHT signs per (device, head_dim) (supports heterogeneous HMA head dims like D=512 + D=256).
        self._wht_signs_by_dev_dim: dict[tuple[torch.device, int], torch.Tensor] = {}

        # Scheduler-side state.
        self._matched_hints: dict[str, _PendingSchedulerLoad] = {}
        self._pending_loads: dict[str, _PendingSchedulerLoad] = {}
        self._latest_alloc_blocks: dict[str, list[list[int]]] = {}
        self._tracked_reqs: dict[str, _TrackedRequest] = {}
        self._last_hit_sources: dict[str, tuple[CacheTier, int]] = {}
        self._staged_recurrent_req_ids: set[str] = set()
        self._pending_discard_staged_reqs: set[str] = set()

        # Worker-side state.
        self._registered_kv_caches: dict[str, Any] = {}
        # Recurrent layer caches seen via save_kv_layer (fallback when register_kv_caches was not called).
        self._recurrent_layer_refs: dict[str, Any] = {}
        # Worker-owned CPU copies of detached recurrent prefill checkpoints:
        # req_id -> (boundary_tokens, {group_idx: {"state0": Tensor, ...}})
        self._staged_recurrent_states: dict[str, tuple[int, dict[int, dict[str, torch.Tensor]]]] = {}
        self._layer_load_events: dict[str, tuple[Any, torch.device] | None] = {}
        self._load_stream: Any = None
        self._save_stream: Any = None
        # Pending saves: req_id -> group_idx -> local_layer_idx -> (kq, vq, ks, vs, ev_done)
        self._pending_save_layers: dict[
            str, dict[int, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]]]
        ] = {}
        self._pending_save_indexer_layers: dict[str, dict[int, dict[int, tuple[torch.Tensor, Any]]]] = {}
        self._pending_save_meta: dict[str, OasisSaveReqMeta] = {}
        self._pending_save_nvfp4_layouts: dict[str, dict[int, dict[int, dict[str, Any]]]] = {}
        self._nvfp4_layer_scales: dict[str, tuple[str, str]] = {}
        self._nvfp4_group_specs: dict[int, Any] = self._collect_primary_specs_by_group(kv_cache_config)
        # Async load completion tracking (H3 & M2): never used for synchronous loads or sends (H1).
        self._inflight_async_recvs: dict[str, tuple[Any, torch.device] | None] = {}
        self._ready_async_recvs: set[str] = set()
        self._failed_async_recvs: set[str] = set()
        self._failed_load_blocks: set[int] = set()
        self._failed_load_reqs: set[str] = set()
        self._outstanding_async_recv_reqs: set[str] = set()
        self._scheduler_failed_recv_reqs: set[str] = set()
        self._uncacheable_reqs: set[str] = set()

        # Defense-in-depth: reject lossy re-quantization on packed NVFP4 KV caches.
        if self.oasis_cfg.pcie_quant != "none" and any(
            g.kv_quant_mode_name == "NVFP4" for g in self._groups
        ):
            raise ValueError(
                f"OasisKVConnector does not support pcie_quant={self.oasis_cfg.pcie_quant!r} with "
                "KVQuantMode.NVFP4 KV caches (lossy re-quantization of packed NVFP4 nibbles and FP8 "
                "block scales is unsupported). Set pcie_quant='none' for lossless raw-byte pass-through."
            )

        # Reject dynamic per-step FP8 / NVFP4 KV scaling (calculate_kv_scales=True): cached quantized
        # payloads would otherwise be replayed under mismatched dynamic scales across requests or restarts.
        cache_cfg = getattr(vllm_config, "cache_config", None)
        if bool(getattr(cache_cfg, "calculate_kv_scales", False)) and any(
            g.kv_quant_mode_name in ("FP8_PER_TENSOR", "NVFP4")
            or g.fp8_semantic_dtype_name is not None
            or (g.storage_dtype is not None and _is_fp8_dtype(g.storage_dtype))
            for g in self._groups
        ):
            raise ValueError(
                "OasisKVConnector does not support calculate_kv_scales=True with FP8 or NVFP4 KV caches "
                "(dynamic per-step k_scale/v_scale cannot be safely reused across requests/restarts)."
            )

        # Backward-compat aliases referencing Group 0's NVMe discovery state.
        self._last_nvme_rescan_ts: float = self._groups[0].last_nvme_rescan_ts
        self._last_nvme_dir_mtime_ns: int = self._groups[0].last_nvme_dir_mtime_ns
        self._neg_hash_cache: OrderedDict[str, int] = self._groups[0].neg_hash_cache

        # In pipeline-parallel HMA, each worker publishes its owned group config_sigs so the
        # scheduler can atomically verify prefix presence across ALL PP stages before reporting a hit.
        if (
            self._is_hma
            and self._pp_size > 1
            and role == KVConnectorRole.WORKER
            and self._base_nvme_dir is not None
        ):
            self._write_pp_stage_manifest()

    @staticmethod
    def _collect_primary_specs_by_group(kv_cache_config: Any) -> dict[int, Any]:
        out: dict[int, Any] = {}
        raw_groups = (
            list(getattr(kv_cache_config, "kv_cache_groups", None) or ())
            if kv_cache_config is not None and hasattr(kv_cache_config, "kv_cache_groups")
            else []
        )
        for g_idx, grp in enumerate(raw_groups):
            spec_items, geom_specs, _ = _group_spec_items(grp, group_idx=g_idx)
            specs = [s for _, s in spec_items if not _is_qsa_indexer_spec(s)] or [
                s for s in geom_specs if not _is_qsa_indexer_spec(s)
            ]
            if specs:
                out[g_idx] = specs[0]
        return out

    def _detect_group_attention_layer(
        self,
        g: _KVGroupState,
        kv_layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, str, dict[str, Any] | None]:
        """Validate & split an attention KV buffer, returning NVFP4 layout metadata when applicable."""
        if g.kv_quant_mode_name == "NVFP4":
            if g.nvfp4_packing is None or g.storage_content_dim is None:
                raise ValueError(
                    f"OasisKVConnector NVFP4 group {g.group_idx} missing packing/content_dim metadata."
                )
            k_buf, v_buf, layout, nvfp4_meta = _inspect_nvfp4_tensor_layout(
                kv_layer,
                block_size=g.block_size,
                num_kv_heads=g.num_kv_heads,
                content_dim=g.storage_content_dim,
                expected_packing=g.nvfp4_packing,
                expected_kv_layout=g.nvfp4_kv_layout,
                layout_hint=self.oasis_cfg.kv_layout,
                expected_swizzle_tag=g.nvfp4_v_scale_swizzle,
                spec=self._nvfp4_group_specs.get(g.group_idx),
                cache_cfg=getattr(self._vllm_config, "cache_config", None),
            )
            return k_buf, v_buf, layout, nvfp4_meta
        k_buf, v_buf, layout = _split_and_detect_kv_layer(
            kv_layer,
            block_size=g.block_size,
            num_kv_heads=g.num_kv_heads,
            head_dim=g.head_dim,
            layout_hint=self.oasis_cfg.kv_layout,
            content_dim=g.storage_content_dim,
        )
        return k_buf, v_buf, layout, None

    def _record_nvfp4_layer_scales_from_context(self, forward_context: Any) -> None:
        if forward_context is None or not any(g.kv_quant_mode_name == "NVFP4" for g in self._groups):
            return
        no_compile = getattr(forward_context, "no_compile_layers", None)
        if not isinstance(no_compile, Mapping):
            return
        for lname, layer in no_compile.items():
            if lname in self._nvfp4_layer_scales:
                continue
            mapping = self._layer_name_to_group_and_idx.get(lname)
            if mapping is None:
                continue
            g = self._groups[mapping[0]]
            if g.kv_quant_mode_name != "NVFP4":
                continue
            fp = _extract_layer_kv_scale_fingerprint(layer)
            if fp is not None:
                self._nvfp4_layer_scales[lname] = fp

    def _write_pp_stage_manifest(self) -> None:
        assert self._base_nvme_dir is not None
        stage_dir = self._base_nvme_dir / f"tp{self._tp_rank}_pp{self._pp_rank}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "pp_rank": self._pp_rank,
            "pp_size": self._pp_size,
            "tp_rank": self._tp_rank,
            "tp_size": self._tp_size,
            "owned_groups": {
                str(g.group_idx): dict(g.config_sig)
                for g in self._groups
                if g.num_layers > 0
            },
        }
        dst = stage_dir / "stage_groups.json"
        tmp = stage_dir / f".stage_groups.json.tmp.{os.getpid()}.{threading.get_ident()}"
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        os.replace(tmp, dst)

    def _get_pp_remote_group_state(
        self,
        pp_r: int,
        g_idx: int,
        remote_sig: dict[str, Any],
        manifest_mtime_ns: int,
    ) -> _KVGroupState | None:
        """Build or reuse a read-only `_KVGroupState` pointing at PP stage `pp_r`'s group `g_idx` NVMe shard."""
        if self._base_nvme_dir is None or self._base_pc_cfg is None:
            return None
        if not (0 <= g_idx < len(self._groups)):
            return None

        # Validate manifest field types & retention agreement BEFORE same-rank reuse
        # (Python dict equality treats int 1 == True == 1.0!).
        kind_raw = remote_sig.get("hma_group_kind", "full")
        if kind_raw not in ("full", "swa"):
            return None
        kind: Literal["full", "swa"] = "swa" if kind_raw == "swa" else "full"
        raw_sw = remote_sig.get("sliding_window")
        if raw_sw is not None and not (_is_exact_int(raw_sw) and raw_sw > 0):
            return None
        sw = int(raw_sw) if raw_sw is not None else None
        raw_bs = remote_sig.get("block_size")
        raw_nl = remote_sig.get("num_layers")
        raw_hkv = remote_sig.get("num_kv_heads")
        raw_hd = remote_sig.get("head_dim")
        if not (
            _is_exact_int(raw_bs)
            and raw_bs > 0
            and _is_exact_int(raw_nl)
            and raw_nl > 0
            and _is_exact_int(raw_hkv)
            and raw_hkv > 0
            and _is_exact_int(raw_hd)
            and raw_hd > 0
        ):
            return None
        bs, nl, hkv, hd = int(raw_bs), int(raw_nl), int(raw_hkv), int(raw_hd)

        raw_extra = remote_sig.get("extra_retained_tokens", 0)
        if not (_is_exact_int(raw_extra) and raw_extra >= 0):
            return None
        if int(raw_extra) != int(self._groups[g_idx].extra_retained_tokens):
            return None

        # Reuse local group state directly when stage & config_sig match exactly (after strict type checks).
        if (
            pp_r == self._pp_rank
            and self._groups[g_idx].prefix_cache is not None
            and self._groups[g_idx].config_sig == remote_sig
        ):
            return self._groups[g_idx]

        try:
            ns = config_sig_namespace(remote_sig)
        except (TypeError, ValueError):
            return None
        cache_key = (pp_r, g_idx)
        cached = self._pp_remote_groups_cache.get(cache_key)
        if cached is not None and cached[0] == manifest_mtime_ns and cached[1] == ns:
            return cached[2]

        g_dir = self._base_nvme_dir / f"tp{self._tp_rank}_pp{pp_r}" / f"g{g_idx}"
        if not g_dir.is_dir():
            return None

        ro_cfg = PrefixCacheConfig(
            ram_budget_bytes=0,
            nvme_dir=g_dir,
            nvme_budget_bytes=max(1, int(self._base_pc_cfg.nvme_budget_bytes)),
            cache_mode="nvme",
            verify_crc=self._base_pc_cfg.verify_crc,
            fsync_nvme=False,
            read_only=True,
        )
        ro_pc = OasisPrefixCache(ro_cfg)
        g_state = _KVGroupState(
            group_idx=g_idx,
            kind=kind,
            sliding_window=sw,
            layer_names=[],
            num_layers=nl,
            num_q_heads=hkv,
            num_kv_heads=hkv,
            head_dim=hd,
            block_size=bs,
            core_cfg=self._groups[g_idx].core_cfg,
            config_sig=dict(remote_sig),
            namespace=ns,
            prefix_cache=ro_pc,
            layer_name_to_local_idx={},
            extra_retained_tokens=int(raw_extra),
        )
        g_state.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g_state)
        self._pp_remote_groups_cache[cache_key] = (manifest_mtime_ns, ns, g_state)
        return g_state

    def _discover_pp_matching_groups(self) -> list[tuple[int, _KVGroupState]] | None:
        """Resolve ALL `(pp_rank, _KVGroupState)` pairs across every PP stage for atomic scheduler matching.

        Fails closed (`None`) if any PP stage's `stage_groups.json` is missing/malformed, if any
        group has no owning stage, or if shared NVMe storage is absent.
        """
        if self._base_nvme_dir is None:
            return None

        stage_states: list[tuple[int, _KVGroupState]] = []
        covered_groups: set[int] = set()
        for pp_r in range(self._pp_size):
            manifest_path = self._base_nvme_dir / f"tp{self._tp_rank}_pp{pp_r}" / "stage_groups.json"
            try:
                if not manifest_path.is_file():
                    return None
                mtime_ns = manifest_path.stat().st_mtime_ns
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return None
            if not isinstance(data, dict):
                return None
            m_pp_rank = data.get("pp_rank")
            m_pp_size = data.get("pp_size")
            m_tp_rank = data.get("tp_rank")
            m_tp_size = data.get("tp_size")
            if (
                not (_is_exact_int(m_pp_rank) and m_pp_rank == pp_r)
                or not (_is_exact_int(m_pp_size) and m_pp_size == self._pp_size)
                or not (_is_exact_int(m_tp_rank) and m_tp_rank == self._tp_rank)
                or not (_is_exact_int(m_tp_size) and m_tp_size == self._tp_size)
            ):
                return None
            owned = data.get("owned_groups")
            if not isinstance(owned, dict):
                return None
            for g_str, sig in owned.items():
                if not isinstance(g_str, str):
                    return None
                try:
                    g_idx = int(g_str)
                except (ValueError, TypeError):
                    return None
                if not (0 <= g_idx < self._num_groups) or not isinstance(sig, dict):
                    return None
                if not all(
                    _is_exact_int(sig.get(f)) and sig[f] > 0
                    for f in ("block_size", "head_dim", "num_kv_heads", "num_layers")
                ):
                    return None
                try:
                    g_state = self._get_pp_remote_group_state(pp_r, g_idx, sig, mtime_ns)
                except (TypeError, ValueError, KeyError, OSError):
                    return None
                if g_state is None:
                    return None
                stage_states.append((pp_r, g_state))
                covered_groups.add(g_idx)

        # Ensure every HMA group (0..num_groups-1) is owned by at least one PP stage.
        if len(covered_groups) < self._num_groups or not stage_states:
            return None
        return stage_states

    # ------------------------------------------------------------------ metadata / class hooks
    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config: dict[str, Any]) -> bool:
        return True

    @property
    def requires_kv_delivery(self) -> bool:
        # Prefix cache saves are best-effort; a dropped save is merely a future miss.
        return False

    @property
    def cache_mode(self) -> str:
        return self.oasis_cfg.cache_mode

    @property
    def is_hma(self) -> bool:
        return self._is_hma

    @property
    def num_groups(self) -> int:
        return self._num_groups

    @property
    def has_recurrent_groups(self) -> bool:
        return self._has_recurrent

    @property
    def has_qsa_indexer_groups(self) -> bool:
        return self._has_qsa_indexer

    @property
    def has_scratch_groups(self) -> bool:
        return self._has_scratch

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        """vLLM 0.34.0+ hook: never advertise completing a divergent local hybrid hit (matches `OffloadingConnector`).

        Matching runs against `num_computed_tokens` from vLLM's local lookup, and a divergent local hybrid hit
        (deeper full-attention hit than the local recurrent state) would require this connector to restore
        state for groups whose local blocks vLLM has already chosen; that contract is not verified here, so
        vLLM falls back to its conservative common-prefix local hit.
        """
        return False

    def get_loaded_kv_cache_group_ids(self, request: Any) -> tuple[int, ...]:
        """KV cache groups restored by a positive hit (excludes ephemeral `CircularBufferManager` scratch groups).

        Reported for every recurrent / QSA / scratch hybrid regardless of `prefix_cacheable` (`"none"`-mode
        Mamba groups are not locally prefix-cacheable in vLLM but a positive hit here still restores their state,
        while `CircularBufferManager` scratch groups hold 0 prefix state across block boundaries).
        """
        if self._has_recurrent or self._has_qsa_indexer or self._has_scratch:
            return tuple(g.group_idx for g in self._groups if g.kind != "scratch")
        parent = getattr(super(), "get_loaded_kv_cache_group_ids", None)
        if callable(parent):
            return parent(request)
        return tuple(range(self._num_groups))

    @property
    def config_sig(self) -> dict[str, Any]:
        return dict(self._config_sig)

    @property
    def group_config_sigs(self) -> list[dict[str, Any]]:
        return [dict(g.config_sig) for g in self._groups]

    def group_cache_stats(self, group_idx: int) -> PrefixCacheStats | None:
        g = self._groups[group_idx]
        return g.prefix_cache.stats() if g.prefix_cache is not None else None

    def cache_stats(self) -> PrefixCacheStats | None:
        if not self._is_hma:
            return self.prefix_cache.stats() if self.prefix_cache is not None else None
        active = [g.prefix_cache.stats() for g in self._groups if g.prefix_cache is not None]
        if not active:
            return None
        return PrefixCacheStats(
            ram_bytes=sum(s.ram_bytes for s in active),
            nvme_bytes=sum(s.nvme_bytes for s in active),
            ram_entries=sum(s.ram_entries for s in active),
            nvme_entries=sum(s.nvme_entries for s in active),
            ram_hits=sum(s.ram_hits for s in active),
            nvme_hits=sum(s.nvme_hits for s in active),
            misses=sum(s.misses for s in active),
            spills_to_nvme=sum(s.spills_to_nvme for s in active),
            ram_evictions=sum(s.ram_evictions for s in active),
            nvme_evictions=sum(s.nvme_evictions for s in active),
            corrupt_evictions=sum(s.corrupt_evictions for s in active),
            nvme_save_count=sum(s.nvme_save_count for s in active),
            nvme_load_count=sum(s.nvme_load_count for s in active),
            nvme_save_ms_total=sum(s.nvme_save_ms_total for s in active),
            nvme_load_ms_total=sum(s.nvme_load_ms_total for s in active),
        )

    def _caches_enabled(self) -> bool:
        if self.cache_mode == "off":
            return False
        active = [g for g in self._groups if g.is_cacheable]
        if not active:
            return False
        return all(g.prefix_cache is not None for g in active)

    def _get_wht_signs(self, device: torch.device, head_dim: int | None = None) -> torch.Tensor:
        d = self._head_dim if head_dim is None else int(head_dim)
        key = (device, d)
        signs = self._wht_signs_by_dev_dim.get(key)
        if signs is None:
            signs = make_wht_kv_signs(d, device=device)
            self._wht_signs_by_dev_dim[key] = signs
        return signs

    @staticmethod
    def _read_group_nvme_dir_mtime_ns(g: _KVGroupState) -> int:
        if g.prefix_cache is None or not g.prefix_cache._nvme_enabled():
            return -1
        nvme_dir = g.prefix_cache.cfg.nvme_dir
        if nvme_dir is None:
            return -1
        try:
            return Path(nvme_dir).stat().st_mtime_ns
        except OSError:
            return -1

    def _read_nvme_dir_mtime_ns(self) -> int:
        return self._read_group_nvme_dir_mtime_ns(self._groups[0])

    @staticmethod
    def _record_group_neg_miss(g: _KVGroupState, terminal_hash: str, mtime_ns: int) -> None:
        g.neg_hash_cache[terminal_hash] = mtime_ns
        g.neg_hash_cache.move_to_end(terminal_hash)
        while len(g.neg_hash_cache) > _NEG_CACHE_MAX_ENTRIES:
            g.neg_hash_cache.popitem(last=False)

    def _refresh_group_nvme_miss_if_needed(
        self,
        g: _KVGroupState,
        token_ids: Sequence[int],
        probe_hashes: Sequence[str] | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Rate-limited cross-process NVMe discovery on miss (M5) for group `g`.

        Rescans the group's NVMe index when its directory mtime changed, or when any of `probe_hashes`
        (default: the terminal hash of `token_ids`) exists on disk but is not indexed yet. Recurrent callers
        pass every candidate exact-boundary hash deeper than their current best hit, since a peer may have
        committed a checkpoint at an intermediate boundary rather than at the terminal one.

        Worker-side load resolution passes `force=True` on a miss for a scheduler-promised hit so a stale
        consumer-worker index (coarse filesystem mtime, parent-subprefix filename, or recent Turn N-1 rescan
        within cooldown) cannot turn a valid cross-process NVMe load into a spurious `FileNotFoundError`.
        """
        if g.prefix_cache is None or not g.prefix_cache._nvme_enabled():
            return False
        nvme_dir = g.prefix_cache.cfg.nvme_dir
        if nvme_dir is None:
            return False
        nvme_root = Path(nvme_dir)
        try:
            dir_mtime_ns = nvme_root.stat().st_mtime_ns
        except OSError:
            return False

        now = time.monotonic()
        if force:
            g.neg_hash_cache.clear()
            g.swa_meta_cache.clear()
            g.last_nvme_dir_mtime_ns = dir_mtime_ns
            setattr(g.prefix_cache, "_vllm_last_mtime_ns", dir_mtime_ns)
            g.last_nvme_rescan_ts = now
            g.prefix_cache.refresh_nvme_index()
            return True

        if probe_hashes is None:
            hashes = chain_block_hashes(token_ids, g.block_size, g.namespace)
            probes: list[str] = [hashes[-1]] if hashes else []
        else:
            probes = list(probe_hashes)
        if not probes:
            return False

        shared_mtime = getattr(g.prefix_cache, "_vllm_last_mtime_ns", g.last_nvme_dir_mtime_ns)
        if dir_mtime_ns != shared_mtime and dir_mtime_ns != g.last_nvme_dir_mtime_ns:
            g.neg_hash_cache.clear()
            g.swa_meta_cache.clear()
            if (now - g.last_nvme_rescan_ts) >= self._nvme_rescan_cooldown_s:
                g.last_nvme_dir_mtime_ns = dir_mtime_ns
                setattr(g.prefix_cache, "_vllm_last_mtime_ns", dir_mtime_ns)
                g.last_nvme_rescan_ts = now
                g.prefix_cache.refresh_nvme_index()
                return True
            return False
        g.last_nvme_dir_mtime_ns = dir_mtime_ns

        # Directory mtime unchanged: fast-path negative lookup cache prevents O(blocks) stat storms
        # when rescan cooldown is enabled.
        if self._nvme_rescan_cooldown_s > 0.0:
            probes = [h for h in probes if g.neg_hash_cache.get(h) != dir_mtime_ns]
        if not probes:
            return False

        # O(len(probes)) stats handle coarse filesystem mtime granularity (usually just the terminal hash).
        for h in probes:
            with g.prefix_cache._lock:
                already_indexed = h in g.prefix_cache._nvme
            if already_indexed:
                continue
            if (nvme_root / _safe_filename(h)).is_file():
                if (now - g.last_nvme_rescan_ts) >= self._nvme_rescan_cooldown_s:
                    g.last_nvme_rescan_ts = now
                    g.swa_meta_cache.clear()
                    g.prefix_cache.refresh_nvme_index()
                    return True
                return False

        for h in probes:
            self._record_group_neg_miss(g, h, dir_mtime_ns)
        return False

    def _refresh_nvme_miss_if_needed(self, token_ids: Sequence[int]) -> bool:
        return self._refresh_group_nvme_miss_if_needed(self._groups[0], token_ids)

    # ------------------------------------------------------------------ SWA snapshot metadata helpers
    @staticmethod
    def _extract_swa_meta_from_manifest(
        g: _KVGroupState,
        resident_meta: dict[str, Any] | None,
        n_blocks: int,
    ) -> tuple[int, list[bool] | None, int]:
        rm = resident_meta if isinstance(resident_meta, dict) else {}
        raw_mask = rm.get("valid_block_mask")
        valid_mask: list[bool] | None = (
            [bool(x) for x in raw_mask] if isinstance(raw_mask, list) else None
        )
        if "live_start_block" in rm and rm["live_start_block"] is not None:
            live_start = int(rm["live_start_block"])
        elif valid_mask is not None:
            live_start = _compute_live_start_block(valid_mask)
        elif g.sliding_window is not None and n_blocks * g.block_size >= g.sliding_window:
            # Conservative default if metadata is absent on an SWA snapshot: only exact-length match is safe.
            live_start = _swa_required_start_block(
                n_blocks * g.block_size, g.sliding_window, g.block_size, g.extra_retained_tokens
            )
        else:
            live_start = 0
        return live_start, valid_mask, int(n_blocks)

    def _get_group_swa_snapshot_meta(
        self,
        g: _KVGroupState,
        key: str,
    ) -> tuple[int, list[bool] | None, int] | None:
        """Inspect `(live_start_block, valid_block_mask, n_blocks)` for `key` without loading tensor payloads."""
        pc = g.prefix_cache
        if pc is None:
            return None
        disk_path: Path | None = None
        disk_gen = 0
        disk_n_blocks = 0
        with pc._lock:
            ram_item = pc._ram.get(key)
            if ram_item is not None:
                snap, _ = ram_item
                return self._extract_swa_meta_from_manifest(g, snap.resident_meta, snap.n_blocks)
            disk_entry = pc._nvme.get(key)
            if disk_entry is None:
                return None
            if not pc._is_live_nvme_locked(key):
                for ck in [k for k in g.swa_meta_cache if k[0] == key]:
                    g.swa_meta_cache.pop(ck, None)
                return None
            disk_path = disk_entry.path
            disk_gen = disk_entry.generation
            disk_n_blocks = disk_entry.n_blocks

        cache_key = (key, disk_gen)
        cached = g.swa_meta_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            manifest, _, _, _, _ = OasisKVSnapshot.read_header_okvp1(disk_path)
            info = self._extract_swa_meta_from_manifest(
                g, manifest.get("resident_meta"), int(manifest.get("n_blocks", disk_n_blocks))
            )
            g.swa_meta_cache[cache_key] = info
            return info
        except Exception:
            return None

    def _is_swa_snapshot_valid_for_match(
        self,
        g: _KVGroupState,
        key: str,
        matched_blocks: int,
    ) -> bool:
        """Return True iff `key` has live (non-null) SWA blocks covering `[req_start, matched_blocks)`."""
        assert g.sliding_window is not None
        info = self._get_group_swa_snapshot_meta(g, key)
        if info is None:
            return False
        live_start, valid_mask, snap_n_blocks = info
        if snap_n_blocks < matched_blocks:
            return False
        req_start = _swa_required_start_block(
            matched_blocks * g.block_size, g.sliding_window, g.block_size, g.extra_retained_tokens
        )
        if live_start > req_start:
            return False
        if valid_mask is not None:
            if len(valid_mask) < matched_blocks:
                return False
            if not all(valid_mask[req_start:matched_blocks]):
                return False
        return True

    def _match_swa_group_once(
        self,
        g: _KVGroupState,
        token_ids: Sequence[int],
        min_blocks: int,
    ) -> tuple[int, str, CacheTier] | None:
        """Longest block-aligned prefix in SWA group `g` whose required sliding window is 100% live."""
        pc = g.prefix_cache
        if pc is None:
            return None
        hashes = chain_block_hashes(token_ids, g.block_size, g.namespace)
        if len(hashes) < min_blocks:
            return None
        for idx in range(len(hashes) - 1, min_blocks - 2, -1):
            h = hashes[idx]
            cand_blocks = idx + 1
            cand_toks = cand_blocks * g.block_size
            candidates: list[tuple[str, CacheTier]] = []
            dead_keys: list[str] = []
            with pc._lock:
                if h in pc._ram:
                    candidates.append((h, "ram"))
                elif h in pc._nvme:
                    if pc._is_live_nvme_locked(h):
                        candidates.append((h, "nvme"))
                    else:
                        dead_keys.append(h)
                parents = pc._subprefix.get(h)
                if parents:
                    parent_list = list(parents)
                    ram_parents = [pk for pk in parent_list if pk != h and pk in pc._ram]
                    nvme_parents = [pk for pk in parent_list if pk != h and pk not in pc._ram and pk in pc._nvme]
                    for pk in ram_parents:
                        candidates.append((pk, "ram"))
                    for pk in nvme_parents:
                        if pc._is_live_nvme_locked(pk):
                            candidates.append((pk, "nvme"))
                        else:
                            dead_keys.append(pk)
            if dead_keys and g.swa_meta_cache:
                dead_set = set(dead_keys)
                for ck in [k for k in g.swa_meta_cache if k[0] in dead_set]:
                    g.swa_meta_cache.pop(ck, None)
            for cand_key, tier in candidates:
                if self._is_swa_snapshot_valid_for_match(g, cand_key, cand_blocks):
                    return cand_toks, cand_key, tier
        return None

    def _match_group_prefix(
        self,
        g: _KVGroupState,
        token_ids: Sequence[int],
        *,
        min_blocks: int,
        allow_nvme_refresh: bool = True,
    ) -> tuple[int, str, CacheTier] | None:
        pc = g.prefix_cache
        if pc is None:
            return None
        if g.kind == "swa":
            hit = self._match_swa_group_once(g, token_ids, min_blocks)
            if hit is None and allow_nvme_refresh and self._refresh_group_nvme_miss_if_needed(g, token_ids):
                hit = self._match_swa_group_once(g, token_ids, min_blocks)
            return hit
        hit = pc.match_prefix(token_ids, g.config_sig, min_blocks=min_blocks)
        if hit is None and allow_nvme_refresh and self._refresh_group_nvme_miss_if_needed(g, token_ids):
            hit = pc.match_prefix(token_ids, g.config_sig, min_blocks=min_blocks)
        return hit

    # ------------------------------------------------------------------ recurrent exact-boundary matching
    def _recurrent_exact_boundaries(
        self,
        g: _KVGroupState,
        token_ids: Sequence[int],
    ) -> dict[int, tuple[str, CacheTier]]:
        """`{L: (key, tier)}` for every boundary `L` of `token_ids` holding a recurrent snapshot saved at EXACTLY `L`.

        Only exact terminal-hash lookups are used: a snapshot saved at `N` tokens is never reported for
        any `L != N` (recurrent state is a running summary, not a reusable prefix).
        """
        pc = g.prefix_cache
        geom = g.recurrent
        if pc is None or geom is None:
            return {}
        hashes = chain_block_hashes(token_ids, g.block_size, g.namespace)
        if not hashes:
            return {}
        step = geom.boundary_step(g.block_size)
        cand: dict[int, str] = {}
        for i, h in enumerate(hashes):
            L = (i + 1) * g.block_size
            if L % step == 0:
                cand[L] = h
        found = pc.lookup_exact_keys(list(cand.values()))
        return {L: (h, found[h]) for L, h in cand.items() if h in found}

    def _exact_hybrid_hit_at(
        self,
        searchable: Sequence[int],
        L: int,
        min_tokens: int,
        rec_hits: dict[int, dict[int, tuple[str, CacheTier]]] | None = None,
    ) -> tuple[list[str], list[CacheTier]] | None:
        """Validate a hit of EXACTLY `L` tokens across every attention AND every recurrent group.

        Attention groups (Full + SWA) must cover exactly `L` (SWA windows re-validated at `L`); every
        recurrent group must hold a lossless snapshot saved at exactly `L`.
        """
        if L <= 0 or L > len(searchable) or L % self._block_alignment != 0:
            return None
        keys: list[str] = [""] * self._num_groups
        tiers: list[CacheTier] = ["ram"] * self._num_groups
        sub = searchable[:L]
        for g in self._groups:
            if not g.is_cacheable:
                continue
            gi = g.group_idx
            if g.kind == "mamba":
                hits = rec_hits.get(gi) if rec_hits is not None else None
                if hits is None:
                    hits = self._recurrent_exact_boundaries(g, sub)
                    # Terminal hash of `sub` is exactly the `L`-token boundary key: probe it on a miss.
                    if L not in hits and self._refresh_group_nvme_miss_if_needed(g, sub):
                        hits = self._recurrent_exact_boundaries(g, sub)
                entry = hits.get(L)
                if entry is None:
                    return None
                keys[gi], tiers[gi] = entry
            else:
                g_min_blks = max(1, min_tokens // g.block_size)
                h = self._match_group_prefix(g, sub, min_blocks=g_min_blks, allow_nvme_refresh=False)
                # A shorter in-memory hit (e.g. an earlier turn) must not mask a peer's newer, deeper NVMe save.
                if (h is None or h[0] < L) and self._refresh_group_nvme_miss_if_needed(g, sub):
                    h = self._match_group_prefix(g, sub, min_blocks=g_min_blks, allow_nvme_refresh=False)
                if h is None or h[0] != L:
                    return None
                keys[gi], tiers[gi] = h[1], h[2]
        return keys, tiers

    def _aggregate_tier(self, tiers_by_group: Sequence[CacheTier]) -> CacheTier:
        """`"nvme"` if any active group's part of a hit comes from NVMe, else `"ram"`."""
        return "nvme" if any(
            t == "nvme" for g, t in zip(self._groups, tiers_by_group) if g.is_cacheable
        ) else "ram"

    def _match_recurrent_hybrid(
        self,
        req_id: str,
        prompt_ids: list[int],
        searchable: Sequence[int],
        num_computed_tokens: int,
        min_blocks: int,
    ) -> tuple[int, bool]:
        """Deepest `L` with valid attention KV AND exact recurrent snapshots in every recurrent group.

        TP > 1 note: the scheduler only sees rank 0's NVMe shard (same as attention groups). Each worker rank
        saves and loads its own recurrent shard (`tp_rank` is part of the group signature/namespace); if a
        non-zero rank lacks the snapshot at load time, its load fails loudly (sync HMA raises pre-forward,
        async reports a failed receive and vLLM recomputes) rather than restoring a mismatched state.
        `cache_mode="ram"` with `tp_size > 1` is rejected at init.
        """
        align = self._block_alignment
        min_tokens = min_blocks * align
        limit = (len(searchable) // align) * align
        if limit < min_tokens or limit <= num_computed_tokens:
            return 0, False
        sub = searchable[:limit]
        rec_hits: dict[int, dict[int, tuple[str, CacheTier]]] = {}
        cands: set[int] | None = None
        for g in self._groups:
            if g.kind != "mamba" or g.num_layers == 0:
                continue
            assert g.recurrent is not None
            hits = self._recurrent_exact_boundaries(g, sub)
            step = g.recurrent.boundary_step(g.block_size)
            floor = max(int(num_computed_tokens), min_tokens - 1, max(hits, default=0))
            deeper = [L for L in range((limit // step) * step, floor, -step) if L > 0]
            if deeper:
                # No exact hit at the deepest capturable boundary: a peer process (multi-turn Turn N-1) may
                # have committed a deeper checkpoint than the one(s) already indexed here. Probe them.
                # deliberate: probe at most the deepest _NVME_PROBE_MAX boundaries; the dir-mtime rescan
                # covers the rest unless the filesystem's mtime granularity hides the write.
                hashes = chain_block_hashes(sub, g.block_size, g.namespace)
                probe = [hashes[L // g.block_size - 1] for L in deeper[:_NVME_PROBE_MAX]]
                if self._refresh_group_nvme_miss_if_needed(g, sub, probe_hashes=probe):
                    hits = self._recurrent_exact_boundaries(g, sub)
            rec_hits[g.group_idx] = hits
            cands = set(hits) if cands is None else (cands & set(hits))
            if not cands:
                return 0, False
        if not cands:
            return 0, False
        for L in sorted(cands, reverse=True):
            if L < min_tokens or L <= num_computed_tokens:
                break
            res = self._exact_hybrid_hit_at(searchable, L, min_tokens, rec_hits)
            if res is None:
                continue
            keys, tiers = res
            primary_key = next((keys[g.group_idx] for g in self._groups if g.is_paged_kv and keys[g.group_idx]), "")
            agg_tier = self._aggregate_tier(tiers)
            is_async = bool(self.oasis_cfg.async_load)
            self._matched_hints[req_id] = _PendingSchedulerLoad(
                req_id=req_id,
                cache_key=primary_key,
                matched_tokens=L,
                num_computed_tokens=int(num_computed_tokens),
                tier=agg_tier,
                is_async=is_async,
                token_ids=list(prompt_ids[:L]),
                cache_keys_by_group=keys,
                tiers_by_group=tiers,
                recurrent_exact_tokens=L,
            )
            return L - int(num_computed_tokens), is_async
        return 0, False

    # ------------------------------------------------------------------ Scheduler-side API
    @staticmethod
    def _is_cacheable_request(request: Any) -> bool:
        """Fail closed for requests whose KV depends on LoRA adapters, multimodal inputs, embeds, or cache salts."""
        if getattr(request, "lora_request", None) is not None:
            return False
        if getattr(request, "cache_salt", None):
            return False
        if getattr(request, "prompt_embeds", None) is not None:
            return False
        for attr in ("mm_features", "mm_inputs", "mm_hashes", "mm_positions", "multi_modal_data", "mm_kwargs"):
            val = getattr(request, attr, None)
            if val is not None and (not isinstance(val, (list, tuple, dict, set)) or len(val) > 0):
                return False
        return True

    def get_num_new_matched_tokens(
        self,
        request: Any,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Return `(num_new_matched_tokens, load_kv_async)` beyond `num_computed_tokens`.

        Side-effect free with respect to cache eviction; leaves the final token uncached so
        vLLM always runs at least one token forward to emit logits.
        """
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        if req_id and req_id in self._scheduler_failed_recv_reqs:
            return 0, False
        if not self._is_cacheable_request(request):
            if req_id:
                self._uncacheable_reqs.add(req_id)
            return 0, False

        pp_hma_read = (
            self._is_hma
            and self._pp_size > 1
            and self.cache_mode != "off"
            and self._base_nvme_dir is not None
        )
        if (not self._caches_enabled() and not pp_hma_read) or not self._can_read:
            return 0, False

        prompt_ids = list(getattr(request, "prompt_token_ids", None) or ())
        if len(prompt_ids) <= 1:
            return 0, False
        searchable = prompt_ids[:-1]
        min_blocks = self.oasis_cfg.prefix_cache_min_blocks

        if not self._is_hma:
            if len(searchable) < min_blocks * self._block_size:
                return 0, False
            hit = self._match_group_prefix(self._groups[0], searchable, min_blocks=min_blocks)
            if hit is None:
                return 0, False
            matched_tokens, cache_key, tier = hit
            if matched_tokens <= int(num_computed_tokens):
                return 0, False

            is_async = bool(self.oasis_cfg.async_load)
            self._matched_hints[req_id] = _PendingSchedulerLoad(
                req_id=req_id,
                cache_key=cache_key,
                matched_tokens=matched_tokens,
                num_computed_tokens=int(num_computed_tokens),
                tier=tier,
                is_async=is_async,
                token_ids=list(prompt_ids[:matched_tokens]),
                cache_keys_by_group=[cache_key],
                tiers_by_group=[tier],
            )
            return matched_tokens - int(num_computed_tokens), is_async

        if self._has_recurrent:
            return self._match_recurrent_hybrid(req_id, prompt_ids, searchable, int(num_computed_tokens), min_blocks)

        # Multi-group HMA: atomic agreement across ALL active groups (and ALL owning PP stages
        # when pp_size > 1) aligned to lcm(block_sizes).
        if self._pp_size > 1:
            stage_groups = self._discover_pp_matching_groups()
            if stage_groups is None:
                return 0, False
        else:
            active_groups = [g for g in self._groups if g.is_cacheable]
            if not active_groups:
                return 0, False
            stage_groups = [(self._pp_rank, g) for g in active_groups]

        align = self._block_alignment
        min_tokens = min_blocks * align
        limit = (len(searchable) // align) * align
        if limit < min_tokens or limit <= int(num_computed_tokens):
            return 0, False

        agreed_stage_hits: list[tuple[int, _KVGroupState, tuple[int, str, CacheTier]]] | None = None
        while limit >= min_tokens and limit > int(num_computed_tokens):
            sub_toks = searchable[:limit]
            cur_stage_hits: list[tuple[int, _KVGroupState, tuple[int, str, CacheTier]]] = []
            min_matched = limit
            for pp_r, g in stage_groups:
                g_min_blks = max(1, min_tokens // g.block_size)
                h = self._match_group_prefix(g, sub_toks, min_blocks=g_min_blks)
                if h is None:
                    return 0, False
                cur_stage_hits.append((pp_r, g, h))
                if h[0] < min_matched:
                    min_matched = h[0]
            aligned_matched = (min_matched // align) * align
            if aligned_matched < min_tokens or aligned_matched <= int(num_computed_tokens):
                return 0, False
            if all(h[0] == aligned_matched for _, _, h in cur_stage_hits):
                agreed_stage_hits = cur_stage_hits
                break
            # Shrink candidate length and re-validate all groups (crucial for SWA window checks).
            limit = aligned_matched

        if agreed_stage_hits is None:
            return 0, False

        matched_tokens = agreed_stage_hits[0][2][0]
        keys_by_group: list[str] = [""] * self._num_groups
        tiers_by_group: list[CacheTier] = ["ram"] * self._num_groups
        for pp_r, g, h in agreed_stage_hits:
            gi = g.group_idx
            if keys_by_group[gi] == "" or pp_r == 0:
                keys_by_group[gi] = h[1]
            if h[2] == "nvme":
                tiers_by_group[gi] = "nvme"
        agg_tier: CacheTier = "nvme" if any(h[2] == "nvme" for _, _, h in agreed_stage_hits) else "ram"
        primary_key = next((k for k in keys_by_group if k), "")
        is_async = bool(self.oasis_cfg.async_load)
        self._matched_hints[req_id] = _PendingSchedulerLoad(
            req_id=req_id,
            cache_key=primary_key,
            matched_tokens=matched_tokens,
            num_computed_tokens=int(num_computed_tokens),
            tier=agg_tier,
            is_async=is_async,
            token_ids=list(prompt_ids[:matched_tokens]),
            cache_keys_by_group=keys_by_group,
            tiers_by_group=tiers_by_group,
        )
        return matched_tokens - int(num_computed_tokens), is_async

    def get_external_cache_hit_sources(
        self,
        request: Any,
        num_external_tokens: int,
    ) -> dict[Any, int]:
        if num_external_tokens <= 0:
            return {}
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        info = self._last_hit_sources.get(req_id)
        tier = info[0] if info is not None else "ram"
        if _CacheHitSource is not None:
            src = _CacheHitSource.DISK if tier == "nvme" else _CacheHitSource.HOST
            return {src: int(num_external_tokens)}
        return {tier: int(num_external_tokens)}

    def _get_authoritative_blocks_by_group(self, req_id: str) -> list[list[int]] | None:
        """Fetch the current authoritative full block table for `req_id` (preserving SWA null_block=0 evictions).

        Prefers `self._kv_cache_manager.get_blocks(req_id)` when attached by vLLM V1, falling back to
        the latest full block table snapshot passed to `update_state_after_alloc()`.
        """
        kcm = getattr(self, "_kv_cache_manager", None)
        if kcm is not None and callable(getattr(kcm, "get_blocks", None)):
            try:
                live_blocks = kcm.get_blocks(req_id)
                if live_blocks is not None:
                    norm = _normalize_block_ids_by_group(live_blocks, expected_groups=self._num_groups)
                    if any(norm):
                        self._latest_alloc_blocks.pop(req_id, None)
                        return norm
            except Exception:
                pass
        return self._latest_alloc_blocks.pop(req_id, None)

    def _authoritative_recurrent_block_objs(self, req_id: str, group_idx: int) -> list[Any] | None:
        """Position-indexed vLLM `KVCacheBlock`s of `req_id` in recurrent group `group_idx`, or `None`.

        Sources (vLLM 0.34 scheduler, bound via `bind_kv_cache_manager`): `get_blocks(req_id).blocks[g]`,
        else `coordinator.single_type_managers[g].req_to_blocks[req_id]`. Returns `None` unless every block
        exposes `block_id` and `block_hash_num_tokens` (the exact token count a hashed align-mode block's
        state covers), so callers fall back to the conservative prompt-end rule.
        """
        kcm = getattr(self, "_kv_cache_manager", None)
        if kcm is None:
            return None
        seq: Any = None
        get_blocks = getattr(kcm, "get_blocks", None)
        if callable(get_blocks):
            try:
                kv_blocks = get_blocks(req_id)
            except (KeyError, AttributeError, TypeError) as exc:
                logger.debug("OasisKVConnector: kv_cache_manager.get_blocks(%r) failed: %s", req_id, exc)
                kv_blocks = None
            per_group = getattr(kv_blocks, "blocks", None)
            if isinstance(per_group, (list, tuple)) and len(per_group) == self._num_groups:
                seq = per_group[group_idx]
        if seq is None:
            managers = getattr(getattr(kcm, "coordinator", None), "single_type_managers", None)
            if isinstance(managers, (list, tuple)) and len(managers) == self._num_groups:
                req_to_blocks = getattr(managers[group_idx], "req_to_blocks", None)
                if isinstance(req_to_blocks, Mapping):
                    seq = req_to_blocks.get(req_id)
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)) or len(seq) == 0:
            return None
        objs = list(seq)
        if not all(hasattr(b, "block_id") and hasattr(b, "block_hash_num_tokens") for b in objs):
            return None
        return objs

    def update_state_after_alloc(
        self,
        request: Any,
        blocks: Any,
        num_external_tokens: int,
    ) -> None:
        """Record allocated block IDs for a request scheduled to load or save via `OasisPrefixCache`."""
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        if not self._is_cacheable_request(request):
            if req_id:
                self._uncacheable_reqs.add(req_id)
            self._matched_hints.pop(req_id, None)
            self._latest_alloc_blocks.pop(req_id, None)
            return

        # Always capture the authoritative full block table (even when num_external_tokens == 0) so
        # chunked HMA SWA requests preserve evicted `null_block == 0` slots instead of stale recycled pages.
        block_ids_by_group: list[list[int]] | None = None
        if blocks is not None:
            block_ids_by_group = _normalize_block_ids_by_group(blocks, expected_groups=self._num_groups)
            if req_id and any(block_ids_by_group):
                self._latest_alloc_blocks[req_id] = [list(b) for b in block_ids_by_group]

        hint = self._matched_hints.pop(req_id, None)
        if int(num_external_tokens) <= 0 or hint is None:
            return
        if block_ids_by_group is None:
            block_ids_by_group = [[] for _ in range(self._num_groups)]
        total_matched = hint.num_computed_tokens + int(num_external_tokens)
        if self._has_recurrent and total_matched != hint.recurrent_exact_tokens:
            # Recurrent state exists only at its exact saved boundary: re-validate every group at the new
            # length (vLLM granted fewer external tokens than matched), or fail the load closed.
            prompt_ids = list(getattr(request, "prompt_token_ids", None) or ())
            res = self._exact_hybrid_hit_at(prompt_ids[:-1], total_matched, self._block_alignment)
            if res is None:
                hint.failed = True
            else:
                hint.cache_keys_by_group, hint.tiers_by_group = res
                hint.tier = self._aggregate_tier(hint.tiers_by_group)
                hint.cache_key = next(
                    (res[0][g.group_idx] for g in self._groups if g.is_paged_kv and res[0][g.group_idx]),
                    hint.cache_key,
                )
                hint.recurrent_exact_tokens = total_matched
                hint.token_ids = prompt_ids[:total_matched]
        hint.matched_tokens = total_matched
        hint.block_ids_by_group = block_ids_by_group
        hint.block_ids = list(block_ids_by_group[0])
        if len(hint.token_ids) < total_matched:
            prompt_ids = list(getattr(request, "prompt_token_ids", None) or ())
            hint.token_ids = prompt_ids[:total_matched]
        self._pending_loads[req_id] = hint
        if hint.is_async and req_id:
            self._outstanding_async_recv_reqs.add(req_id)
        self._last_hit_sources[req_id] = (hint.tier, int(num_external_tokens))

    def _build_load_meta(
        self,
        pending: _PendingSchedulerLoad,
        full_block_ids_by_group: list[list[int]] | None = None,
        *,
        sched_toks: int = 0,
    ) -> OasisLoadReqMeta:
        """Build an `OasisLoadReqMeta`, emitting `failed=True` instead of silently dropping on mismatch (H3)."""
        if not self._is_hma:
            B = self._block_size
            matched_blocks = pending.matched_tokens // B
            start_blk = pending.num_computed_tokens // B
            need_new_blks = matched_blocks - start_blk
            full_blks = full_block_ids_by_group[0] if full_block_ids_by_group else []

            if need_new_blks <= 0:
                return OasisLoadReqMeta(
                    req_id=pending.req_id,
                    cache_key=pending.cache_key,
                    matched_tokens=0,
                    matched_blocks=matched_blocks,
                    block_ids=[],
                    tier=pending.tier,
                    start_block_idx=start_blk,
                    is_async=pending.is_async,
                    token_ids=list(pending.token_ids),
                    failed=True,
                )

            if len(full_blks) >= matched_blocks:
                load_blks = list(full_blks[start_blk:matched_blocks])
            elif len(pending.block_ids) >= matched_blocks:
                load_blks = list(pending.block_ids[start_blk:matched_blocks])
            elif len(pending.block_ids) >= need_new_blks:
                load_blks = list(pending.block_ids[:need_new_blks])
            else:
                err_blks = list(pending.block_ids) if pending.block_ids else list(full_blks)
                return OasisLoadReqMeta(
                    req_id=pending.req_id,
                    cache_key=pending.cache_key,
                    matched_tokens=matched_blocks * B,
                    matched_blocks=matched_blocks,
                    block_ids=err_blks,
                    tier=pending.tier,
                    start_block_idx=start_blk,
                    is_async=pending.is_async,
                    token_ids=list(pending.token_ids),
                    failed=True,
                )

            return OasisLoadReqMeta(
                req_id=pending.req_id,
                cache_key=pending.cache_key,
                matched_tokens=matched_blocks * B,
                matched_blocks=matched_blocks,
                block_ids=load_blks,
                tier=pending.tier,
                start_block_idx=start_blk,
                is_async=pending.is_async,
                token_ids=list(pending.token_ids),
                failed=False,
            )

        # Multi-group HMA load metadata construction.
        matched_blocks_by_group: list[int] = []
        start_blk_by_group: list[int] = []
        load_blks_by_group: list[list[int]] = []

        failed = bool(pending.failed)

        for g_idx, g in enumerate(self._groups):
            full_g = full_block_ids_by_group[g_idx] if full_block_ids_by_group else []
            pend_g = pending.block_ids_by_group[g_idx] if g_idx < len(pending.block_ids_by_group) else []
            if g.kind == "scratch":
                # CircularBufferManager scratch ring holds 0 prefix state across block boundaries.
                matched_blocks_by_group.append(0)
                start_blk_by_group.append(0)
                load_blks_by_group.append([])
                continue
            if g.kind == "mamba":
                # Exact recurrent state at `matched_tokens` goes into the checkpoint block `idx` (none: slot 0;
                # align: `matched_tokens // mamba_block_size - 1`). For sync align-mode loads that also run
                # `sched_toks > 0` in the same step, vLLM's worker copies `idx -> run_idx` BEFORE calling
                # `start_load_kv` and reads initial states from `run_idx = (matched_tokens + sched_toks - 1) //
                # mamba_block_size`; mirror into `run_idx` too so forward sees the restored state rather than
                # the stale pre-load copy.
                assert g.recurrent is not None
                matched_blocks_by_group.append(pending.matched_tokens // g.block_size)
                start_blk_by_group.append(0)
                if g.num_layers == 0:
                    load_blks_by_group.append([])
                    continue
                idx = g.recurrent.state_block_index(pending.matched_tokens)
                tbl = full_g if (idx is not None and len(full_g) > idx) else pend_g
                target = int(tbl[idx]) if (idx is not None and len(tbl) > idx) else 0
                if target == 0 or pending.matched_tokens != pending.recurrent_exact_tokens:
                    failed = True
                    load_blks_by_group.append([])
                else:
                    targets = [target]
                    if (
                        g.recurrent.mamba_cache_mode == "align"
                        and not pending.is_async
                        and sched_toks > 0
                    ):
                        run_idx = (pending.matched_tokens + int(sched_toks) - 1) // g.recurrent.mamba_block_size
                        if run_idx != idx and 0 <= run_idx < len(tbl):
                            run_target = int(tbl[run_idx])
                            if run_target != 0 and run_target != target:
                                targets.append(run_target)
                    load_blks_by_group.append(targets)
                continue
            B_g = g.block_size
            mb_g = pending.matched_tokens // B_g
            sb_g = pending.num_computed_tokens // B_g
            need_g = mb_g - sb_g
            matched_blocks_by_group.append(mb_g)
            start_blk_by_group.append(sb_g)

            if not g.is_cacheable:
                # PP empty group on this stage: preserve slot with whatever blocks were supplied.
                load_blks_by_group.append(list(full_g[sb_g:mb_g]) if len(full_g) >= mb_g else list(pend_g[: max(0, need_g)]))
                continue
            if need_g <= 0:
                failed = True
                load_blks_by_group.append([])
            elif len(full_g) >= mb_g:
                load_blks_by_group.append(list(full_g[sb_g:mb_g]))
            elif len(pend_g) >= mb_g:
                load_blks_by_group.append(list(pend_g[sb_g:mb_g]))
            elif len(pend_g) >= need_g:
                load_blks_by_group.append(list(pend_g[:need_g]))
            else:
                failed = True
                load_blks_by_group.append(list(pend_g) if pend_g else list(full_g))

        aligned_tokens = (pending.matched_tokens // self._block_alignment) * self._block_alignment
        has_bad_paged_range = any(
            g.is_paged_kv and g.is_cacheable and matched_blocks_by_group[g.group_idx] <= start_blk_by_group[g.group_idx]
            for g in self._groups
        )
        primary_g_idx = next(
            (g.group_idx for g in self._groups if g.is_paged_kv and g.is_cacheable),
            0,
        )
        return OasisLoadReqMeta(
            req_id=pending.req_id,
            cache_key=pending.cache_key,
            matched_tokens=0 if (failed and has_bad_paged_range) else aligned_tokens,
            matched_blocks=matched_blocks_by_group[primary_g_idx],
            block_ids=list(load_blks_by_group[primary_g_idx]),
            tier=pending.tier,
            start_block_idx=start_blk_by_group[primary_g_idx],
            is_async=pending.is_async,
            token_ids=list(pending.token_ids),
            failed=failed,
            cache_keys_by_group=list(pending.cache_keys_by_group),
            matched_blocks_by_group=matched_blocks_by_group,
            start_block_idx_by_group=start_blk_by_group,
            block_ids_by_group=load_blks_by_group,
            tiers_by_group=list(pending.tiers_by_group),
        )

    def build_connector_meta(self, scheduler_output: Any) -> OasisKVConnectorMetadata:
        """Build per-step load & save metadata for workers and clear per-step scheduler staging."""
        meta = OasisKVConnectorMetadata()
        min_blocks = self.oasis_cfg.prefix_cache_min_blocks
        num_sched_map: dict[str, int] = dict(getattr(scheduler_output, "num_scheduled_tokens", None) or {})

        new_reqs = list(getattr(scheduler_output, "scheduled_new_reqs", None) or ())
        new_req_ids = {
            str(getattr(r, "req_id", getattr(r, "request_id", "")))
            for r in new_reqs
        }
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        cached_req_ids: set[str] = set()
        if cached is not None:
            if hasattr(cached, "req_ids"):
                cached_req_ids = {str(rid) for rid in (getattr(cached, "req_ids", None) or ())}
            elif isinstance(cached, Sequence):
                cached_req_ids = {
                    str(getattr(item, "req_id", getattr(item, "request_id", "")))
                    for item in cached
                }

        # 0. Discard staged recurrent snapshots for requests preempted on this step (upstream vLLM
        #    reports them via `preempted_req_ids` and resends resumed requests via `scheduled_new_reqs`).
        preempted_ids = {
            str(pre_id) for pre_id in (getattr(scheduler_output, "preempted_req_ids", None) or ())
        }
        for pre_id in preempted_ids:
            self._discard_staged_recurrent(pre_id)
            self._matched_hints.pop(pre_id, None)
            if pre_id not in new_req_ids:
                self._pending_loads.pop(pre_id, None)
                self._latest_alloc_blocks.pop(pre_id, None)

        # 1. Process newly scheduled requests (may carry load, save, or both).
        for new_req in new_reqs:
            req_id = str(getattr(new_req, "req_id", getattr(new_req, "request_id", "")))
            # Always discard any prior staged recurrent checkpoint for this req_id (e.g. preempted
            # and resent via scheduled_new_reqs without preempted_req_ids, or req_id reuse).
            self._discard_staged_recurrent(req_id)
            if req_id in self._uncacheable_reqs or not self._is_cacheable_request(new_req):
                self._uncacheable_reqs.add(req_id)
                self._pending_loads.pop(req_id, None)
                self._tracked_reqs.pop(req_id, None)
                continue
            token_ids = list(getattr(new_req, "prompt_token_ids", None) or ())
            raw_new_blks = getattr(new_req, "block_ids", None)
            block_ids_by_group = _normalize_block_ids_by_group(
                raw_new_blks, expected_groups=self._num_groups
            )
            auth_blks = self._get_authoritative_blocks_by_group(req_id)
            if auth_blks is not None:
                block_ids_by_group = auth_blks
            num_computed = int(getattr(new_req, "num_computed_tokens", 0) or 0)
            sched_toks = int(num_sched_map.get(req_id, max(0, len(token_ids) - num_computed)))

            pending = self._pending_loads.pop(req_id, None)
            loaded_blocks = 0
            loaded_tokens = 0
            if pending is not None and pending.matched_tokens > 0:
                if not pending.token_ids and token_ids:
                    pending.token_ids = list(token_ids[: pending.matched_tokens])
                load_meta = self._build_load_meta(
                    pending, full_block_ids_by_group=block_ids_by_group, sched_toks=sched_toks
                )
                meta.loads.append(load_meta)
                if not load_meta.failed:
                    loaded_blocks = load_meta.matched_blocks
                    loaded_tokens = load_meta.matched_tokens

            tracked = _TrackedRequest(
                req_id=req_id,
                token_ids=token_ids,
                block_ids=list(block_ids_by_group[0]),
                num_computed_tokens=num_computed + sched_toks,
                saved_blocks=loaded_blocks,
                block_ids_by_group=[list(b) for b in block_ids_by_group],
                saved_tokens=loaded_tokens,
                step_start_tokens=num_computed,
            )
            self._tracked_reqs[req_id] = tracked
            self._maybe_enqueue_save(meta, tracked, min_blocks, scheduler_output=scheduler_output)

        # 2. Process cached/continuing requests (chunked prefill completion + preemption resume).
        if cached is not None:
            self._process_cached_reqs(
                meta, cached, num_sched_map, min_blocks, scheduler_output=scheduler_output
            )

        # 3. Clean up finished request bookkeeping (and suppress same-step staging for finished requests).
        finished_ids = {str(fin_id) for fin_id in (getattr(scheduler_output, "finished_req_ids", None) or ())}
        if finished_ids:
            if meta.recurrent_stages:
                meta.recurrent_stages = [
                    sm for sm in meta.recurrent_stages if sm.req_id not in finished_ids
                ]
            for fin_id in finished_ids:
                self._cleanup_request_state(fin_id)

        # 4. Drain any pending async loads not in scheduled_new_reqs (no-forward async load steps).
        # Never silently drop (H3): emit failed=True if block allocation was incomplete.
        for _req_id, pending in list(self._pending_loads.items()):
            meta.loads.append(self._build_load_meta(pending, full_block_ids_by_group=None))
        self._pending_loads.clear()

        # 5. Broadcast worker-side discards for preempted / finished / superseded staged checkpoints.
        if self._pending_discard_staged_reqs:
            meta.discard_staged_recurrent_req_ids = sorted(self._pending_discard_staged_reqs)
            self._pending_discard_staged_reqs.clear()
        return meta

    def _discard_staged_recurrent(self, req_id: str) -> None:
        had_staged = req_id in self._staged_recurrent_req_ids
        tracked = self._tracked_reqs.get(req_id)
        if tracked is not None and getattr(tracked, "staged_recurrent_boundary", None) is not None:
            tracked.staged_recurrent_boundary = None
            had_staged = True
        self._staged_recurrent_req_ids.discard(req_id)
        if had_staged:
            self._pending_discard_staged_reqs.add(req_id)

    def _update_tracked_blocks(
        self,
        tracked: _TrackedRequest,
        new_blocks_raw: Any,
        *,
        is_resumed: bool,
        new_num_computed_tokens: int,
    ) -> None:
        # Prefer the current authoritative full block table (from kv_cache_manager or
        # update_state_after_alloc) so evicted SWA blocks stay 0 (null_block) instead of
        # retaining stale recycled physical page IDs from earlier chunks.
        auth_blks = self._get_authoritative_blocks_by_group(tracked.req_id)
        if auth_blks is not None:
            tracked.block_ids_by_group = [list(b) for b in auth_blks]
            tracked.block_ids = list(auth_blks[0])
            if is_resumed:
                tracked.saved_blocks = 0
                tracked.saved_tokens = 0
                self._discard_staged_recurrent(tracked.req_id)
            return

        if new_blocks_raw is not None:
            norm_by_group = _normalize_block_ids_by_group(new_blocks_raw, expected_groups=self._num_groups)
            if is_resumed:
                # H2: preemption freed prior blocks; REPLACE with the new block table!
                tracked.block_ids_by_group = [list(b) for b in norm_by_group]
                tracked.block_ids = list(norm_by_group[0])
                tracked.saved_blocks = 0
                tracked.saved_tokens = 0
                self._discard_staged_recurrent(tracked.req_id)
            else:
                for g_idx in range(self._num_groups):
                    tracked.block_ids_by_group[g_idx].extend(norm_by_group[g_idx])
                tracked.block_ids = tracked.block_ids_by_group[0]
        elif is_resumed:
            tracked.block_ids_by_group = [[] for _ in range(self._num_groups)]
            tracked.block_ids = []
            tracked.saved_blocks = 0
            tracked.saved_tokens = 0
            self._discard_staged_recurrent(tracked.req_id)

        # Defense-in-depth for delta-only chunked HMA SWA updates: even when `new_block_ids` is
        # None or empty (e.g. a 63+1 token final chunk that allocates no new page), earlier-chunk
        # SWA blocks outside the current sliding window may already have been freed/recycled by
        # SlidingWindowManager -> mark them null (0).
        if self._is_hma and not is_resumed:
            aligned_end = (int(new_num_computed_tokens) // self._block_alignment) * self._block_alignment
            for g in self._groups:
                if g.kind == "swa" and g.sliding_window is not None:
                    req_start = _swa_required_start_block(
                        max(aligned_end, int(new_num_computed_tokens)),
                        g.sliding_window,
                        g.block_size,
                        g.extra_retained_tokens,
                    )
                    blks_g = tracked.block_ids_by_group[g.group_idx]
                    for idx in range(min(req_start, len(blks_g))):
                        blks_g[idx] = 0
                elif g.kind == "mamba" and g.recurrent is not None and g.recurrent.mamba_cache_mode == "align":
                    # Delta-only fallback: vLLM nulls (and may recycle) align-mode state blocks behind the
                    # resident tail via remove_skipped_blocks. Conservatively trust only the last two.
                    resident_from = max(0, -(-int(new_num_computed_tokens) // g.recurrent.mamba_block_size) - 2)
                    blks_g = tracked.block_ids_by_group[g.group_idx]
                    for idx in range(min(resident_from, len(blks_g))):
                        blks_g[idx] = 0
            tracked.block_ids = tracked.block_ids_by_group[0]

    def _process_cached_reqs(
        self,
        meta: OasisKVConnectorMetadata,
        cached: Any,
        num_sched_map: dict[str, int],
        min_blocks: int,
        *,
        scheduler_output: Any = None,
    ) -> None:
        # Handle both vLLM V1 CachedRequestData (parallel lists) and list-of-objects test fixtures.
        if hasattr(cached, "req_ids"):
            req_ids = list(getattr(cached, "req_ids", None) or ())
            new_blocks_list = list(getattr(cached, "new_block_ids", None) or ())
            num_computed_list = list(getattr(cached, "num_computed_tokens", None) or ())
            resumed_flags = getattr(cached, "resumed_from_preemption", None)
            resumed_id_set = set(str(x) for x in (getattr(cached, "resumed_req_ids", None) or ()))

            for i, raw_id in enumerate(req_ids):
                req_id = str(raw_id)
                tracked = self._tracked_reqs.get(req_id)
                if tracked is None:
                    continue
                is_resumed = (req_id in resumed_id_set) or (
                    resumed_flags is not None and i < len(resumed_flags) and bool(resumed_flags[i])
                )
                base_comp = int(num_computed_list[i]) if i < len(num_computed_list) else tracked.num_computed_tokens
                new_comp = base_comp + int(num_sched_map.get(req_id, 0))
                raw_nb = new_blocks_list[i] if i < len(new_blocks_list) else None
                self._update_tracked_blocks(
                    tracked, raw_nb, is_resumed=is_resumed, new_num_computed_tokens=new_comp
                )
                tracked.step_start_tokens = base_comp
                tracked.num_computed_tokens = new_comp
                self._maybe_enqueue_save(meta, tracked, min_blocks, scheduler_output=scheduler_output)
        elif isinstance(cached, Sequence):
            for item in cached:
                req_id = str(getattr(item, "req_id", getattr(item, "request_id", "")))
                tracked = self._tracked_reqs.get(req_id)
                if tracked is None:
                    continue
                is_resumed = bool(getattr(item, "resumed_from_preemption", False))
                base_comp = int(getattr(item, "num_computed_tokens", tracked.num_computed_tokens))
                new_comp = base_comp + int(num_sched_map.get(req_id, 0))
                raw_nb = getattr(item, "new_block_ids", None)
                self._update_tracked_blocks(
                    tracked, raw_nb, is_resumed=is_resumed, new_num_computed_tokens=new_comp
                )
                tracked.step_start_tokens = base_comp
                tracked.num_computed_tokens = new_comp
                self._maybe_enqueue_save(meta, tracked, min_blocks, scheduler_output=scheduler_output)

    def _maybe_enqueue_save(
        self,
        meta: OasisKVConnectorMetadata,
        tracked: _TrackedRequest,
        min_blocks: int,
        *,
        scheduler_output: Any = None,
    ) -> None:
        pp_hma_write = (
            self._is_hma
            and self._pp_size > 1
            and self.cache_mode != "off"
            and self._base_nvme_dir is not None
        )
        if (not self._caches_enabled() and not pp_hma_write) or not self._can_write:
            return
        prompt_len = len(tracked.token_ids)
        computed_prompt = min(tracked.num_computed_tokens, prompt_len)
        # MEDIUM-2: save once when prompt prefill completes (avoids O(chunks^2) re-saves during chunked prefill).
        # On intermediate chunks of recurrent hybrids, still stage any detached `mamba_prefill_checkpoints`
        # into worker-owned CPU memory during this same step so they are not lost when the final chunk
        # crosses no block boundary (with zero unowned GPU block retention across steps).
        if computed_prompt < prompt_len:
            self._maybe_enqueue_recurrent_stage(
                meta, tracked, min_blocks, scheduler_output=scheduler_output
            )
            return

        # HIGH-1: in multi-process TP/PP or separate scheduler/worker processes, mixed mode must
        # write-through to NVMe so the scheduler process can discover worker-saved prefixes.
        force_write_through = self.cache_mode == "mixed" and (
            self._world_size > 1 or not self._share_process_cache
        )

        if not self._is_hma:
            B = self._block_size
            aligned_blocks = min(computed_prompt // B, len(tracked.block_ids))
            if aligned_blocks < min_blocks or aligned_blocks <= tracked.saved_blocks:
                return
            aligned_tokens = aligned_blocks * B
            assert self.prefix_cache is not None
            hit = self.prefix_cache.match_prefix(
                tracked.token_ids[:aligned_tokens],
                self._config_sig,
                min_blocks=min_blocks,
            )
            if hit is not None and hit[0] >= aligned_tokens:
                tracked.saved_blocks = aligned_blocks
                tracked.saved_tokens = aligned_tokens
                return
            meta.saves.append(
                OasisSaveReqMeta(
                    req_id=tracked.req_id,
                    token_ids=list(tracked.token_ids[:aligned_tokens]),
                    block_ids=list(tracked.block_ids[:aligned_blocks]),
                    num_blocks_to_save=aligned_blocks,
                    persist_nvme=bool(self.oasis_cfg.persist_nvme) or force_write_through,
                )
            )
            tracked.saved_blocks = aligned_blocks
            tracked.saved_tokens = aligned_tokens
            return

        # Multi-group HMA save check (recurrent & scratch groups never constrain paged block coverage).
        attn_all = [g for g in self._groups if g.is_paged_kv]
        check_groups = list(attn_all) if self._pp_size > 1 else [g for g in attn_all if g.is_cacheable]
        if not check_groups:
            return
        align = self._block_alignment
        min_tokens = min_blocks * align
        max_avail = min(
            min(computed_prompt // g.block_size, len(tracked.block_ids_by_group[g.group_idx])) * g.block_size
            for g in check_groups
        )
        aligned_tokens = (max_avail // align) * align
        if aligned_tokens < min_tokens or aligned_tokens <= tracked.saved_tokens:
            self._discard_staged_recurrent(tracked.req_id)
            return

        coverage_tokens = aligned_tokens
        rec_bounds: list[int] | None = None
        rec_blocks: list[list[int]] | None = None
        use_staged_bnd: int | None = None
        if self._has_recurrent:
            min_rec_tokens = max(min_tokens, tracked.saved_tokens + 1)
            cps = self._recurrent_save_checkpoints(
                tracked,
                aligned_tokens,
                min_rec_tokens,
                scheduler_output=scheduler_output,
            )
            staged_bnd = tracked.staged_recurrent_boundary
            valid_staged = (
                staged_bnd
                if (staged_bnd is not None and min_rec_tokens <= staged_bnd <= aligned_tokens)
                else None
            )
            if cps is not None and (valid_staged is None or cps[0][-1] >= valid_staged):
                # Final chunk produced a checkpoint at least as deep as any staged earlier chunk -> final wins.
                rec_bounds, rec_blocks = cps
            elif valid_staged is not None:
                # Final chunk crossed no deeper boundary -> commit the staged CPU checkpoint from an earlier chunk.
                rec_bounds = [valid_staged]
                rec_blocks = [[] for _ in range(self._num_groups)]
                use_staged_bnd = valid_staged
            else:
                # No exact recurrent checkpoint is capturable at this step, so no hybrid hit could ever use
                # this prefix: skip the save entirely (and never retry on later decode steps).
                self._discard_staged_recurrent(tracked.req_id)
                tracked.saved_tokens = coverage_tokens
                return
            # Attention KV beyond the deepest exact recurrent checkpoint can never be part of a valid hit.
            aligned_tokens = rec_bounds[-1]

        # Validate per-group block tables: full/qsa_indexer groups cannot have null block 0; SWA groups
        # must have all required live tail blocks non-null; scratch & mamba groups have no paged save blocks.
        blks_to_save_by_group: list[list[int]] = []
        n_blks_by_group: list[int] = []
        for g in self._groups:
            if not g.is_paged_kv:
                blks_to_save_by_group.append([])
                n_blks_by_group.append(0)
                continue
            nb_g = aligned_tokens // g.block_size
            blks_g = list(tracked.block_ids_by_group[g.group_idx][:nb_g])
            if g.is_cacheable or self._pp_size > 1:
                if g.kind in ("full", "qsa_indexer"):
                    if any(b == 0 for b in blks_g):
                        self._discard_staged_recurrent(tracked.req_id)
                        return
                else:
                    assert g.sliding_window is not None
                    req_start = _swa_required_start_block(
                        aligned_tokens, g.sliding_window, g.block_size, g.extra_retained_tokens
                    )
                    if any(b == 0 for b in blks_g[req_start:nb_g]):
                        self._discard_staged_recurrent(tracked.req_id)
                        return
            blks_to_save_by_group.append(blks_g)
            n_blks_by_group.append(nb_g)

        # Skip if ALL active groups (and ALL owning PP stages when pp_size > 1) already hold a valid prefix.
        all_cached = True
        save_toks = tracked.token_ids[:aligned_tokens]
        if self._pp_size > 1:
            pp_stage_groups = self._discover_pp_matching_groups()
            if pp_stage_groups is None:
                all_cached = False
            else:
                for _pp_r, g in pp_stage_groups:
                    g_min_blks = max(1, min_tokens // g.block_size)
                    h = self._match_group_prefix(g, save_toks, min_blocks=g_min_blks, allow_nvme_refresh=False)
                    if h is None or h[0] < aligned_tokens:
                        all_cached = False
                        break
        else:
            for g in check_groups:
                g_min_blks = max(1, min_tokens // g.block_size)
                h = self._match_group_prefix(g, save_toks, min_blocks=g_min_blks, allow_nvme_refresh=False)
                if h is None or h[0] < aligned_tokens:
                    all_cached = False
                    break
        if all_cached and rec_bounds is not None:
            for g in self._groups:
                if g.kind != "mamba" or g.num_layers == 0:
                    continue
                have = self._recurrent_exact_boundaries(g, save_toks)
                if any(b not in have for b in rec_bounds):
                    all_cached = False
                    break
        if all_cached:
            self._discard_staged_recurrent(tracked.req_id)
            tracked.saved_tokens = coverage_tokens
            tracked.saved_blocks = n_blks_by_group[check_groups[0].group_idx]
            return

        primary_idx = check_groups[0].group_idx
        meta.saves.append(
            OasisSaveReqMeta(
                req_id=tracked.req_id,
                token_ids=list(save_toks),
                block_ids=list(blks_to_save_by_group[primary_idx]),
                num_blocks_to_save=n_blks_by_group[primary_idx],
                persist_nvme=bool(self.oasis_cfg.persist_nvme) or force_write_through,
                block_ids_by_group=blks_to_save_by_group,
                num_blocks_to_save_by_group=n_blks_by_group,
                recurrent_boundaries=rec_bounds,
                recurrent_block_ids_by_group=rec_blocks,
                use_staged_recurrent_boundary=use_staged_bnd,
            )
        )
        # Worker wait_for_save() pops any staged state for every req_id present in meta.saves.
        tracked.staged_recurrent_boundary = None
        self._staged_recurrent_req_ids.discard(tracked.req_id)
        tracked.saved_tokens = coverage_tokens
        tracked.saved_blocks = n_blks_by_group[primary_idx]

    @staticmethod
    def _parse_mamba_prefill_checkpoint_entry(
        entry: Any,
        *,
        group_idx: int,
        req_id: str,
    ) -> tuple[int, int]:
        """Parse one detached `mamba_prefill_checkpoints[group_idx][req_id]` entry as `(query_offset, block_id)`.

        Restricts entries strictly to 2-element `(tuple, list)` of exact ints (matching upstream's
        `tuple[int, int]` contract) and rejects malformed values (including `range(2**70)`, `memoryview`,
        `Mapping`, `str`, `bytes`, `bytearray`, bools, floats, and wrong length) cleanly with a warning.
        """
        try:
            if not isinstance(entry, (tuple, list)):
                raise TypeError(
                    f"expected (query_offset, block_id) tuple/list, got {type(entry).__name__}"
                )
            if len(entry) != 2:
                raise ValueError(f"expected length 2, got {len(entry)}")
            raw_q_off, raw_bid = entry[0], entry[1]
            if not _is_exact_int(raw_q_off) or not _is_exact_int(raw_bid):
                raise TypeError(f"expected exact ints, got ({raw_q_off!r}, {raw_bid!r})")
            return int(raw_q_off), int(raw_bid)
        except (TypeError, ValueError, OverflowError, IndexError, KeyError) as exc:
            logger.warning(
                "OasisKVConnector: ignoring malformed mamba_prefill_checkpoints entry "
                "for group %d req %r (%r): %s",
                group_idx,
                req_id,
                entry,
                exc,
            )
            return 0, 0

    def _detached_mamba_checkpoint_for_group(
        self,
        g: _KVGroupState,
        tracked: _TrackedRequest,
        *,
        max_tokens: int,
        scheduler_output: Any,
    ) -> tuple[int, int] | None:
        """Read one group's detached `scheduler_output.mamba_prefill_checkpoints` entry (post-`v0.35.0` `main`).

        Returns `(checkpoint_token_pos, physical_block_id)` if valid and aligned to `boundary_step`, else `None`.
        """
        geom = g.recurrent
        assert geom is not None
        if geom.mamba_cache_mode != "align":
            return None
        mpc = getattr(scheduler_output, "mamba_prefill_checkpoints", None)
        if not isinstance(mpc, Mapping):
            return None
        grp_mpc = mpc.get(g.group_idx)
        if not isinstance(grp_mpc, Mapping):
            return None
        entry = grp_mpc.get(tracked.req_id)
        if entry is None:
            return None
        q_off, ckpt_bid = self._parse_mamba_prefill_checkpoint_entry(
            entry, group_idx=g.group_idx, req_id=tracked.req_id
        )
        if ckpt_bid <= 0 or q_off <= 0:
            return None
        step = geom.boundary_step(g.block_size)
        ckpt_pos = int(tracked.step_start_tokens) + q_off
        if ckpt_pos <= max_tokens and ckpt_pos % step == 0:
            return ckpt_pos, ckpt_bid
        return None

    def _maybe_enqueue_recurrent_stage(
        self,
        meta: OasisKVConnectorMetadata,
        tracked: _TrackedRequest,
        min_blocks: int,
        *,
        scheduler_output: Any,
    ) -> None:
        """Emit a same-step CPU staging instruction when an intermediate chunk exports detached checkpoints."""
        if not self._has_recurrent or scheduler_output is None:
            return
        check_groups = [g for g in self._groups if g.is_paged_kv and g.is_cacheable]
        if not check_groups:
            return
        prompt_len = len(tracked.token_ids)
        computed_prompt = min(tracked.num_computed_tokens, prompt_len)
        align = self._block_alignment
        min_tokens = max(min_blocks * align, tracked.saved_tokens + 1)
        prev_staged = tracked.staged_recurrent_boundary or 0
        max_avail = min(
            min(computed_prompt // g.block_size, len(tracked.block_ids_by_group[g.group_idx])) * g.block_size
            for g in check_groups
        )
        max_tokens = min(computed_prompt, (max_avail // align) * align)
        if max_tokens < min_tokens or max_tokens <= prev_staged:
            return

        per_group: dict[int, tuple[int, int]] = {}
        common_bnd: int | None = None
        for g in self._groups:
            if g.kind != "mamba" or g.num_layers == 0:
                continue
            item = self._detached_mamba_checkpoint_for_group(
                g, tracked, max_tokens=max_tokens, scheduler_output=scheduler_output
            )
            if item is None:
                return
            pos, bid = item
            if common_bnd is None:
                common_bnd = pos
            elif pos != common_bnd:
                return
            per_group[g.group_idx] = (pos, bid)

        if common_bnd is None or common_bnd < min_tokens or common_bnd <= prev_staged:
            return
        stage_blks = [
            per_group[gi][1] if gi in per_group else 0 for gi in range(self._num_groups)
        ]
        meta.recurrent_stages.append(
            OasisRecurrentStageMeta(
                req_id=tracked.req_id,
                boundary_tokens=common_bnd,
                block_ids_by_group=stage_blks,
            )
        )
        tracked.staged_recurrent_boundary = common_bnd
        self._staged_recurrent_req_ids.add(tracked.req_id)

    def _recurrent_save_checkpoints(
        self,
        tracked: _TrackedRequest,
        max_tokens: int,
        min_tokens: int,
        *,
        scheduler_output: Any = None,
    ) -> tuple[list[int], list[list[int]]] | None:
        """Exact recurrent checkpoints capturable at the end of THIS step, common to every recurrent group.

        Returns `(boundaries_ascending, state_block_per_boundary_by_group)` or `None`. Only the forward step
        that completes the prompt prefill qualifies: afterwards the `"none"`-mode slot keeps advancing past
        the prompt, so labelling it with a prompt boundary would be wrong.

        - `"none"`: one slot holds the state after exactly `num_computed_tokens`; it is a checkpoint only
          when that equals the prompt length AND is hash-block aligned (never an intermediate prefix).
        - `"align"`: column `i` does NOT reliably hold the state at `(i + 1) * mamba_block_size` (vLLM 0.34
          internal prefill checkpoints, partial-tail blocks and chunked-prefill scratch columns can hold
          e.g. a 4992- or 16-token state in column 0). So:
            * with vLLM's per-block `block_hash_num_tokens` (scheduler `KVCacheManager`), column `i` is a
              checkpoint at `bnd = (i + 1) * mamba_block_size` only if its block's hash covers exactly `bnd`;
            * otherwise only the prompt-end column `end // mamba_block_size - 1` is used, and only when the
              prompt ends exactly on a `boundary_step` multiple: vLLM's prompt-completing forward writes the
              running state for `end` tokens into column `cdiv(end, mamba_block_size) - 1`, which is that
              column (internal checkpoints use column `cdiv(end, mamba_block_size) - 2`). A column whose
              authoritative hash says it covers some other token count is never used.
        """
        prompt_len = len(tracked.token_ids)
        end_tokens = int(tracked.num_computed_tokens)
        if tracked.step_start_tokens >= prompt_len or end_tokens < prompt_len:
            return None
        per_group: dict[int, dict[int, int]] = {}
        common: set[int] | None = None
        for g in self._groups:
            if g.kind != "mamba" or g.num_layers == 0:
                continue
            geom = g.recurrent
            assert geom is not None
            blks = tracked.block_ids_by_group[g.group_idx]
            cps: dict[int, int] = {}
            if geom.mamba_cache_mode == "none":
                if (
                    end_tokens == prompt_len
                    and end_tokens <= max_tokens
                    and end_tokens % g.block_size == 0
                    and blks
                    and int(blks[0]) != 0
                ):
                    cps[end_tokens] = int(blks[0])
            else:
                step = geom.boundary_step(g.block_size)
                mbs = geom.mamba_block_size
                objs = self._authoritative_recurrent_block_objs(tracked.req_id, g.group_idx)
                if objs is not None:
                    for idx, obj in enumerate(objs):
                        bnd = (idx + 1) * mbs
                        if bnd > max_tokens:
                            break
                        n_tok = obj.block_hash_num_tokens
                        if bnd % step == 0 and n_tok is not None and int(n_tok) == bnd:
                            bid = int(obj.block_id)
                            if bid != 0 and not bool(getattr(obj, "is_null", False)):
                                cps[bnd] = bid
                if end_tokens == prompt_len and end_tokens <= max_tokens and end_tokens % step == 0:
                    end_idx = end_tokens // mbs - 1
                    if objs is not None:
                        obj = objs[end_idx] if end_idx < len(objs) else None
                        known = None if obj is None else obj.block_hash_num_tokens
                        bid = 0 if obj is None or bool(getattr(obj, "is_null", False)) else int(obj.block_id)
                    else:
                        known = None
                        bid = int(blks[end_idx]) if end_idx < len(blks) else 0
                    # Unhashed (e.g. caching disabled / sparse retention) -> trust vLLM's prompt-end write;
                    # hashed at a different token count -> the column holds some other state: skip it.
                    if bid != 0 and (known is None or int(known) == end_tokens):
                        cps[end_tokens] = bid
                # vLLM post-`v0.35.0` `main`: MambaManager exports interior prefill checkpoints into
                # detached blocks outside req_to_blocks via `scheduler_output.mamba_prefill_checkpoints`
                # (`group_id -> {req_id: (query_offset, block_id)}`); `v0.35.0` tag uses in-table blocks.
                # Detached blocks are retained only for the duration of this forward step and hold the
                # exact state at `step_start_tokens + query_offset`.
                detached = self._detached_mamba_checkpoint_for_group(
                    g, tracked, max_tokens=max_tokens, scheduler_output=scheduler_output
                )
                if detached is not None:
                    ckpt_pos, ckpt_bid = detached
                    cps[ckpt_pos] = ckpt_bid
            per_group[g.group_idx] = cps
            common = set(cps) if common is None else (common & set(cps))
        bounds = sorted(b for b in (common or ()) if b >= min_tokens)
        if not bounds:
            return None
        blocks_by_group = [
            [per_group[gi][b] for b in bounds] if gi in per_group else [] for gi in range(self._num_groups)
        ]
        return bounds, blocks_by_group

    def update_connector_output(self, connector_output: Any) -> None:
        """Record worker-reported failed async receives so recompute retries skip external hits."""
        if connector_output is None:
            return
        failed_recving = getattr(connector_output, "failed_recving", None) or ()
        finished_recving = getattr(connector_output, "finished_recving", None) or ()
        for raw_rid in failed_recving:
            rid = str(raw_rid)
            is_active = (
                rid in self._outstanding_async_recv_reqs
                or rid in self._pending_loads
                or rid in self._matched_hints
                or rid in self._tracked_reqs
            )
            self._outstanding_async_recv_reqs.discard(rid)
            self._matched_hints.pop(rid, None)
            self._pending_loads.pop(rid, None)
            if is_active:
                self._scheduler_failed_recv_reqs.add(rid)
                self._discard_staged_recurrent(rid)
        for raw_rid in finished_recving:
            self._outstanding_async_recv_reqs.discard(str(raw_rid))

    def _cleanup_request_state(self, req_id: str) -> None:
        self._discard_staged_recurrent(req_id)
        self._tracked_reqs.pop(req_id, None)
        self._matched_hints.pop(req_id, None)
        self._pending_loads.pop(req_id, None)
        self._latest_alloc_blocks.pop(req_id, None)
        self._last_hit_sources.pop(req_id, None)
        self._uncacheable_reqs.discard(req_id)
        self._failed_load_reqs.discard(req_id)
        self._outstanding_async_recv_reqs.discard(req_id)
        self._scheduler_failed_recv_reqs.discard(req_id)

    def request_finished(
        self,
        request: Any,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        self._cleanup_request_state(req_id)
        return False, None

    def request_finished_all_groups(
        self,
        request: Any,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Required `SupportsHMA` abstract hook for multi-group request completion.

        `block_ids` spans ALL groups including recurrent (`MambaSpec`) groups. Nothing is saved here: by
        request end a `"none"`-mode recurrent slot already includes generated tokens, so recurrent
        checkpoints are captured only in the step that completes the prompt prefill.
        """
        del block_ids
        req_id = str(getattr(request, "request_id", getattr(request, "req_id", "")))
        self._cleanup_request_state(req_id)
        return False, None

    # ------------------------------------------------------------------ Worker-side API
    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        """Register vLLM's per-layer paged KV cache tensors on the worker."""
        if not self._is_hma:
            g0 = self._groups[0]
            if g0.layer_names and any(ln in kv_caches for ln in g0.layer_names):
                # Honor canonical spec order from kv_cache_config so dict insertion order cannot swap layers.
                registered_g0: dict[str, Any] = {}
                for lname in g0.layer_names:
                    if lname not in kv_caches:
                        continue
                    kv_layer = kv_caches[lname]
                    if g0.storage_dtype is not None or g0.kv_quant_mode_name == "NVFP4":
                        k_buf, _v_buf, _layout, _nvfp4_meta = self._detect_group_attention_layer(g0, kv_layer)
                        if g0.storage_dtype is not None and k_buf.dtype != g0.storage_dtype:
                            raise ValueError(
                                f"Attention layer {lname!r} dtype {k_buf.dtype} != expected spec dtype {g0.storage_dtype}"
                            )
                    registered_g0[lname] = kv_layer
                self._registered_kv_caches = registered_g0
                self._layer_name_to_idx = dict(g0.layer_name_to_local_idx)
                self._layer_name_to_group_and_idx = {
                    name: (0, idx) for name, idx in g0.layer_name_to_local_idx.items()
                }
                g0.num_layers = len(g0.layer_names)
                self._num_layers = len(g0.layer_names)
                return

            if g0.storage_dtype is not None or g0.kv_quant_mode_name == "NVFP4":
                for lname, kv_layer in kv_caches.items():
                    k_buf, _v_buf, _layout, _nvfp4_meta = self._detect_group_attention_layer(g0, kv_layer)
                    if g0.storage_dtype is not None and k_buf.dtype != g0.storage_dtype:
                        raise ValueError(
                            f"Attention layer {lname!r} dtype {k_buf.dtype} != expected spec dtype {g0.storage_dtype}"
                        )
            self._registered_kv_caches = dict(kv_caches)
            self._layer_name_to_idx = {name: i for i, name in enumerate(kv_caches.keys())}
            self._layer_name_to_group_and_idx = {name: (0, i) for i, name in enumerate(kv_caches.keys())}
            g0.layer_name_to_local_idx = dict(self._layer_name_to_idx)
            g0.num_layers = len(kv_caches)
            self._num_layers = len(kv_caches)
            return

        registered: dict[str, Any] = {}
        for lname, kv_layer in kv_caches.items():
            if lname in self._scratch_layer_names:
                # Ephemeral CircularBufferManager scratch ring: never loaded or saved across prefix boundaries.
                continue
            idx_mapping = self._indexer_layer_name_to_group_and_idx.get(lname)
            if idx_mapping is not None:
                g_idx, _idx_local = idx_mapping
                g = self._groups[g_idx]
                assert g.qsa_indexer is not None
                _detect_qsa_indexer_layer_layout(kv_layer, g.qsa_indexer, layer_name=lname)
                registered[lname] = kv_layer
                continue
            mapping = self._layer_name_to_group_and_idx.get(lname)
            if mapping is None:
                # Skip alias / KV-sharing layers not listed in physical kv_cache_groups.
                continue
            g_idx, _local_idx = mapping
            g = self._groups[g_idx]
            if g.kind == "mamba":
                assert g.recurrent is not None
                _detect_recurrent_layer_layout(kv_layer, g.recurrent, layer_name=lname)
            else:
                k_buf, _v_buf, _layout, _nvfp4_meta = self._detect_group_attention_layer(g, kv_layer)
                if g.storage_dtype is not None and k_buf.dtype != g.storage_dtype:
                    raise ValueError(
                        f"Attention layer {lname!r} dtype {k_buf.dtype} != expected spec dtype {g.storage_dtype}"
                    )
            registered[lname] = kv_layer
        self._registered_kv_caches = registered

    def _resolve_layer_kv_caches(self, forward_context: Any) -> list[tuple[str, Any]]:
        """Collect ordered `(layer_name, kv_cache)` pairs, merging `forward_context` with `register_kv_caches`.

        Always backfills any layer absent from `forward_context.no_compile_layers` using
        `self._registered_kv_caches` so partial forward-context subsets never cause silent partial restores.
        """
        by_name: dict[str, Any] = {}
        if forward_context is not None:
            no_compile = getattr(forward_context, "no_compile_layers", None)
            if isinstance(no_compile, dict) and no_compile:
                for lname, layer in no_compile.items():
                    if lname in self._scratch_layer_names:
                        continue
                    kv = getattr(layer, "kv_cache", None)
                    if kv is None:
                        continue
                    mapping = self._layer_name_to_group_and_idx.get(lname) if self._is_hma else None
                    rec_geom = self._groups[mapping[0]].recurrent if mapping is not None else None
                    if rec_geom is not None:
                        # A recurrent layer's `[conv_state, ssm_state]` list is NOT a virtual-engine wrapper.
                        kv = _unwrap_recurrent_layer_cache(kv, rec_geom)
                    elif isinstance(kv, list) and len(kv) > 0 and isinstance(kv[0], torch.Tensor):
                        ve = int(getattr(forward_context, "virtual_engine", 0) or 0)
                        kv = kv[ve]
                    by_name[lname] = kv
            elif isinstance(getattr(forward_context, "kv_caches", None), dict):
                for lname, kv in forward_context.kv_caches.items():
                    if lname not in self._scratch_layer_names:
                        by_name[lname] = kv
        if self._registered_kv_caches:
            for lname, kv in self._registered_kv_caches.items():
                by_name.setdefault(lname, kv)

        pairs = list(by_name.items())
        if self._is_hma:
            # Only physical KV / indexer / recurrent layers mapped to a cacheable HMA group participate.
            return [
                (lname, kv)
                for lname, kv in pairs
                if lname in self._layer_name_to_group_and_idx or lname in self._indexer_layer_name_to_group_and_idx
            ]

        if self._registered_kv_caches:
            # MEDIUM-3: skip unregistered layers (e.g., KV-sharing alias layers) so load/save layer counts stay exact.
            pairs = [(lname, kv) for lname, kv in pairs if lname in self._layer_name_to_idx]
        else:
            for lname, _ in pairs:
                if lname not in self._layer_name_to_idx:
                    idx = len(self._layer_name_to_idx)
                    self._layer_name_to_idx[lname] = idx
                    self._layer_name_to_group_and_idx[lname] = (0, idx)
                    self._groups[0].layer_name_to_local_idx[lname] = idx
        return pairs

    def _drain_outstanding_load_events(self) -> None:
        """Ensure current CUDA stream waits on any un-awaited layer load events before clearing (H3)."""
        if not self._layer_load_events:
            return
        for item in self._layer_load_events.values():
            if item is not None:
                ev, dev = item
                torch.cuda.current_stream(dev).wait_event(ev)
        self._layer_load_events.clear()

    def _quantize_layer_blocks(
        self,
        k_hbd: torch.Tensor,  # (H, nb, B, D)
        v_hbd: torch.Tensor,  # (H, nb, B, D)
        *,
        head_dim: int | None = None,
        fp8_reinterpret_dtype: torch.dtype | None = None,
        storage_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]:
        """Quantize one layer's `(H, nb, B, D)` K/V blocks on-device and stage D2H.

        On CUDA (M4), runs non-blocking D2H copies into pinned host buffers on a dedicated
        `_save_stream` and returns a `torch.cuda.Event` joined once in `wait_for_save()`,
        avoiding any blocking `.cpu()` sync inside `save_kv_layer()`.
        """
        mode = self.oasis_cfg.pcie_quant
        if mode == "none":
            if k_hbd.dtype == torch.uint8 or _is_fp8_dtype(k_hbd.dtype):
                # Preserve FP8 / uint8-backed FP8 bit patterns verbatim (never numeric-cast uint8!).
                kq = k_hbd.contiguous()
                vq = v_hbd.contiguous()
            else:
                target_dt = storage_dtype if (storage_dtype is not None and storage_dtype != torch.uint8) else self._kv_dtype
                if _is_fp8_dtype(target_dt) and not _is_fp8_dtype(k_hbd.dtype):
                    target_dt = k_hbd.dtype
                kq = k_hbd.to(target_dt).contiguous()
                vq = v_hbd.to(target_dt).contiguous()
            ks = None
            vs = None
        else:
            # Reinterpret vLLM's `uint8` FP8 storage bytes as semantic FP8 before numeric quantization.
            if k_hbd.dtype == torch.uint8 or v_hbd.dtype == torch.uint8:
                if fp8_reinterpret_dtype is None:
                    raise ValueError(
                        "Cannot quantize uint8 KV tensor without an FP8 semantic dtype (fp8_reinterpret_dtype=None)."
                    )
                k_sem = k_hbd.contiguous().view(fp8_reinterpret_dtype)
                v_sem = v_hbd.contiguous().view(fp8_reinterpret_dtype)
            else:
                k_sem = k_hbd
                v_sem = v_hbd
            if mode == "wht_int4":
                signs = self._get_wht_signs(k_sem.device, head_dim=head_dim)
                k_in = k_sem.to(torch.bfloat16) if _is_fp8_dtype(k_sem.dtype) else k_sem
                v_in = v_sem.to(torch.bfloat16) if _is_fp8_dtype(v_sem.dtype) else v_sem
                kq, ks = quantize_wht_int4_per_token(k_in, signs)
                vq, vs = quantize_wht_int4_per_token(v_in, signs)
            elif mode == "int8":
                kq, ks = _quantize_int8_per_token(k_sem)
                vq, vs = _quantize_int8_per_token(v_sem)
            else:
                raise ValueError(f"Unsupported pcie_quant mode: {mode!r}")

        if kq.device.type != "cuda":
            return (
                kq.contiguous(),
                vq.contiguous(),
                ks.contiguous() if ks is not None else None,
                vs.contiguous() if vs is not None else None,
                None,
            )

        dev = kq.device
        if self._save_stream is None:
            self._save_stream = torch.cuda.Stream(device=dev)
        cur_stream = torch.cuda.current_stream(dev)
        ev_ready = torch.cuda.Event()
        ev_ready.record(cur_stream)

        kq_host = torch.empty(kq.shape, dtype=kq.dtype, pin_memory=True)
        vq_host = torch.empty(vq.shape, dtype=vq.dtype, pin_memory=True)
        ks_host = torch.empty(ks.shape, dtype=ks.dtype, pin_memory=True) if ks is not None else None
        vs_host = torch.empty(vs.shape, dtype=vs.dtype, pin_memory=True) if vs is not None else None

        kq.record_stream(self._save_stream)
        vq.record_stream(self._save_stream)
        if ks is not None:
            ks.record_stream(self._save_stream)
        if vs is not None:
            vs.record_stream(self._save_stream)

        with torch.cuda.stream(self._save_stream):
            self._save_stream.wait_event(ev_ready)
            kq_host.copy_(kq, non_blocking=True)
            vq_host.copy_(vq, non_blocking=True)
            if ks is not None and ks_host is not None:
                ks_host.copy_(ks, non_blocking=True)
            if vs is not None and vs_host is not None:
                vs_host.copy_(vs, non_blocking=True)
            ev_done = torch.cuda.Event()
            ev_done.record(self._save_stream)
        return kq_host, vq_host, ks_host, vs_host, ev_done

    def _dequantize_layer_blocks(
        self,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        ks_src: torch.Tensor | None,
        vs_src: torch.Tensor | None,
        *,
        device: torch.device,
        out_dtype: torch.dtype,
        head_dim: int | None = None,
        fp8_reinterpret_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfer compressed layer blocks to `device` and dequantize to `(H, nb, B, D)` `out_dtype`."""
        k_dev = k_src.to(device=device, non_blocking=True)
        v_dev = v_src.to(device=device, non_blocking=True)
        mode = self.oasis_cfg.pcie_quant
        if mode == "none":
            if out_dtype == torch.uint8:
                if k_dev.dtype == torch.uint8:
                    return k_dev, v_dev
                if _is_fp8_dtype(k_dev.dtype):
                    return k_dev.contiguous().view(torch.uint8), v_dev.contiguous().view(torch.uint8)
                raise ValueError(
                    f"Cannot restore lossless snapshot dtype {k_dev.dtype} into uint8 KV buffer."
                )
            if _is_fp8_dtype(out_dtype) and k_dev.dtype == torch.uint8:
                return k_dev.contiguous().view(out_dtype), v_dev.contiguous().view(out_dtype)
            return k_dev.to(out_dtype), v_dev.to(out_dtype)

        if out_dtype == torch.uint8:
            if fp8_reinterpret_dtype is None:
                raise ValueError(
                    "Cannot dequantize into uint8 KV buffer without an FP8 semantic dtype (fp8_reinterpret_dtype=None)."
                )
            semantic_out = fp8_reinterpret_dtype
        else:
            semantic_out = out_dtype

        if mode == "wht_int4":
            assert ks_src is not None and vs_src is not None
            ks_dev = ks_src.to(device=device, non_blocking=True)
            vs_dev = vs_src.to(device=device, non_blocking=True)
            signs = self._get_wht_signs(device, head_dim=head_dim)
            is_fp8_out = _is_fp8_dtype(semantic_out)
            deq_dt = torch.bfloat16 if is_fp8_out else semantic_out
            k_out = dequantize_wht_int4_per_token(k_dev, ks_dev, signs, deq_dt)
            v_out = dequantize_wht_int4_per_token(v_dev, vs_dev, signs, deq_dt)
            if is_fp8_out:
                k_out = _cast_clamped_fp8(k_out, semantic_out)
                v_out = _cast_clamped_fp8(v_out, semantic_out)
        elif mode == "int8":
            assert ks_src is not None and vs_src is not None
            ks_dev = ks_src.to(device=device, non_blocking=True)
            vs_dev = vs_src.to(device=device, non_blocking=True)
            if _is_fp8_dtype(semantic_out):
                k_out = _cast_clamped_fp8(_dequantize_int8_per_token(k_dev, ks_dev, torch.float32), semantic_out)
                v_out = _cast_clamped_fp8(_dequantize_int8_per_token(v_dev, vs_dev, torch.float32), semantic_out)
            else:
                k_out = _dequantize_int8_per_token(k_dev, ks_dev, semantic_out)
                v_out = _dequantize_int8_per_token(v_dev, vs_dev, semantic_out)
        else:
            raise ValueError(f"Unsupported pcie_quant mode: {mode!r}")

        if out_dtype == torch.uint8:
            return k_out.contiguous().view(torch.uint8), v_out.contiguous().view(torch.uint8)
        return k_out, v_out

    def _collect_req_failed_blocks(self, req_meta: OasisLoadReqMeta) -> set[int]:
        if not self._is_hma or req_meta.block_ids_by_group is None:
            return set(req_meta.block_ids)
        return {b for blks in req_meta.block_ids_by_group for b in blks if b != 0}

    def _resolve_group_worker_snapshot(
        self,
        g: _KVGroupState,
        req_meta: OasisLoadReqMeta,
        *,
        cache_key: str,
        start_blk: int,
        matched_blocks: int,
        target_block_ids: list[int],
    ) -> OasisKVSnapshot:
        """Fetch & validate rank-local `OasisKVSnapshot` for group `g` before touching any GPU KV buffer."""
        assert g.prefix_cache is not None
        key = cache_key
        if (self._tp_rank, self._pp_rank) != (0, 0):
            if len(req_meta.token_ids) < req_meta.matched_tokens:
                raise ValueError(
                    f"Non-zero rank (tp={self._tp_rank}, pp={self._pp_rank}) load requires token_ids "
                    f"(got {len(req_meta.token_ids)} < {req_meta.matched_tokens})"
                )
            toks = req_meta.token_ids[: req_meta.matched_tokens]
            hit = self._match_group_prefix(g, toks, min_blocks=1, allow_nvme_refresh=False)
            if (hit is None or hit[0] < req_meta.matched_tokens) and self._refresh_group_nvme_miss_if_needed(
                g, toks, force=True
            ):
                hit = self._match_group_prefix(g, toks, min_blocks=1, allow_nvme_refresh=False)
            if hit is None or hit[0] < req_meta.matched_tokens:
                raise FileNotFoundError(
                    f"Rank (tp={self._tp_rank}, pp={self._pp_rank}) group {g.group_idx} missing prefix shard "
                    f"for req {req_meta.req_id!r}"
                )
            key = hit[1]

        snap = g.prefix_cache.get(key)
        if snap is None and self._refresh_group_nvme_miss_if_needed(
            g, req_meta.token_ids[: req_meta.matched_tokens], probe_hashes=(key,), force=True
        ):
            snap = g.prefix_cache.get(key)
        if snap is None:
            raise FileNotFoundError(f"Prefix cache key {key!r} (group {g.group_idx}) evicted before load")
        snap.validate_compatible(g.config_sig)
        if snap.n_blocks < matched_blocks:
            raise ValueError(
                f"Snapshot {key!r} (group {g.group_idx}) has {snap.n_blocks} blocks < needed {matched_blocks}"
            )

        if self._is_hma:
            eff_targets = target_block_ids
            if len(eff_targets) != (matched_blocks - start_blk):
                if len(eff_targets) >= matched_blocks:
                    eff_targets = eff_targets[start_blk:matched_blocks]
                else:
                    raise ValueError(
                        f"Group {g.group_idx} load target blocks ({len(eff_targets)}) < needed ({matched_blocks - start_blk})"
                    )
            if g.kind in ("full", "qsa_indexer"):
                if any(b == 0 for b in eff_targets):
                    raise ValueError(
                        f"Group {g.group_idx} ({g.kind}) received null block 0 in load target; refusing to clobber null_block"
                    )
            else:
                assert g.sliding_window is not None
                live_start, valid_mask, _ = self._extract_swa_meta_from_manifest(
                    g, snap.resident_meta, snap.n_blocks
                )
                req_start = _swa_required_start_block(
                    matched_blocks * g.block_size,
                    g.sliding_window,
                    g.block_size,
                    g.extra_retained_tokens,
                )
                if live_start > req_start:
                    raise ValueError(
                        f"SWA group {g.group_idx} snapshot live_start_block={live_start} > required {req_start}"
                    )
                for off, dst_blk in enumerate(eff_targets):
                    logical_blk = start_blk + off
                    is_live = (
                        bool(valid_mask[logical_blk])
                        if (valid_mask is not None and logical_blk < len(valid_mask))
                        else (logical_blk >= live_start)
                    )
                    if dst_blk == 0:
                        if logical_blk >= req_start:
                            raise ValueError(
                                f"SWA group {g.group_idx} received null block 0 for required live logical block "
                                f"{logical_blk} (req_start={req_start}); aborting load."
                            )
                        continue
                    if not is_live:
                        raise ValueError(
                            f"SWA group {g.group_idx} destination block {dst_blk} at logical block {logical_blk} "
                            "was evicted/null in saved snapshot; aborting load."
                        )

        if g.qsa_indexer is not None and g.num_indexer_layers > 0:
            qg = g.qsa_indexer
            qsa_t = snap.index_tensors.get("qsa_indexer")
            expected_qsa_shape = (
                g.num_indexer_layers,
                qg.num_kv_heads,
                snap.n_blocks,
                qg.states_per_block,
                qg.head_size,
            )
            if (
                not isinstance(qsa_t, torch.Tensor)
                or qsa_t.dtype != qg.dtype
                or tuple(qsa_t.shape) != expected_qsa_shape
            ):
                raise ValueError(
                    f"Group {g.group_idx} QSA indexer tensor mismatch: got "
                    f"{type(qsa_t).__name__} {getattr(qsa_t, 'dtype', None)}"
                    f"{tuple(qsa_t.shape) if isinstance(qsa_t, torch.Tensor) else ''}, "
                    f"expected {qg.dtype}{expected_qsa_shape}"
                )

        if snap.n_blocks > matched_blocks:
            orig_meta = snap.resident_meta
            snap = snap.slice_blocks(matched_blocks)
            # `slice_blocks()` resets `resident_meta` unless SWA tensors exist; preserve immutable
            # NVFP4 layout & static scale headers so sub-prefix restores still verify strictly.
            if g.kv_quant_mode_name == "NVFP4" and isinstance(orig_meta, dict):
                preserved = {
                    k: orig_meta[k]
                    for k in ("nvfp4_layout", "nvfp4_layer_scales")
                    if k in orig_meta
                }
                if preserved:
                    merged_meta = dict(snap.resident_meta) if isinstance(snap.resident_meta, dict) else {}
                    merged_meta.update(preserved)
                    snap.resident_meta = merged_meta
        return snap

    def _resolve_worker_snapshot(self, req_meta: OasisLoadReqMeta) -> OasisKVSnapshot:
        """Single-group compatibility wrapper around `_resolve_group_worker_snapshot`."""
        return self._resolve_group_worker_snapshot(
            self._groups[0],
            req_meta,
            cache_key=req_meta.cache_key,
            start_blk=req_meta.start_block_idx,
            matched_blocks=req_meta.matched_blocks,
            target_block_ids=req_meta.block_ids,
        )

    def _get_recurrent_layer_cache(self, lname: str, fallback: Any = None) -> Any:
        """Prefer the cache passed to `register_kv_caches` (vLLM's raw `kv_caches[layer]`) for recurrent layers."""
        kv = self._registered_kv_caches.get(lname)
        if kv is None:
            kv = self._recurrent_layer_refs.get(lname)
        if kv is None and fallback is not None:
            # forward_context `layer.kv_cache` may wrap the per-layer cache in a 1-element virtual-engine list.
            mapping = self._layer_name_to_group_and_idx.get(lname)
            geom = self._groups[mapping[0]].recurrent if mapping is not None else None
            kv = _unwrap_recurrent_layer_cache(fallback, geom) if geom is not None else fallback
        if kv is None:
            raise KeyError(f"Recurrent layer {lname!r} has no registered KV cache")
        return kv

    def _resolve_recurrent_worker_snapshot(
        self,
        g: _KVGroupState,
        req_meta: OasisLoadReqMeta,
        *,
        cache_key: str,
    ) -> OasisKVSnapshot:
        """Fetch & validate the lossless recurrent snapshot saved at EXACTLY `req_meta.matched_tokens`."""
        assert g.prefix_cache is not None and g.recurrent is not None
        L = int(req_meta.matched_tokens)
        exact_key: str | None = None
        if len(req_meta.token_ids) >= L > 0:
            hashes = chain_block_hashes(req_meta.token_ids[:L], g.block_size, g.namespace)
            exact_key = hashes[-1] if len(hashes) * g.block_size == L else None
        key = cache_key
        if (self._tp_rank, self._pp_rank) != (0, 0):
            # Non-zero ranks resolve their own namespace from the token ids (exact terminal hash only).
            if exact_key is None:
                raise ValueError(
                    f"Rank (tp={self._tp_rank}, pp={self._pp_rank}) recurrent load requires {L} token_ids "
                    f"(got {len(req_meta.token_ids)})"
                )
            key = exact_key
        elif exact_key is not None and exact_key != key:
            raise ValueError(
                f"Recurrent group {g.group_idx} key {key!r} is not the exact {L}-token boundary key for "
                f"req {req_meta.req_id!r}"
            )
        snap = g.prefix_cache.get(key)
        if snap is None and self._refresh_group_nvme_miss_if_needed(
            g, req_meta.token_ids[:L], probe_hashes=(key,), force=True
        ):
            snap = g.prefix_cache.get(key)
        if snap is None:
            raise FileNotFoundError(f"Recurrent snapshot {key!r} (group {g.group_idx}) evicted before load")
        snap.validate_compatible(g.config_sig)
        if snap.kind != "recurrent" or snap.seq_len != L:
            raise ValueError(
                f"Recurrent group {g.group_idx} snapshot is kind={snap.kind!r} seq_len={snap.seq_len}; "
                f"an exact {L}-token boundary state is required"
            )
        tensors = snap.recurrent_tensors or {}
        expected = {f"state{i}" for i in range(g.recurrent.num_states)}
        if set(tensors) != expected:
            raise ValueError(f"Recurrent snapshot {key!r} tensors {sorted(tensors)} != {sorted(expected)}")
        for i, (shape, dt) in enumerate(zip(g.recurrent.shapes, g.recurrent.dtypes)):
            t = tensors[f"state{i}"]
            if tuple(t.shape) != (g.num_layers, *shape) or t.dtype != dt:
                raise ValueError(
                    f"Recurrent snapshot {key!r} state{i} is {t.dtype}{tuple(t.shape)}, "
                    f"expected {dt}{(g.num_layers, *shape)}"
                )
        return snap

    def _stage_recurrent_checkpoints(self, stage_meta: OasisRecurrentStageMeta) -> None:
        """Copy detached prefill checkpoints into worker-owned CPU memory during the exporting step."""
        req_id = stage_meta.req_id
        if req_id in self._failed_load_reqs:
            self._staged_recurrent_states.pop(req_id, None)
            return
        if len(stage_meta.block_ids_by_group) != self._num_groups:
            logger.warning(
                "OasisKVConnector: ignoring recurrent stage for %s with %d group block IDs (expected %d)",
                req_id,
                len(stage_meta.block_ids_by_group),
                self._num_groups,
            )
            self._staged_recurrent_states.pop(req_id, None)
            return
        bnd = int(stage_meta.boundary_tokens)
        try:
            group_tensors: dict[int, dict[str, torch.Tensor]] = {}
            for g in self._groups:
                if g.kind != "mamba" or g.num_layers == 0:
                    continue
                geom = g.recurrent
                assert geom is not None
                if bnd <= 0 or bnd % g.block_size != 0:
                    raise ValueError(f"Recurrent staged boundary {bnd} is not a positive multiple of {g.block_size}")
                blk = int(stage_meta.block_ids_by_group[g.group_idx])
                if blk <= 0:
                    raise ValueError(f"Recurrent group {g.group_idx} staged block_id={blk} must be > 0")
                caches = [(ln, self._get_recurrent_layer_cache(ln)) for ln in g.layer_names]
                per_layer = [_read_recurrent_block(kv, geom, blk, layer_name=ln) for ln, kv in caches]
                group_tensors[g.group_idx] = {
                    f"state{i}": torch.stack([states[i] for states in per_layer], dim=0).contiguous()
                    for i in range(geom.num_states)
                }
            if group_tensors:
                # Replace any older staged boundary for this req_id immediately to bound host memory.
                self._staged_recurrent_states[req_id] = (bnd, group_tensors)
        except Exception as exc:
            logger.warning(
                "OasisKVConnector.wait_for_save: failed staging recurrent checkpoint for %s at %d: %s",
                req_id,
                bnd,
                exc,
            )
            self._staged_recurrent_states.pop(req_id, None)

    def _capture_recurrent_snapshots(
        self, req_meta: OasisSaveReqMeta
    ) -> list[tuple[_KVGroupState, OasisKVSnapshot]]:
        """Copy every requested exact recurrent checkpoint to lossless CPU snapshots (no cache writes yet)."""
        # Always consume/evict any previously staged checkpoint for this request on commit.
        staged = self._staged_recurrent_states.pop(req_meta.req_id, None)
        bounds = req_meta.recurrent_boundaries
        blocks = req_meta.recurrent_block_ids_by_group
        use_staged = req_meta.use_staged_recurrent_boundary
        if use_staged is not None:
            if not bounds or bounds != [int(use_staged)]:
                raise ValueError(
                    f"Recurrent save for req {req_meta.req_id!r} has inconsistent "
                    f"use_staged_recurrent_boundary={use_staged} vs recurrent_boundaries={bounds!r}"
                )
            if staged is None or staged[0] != int(use_staged):
                raise ValueError(
                    f"Recurrent save for req {req_meta.req_id!r} expected staged checkpoint at "
                    f"{use_staged}, got {None if staged is None else staged[0]}"
                )
            staged_by_group = staged[1]
            out_staged: list[tuple[_KVGroupState, OasisKVSnapshot]] = []
            for g in self._groups:
                if g.kind != "mamba" or g.num_layers == 0:
                    continue
                geom = g.recurrent
                assert geom is not None
                bnd = int(use_staged)
                if bnd % g.block_size != 0:
                    raise ValueError(f"Recurrent boundary {bnd} is not a multiple of {g.block_size}")
                rec_tensors = staged_by_group.get(g.group_idx)
                if rec_tensors is None:
                    raise ValueError(
                        f"Recurrent save for req {req_meta.req_id!r} missing staged group {g.group_idx}"
                    )
                expected_keys = {f"state{i}" for i in range(geom.num_states)}
                if set(rec_tensors) != expected_keys:
                    raise ValueError(
                        f"Recurrent staged tensors {sorted(rec_tensors)} != {sorted(expected_keys)}"
                    )
                for i, (shape, dt) in enumerate(zip(geom.shapes, geom.dtypes)):
                    t = rec_tensors[f"state{i}"]
                    if tuple(t.shape) != (g.num_layers, *shape) or t.dtype != dt:
                        raise ValueError(
                            f"Recurrent staged group {g.group_idx} state{i} is {t.dtype}{tuple(t.shape)}, "
                            f"expected {dt}{(g.num_layers, *shape)}"
                        )
                out_staged.append(
                    (
                        g,
                        OasisKVSnapshot(
                            key="",
                            seq_len=bnd,
                            n_blocks=bnd // g.block_size,
                            config_sig=dict(g.config_sig),
                            host_k=torch.empty((0,), dtype=torch.uint8),
                            host_v=torch.empty((0,), dtype=torch.uint8),
                            resident_meta={
                                "hma_group_idx": g.group_idx,
                                "hma_group_kind": "mamba",
                                "exact_boundary_tokens": bnd,
                            },
                            kind="recurrent",
                            recurrent_tensors=rec_tensors,
                        ),
                    )
                )
            return out_staged

        if not bounds or blocks is None or len(blocks) != self._num_groups:
            raise ValueError(f"Recurrent save for req {req_meta.req_id!r} lacks exact checkpoint metadata")
        out: list[tuple[_KVGroupState, OasisKVSnapshot]] = []
        for g in self._groups:
            if g.kind != "mamba" or g.num_layers == 0:
                continue
            geom = g.recurrent
            assert geom is not None
            g_blks = blocks[g.group_idx]
            if len(g_blks) != len(bounds):
                raise ValueError(f"Recurrent group {g.group_idx} has {len(g_blks)} blocks for {len(bounds)} boundaries")
            caches = [(ln, self._get_recurrent_layer_cache(ln)) for ln in g.layer_names]
            for bnd, blk in zip(bounds, g_blks):
                if bnd % g.block_size != 0:
                    raise ValueError(f"Recurrent boundary {bnd} is not a multiple of {g.block_size}")
                per_layer = [_read_recurrent_block(kv, geom, int(blk), layer_name=ln) for ln, kv in caches]
                rec_tensors = {
                    f"state{i}": torch.stack([states[i] for states in per_layer], dim=0).contiguous()
                    for i in range(geom.num_states)
                }
                out.append(
                    (
                        g,
                        OasisKVSnapshot(
                            key="",
                            seq_len=int(bnd),
                            n_blocks=int(bnd) // g.block_size,
                            config_sig=dict(g.config_sig),
                            host_k=torch.empty((0,), dtype=torch.uint8),
                            host_v=torch.empty((0,), dtype=torch.uint8),
                            resident_meta={
                                "hma_group_idx": g.group_idx,
                                "hma_group_kind": "mamba",
                                "exact_boundary_tokens": int(bnd),
                            },
                            kind="recurrent",
                            recurrent_tensors=rec_tensors,
                        ),
                    )
                )
        return out

    def _mark_load_failed(self, req_meta: OasisLoadReqMeta) -> None:
        # In vLLM 0.34.0+, scheduler._handle_invalid_blocks raises RuntimeError if
        # invalid_block_ids is non-empty for multi-group HMA. Never emit flat block IDs in HMA.
        if not self._is_hma:
            self._failed_load_blocks.update(self._collect_req_failed_blocks(req_meta))
        self._failed_load_reqs.add(req_meta.req_id)
        self._staged_recurrent_states.pop(req_meta.req_id, None)
        if req_meta.is_async:
            self._inflight_async_recvs.pop(req_meta.req_id, None)
            self._ready_async_recvs.add(req_meta.req_id)
            self._failed_async_recvs.add(req_meta.req_id)

    @torch.no_grad()
    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        """Load matched `OKVP1` prefixes from `OasisPrefixCache` into vLLM's paged KV buffers."""
        del kwargs
        # H3: never drop an un-awaited CUDA event from a prior no-forward step before clearing.
        self._drain_outstanding_load_events()
        self._failed_load_blocks.clear()
        if not self.has_connector_metadata() or not self._caches_enabled():
            return
        # Record static NVFP4 layer k_scale/v_scale fingerprints once per layer from forward_context
        # (even on save-only steps so wait_for_save() binds them into saved snapshot metadata).
        try:
            self._record_nvfp4_layer_scales_from_context(forward_context)
        except Exception as exc:
            logger.warning("OasisKVConnector.start_load_kv: invalid NVFP4 layer scale metadata: %s", exc)
            meta_err = self._get_connector_metadata()
            has_sync_hma_load = False
            if isinstance(meta_err, OasisKVConnectorMetadata):
                for rm in meta_err.loads:
                    self._mark_load_failed(rm)
                    if self._is_hma and not rm.is_async:
                        has_sync_hma_load = True
            if has_sync_hma_load:
                raise RuntimeError(f"OasisKVConnector invalid NVFP4 layer scale metadata: {exc}") from exc
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, OasisKVConnectorMetadata)
        if not meta.loads:
            return

        sync_hma_errors: list[str] = []

        def _record_failure(req_meta: OasisLoadReqMeta, reason: str) -> None:
            self._mark_load_failed(req_meta)
            if self._is_hma and not req_meta.is_async:
                sync_hma_errors.append(f"req={req_meta.req_id!r}: {reason}")

        def _raise_if_sync_hma_failed() -> None:
            if sync_hma_errors:
                raise RuntimeError(
                    "OasisKVConnector synchronous HMA KV load failed pre-forward "
                    "(vLLM HMA cannot recover via flat invalid_block_ids): "
                    + "; ".join(sync_hma_errors)
                )

        # Handle scheduler-flagged failed loads first so async waiters never hang (H3)
        # and dependent saves for failed loads are suppressed.
        active_loads: list[OasisLoadReqMeta] = []
        for req_meta in meta.loads:
            if req_meta.failed:
                _record_failure(req_meta, "scheduler flagged load failure")
            else:
                active_loads.append(req_meta)

        if not active_loads:
            _raise_if_sync_hma_failed()
            return

        # Verify ALL expected worker-local layers are present BEFORE copying any tensor (no partial restores).
        layer_pairs = self._resolve_layer_kv_caches(forward_context)
        present_names = {lname for lname, _ in layer_pairs}
        if self._is_hma:
            expected_names = {
                ln
                for g in self._groups
                if g.is_cacheable
                for ln in (*g.layer_names, *g.indexer_layer_names)
            }
            missing = expected_names - present_names
            if not layer_pairs or missing:
                logger.warning(
                    "OasisKVConnector.start_load_kv: missing expected HMA layers %s; aborting load atomically",
                    sorted(missing),
                )
                reason = f"missing expected HMA layers {sorted(missing)}"
                for req_meta in active_loads:
                    _record_failure(req_meta, reason)
                _raise_if_sync_hma_failed()
                return
        else:
            expected_count = max(self._num_layers, len(self._layer_name_to_idx))
            if not layer_pairs or len(layer_pairs) < expected_count:
                logger.warning(
                    "OasisKVConnector.start_load_kv: got %d/%d KV layers; aborting load atomically",
                    len(layer_pairs),
                    expected_count,
                )
                for req_meta in active_loads:
                    _record_failure(req_meta, f"missing KV layers ({len(layer_pairs)}/{expected_count})")
                return

        # Pre-validate ALL layer KV / QSA indexer / recurrent buffer shapes & per-group capacity before copying.
        parsed_layers: list[tuple[str, int, int, torch.Tensor, torch.Tensor, str]] = []
        parsed_indexer_layers: list[tuple[str, int, int, torch.Tensor, str]] = []
        recurrent_layers: dict[int, list[tuple[int, str, Any]]] = {}
        min_buf_blocks_by_group: dict[int, int] = {}
        parsed_nvfp4_layouts_by_group: dict[int, dict[str, Any]] = {}
        parsed_layer_names_by_group: dict[int, list[str]] = {}
        try:
            for lname, kv_layer in layer_pairs:
                idx_mapping = self._indexer_layer_name_to_group_and_idx.get(lname)
                if idx_mapping is not None:
                    g_idx, idx_l = idx_mapping
                    g = self._groups[g_idx]
                    assert g.qsa_indexer is not None
                    idx_layout, idx_cap = _detect_qsa_indexer_layer_layout(
                        kv_layer, g.qsa_indexer, layer_name=lname
                    )
                    parsed_indexer_layers.append((lname, g_idx, idx_l, kv_layer, idx_layout))
                    prev_cap = min_buf_blocks_by_group.get(g_idx)
                    min_buf_blocks_by_group[g_idx] = idx_cap if prev_cap is None else min(prev_cap, idx_cap)
                    continue
                g_idx, l_idx = self._layer_name_to_group_and_idx[lname]
                g = self._groups[g_idx]
                if g.kind == "mamba":
                    assert g.recurrent is not None
                    kv_rec = self._get_recurrent_layer_cache(lname, kv_layer)
                    _layout, rec_cap = _detect_recurrent_layer_layout(kv_rec, g.recurrent, layer_name=lname)
                    recurrent_layers.setdefault(g_idx, []).append((l_idx, lname, kv_rec))
                    prev_cap = min_buf_blocks_by_group.get(g_idx)
                    min_buf_blocks_by_group[g_idx] = rec_cap if prev_cap is None else min(prev_cap, rec_cap)
                    continue
                k_buf, v_buf, layout, nvfp4_meta = self._detect_group_attention_layer(g, kv_layer)
                if g.storage_dtype is not None and k_buf.dtype != g.storage_dtype:
                    raise ValueError(
                        f"Attention layer {lname!r} dtype {k_buf.dtype} != expected spec dtype {g.storage_dtype}"
                    )
                if nvfp4_meta is not None:
                    prev_meta = parsed_nvfp4_layouts_by_group.get(g_idx)
                    if prev_meta is not None and prev_meta != nvfp4_meta:
                        raise ValueError(
                            f"NVFP4 group {g_idx} has inconsistent layer layouts: {prev_meta!r} != {nvfp4_meta!r}"
                        )
                    parsed_nvfp4_layouts_by_group[g_idx] = nvfp4_meta
                parsed_layers.append((lname, g_idx, l_idx, k_buf, v_buf, layout))
                parsed_layer_names_by_group.setdefault(g_idx, []).append(lname)
                cap = int(k_buf.shape[0])
                prev_cap = min_buf_blocks_by_group.get(g_idx)
                min_buf_blocks_by_group[g_idx] = cap if prev_cap is None else min(prev_cap, cap)
        except Exception as exc:
            logger.warning("OasisKVConnector.start_load_kv: invalid KV cache tensor shape: %s", exc)
            for req_meta in active_loads:
                _record_failure(req_meta, f"invalid KV cache tensor shape: {exc}")
            _raise_if_sync_hma_failed()
            return

        # Phase 1: Atomically fetch & validate ALL active group snapshots + block-ID bounds before touching ANY KV tensor.
        loaded_reqs: list[tuple[OasisLoadReqMeta, list[OasisKVSnapshot | None]]] = []
        for req_meta in active_loads:
            try:
                if not self._is_hma:
                    snap0 = self._resolve_worker_snapshot(req_meta)
                    cap0 = min_buf_blocks_by_group[0]
                    sb0, eb0 = req_meta.start_block_idx, req_meta.matched_blocks
                    t0 = req_meta.block_ids if len(req_meta.block_ids) == (eb0 - sb0) else req_meta.block_ids[sb0:eb0]
                    if len(t0) != (eb0 - sb0) or any(b < 0 or b >= cap0 for b in t0):
                        raise IndexError(f"Destination block IDs out of range [0, {cap0}) for req {req_meta.req_id!r}")
                    snaps: list[OasisKVSnapshot | None] = [snap0]
                else:
                    assert (
                        req_meta.cache_keys_by_group is not None
                        and req_meta.matched_blocks_by_group is not None
                        and req_meta.start_block_idx_by_group is not None
                        and req_meta.block_ids_by_group is not None
                    )
                    snaps = []
                    for g in self._groups:
                        gi = g.group_idx
                        if not g.is_cacheable:
                            # Scratch group (CircularBufferManager) or PP stage owning 0 layers: no-op slot.
                            snaps.append(None)
                            continue
                        if g.kind == "mamba":
                            snap_r = self._resolve_recurrent_worker_snapshot(
                                g, req_meta, cache_key=req_meta.cache_keys_by_group[gi]
                            )
                            tgt_r = req_meta.block_ids_by_group[gi]
                            cap_r = min_buf_blocks_by_group.get(gi, 0)
                            if not (1 <= len(tgt_r) <= 2) or any(not (0 < int(b) < cap_r) for b in tgt_r):
                                raise IndexError(
                                    f"Recurrent group {gi} state target {tgt_r} invalid (null block or outside "
                                    f"[1, {cap_r})) for req {req_meta.req_id!r}"
                                )
                            snaps.append(snap_r)
                            continue
                        sb_g = req_meta.start_block_idx_by_group[gi]
                        eb_g = req_meta.matched_blocks_by_group[gi]
                        raw_tg = req_meta.block_ids_by_group[gi]
                        snap_g = self._resolve_group_worker_snapshot(
                            g,
                            req_meta,
                            cache_key=req_meta.cache_keys_by_group[gi],
                            start_blk=sb_g,
                            matched_blocks=eb_g,
                            target_block_ids=raw_tg,
                        )
                        cap_g = min_buf_blocks_by_group[gi]
                        tg = raw_tg if len(raw_tg) == (eb_g - sb_g) else raw_tg[sb_g:eb_g]
                        if len(tg) != (eb_g - sb_g) or any(b < 0 or b >= cap_g for b in tg):
                            raise IndexError(
                                f"Group {gi} destination block IDs out of range [0, {cap_g}) for req {req_meta.req_id!r}"
                            )
                        snaps.append(snap_g)
                # Verify NVFP4 physical layout, stride order, swizzle tag, and static layer k_scale/v_scale
                # fingerprints BEFORE copying a single byte into any KV cache buffer.
                for g in self._groups:
                    if g.kv_quant_mode_name != "NVFP4":
                        continue
                    gi = g.group_idx
                    snap_g = snaps[gi]
                    if snap_g is None:
                        continue
                    res_meta = snap_g.resident_meta
                    saved_nvfp4_layout = res_meta.get("nvfp4_layout") if isinstance(res_meta, dict) else None
                    cur_nvfp4_layout = parsed_nvfp4_layouts_by_group.get(gi)
                    if not isinstance(saved_nvfp4_layout, dict) or cur_nvfp4_layout is None:
                        raise ValueError(
                            f"NVFP4 group {gi} snapshot missing layout header for req {req_meta.req_id!r}; "
                            "refusing unsafe raw-byte restore."
                        )
                    if saved_nvfp4_layout != cur_nvfp4_layout:
                        raise ValueError(
                            f"NVFP4 group {gi} layout/stride/swizzle mismatch for req {req_meta.req_id!r}: "
                            f"snapshot={saved_nvfp4_layout!r} != destination={cur_nvfp4_layout!r}"
                        )
                    saved_scales = res_meta.get("nvfp4_layer_scales") if isinstance(res_meta, dict) else None
                    g_lnames = g.layer_names or parsed_layer_names_by_group.get(gi, [])
                    cur_scales = {
                        ln: list(self._nvfp4_layer_scales[ln])
                        for ln in g_lnames
                        if ln in self._nvfp4_layer_scales
                    }
                    if cur_scales and len(cur_scales) != len(g_lnames):
                        raise ValueError(
                            f"NVFP4 group {gi} exposes partial layer scales ({len(cur_scales)}/{len(g_lnames)})."
                        )
                    if saved_scales is not None or cur_scales:
                        if not isinstance(saved_scales, dict) or not cur_scales or saved_scales != cur_scales:
                            raise ValueError(
                                f"NVFP4 group {gi} static k_scale/v_scale mismatch for req {req_meta.req_id!r}; "
                                "refusing to restore bytes quantized under different scales."
                            )
                loaded_reqs.append((req_meta, snaps))
            except Exception as exc:
                logger.warning("OasisKVConnector load failed for req %s: %s", req_meta.req_id, exc)
                _record_failure(req_meta, str(exc))

        if sync_hma_errors:
            _raise_if_sync_hma_failed()
        if not loaded_reqs:
            return

        first_dev = (
            parsed_layers[0][3].device
            if parsed_layers
            else (parsed_indexer_layers[0][3].device if parsed_indexer_layers else torch.device("cpu"))
        )
        use_cuda = first_dev.type == "cuda"
        if use_cuda and self._load_stream is None:
            self._load_stream = torch.cuda.Stream(device=first_dev)

        def _load_one_layer(
            g_idx: int,
            l_idx: int,
            k_buf: torch.Tensor,
            v_buf: torch.Tensor,
            layout: str,
        ) -> None:
            g = self._groups[g_idx]
            dev = k_buf.device
            out_dtype = k_buf.dtype
            for req_meta, snaps in loaded_reqs:
                snap = snaps[g_idx]
                if snap is None:
                    continue
                if self._is_hma:
                    assert (
                        req_meta.start_block_idx_by_group is not None
                        and req_meta.matched_blocks_by_group is not None
                        and req_meta.block_ids_by_group is not None
                    )
                    sb = req_meta.start_block_idx_by_group[g_idx]
                    eb = req_meta.matched_blocks_by_group[g_idx]
                    raw_targets = req_meta.block_ids_by_group[g_idx]
                else:
                    sb = req_meta.start_block_idx
                    eb = req_meta.matched_blocks
                    raw_targets = req_meta.block_ids

                if sb >= eb:
                    continue
                target_block_ids = raw_targets if len(raw_targets) == (eb - sb) else raw_targets[sb:eb]

                if self._is_hma:
                    # Null block safety: NEVER write restored KV data into vLLM's shared null_block (block_id == 0).
                    src_indices: list[int] = []
                    dst_blocks: list[int] = []
                    for off, dst_blk in enumerate(target_block_ids):
                        if dst_blk == 0:
                            continue
                        src_indices.append(sb + off)
                        dst_blocks.append(dst_blk)
                    if not dst_blocks:
                        continue
                    blk_t = torch.tensor(dst_blocks, dtype=torch.int64, device=dev)
                    if src_indices == list(range(src_indices[0], src_indices[0] + len(src_indices))):
                        s0, s1 = src_indices[0], src_indices[-1] + 1
                        k_slice = snap.host_k[l_idx, :, s0:s1]
                        v_slice = snap.host_v[l_idx, :, s0:s1]
                        ks_slice = snap.host_k_scale[l_idx, :, s0:s1] if snap.host_k_scale is not None else None
                        vs_slice = snap.host_v_scale[l_idx, :, s0:s1] if snap.host_v_scale is not None else None
                    else:
                        idx_t = torch.tensor(src_indices, dtype=torch.int64)
                        k_slice = snap.host_k[l_idx, :, idx_t]
                        v_slice = snap.host_v[l_idx, :, idx_t]
                        ks_slice = snap.host_k_scale[l_idx, :, idx_t] if snap.host_k_scale is not None else None
                        vs_slice = snap.host_v_scale[l_idx, :, idx_t] if snap.host_v_scale is not None else None
                else:
                    blk_t = torch.tensor(target_block_ids, dtype=torch.int64, device=dev)
                    k_slice = snap.host_k[l_idx, :, sb:eb]
                    v_slice = snap.host_v[l_idx, :, sb:eb]
                    ks_slice = snap.host_k_scale[l_idx, :, sb:eb] if snap.host_k_scale is not None else None
                    vs_slice = snap.host_v_scale[l_idx, :, sb:eb] if snap.host_v_scale is not None else None

                k_hbd, v_hbd = self._dequantize_layer_blocks(
                    k_slice,
                    v_slice,
                    ks_slice,
                    vs_slice,
                    device=dev,
                    out_dtype=out_dtype,
                    head_dim=g.head_dim,
                    fp8_reinterpret_dtype=g.fp8_reinterpret_dtype,
                )
                if layout == "NHD":
                    k_buf[blk_t] = k_hbd.permute(1, 2, 0, 3)
                    v_buf[blk_t] = v_hbd.permute(1, 2, 0, 3)
                else:
                    k_buf[blk_t] = k_hbd.permute(1, 0, 2, 3)
                    v_buf[blk_t] = v_hbd.permute(1, 0, 2, 3)

        def _load_one_indexer_layer(
            g_idx: int,
            idx_l: int,
            kv_buf: torch.Tensor,
            layout: str,
        ) -> None:
            dev = kv_buf.device
            for req_meta, snaps in loaded_reqs:
                snap = snaps[g_idx]
                if snap is None:
                    continue
                qsa_t = snap.index_tensors.get("qsa_indexer")
                if qsa_t is None:
                    continue
                assert (
                    req_meta.start_block_idx_by_group is not None
                    and req_meta.matched_blocks_by_group is not None
                    and req_meta.block_ids_by_group is not None
                )
                sb = req_meta.start_block_idx_by_group[g_idx]
                eb = req_meta.matched_blocks_by_group[g_idx]
                raw_targets = req_meta.block_ids_by_group[g_idx]
                if sb >= eb:
                    continue
                target_block_ids = raw_targets if len(raw_targets) == (eb - sb) else raw_targets[sb:eb]
                src_indices: list[int] = []
                dst_blocks: list[int] = []
                for off, dst_blk in enumerate(target_block_ids):
                    if dst_blk == 0:
                        continue
                    src_indices.append(sb + off)
                    dst_blocks.append(dst_blk)
                if not dst_blocks:
                    continue
                blk_t = torch.tensor(dst_blocks, dtype=torch.int64, device=dev)
                if src_indices == list(range(src_indices[0], src_indices[0] + len(src_indices))):
                    s0, s1 = src_indices[0], src_indices[-1] + 1
                    src_slice = qsa_t[idx_l, :, s0:s1]
                else:
                    idx_t = torch.tensor(src_indices, dtype=torch.int64)
                    src_slice = qsa_t[idx_l, :, idx_t]
                _write_qsa_indexer_blocks(kv_buf, blk_t, src_slice, layout)

        try:
            if recurrent_layers:
                # Exact recurrent states are written on the current stream so the forward that follows
                # (Mamba/GDN layers never call wait_for_layer_load) always observes them.
                for req_meta, snaps in loaded_reqs:
                    for gi, rec_layers in recurrent_layers.items():
                        snap_r = snaps[gi]
                        g_r = self._groups[gi]
                        if snap_r is None or g_r.recurrent is None:
                            continue
                        assert req_meta.block_ids_by_group is not None and snap_r.recurrent_tensors is not None
                        for dst_blk_raw in req_meta.block_ids_by_group[gi]:
                            dst_blk = int(dst_blk_raw)
                            for l_idx, lname, kv_rec in sorted(rec_layers, key=lambda x: x[0]):
                                states = [
                                    snap_r.recurrent_tensors[f"state{i}"][l_idx]
                                    for i in range(g_r.recurrent.num_states)
                                ]
                                _write_recurrent_block(kv_rec, g_r.recurrent, dst_blk, states, layer_name=lname)
            has_sync_req = any(not req_meta.is_async for req_meta, _ in loaded_reqs)
            if use_cuda and self._load_stream is not None:
                cur_stream = torch.cuda.current_stream(first_dev)
                self._load_stream.wait_stream(cur_stream)
                need_pre_forward_stream_join = False
                for lname, g_idx, l_idx, k_buf, v_buf, layout in parsed_layers:
                    with torch.cuda.stream(self._load_stream):
                        _load_one_layer(g_idx, l_idx, k_buf, v_buf, layout)
                        ev = torch.cuda.Event()
                        ev.record(self._load_stream)
                    if self._groups[g_idx].no_layer_hooks:
                        need_pre_forward_stream_join = True
                    else:
                        self._layer_load_events[lname] = (ev, first_dev)
                for lname, g_idx, idx_l, kv_buf, idx_layout in parsed_indexer_layers:
                    with torch.cuda.stream(self._load_stream):
                        _load_one_indexer_layer(g_idx, idx_l, kv_buf, idx_layout)
                    need_pre_forward_stream_join = True
                if has_sync_req and need_pre_forward_stream_join:
                    # QSA sparse attention & indexer layers never invoke wait_for_layer_load; join on GPU stream.
                    with torch.cuda.stream(self._load_stream):
                        join_ev = torch.cuda.Event()
                        join_ev.record(self._load_stream)
                    cur_stream.wait_event(join_ev)
                async_reqs = [req_meta.req_id for req_meta, _ in loaded_reqs if req_meta.is_async]
                if async_reqs:
                    with torch.cuda.stream(self._load_stream):
                        req_done_ev = torch.cuda.Event()
                        req_done_ev.record(self._load_stream)
                    for rid in async_reqs:
                        self._inflight_async_recvs[rid] = (req_done_ev, first_dev)
            else:
                for lname, g_idx, l_idx, k_buf, v_buf, layout in parsed_layers:
                    _load_one_layer(g_idx, l_idx, k_buf, v_buf, layout)
                    if not self._groups[g_idx].no_layer_hooks:
                        self._layer_load_events[lname] = None
                for _lname, g_idx, idx_l, kv_buf, idx_layout in parsed_indexer_layers:
                    _load_one_indexer_layer(g_idx, idx_l, kv_buf, idx_layout)
                for req_meta, _ in loaded_reqs:
                    if req_meta.is_async:
                        self._inflight_async_recvs[req_meta.req_id] = None
        except Exception as exc:
            logger.warning("OasisKVConnector KV copy failed during start_load_kv: %s", exc)
            if use_cuda and self._load_stream is not None:
                self._load_stream.synchronize()
            self._layer_load_events.clear()
            for req_meta, _ in loaded_reqs:
                _record_failure(req_meta, f"KV copy failed: {exc}")
            _raise_if_sync_hma_failed()

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Ensure layer `layer_name`'s KV blocks have finished loading before attention runs."""
        item = self._layer_load_events.pop(layer_name, None)
        if item is not None:
            ev, dev = item
            torch.cuda.current_stream(dev).wait_event(ev)

    def _stage_tensor_d2h(self, t: torch.Tensor) -> tuple[torch.Tensor, Any]:
        """Copy one contiguous tensor to CPU/pinned host memory, asynchronously on `_save_stream` on CUDA."""
        if t.device.type != "cuda":
            return t.detach().contiguous().clone(), None
        dev = t.device
        if self._save_stream is None:
            self._save_stream = torch.cuda.Stream(device=dev)
        cur_stream = torch.cuda.current_stream(dev)
        ev_ready = torch.cuda.Event()
        ev_ready.record(cur_stream)
        host_t = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        t.record_stream(self._save_stream)
        with torch.cuda.stream(self._save_stream):
            self._save_stream.wait_event(ev_ready)
            host_t.copy_(t, non_blocking=True)
            ev_done = torch.cuda.Event()
            ev_done.record(self._save_stream)
        return host_t, ev_done

    def _capture_attention_layer_for_saves(
        self,
        g: _KVGroupState,
        l_idx: int,
        kv_layer: Any,
        saves: Sequence[OasisSaveReqMeta],
    ) -> None:
        g_idx = g.group_idx
        k_buf, v_buf, layout, nvfp4_meta = self._detect_group_attention_layer(g, kv_layer)
        if g.storage_dtype is not None and k_buf.dtype != g.storage_dtype:
            raise ValueError(
                f"Attention layer group {g_idx} layer {l_idx} dtype {k_buf.dtype} != expected spec dtype {g.storage_dtype}"
            )
        dev = k_buf.device

        for req_meta in saves:
            if req_meta.req_id in self._failed_load_reqs:
                # Suppress publishing any prefix whose prior load failed/aborted in this request.
                continue
            existing = self._pending_save_layers.get(req_meta.req_id, {}).get(g_idx, {})
            if l_idx in existing:
                continue
            if nvfp4_meta is not None:
                self._pending_save_nvfp4_layouts.setdefault(req_meta.req_id, {}).setdefault(g_idx, {})[l_idx] = (
                    nvfp4_meta
                )
            if self._is_hma:
                assert req_meta.block_ids_by_group is not None and req_meta.num_blocks_to_save_by_group is not None
                n_save = req_meta.num_blocks_to_save_by_group[g_idx]
                blk_ids = req_meta.block_ids_by_group[g_idx][:n_save]
            else:
                n_save = req_meta.num_blocks_to_save
                blk_ids = req_meta.block_ids[:n_save]

            blk_t = torch.tensor(blk_ids, dtype=torch.int64, device=dev)
            k_sel = k_buf[blk_t]
            v_sel = v_buf[blk_t]
            if self._is_hma:
                null_positions = [i for i, b in enumerate(blk_ids) if b == 0]
                if null_positions:
                    # Never treat vLLM's shared null_block (block_id == 0) as valid saved KV data.
                    k_sel = k_sel.clone()
                    v_sel = v_sel.clone()
                    null_t = torch.tensor(null_positions, dtype=torch.int64, device=dev)
                    k_sel[null_t] = 0
                    v_sel[null_t] = 0

            if layout == "NHD":
                k_hbd = k_sel.permute(2, 0, 1, 3).contiguous()
                v_hbd = v_sel.permute(2, 0, 1, 3).contiguous()
            else:
                k_hbd = k_sel.permute(1, 0, 2, 3).contiguous()
                v_hbd = v_sel.permute(1, 0, 2, 3).contiguous()

            quant_tuple = self._quantize_layer_blocks(
                k_hbd,
                v_hbd,
                head_dim=g.head_dim,
                fp8_reinterpret_dtype=g.fp8_reinterpret_dtype,
                storage_dtype=g.storage_dtype,
            )
            self._pending_save_layers.setdefault(req_meta.req_id, {}).setdefault(g_idx, {})[l_idx] = quant_tuple
            self._pending_save_meta[req_meta.req_id] = req_meta

    def _capture_indexer_layer_for_saves(
        self,
        g: _KVGroupState,
        idx_l: int,
        lname: str,
        kv_layer: Any,
        saves: Sequence[OasisSaveReqMeta],
    ) -> None:
        assert g.qsa_indexer is not None
        g_idx = g.group_idx
        layout, _cap = _detect_qsa_indexer_layer_layout(kv_layer, g.qsa_indexer, layer_name=lname)
        for req_meta in saves:
            if req_meta.req_id in self._failed_load_reqs:
                continue
            existing = self._pending_save_indexer_layers.get(req_meta.req_id, {}).get(g_idx, {})
            if idx_l in existing:
                continue
            assert req_meta.block_ids_by_group is not None and req_meta.num_blocks_to_save_by_group is not None
            n_save = req_meta.num_blocks_to_save_by_group[g_idx]
            blk_ids = req_meta.block_ids_by_group[g_idx][:n_save]
            hbsd = _read_qsa_indexer_blocks(kv_layer, blk_ids, g.qsa_indexer, layout)
            staged = self._stage_tensor_d2h(hbsd)
            self._pending_save_indexer_layers.setdefault(req_meta.req_id, {}).setdefault(g_idx, {})[idx_l] = staged
            self._pending_save_meta[req_meta.req_id] = req_meta

    @torch.no_grad()
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        """Extract & compress `layer_name`'s KV blocks for every request scheduled to save."""
        del attn_metadata, kwargs
        if not self.has_connector_metadata() or not self._caches_enabled():
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, OasisKVConnectorMetadata)
        if not meta.saves:
            return

        if self._is_hma:
            if layer_name in self._scratch_layer_names:
                return
            idx_mapping = self._indexer_layer_name_to_group_and_idx.get(layer_name)
            if idx_mapping is not None:
                g_idx, idx_l = idx_mapping
                self._capture_indexer_layer_for_saves(self._groups[g_idx], idx_l, layer_name, kv_layer, meta.saves)
                return
            mapping = self._layer_name_to_group_and_idx.get(layer_name)
            if mapping is None:
                # Skip KV-sharing alias layers not in physical kv_cache_groups.
                return
            g_idx, l_idx = mapping
            if self._groups[g_idx].kind == "mamba":
                # Recurrent states are captured losslessly at wait_for_save (end of forward), never here.
                if layer_name not in self._registered_kv_caches:
                    self._recurrent_layer_refs[layer_name] = kv_layer
                return
        else:
            if self._registered_kv_caches and layer_name not in self._layer_name_to_idx:
                # MEDIUM-3: skip unregistered KV-sharing alias layers so expected_layers stays exact.
                return
            if layer_name not in self._layer_name_to_idx:
                idx = len(self._layer_name_to_idx)
                self._layer_name_to_idx[layer_name] = idx
                self._layer_name_to_group_and_idx[layer_name] = (0, idx)
                self._groups[0].layer_name_to_local_idx[layer_name] = idx
            g_idx, l_idx = self._layer_name_to_group_and_idx[layer_name]

        self._capture_attention_layer_for_saves(self._groups[g_idx], l_idx, kv_layer, meta.saves)

    @torch.no_grad()
    def wait_for_save(self) -> None:
        """Join async D2H save events, assemble compressed `OasisKVSnapshot`s, and commit to cache.

        Best-effort (M3): logs and swallows transient I/O or capacity errors instead of crashing
        the engine step. Never populates `finished_sending` (H1).
        """
        if not self._caches_enabled():
            self._pending_save_layers.clear()
            self._pending_save_indexer_layers.clear()
            self._pending_save_nvfp4_layouts.clear()
            self._pending_save_meta.clear()
            self._staged_recurrent_states.clear()
            return

        meta: OasisKVConnectorMetadata | None = None
        if self.has_connector_metadata():
            raw_meta = self._get_connector_metadata()
            if isinstance(raw_meta, OasisKVConnectorMetadata):
                meta = raw_meta

        # Clear any worker-staged recurrent checkpoints discarded by scheduler (preemption, cancellation,
        # finish, all-cached) BEFORE saves or new same-step re-staging runs so stale snapshots can never
        # survive or be committed.
        if meta is not None and meta.discard_staged_recurrent_req_ids:
            for drop_id in meta.discard_staged_recurrent_req_ids:
                self._staged_recurrent_states.pop(drop_id, None)

        # Post-forward capture for layers whose attention backend does not invoke save_kv_layer()
        # (e.g. vLLM 0.35 Qwen4ExpQSABackend with supports_kv_connector()==False and QSACompressedKeyCache).
        if self._is_hma and meta is not None and meta.saves:
            live_saves = [rm for rm in meta.saves if rm.req_id not in self._failed_load_reqs]
            for rm in meta.saves:
                if rm.req_id in self._failed_load_reqs:
                    self._staged_recurrent_states.pop(rm.req_id, None)
            if live_saves:
                for g in self._groups:
                    if not g.is_cacheable or not g.is_paged_kv:
                        continue
                    if g.no_layer_hooks:
                        for l_idx, lname in enumerate(g.layer_names):
                            kv_layer = self._registered_kv_caches.get(lname)
                            if kv_layer is not None:
                                try:
                                    self._capture_attention_layer_for_saves(g, l_idx, kv_layer, live_saves)
                                except Exception as exc:
                                    logger.warning(
                                        "OasisKVConnector.wait_for_save: failed post-forward capture for %s: %s",
                                        lname,
                                        exc,
                                    )
                    for idx_l, lname in enumerate(g.indexer_layer_names):
                        kv_layer = self._registered_kv_caches.get(lname)
                        if kv_layer is not None:
                            try:
                                self._capture_indexer_layer_for_saves(g, idx_l, lname, kv_layer, live_saves)
                            except Exception as exc:
                                logger.warning(
                                    "OasisKVConnector.wait_for_save: failed indexer capture for %s: %s",
                                    lname,
                                    exc,
                                )

        req_ids_to_commit = list(
            dict.fromkeys((*self._pending_save_layers.keys(), *self._pending_save_indexer_layers.keys()))
        )
        for req_id in req_ids_to_commit:
            group_map = self._pending_save_layers.get(req_id, {})
            idx_group_map = self._pending_save_indexer_layers.get(req_id, {})
            req_meta = self._pending_save_meta.pop(req_id, None)
            if req_meta is None or req_id in self._failed_load_reqs:
                self._staged_recurrent_states.pop(req_id, None)
                continue
            try:
                # Verify completeness across ALL active paged groups (attention + QSA indexer) before committing.
                active_groups = [g for g in self._groups if g.is_cacheable and g.is_paged_kv]
                ordered_by_group: list[
                    tuple[
                        _KVGroupState,
                        list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]],
                        list[tuple[torch.Tensor, Any]],
                    ]
                ] = []
                incomplete = False
                for g in active_groups:
                    expected_g = (
                        max(self._num_layers, len(self._layer_name_to_idx))
                        if not self._is_hma
                        else g.num_layers
                    )
                    layer_map = group_map.get(g.group_idx, {})
                    if expected_g > 0 and len(layer_map) < expected_g:
                        logger.warning(
                            "OasisKVConnector.wait_for_save: req %s group %d collected %d/%d layers; "
                            "skipping incomplete snapshot",
                            req_id,
                            g.group_idx,
                            len(layer_map),
                            expected_g,
                        )
                        incomplete = True
                        break
                    expected_idx = g.num_indexer_layers
                    idx_map = idx_group_map.get(g.group_idx, {})
                    if expected_idx > 0 and len(idx_map) < expected_idx:
                        logger.warning(
                            "OasisKVConnector.wait_for_save: req %s group %d collected %d/%d QSA indexer layers; "
                            "skipping incomplete snapshot",
                            req_id,
                            g.group_idx,
                            len(idx_map),
                            expected_idx,
                        )
                        incomplete = True
                        break
                    ordered_attn = [layer_map[l] for l in range(expected_g)] if expected_g > 0 else []
                    ordered_idx = [idx_map[l] for l in range(expected_idx)] if expected_idx > 0 else []
                    ordered_by_group.append((g, ordered_attn, ordered_idx))
                if incomplete:
                    self._staged_recurrent_states.pop(req_id, None)
                    continue

                # Capture exact recurrent checkpoints (lossless, end of this forward) BEFORE committing any
                # attention snapshot; a recurrent hybrid prefix without its recurrent state is never saved.
                rec_snaps: list[tuple[_KVGroupState, OasisKVSnapshot]] = []
                if self._has_recurrent:
                    rec_snaps = self._capture_recurrent_snapshots(req_meta)
                    if not rec_snaps:
                        continue

                # M4: synchronize async CUDA D2H events once before touching pinned host tensors.
                for _g, ordered_attn, ordered_idx in ordered_by_group:
                    for item in ordered_attn:
                        ev_done = item[4]
                        if ev_done is not None:
                            ev_done.synchronize()
                    for _t_idx, ev_idx in ordered_idx:
                        if ev_idx is not None:
                            ev_idx.synchronize()

                for g, ordered_attn, ordered_idx in ordered_by_group:
                    assert g.prefix_cache is not None
                    if ordered_attn:
                        host_k = torch.stack([t[0] for t in ordered_attn], dim=0).contiguous()
                        host_v = torch.stack([t[1] for t in ordered_attn], dim=0).contiguous()
                        has_scales = ordered_attn[0][2] is not None
                        host_ks = torch.stack([t[2] for t in ordered_attn], dim=0).contiguous() if has_scales else None
                        host_vs = torch.stack([t[3] for t in ordered_attn], dim=0).contiguous() if has_scales else None
                    else:
                        host_k = torch.empty((0,), dtype=torch.uint8)
                        host_v = torch.empty((0,), dtype=torch.uint8)
                        host_ks = None
                        host_vs = None

                    idx_tensors: dict[str, torch.Tensor] = {}
                    if ordered_idx:
                        idx_tensors["qsa_indexer"] = torch.stack([t[0] for t in ordered_idx], dim=0).contiguous()

                    if self._is_hma:
                        assert (
                            req_meta.num_blocks_to_save_by_group is not None
                            and req_meta.block_ids_by_group is not None
                        )
                        n_blks = req_meta.num_blocks_to_save_by_group[g.group_idx]
                        blks_g = req_meta.block_ids_by_group[g.group_idx][:n_blks]
                        seq_len = n_blks * g.block_size
                        if g.kind == "swa":
                            valid_mask = [b != 0 for b in blks_g]
                            live_start = _compute_live_start_block(valid_mask)
                            res_meta: dict[str, Any] | None = {
                                "hma_group_idx": g.group_idx,
                                "hma_group_kind": "swa",
                                "live_start_block": live_start,
                                "has_null_blocks": live_start > 0 or not all(valid_mask),
                                "valid_block_mask": valid_mask,
                            }
                        else:
                            res_meta = {
                                "hma_group_idx": g.group_idx,
                                "hma_group_kind": g.kind,
                            }
                    else:
                        n_blks = req_meta.num_blocks_to_save
                        seq_len = n_blks * g.block_size
                        res_meta = None

                    if g.kv_quant_mode_name == "NVFP4":
                        lay_map = self._pending_save_nvfp4_layouts.get(req_id, {}).get(g.group_idx, {})
                        if len(lay_map) < len(ordered_attn) or not ordered_attn:
                            raise ValueError(
                                f"NVFP4 group {g.group_idx} missing per-layer layout metadata for req {req_id!r}"
                            )
                        first_nvfp4_meta = lay_map[0]
                        for li in range(1, len(ordered_attn)):
                            if lay_map[li] != first_nvfp4_meta:
                                raise ValueError(
                                    f"NVFP4 group {g.group_idx} inconsistent layer layouts for req {req_id!r}: "
                                    f"{first_nvfp4_meta!r} != {lay_map[li]!r}"
                                )
                        if res_meta is None:
                            res_meta = {}
                        res_meta["nvfp4_layout"] = dict(first_nvfp4_meta)
                        g_lnames = g.layer_names or [
                            ln for ln, gi_li in self._layer_name_to_group_and_idx.items() if gi_li[0] == g.group_idx
                        ]
                        saved_scales = {
                            ln: list(self._nvfp4_layer_scales[ln])
                            for ln in g_lnames
                            if ln in self._nvfp4_layer_scales
                        }
                        if saved_scales:
                            if len(saved_scales) != len(g_lnames):
                                raise ValueError(
                                    f"NVFP4 group {g.group_idx} exposes partial layer scales "
                                    f"({len(saved_scales)}/{len(g_lnames)}) for req {req_id!r}"
                                )
                            res_meta["nvfp4_layer_scales"] = saved_scales

                    snap = OasisKVSnapshot(
                        key="",
                        seq_len=seq_len,
                        n_blocks=n_blks,
                        config_sig=dict(g.config_sig),
                        host_k=host_k,
                        host_v=host_v,
                        host_k_scale=host_ks,
                        host_v_scale=host_vs,
                        index_tensors=idx_tensors,
                        resident_meta=res_meta,
                        kind="prefix",
                    )
                    g.prefix_cache.put_prefix(
                        req_meta.token_ids[:seq_len],
                        snap,
                        persist_nvme=req_meta.persist_nvme,
                    )
                    # M5: update recorded dir mtime on both self and shared cache so self-writes never trigger rescan.
                    g.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g)
                    setattr(g.prefix_cache, "_vllm_last_mtime_ns", g.last_nvme_dir_mtime_ns)
                    g.neg_hash_cache.clear()
                    g.swa_meta_cache.clear()
                for g, rsnap in rec_snaps:
                    assert g.prefix_cache is not None
                    g.prefix_cache.put_exact(
                        req_meta.token_ids[: rsnap.seq_len], rsnap, persist_nvme=req_meta.persist_nvme
                    )
                    g.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g)
                    setattr(g.prefix_cache, "_vllm_last_mtime_ns", g.last_nvme_dir_mtime_ns)
                    g.neg_hash_cache.clear()
                self._last_nvme_dir_mtime_ns = self._groups[0].last_nvme_dir_mtime_ns
            except Exception as exc:
                self._staged_recurrent_states.pop(req_id, None)
                logger.warning("OasisKVConnector.wait_for_save: skipping prefix save for %s: %s", req_id, exc)

        # Ensure any save meta whose layer hooks failed completely still clears its staged checkpoint.
        if meta is not None and meta.saves:
            for rm in meta.saves:
                self._staged_recurrent_states.pop(rm.req_id, None)

        self._pending_save_layers.clear()
        self._pending_save_indexer_layers.clear()
        self._pending_save_nvfp4_layouts.clear()
        self._pending_save_meta.clear()

        # Copy any detached recurrent prefill checkpoints exported on intermediate chunks into
        # worker-owned CPU memory before this step completes and vLLM releases the detached blocks.
        if meta is not None and meta.recurrent_stages:
            for stage_meta in meta.recurrent_stages:
                self._stage_recurrent_checkpoints(stage_meta)

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        """Return `(None, finished_recving)` for completed asynchronous loads.

        - H1: `finished_sending` is ALWAYS `None` because `request_finished()` returns `False`.
        - M2: synchronous loads never populate `finished_recving`.
        - H3: CUDA async loads are reported only once their completion event reports `ev.query() == True`.
        """
        for raw_fin_id in finished_req_ids or ():
            fin_id = str(raw_fin_id)
            self._failed_load_reqs.discard(fin_id)
            self._pending_save_layers.pop(fin_id, None)
            self._pending_save_nvfp4_layouts.pop(fin_id, None)
            self._pending_save_meta.pop(fin_id, None)
            self._staged_recurrent_states.pop(fin_id, None)

        recving: set[str] = set(self._ready_async_recvs)
        self._ready_async_recvs.clear()

        for req_id, item in list(self._inflight_async_recvs.items()):
            if item is None:
                recving.add(req_id)
                self._inflight_async_recvs.pop(req_id, None)
            else:
                ev, _dev = item
                if ev.query():
                    recving.add(req_id)
                    self._inflight_async_recvs.pop(req_id, None)

        return None, (recving or None)

    def get_transfer_results(
        self,
        finished_req_ids: set[str],
    ) -> KVConnectorTransferResults:
        """vLLM 0.34.0+ transfer result hook surfacing failed async loads via `failed_recving`."""
        sending, recving = self.get_finished(finished_req_ids)
        failed = set(self._failed_async_recvs)
        self._failed_async_recvs.clear()
        finished_recving = set(recving or ()) | failed
        return KVConnectorTransferResults(
            finished_sending=set(sending or ()),
            finished_recving=finished_recving,
            failed_recving=failed,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self._is_hma:
            # vLLM 0.34.0 scheduler._handle_invalid_blocks raises RuntimeError if invalid_block_ids
            # is non-empty for multi-group HMA.
            self._failed_load_blocks.clear()
            return set()
        out = set(self._failed_load_blocks)
        self._failed_load_blocks.clear()
        return out

    def reset_cache(self) -> bool:
        if not any(g.prefix_cache is not None for g in self._groups):
            return False
        for g in self._groups:
            if g.prefix_cache is None:
                continue
            with g.prefix_cache._lock:
                for k in list(g.prefix_cache._ram.keys()) + list(g.prefix_cache._nvme.keys()):
                    g.prefix_cache.delete(k)
            g.neg_hash_cache.clear()
            g.swa_meta_cache.clear()
            g.last_nvme_dir_mtime_ns = self._read_group_nvme_dir_mtime_ns(g)
        self._last_nvme_dir_mtime_ns = self._groups[0].last_nvme_dir_mtime_ns
        return True

    def shutdown(self) -> None:
        self._drain_outstanding_load_events()
        self._pending_save_layers.clear()
        self._pending_save_indexer_layers.clear()
        self._pending_save_nvfp4_layouts.clear()
        self._pending_save_meta.clear()
        self._nvfp4_layer_scales.clear()
        self._staged_recurrent_states.clear()
        self._staged_recurrent_req_ids.clear()
        self._pending_discard_staged_reqs.clear()
        self._inflight_async_recvs.clear()
        self._ready_async_recvs.clear()
        self._failed_async_recvs.clear()
        self._tracked_reqs.clear()
        self._matched_hints.clear()
        self._pending_loads.clear()
        self._latest_alloc_blocks.clear()
        self._failed_load_reqs.clear()
        self._outstanding_async_recv_reqs.clear()
        self._scheduler_failed_recv_reqs.clear()
        self._pp_remote_groups_cache.clear()
        self._recurrent_layer_refs.clear()
        for g in self._groups:
            g.neg_hash_cache.clear()
            g.swa_meta_cache.clear()
