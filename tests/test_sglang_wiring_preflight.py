"""CPU unit tests for atomic in-memory preflight in integrations/sglang/apply_wiring.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
APPLY_SCRIPT = REPO_ROOT / "integrations" / "sglang" / "apply_wiring.py"
SRC_DIR = REPO_ROOT / "src" / "oasiskv" / "integrations" / "sglang"

RUNTIME_DST_PATHS = (
    "mem_cache/oasiskv_memory_pool.py",
    "mem_cache/oasiskv_draft_ring.py",
    "managers/oasiskv_coordinator.py",
    "layers/attention/oasiskv_backend.py",
    "mem_cache/oasiskv_qsa.py",
)


def _load_apply_wiring():
    spec = importlib.util.spec_from_file_location("basinkv_apply_wiring", APPLY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_tree_files(variant: str = "main") -> Dict[str, str]:
    """Minimal synthetic SGLang srt files covering every anchor in apply_wiring.py."""
    assert variant in ("main", "v1.0.0")
    if variant == "main":
        pool_cfg = """class P:
    def _compute_cell_size(self, model_config, num_layers, kvc):
        cell_size = 0
        cell_size += self._compute_qsa_cell_size(
            hf_config=model_config.hf_config,
            num_layers=num_layers,
            kv_shard_size=kvc.kv_shard_size,
        )
        cell_size += self._compute_sdsa_cell_size(
            hf_config=model_config.hf_config, num_layers=num_layers
        )
        return cell_size
"""
        kv_cfg_rest = """        draft_kv_ring_gb = self._dflash_draft_kv_ring_bytes() / (1 << 30)
        hyv4_dfly_buffer_gb = self._hyv4_dfly_buffer_bytes() / (1 << 30)
        rest_memory -= draft_kv_ring_gb + hyv4_dfly_buffer_gb

        # Loaded weights (target + draft) can exceed the static budget
        if rest_memory <= 0:
            # The multimodal reservation, draft KV ring, and DFLY buffers come
            # out of the budget at any fraction, so the fraction has to leave
            # room for them as well as for the weights.
            reserved_gb = mm_reservation_gb + draft_kv_ring_gb + hyv4_dfly_buffer_gb
"""
        kv_cfg_mamba_fn = """    def _mamba_sized_after_capture(self) -> bool:
        return (
            self.mambaish_config is not None
            and self.post_capture_kv_active
            and not self.is_draft_worker
            and not get_memory().enable_unified_memory
        )
"""
        kv_cfg_swa_sig = """    def _build_hybrid_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
        mha_pool_class: type,
        hybrid_pool_class: Optional[type] = None,
    ) -> KVCache:
"""
        kv_cfg_swa_call = """        token_to_kv_pool = (hybrid_pool_class or SWAKVPool)(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
"""
        req_retirer_retract = """        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)

        if req.eviction_request is not None and not isinstance(
            req.finished_reason, FINISH_ABORT
        ):
            pass
"""
        eagle_post = """    clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)

    logits, sampling_info = verify.adjust(
        logits_output, host_tree=host_tree, barrier=sampling_barrier
    )
    # The post-verify graphs skip the c128 cleanup below. They replay only rounds
    # no stage edits, so commit never cuts their accept.
    post = None
    if post_verify_graphs is not None and not clears_c128:
        pass
"""
        sched_prepare = """        new_batch.prepare_for_extend()
        self.sampling_params_pool.admit(new_batch.reqs)

        if self.tp_worker.model_runner.prefill_aware_swa:
            pass
"""
        sb_init_tensors = """        # Init tensors
        reqs = self.reqs
        input_ids = [r.get_extend_ids() for r in reqs]
"""
        model_hook_exaone = """            accepted_backends = ["fa3", "triton", "trtllm_mha", "intel_xpu"]
            attention_backend = resolved_view(server_args).attention_backend
"""
        auto_kv_sizing_file = """class AutoKVSizingInputs:
    enable_hisparse: bool


def _inputs_from(server_args):
    return AutoKVSizingInputs(
        enable_hisparse=cfg.enable_hisparse,
    )


def _static_capability_miss(inputs):
    if inputs.compressed_kv_or_minimax_sparse:
        return "compressed-KV and MiniMax sparse pools allocate eagerly"
    return None
"""
    else:
        pool_cfg = """class P:
    def _compute_cell_size(self, model_config, num_layers, kvc):
        cell_size = 0
        cell_size += self._compute_qsa_cell_size(
            hf_config=model_config.hf_config,
            num_layers=num_layers,
            kv_shard_size=kvc.kv_shard_size,
        )
        return cell_size
"""
        kv_cfg_rest = """        rest_memory -= self._dflash_draft_kv_ring_bytes() / (1 << 30)
"""
        kv_cfg_mamba_fn = ""
        kv_cfg_swa_sig = """    def _build_hybrid_swa_kv_pool(
        self,
        *,
        full_max_total_num_tokens: Optional[int],
        swa_max_total_num_tokens: Optional[int],
        mha_pool_class: type,
    ) -> KVCache:
"""
        kv_cfg_swa_call = """        token_to_kv_pool = SWAKVPool(
            size=full_max_total_num_tokens,
            size_swa=size_swa,
            page_size=self.pool_page_size,
            dtype=self.kv_cache_dtype,
            post_capture_active=self.post_capture_kv_active,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            swa_attention_layer_ids=swa_attention_layer_ids,
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            token_to_kv_pool_class=swa_pool_class,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            **kwargs,
        )
"""
        req_retirer_retract = """        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)

        # PD decode backs the KV up
"""
        eagle_post = """    clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)
    # SGLang's post-verify graphs when they are on, for a batch they can replay;
    # they skip the c128 cleanup below, so not for a KV pool that needs it.
    post = (
        None
        if post_verify_graphs is None or clears_c128
        else None
    )
"""
        sched_prepare = """        new_batch.prepare_for_extend()

        if self.tp_worker.model_runner.prefill_aware_swa:
            pass
"""
        sb_init_tensors = """        # Init tensors
        reqs = self.reqs
        input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
"""
        model_hook_exaone = """            accepted_backends = ["fa3", "triton", "trtllm_mha"]
            attention_backend = resolved_view(server_args).attention_backend
"""
        auto_kv_sizing_file = None

    files = {
        "arg_groups/fields/memory.py": """class MemoryArgs:
    x: A[
        Optional[str],
        Arg(
            aliases=["--hierarchical-sparse-attention-extra-config"],
        ),
    ] = None
""",
        "arg_groups/hisparse_hook.py": "def validate_hisparse(server_args):\n    pass\n",
        "arg_groups/overrides.py": """@register_post_process
def _hisparse_validation(view):
    from sglang.srt.arg_groups.hisparse_hook import validate_hisparse

    validate_hisparse(view)
    return {}
""",
        "arg_groups/choices.py": """BACKENDS = [
    "flex_attention",
]
""",
        "layers/attention/attention_registry.py": """@register_attention_backend("flex_attention")
def create_flex(runner):
    pass

def _check(runner, allowed):
                prefill_be = runner.prefill_attention_backend_str
                decode_be = runner.decode_attention_backend_str
                assert prefill_be in allowed and decode_be in allowed, (
                    "bad"
                )
            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                    QwenSparseAttnBackend,
                )

                logger.info("Using QSA for sparse full-attention layers.")
                full_attn_backend = QwenSparseAttnBackend(runner)
""",
        "model_executor/pool_configurator.py": pool_cfg,
        "mem_cache/kv_cache_configurator.py": f"""class KVCacheConfigurator:
    def _init_pools(self):
        if x:
            elif isinstance(token_to_kv_pool_allocator, HiSparseTokenToKVPoolAllocator):
                # HiSparse's target allocator hands out logical IDs from its
                # host-expanded address space. Draft KV is direct-indexed by
                # those shared IDs, so its GPU pool must span the same space.
                draft_virtual_id_space = token_to_kv_pool_allocator.size_full
                page = max(int(self.pool_page_size or 1), 1)
                draft_virtual_id_space = (
                    (draft_virtual_id_space + page - 1) // page * page
                )
                sizes = msgspec.structs.replace(
                    sizes, max_total_num_tokens=draft_virtual_id_space
                )
        state = runner_state(
            req_to_token_pool,
            token_to_kv_pool_allocator,
            table_owns_state=draft_owns_state,
        )
        # Initialize token_to_kv_pool_allocator
        need_sort = get_disagg().disaggregation_mode in ("decode", "prefill")
        if token_to_kv_pool_allocator is None:
            if y:
                elif self.is_hybrid_swa:
                    token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
                        sizes.full_max_total_num_tokens,
                        sizes.swa_max_total_num_tokens,
                        page_size=get_schedule().page_size,
                        dtype=self.kv_cache_dtype,
                        device=self.device,
                        kvcache=token_to_kv_pool,
                        need_sort=need_sort,
                        req_to_token_pool=req_to_token_pool,
                    )
                else:
                    if get_memory().enable_hisparse:
                        from sglang.srt.mem_cache.sparsity import (
                            parse_hisparse_config,
                        )
        token_to_kv_pool = pool_class(
            page_size=self.pool_page_size,
            size=max_total_num_tokens,
            dtype=self.kv_cache_dtype,
            head_num=self.model_config.get_num_kv_heads(
                get_parallel().attn_tp_size, get_parallel().attn_dcp_size
            ),
            head_dim=self.model_config.head_dim,
            # if draft worker, we only need 1 attention layer's kv pool
            full_attention_layer_ids=full_attention_layer_ids,
            device=self.device,
            mamba_pool=state_pool,
            enable_memory_saver=get_exec().features.enable_memory_saver,
            enable_kv_cache_copy=(get_spec().speculative_algorithm is not None),
            start_layer=self.layer_info.start_layer,
            full_kv_pool_class=full_pool_class,
            quant_method=quant_method,
            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **extra_args,
        )
    def _dflash_draft_kv_ring_bytes(self) -> int:
        return 0
    def _profile_available_bytes(self):
{kv_cfg_rest}
{kv_cfg_mamba_fn}
    def _apply_token_constraints(self, token_capacity: int) -> int:
        \"\"\"Apply external constraints to token capacity: user cap, PP sync.

        Page alignment is handled by the configurator, not here.
        If constraints change the value, the configurator re-runs and re-aligns.
        \"\"\"
        user_limit = get_schedule().max_total_tokens
                follows_target_swa = self._draft_follows_target_swa()
                token_to_kv_pool = self._build_mha_kv_pool(
                    max_total_num_tokens=(
                        self.memory_pool_config.swa_max_total_num_tokens
                        if follows_target_swa
                        else sizes.max_total_num_tokens
                    ),
                    mha_pool_class=mha_pool_class,
                    quant_method=quant_method,
                )
        if get_memory().enable_unified_memory:
            capacity = allocator.size_full
            if self.is_hybrid_swa:
                token_to_kv_pool = self._build_hybrid_swa_kv_pool(
                    full_max_total_num_tokens=sizes.full_max_total_num_tokens,
                    swa_max_total_num_tokens=sizes.swa_max_total_num_tokens,
                    mha_pool_class=mha_pool_class,
                )
{kv_cfg_swa_sig}
{kv_cfg_swa_call}
""",
        "mem_cache/allocation.py": """            if x:
                if out_cache_loc is None:
                    raise RuntimeError(
                        "HiSparse spec decode failed to allocate logical KV slots."
                    )
            else:
                pass
""",
        "model_executor/model_runner.py": """def _resolve_draft_be(is_draft_worker, draft_attention_backend):
    if not is_draft_worker:
        return None
    return draft_attention_backend or get_spec().speculative_draft_attention_backend

class ModelRunner:
    def __init__(self):
        # For hisparse (must be set before initialize() so CUDA graph capture can see it)
        self.hisparse_coordinator = None
        self.maybe_init_hisparse_coordinator()

        self.init_routed_experts_capturer()
    def maybe_init_hisparse_coordinator(self):
        pass
    @property
    def logical_max_total_num_tokens(self):
        \"\"\"Request-token capacity in logical tokens, not per-rank DCP rows.\"\"\"
        return 0
    def _cap(self):
        if self.enable_hisparse:
            # HiSparse uses the host-backed full pool capacity.
            pass
""",
        "model_executor/runner/decode_cuda_graph_runner.py": """def build_replay_fb_view():
    return dict(
        req_pool_indices=buffers.req_pool_indices[:bs],
        seq_lens=buffers.seq_lens[:bs],
    )
""",
        "managers/scheduler.py": f"""class Scheduler:
    def __init__(self):
        self.init_hisparse_coordinator()
            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            uocr_runtime=self.uocr_runtime,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
        new_batch.hisparse_coordinator = self.hisparse_coordinator
{sched_prepare}
        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
            pass
        if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
            if self.require_mlp_sync:
                pass
""",
        "managers/scheduler_components/batch_result_processor.py": """class BatchResultProcessor:
    hisparse_coordinator: Optional[HiSparseCoordinator]
    req_to_token_pool: ReqToTokenPool
    def run(self):
                    skip_stream_req = req

                    # Incrementally update input logprobs.
                        if get_memory().enable_hisparse:
                            kv_ops.append(
                                partial(
                                    self.hisparse_coordinator.admit_request_into_staging,
                                    req,
                                )
                            )
""",
        "managers/scheduler_components/request_retirer.py": f"""class RequestRetirer:
    def __init__(
        self,
        hisparse_coordinator: Optional[HiSparseCoordinator],
        uocr_runtime: Optional[UocrSchedulerRuntime],
    ):
        self.hisparse_coordinator = hisparse_coordinator
    def release(self, req):
        # HiSparse clears its mapping of the row before the row is freed.
        if req.kv.holds_kv and self.hisparse_coordinator is not None:
            self.hisparse_coordinator.release_request(req)
    def retract(self, req):
{req_retirer_retract}
""",
        "speculative/eagle_worker_common.py": f"""def run_eagle_verify():
{eagle_post}
    if batch.hisparse_coordinator is not None:
        batch.hisparse_coordinator.commit_spec_accept_tokens(
            batch=batch,
            accept_indices=accept_index,
        )
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=return_hidden_states_before_norm,
        extend_position_info=extend_position_info,
        iteration_ids=None if widen else iteration_ids,
    )
    # Forward sees post-write length (draft extend writes num_draft_tokens
    # slots); mutation stays on forward_batch to preserve SB.seq_lens.
""",
        "speculative/spec_utils.py": """def get_window(model_runner):
    # Read through the resolving view: handle_speculative_decoding declares both
    # fields rather than assigning them, so the raw field holds the unvalidated input.
    cfg = resolving_view(model_runner.server_args)
    window_size = int(cfg.speculative_draft_window_size or 0)
""",
        "speculative/eagle_worker_v2.py": """class EagleWorker:
    def draft(self):
        forward_batch, can_run_decode_cuda_graph, iteration_ids = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
            target_translator=self.target_worker.model_runner.runner_ids,
            num_draft_tokens=self.speculative_num_draft_tokens,
        )
        self.draft_runtime.note_draft_extend()
        # Construct input_ids
        if not batch.forward_mode.is_idle():
            pass
    def _draft_extend_for_prefill(
        self,
    ):
        pass
""",
        "speculative/eagle_info.py": """class EagleDraftExtendInput:
    # None for draft-extend's idle batch; attention backends fall back to
    # rebuilding plain metadata from seq_lens when this is None.
    kv_indptr: torch.Tensor = None

    def __post_init__(self):
        # Constant num_tokens_per_req qo layout (required for cuda-graph capture).
        qo_indptr = torch.arange(
            0,
            (bs + 1) * self.num_tokens_per_req,
            step=self.num_tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=device)
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)
""",
        "managers/schedule_batch.py": f"""class ScheduleBatch:
    # HiSparse (engine-level coordinator ref, same across batches)
    hisparse_coordinator: Optional[HiSparseCoordinator] = None
    def prepare_for_extend(self):
{sb_init_tensors}
""",
        "managers/scheduler_components/invariant_checker.py": """class Checker:
    def _check_full_pool(self, ps):
        full_available = ps.full_available_size
""",
        "models/inkling_common/attn.py": """class InklingAttn:
    def forward(self):
        attention_backend = serving_attention_backend(forward_batch)
        assert attention_backend in ("fa4", "triton")
            if fa4:
                attn_output = self.attn(
                    q,
                    k,
                    v,
                    forward_batch,
                    save_kv_cache=not prologue_did_store,
                    score_mod=get_inkling_relative_attention_score_mod(self.rel_extent),
                    aux_tensors=[rel_logits],
                    **extra_attn_kwargs,
                )
            else:
                pass
""",
        "arg_groups/model_hook.py": f"""def check(model_arch):
            supported_backends = [
                "triton",
                "trtllm_mha",
                "fa3",
                "fa4",
                "ascend",
                "intel_amx",
                "intel_xpu",
                "aiter",
            ]
        accepted_backends = gemma4_attention_backends()
        assert (
            prefill_backend in accepted_backends and decode_backend in accepted_backends
        ), (
            "bad"
        )
        assert attention_backend in {{
            "fa3",
            "aiter",
            "triton",
            "ascend",
            "trtllm_mha",
            "intel_xpu",
        }}, (
            "bad"
        )
{model_hook_exaone}
""",
        "speculative/draft_utils.py": """class Draft:
    def make(self):
        # The draft is full-attention only: give it a QSA backend of its own
        # instead of the hybrid wrapper whose linear side has no draft layers.
        backend = QwenSparseAttnBackend(self.draft_model_runner)
""",
        "layers/attention/qwen_sparse_attn_backend.py": """class MultiStep:
    def __init__(self):
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]
""",
    }
    if auto_kv_sizing_file is not None:
        files["arg_groups/auto_kv_sizing.py"] = auto_kv_sizing_file
    return files


def _make_synthetic_sglang(tmp_path: Path, variant: str = "main") -> tuple[Path, Dict[str, str]]:
    srt = tmp_path / "python" / "sglang" / "srt"
    files = _synthetic_tree_files(variant=variant)
    for rel, content in files.items():
        p = srt / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return tmp_path, files


def _snapshot(root: Path) -> Dict[str, str]:
    srt = root / "python" / "sglang" / "srt"
    return {
        str(p.relative_to(srt)): p.read_text(encoding="utf-8")
        for p in sorted(srt.rglob("*.py"))
        if p.is_file() and not p.is_symlink()
    }


def test_atomic_preflight_leaves_all_files_unmodified_on_broken_anchor(tmp_path: Path) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    # Break a late file anchor while file 1 (memory.py) and all earlier files still match.
    broken = srt / "layers" / "attention" / "qwen_sparse_attn_backend.py"
    broken.write_text("# drifted upstream\n", encoding="utf-8")
    before = _snapshot(root)
    memory_py = srt / "arg_groups" / "fields" / "memory.py"
    memory_mtime_ns = memory_py.stat().st_mtime_ns

    res = subprocess.run(
        [sys.executable, str(APPLY_SCRIPT), str(root), str(SRC_DIR)],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "qwen_sparse_attn_backend.py" in (res.stderr + res.stdout)
    assert _snapshot(root) == before
    assert memory_py.stat().st_mtime_ns == memory_mtime_ns
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


def test_atomic_preflight_broken_optional_file_anchor_aborts_cleanly(tmp_path: Path) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    (srt / "arg_groups" / "model_hook.py").write_text("# broken model hook\n", encoding="utf-8")
    before = _snapshot(root)

    mod = _load_apply_wiring()
    with pytest.raises(RuntimeError, match="model_hook.py"):
        mod.apply_wiring(root, str(SRC_DIR), check=False)

    assert _snapshot(root) == before
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


def test_atomic_preflight_broken_mamba_vmm_anchor_aborts_cleanly(tmp_path: Path) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    kv_cfg = srt / "mem_cache" / "kv_cache_configurator.py"
    kv_cfg.write_text(
        kv_cfg.read_text(encoding="utf-8").replace(
            "and not get_memory().enable_unified_memory",
            "and not get_memory().something_else",
        ),
        encoding="utf-8",
    )
    before = _snapshot(root)

    mod = _load_apply_wiring()
    with pytest.raises(RuntimeError, match="kv_cache_configurator.py"):
        mod.apply_wiring(root, str(SRC_DIR), check=False)

    assert _snapshot(root) == before
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


@pytest.mark.parametrize("flag", ["--check", "--dry-run"])
def test_check_and_dry_run_write_zero_files(tmp_path: Path, flag: str) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    before = _snapshot(root)

    res = subprocess.run(
        [sys.executable, str(APPLY_SCRIPT), flag, str(root), "integrations/sglang"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert "preflight ok:" in res.stdout
    assert "no files written" in res.stdout
    assert _snapshot(root) == before
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


@pytest.mark.parametrize("variant", ["main", "v1.0.0"])
def test_apply_wiring_succeeds_and_preserves_multi_edit_composition(
    tmp_path: Path, variant: str
) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant=variant)
    srt = root / "python" / "sglang" / "srt"

    mod = _load_apply_wiring()
    planned = mod.apply_wiring(root, str(REPO_ROOT / "integrations" / "sglang"), check=True)
    assert len(planned) == (29 if variant == "main" else 28)
    for dst in RUNTIME_DST_PATHS:
        assert dst in planned
        assert not (srt / dst).exists()

    written = mod.apply_wiring(root, str(REPO_ROOT / "integrations" / "sglang"), check=False)
    assert written == planned
    for dst in RUNTIME_DST_PATHS:
        assert (srt / dst).is_file()
        assert "OASISKV_REPO_SHIM" not in (srt / dst).read_text(encoding="utf-8")

    # Re-applying onto an already wired tree must fail loudly without modifying files.
    wired_before = _snapshot(root)
    with pytest.raises(RuntimeError, match="already or partially wired"):
        mod.apply_wiring(root, str(REPO_ROOT / "integrations" / "sglang"), check=False)
    assert _snapshot(root) == wired_before

    # Verify multi-edit files contain ALL expected edits (no stale disk overwrite).
    kv_cfg = (srt / "mem_cache" / "kv_cache_configurator.py").read_text(encoding="utf-8")
    assert "def _oasiskv_qsa_gpu_fixed_bytes" in kv_cfg
    assert "def _oasiskv_draft_kv_bytes" in kv_cfg
    assert "post_capture_mamba_active" in kv_cfg
    assert "OasisSWATokenToKVPoolAllocator" in kv_cfg
    assert "OasisQSAPagedAllocator" in kv_cfg

    pool_cfg = (srt / "model_executor" / "pool_configurator.py").read_text(encoding="utf-8")
    assert "if _qsa_cell > 0 and get_memory().enable_oasiskv:" in pool_cfg

    if variant == "main":
        assert "return _qsa_cell + _sdsa_cell" in pool_cfg
        assert "and not get_memory().enable_oasiskv" in kv_cfg
        assert "oasiskv_reserved_gb" in kv_cfg
        assert "+ oasiskv_reserved_gb" in kv_cfg
        auto_kv = (srt / "arg_groups" / "auto_kv_sizing.py").read_text(encoding="utf-8")
        assert "enable_oasiskv: bool = False" in auto_kv
        assert "enable_oasiskv=cfg.enable_oasiskv," in auto_kv
        assert 'if inputs.enable_oasiskv:\n        return "OasisKV pools allocate eagerly"' in auto_kv
    else:
        assert "return _qsa_cell" in pool_cfg
        assert "rest_memory -= self._oasiskv_qsa_gpu_fixed_bytes() / (1 << 30)" in kv_cfg
        assert not (srt / "arg_groups" / "auto_kv_sizing.py").exists()

    sched = (srt / "managers" / "scheduler.py").read_text(encoding="utf-8")
    assert "self.oasiskv_coordinator.move_ready_reqs()" in sched
    assert "self.oasiskv_coordinator.set_decode_producer_stream(self.forward_stream)" in sched
    assert "oasiskv_coordinator=self.oasiskv_coordinator" in sched
    assert "prefill_launched_reqs" in sched

    sb = (srt / "managers" / "schedule_batch.py").read_text(encoding="utf-8")
    assert "self.oasiskv_coordinator.try_restore_prefix(" in sb
    if variant == "main":
        assert "input_ids = [r.get_extend_ids() for r in reqs]" in sb
    else:
        assert "input_ids = [r.get_fill_ids()[r.prefix_len :] for r in reqs]" in sb

    ic = (srt / "managers" / "scheduler_components" / "invariant_checker.py").read_text(
        encoding="utf-8"
    )
    assert "allocator.conserve_available_size()" in ic

    hook = (srt / "arg_groups" / "hisparse_hook.py").read_text(encoding="utf-8")
    assert "def validate_oasiskv(server_args: ServerArgs) -> None:" in hook


def test_python_optimize_flag_still_rejects_broken_anchor(tmp_path: Path) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    broken = srt / "layers" / "attention" / "qwen_sparse_attn_backend.py"
    broken.write_text("# drifted upstream\n", encoding="utf-8")
    before = _snapshot(root)
    memory_py = srt / "arg_groups" / "fields" / "memory.py"
    memory_mtime_ns = memory_py.stat().st_mtime_ns

    res = subprocess.run(
        [sys.executable, "-O", str(APPLY_SCRIPT), str(root), str(SRC_DIR), "--check"],
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "qwen_sparse_attn_backend.py" in (res.stderr + res.stdout)
    assert _snapshot(root) == before
    assert memory_py.stat().st_mtime_ns == memory_mtime_ns
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


@pytest.mark.parametrize(
    "rel,snippet",
    [
        ("arg_groups/fields/memory.py", "    enable_oasiskv: bool = False\n"),
        ("arg_groups/overrides.py", "\ndef _oasiskv_validation(view):\n    pass\n"),
        ("arg_groups/hisparse_hook.py", "\ndef validate_oasiskv(server_args):\n    pass\n"),
    ],
)
def test_partial_wiring_rejected_with_zero_writes(
    tmp_path: Path, rel: str, snippet: str
) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    target = srt / rel
    target.write_text(target.read_text(encoding="utf-8") + snippet, encoding="utf-8")
    before = _snapshot(root)

    mod = _load_apply_wiring()
    with pytest.raises(RuntimeError, match="already or partially wired"):
        mod.apply_wiring(root, str(SRC_DIR), check=False)

    assert _snapshot(root) == before
    for dst in RUNTIME_DST_PATHS:
        assert not (srt / dst).exists()


@pytest.mark.parametrize(
    "dst_rel",
    ["mem_cache/oasiskv_qsa.py", "layers/attention/oasiskv_backend.py"],
)
def test_directory_at_copy_destination_rejected_with_zero_writes(
    tmp_path: Path, dst_rel: str
) -> None:
    root, _ = _make_synthetic_sglang(tmp_path, variant="main")
    srt = root / "python" / "sglang" / "srt"
    blocker = srt / dst_rel
    blocker.mkdir(parents=True)
    before = _snapshot(root)
    memory_py = srt / "arg_groups" / "fields" / "memory.py"
    memory_mtime_ns = memory_py.stat().st_mtime_ns

    mod = _load_apply_wiring()
    with pytest.raises(RuntimeError, match="not a regular file"):
        mod.apply_wiring(root, str(SRC_DIR), check=False)

    assert blocker.is_dir()
    assert _snapshot(root) == before
    assert memory_py.stat().st_mtime_ns == memory_mtime_ns
    for other in RUNTIME_DST_PATHS:
        if other != dst_rel:
            assert not (srt / other).exists()


def test_symlink_destinations_and_file_blocking_parent_rejected_with_zero_writes(
    tmp_path: Path,
) -> None:
    mod = _load_apply_wiring()

    # Case 1: broken symlink at copy destination.
    d1 = tmp_path / "broken_link"
    root1, _ = _make_synthetic_sglang(d1, variant="main")
    srt1 = root1 / "python" / "sglang" / "srt"
    link1 = srt1 / "mem_cache" / "oasiskv_qsa.py"
    link1.symlink_to(d1 / "does_not_exist.py")
    before1 = _snapshot(root1)
    with pytest.raises(RuntimeError, match="symlink"):
        mod.apply_wiring(root1, str(SRC_DIR), check=False)
    assert link1.is_symlink()
    assert _snapshot(root1) == before1

    # Case 2: symlink to directory at copy destination.
    d2 = tmp_path / "dir_link"
    root2, _ = _make_synthetic_sglang(d2, variant="main")
    srt2 = root2 / "python" / "sglang" / "srt"
    real_dir = d2 / "target_dir"
    real_dir.mkdir()
    link2 = srt2 / "mem_cache" / "oasiskv_qsa.py"
    link2.symlink_to(real_dir)
    before2 = _snapshot(root2)
    with pytest.raises(RuntimeError, match="symlink"):
        mod.apply_wiring(root2, str(SRC_DIR), check=False)
    assert link2.is_symlink()
    assert _snapshot(root2) == before2

    # Case 3: regular file blocking an ancestor directory of a destination.
    d3 = tmp_path / "file_parent"
    root3, _ = _make_synthetic_sglang(d3, variant="main")
    srt3 = root3 / "python" / "sglang" / "srt"
    import shutil

    attn_dir = srt3 / "layers" / "attention"
    shutil.rmtree(attn_dir)
    attn_dir.write_text("not a directory\n", encoding="utf-8")
    before3 = _snapshot(root3)
    with pytest.raises(RuntimeError, match="not a directory"):
        mod.apply_wiring(root3, str(SRC_DIR), check=False)
    assert attn_dir.is_file()
    assert _snapshot(root3) == before3


def test_mamba_signature_without_return_annotation_fails_loudly_or_patches(
    tmp_path: Path,
) -> None:
    mod = _load_apply_wiring()

    # Case A: drop `-> bool` AND mutate body -> must fail loudly (not silently skip).
    d1 = tmp_path / "drifted_body"
    root1, _ = _make_synthetic_sglang(d1, variant="main")
    srt1 = root1 / "python" / "sglang" / "srt"
    kv_cfg1 = srt1 / "mem_cache" / "kv_cache_configurator.py"
    kv_cfg1.write_text(
        kv_cfg1.read_text(encoding="utf-8")
        .replace(
            "def _mamba_sized_after_capture(self) -> bool:",
            "def _mamba_sized_after_capture(self):",
        )
        .replace(
            "and not get_memory().enable_unified_memory",
            "and not get_memory().other_flag",
        ),
        encoding="utf-8",
    )
    before1 = _snapshot(root1)
    with pytest.raises(RuntimeError, match="kv_cache_configurator.py"):
        mod.apply_wiring(root1, str(SRC_DIR), check=False)
    assert _snapshot(root1) == before1
    for dst in RUNTIME_DST_PATHS:
        assert not (srt1 / dst).exists()

    # Case B: drop `-> bool` only (body intact) -> must still patch enable_oasiskv.
    d2 = tmp_path / "no_annotation"
    root2, _ = _make_synthetic_sglang(d2, variant="main")
    srt2 = root2 / "python" / "sglang" / "srt"
    kv_cfg2 = srt2 / "mem_cache" / "kv_cache_configurator.py"
    kv_cfg2.write_text(
        kv_cfg2.read_text(encoding="utf-8").replace(
            "def _mamba_sized_after_capture(self) -> bool:",
            "def _mamba_sized_after_capture(self):",
        ),
        encoding="utf-8",
    )
    mod.apply_wiring(root2, str(SRC_DIR), check=False)
    assert "and not get_memory().enable_oasiskv" in kv_cfg2.read_text(encoding="utf-8")


def test_drifted_invariant_checker_and_auto_kv_sizing_fail_loudly(tmp_path: Path) -> None:
    mod = _load_apply_wiring()

    d1 = tmp_path / "drifted_ic"
    root1, _ = _make_synthetic_sglang(d1, variant="main")
    srt1 = root1 / "python" / "sglang" / "srt"
    ic = srt1 / "managers" / "scheduler_components" / "invariant_checker.py"
    ic.write_text(
        "class Checker:\n    def _check_full_pool(self, ps):\n        full_available = ps.other_size\n",
        encoding="utf-8",
    )
    before1 = _snapshot(root1)
    with pytest.raises(RuntimeError, match="invariant_checker.py"):
        mod.apply_wiring(root1, str(SRC_DIR), check=False)
    assert _snapshot(root1) == before1
    for dst in RUNTIME_DST_PATHS:
        assert not (srt1 / dst).exists()

    d2 = tmp_path / "drifted_auto_kv"
    root2, _ = _make_synthetic_sglang(d2, variant="main")
    srt2 = root2 / "python" / "sglang" / "srt"
    auto_kv = srt2 / "arg_groups" / "auto_kv_sizing.py"
    auto_kv.write_text(
        auto_kv.read_text(encoding="utf-8").replace(
            "if inputs.compressed_kv_or_minimax_sparse:",
            "if inputs.other_flag:",
        ),
        encoding="utf-8",
    )
    before2 = _snapshot(root2)
    with pytest.raises(RuntimeError, match="auto_kv_sizing.py"):
        mod.apply_wiring(root2, str(SRC_DIR), check=False)
    assert _snapshot(root2) == before2
    for dst in RUNTIME_DST_PATHS:
        assert not (srt2 / dst).exists()
