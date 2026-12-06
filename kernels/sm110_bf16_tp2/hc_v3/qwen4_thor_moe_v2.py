"""Thor SM110a deterministic 1-pass top-8 MoE finalize hook (zero atomicAdd, PDL)."""
import functools
import os
import sys

_MOD = None

def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")

def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_thor_moe_v2 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()

def get_finalize_module():
    global _MOD
    if _MOD is None:
        import tvm_ffi
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "moe_finalize_sm110.so")
        _MOD = tvm_ffi.load_module(so_path)
    return _MOD

def patch_flashinfer_moe_finalize(mod):
    if not _on("QWEN4_THOR_MOE_FINALIZE_SM110", "1"):
        return
    orig = getattr(mod, "moe_unpermute", None)
    if orig is None or getattr(orig, "_thor_finalize_sm110", False):
        return
    fmod = get_finalize_module()

    @functools.wraps(orig)
    def moe_unpermute(
        permuted_input,
        output,
        expanded_idx_to_permuted_idx,
        topk_scales,
        num_tokens: int,
        top_k: int,
        *,
        enable_pdl: bool = True,
        input_is_expanded: bool = False,
    ):
        if (
            num_tokens > 0
            and top_k == 8
            and output.is_cuda
            and output.dtype == permuted_input.dtype
            and str(output.dtype) == "torch.bfloat16"
            and output.shape[1] % 8 == 0
            and permuted_input.is_contiguous()
            and output.is_contiguous()
            and expanded_idx_to_permuted_idx.is_contiguous()
            and topk_scales.is_contiguous()
        ):
            fmod.moe_finalize_sm110(
                permuted_input,
                output,
                expanded_idx_to_permuted_idx,
                topk_scales,
                int(num_tokens),
                int(top_k),
                1 if input_is_expanded else 0,
                1 if enable_pdl else 0,
            )
            return
        return orig(
            permuted_input,
            output,
            expanded_idx_to_permuted_idx,
            topk_scales,
            num_tokens,
            top_k,
            enable_pdl=enable_pdl,
            input_is_expanded=input_is_expanded,
        )

    moe_unpermute._thor_finalize_sm110 = True
    mod.moe_unpermute = moe_unpermute
    _log("patched flashinfer moe_finalize.moe_unpermute -> moe_finalize_sm110.so (deterministic, zero atomicAdd, PDL)")
