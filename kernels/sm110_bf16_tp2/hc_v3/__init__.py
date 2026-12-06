"""Thor SM110a v2 optimized kernel pack for Qwen4-35B-A3B-NVFP4."""
import sys

def arm_hooks(when_imported_fn=None):
    from . import qwen4_thor_hc, qwen4_thor_quant_v2, qwen4_thor_moe_v2, qwen4_thor_dflash_v2, qwen4_thor_dual_verify

    hooks = (
        ("sglang.srt.layers.hyperconnection", qwen4_thor_hc.patch_hyperconnection),
        ("sglang.srt.model_executor.model_runner", qwen4_thor_hc.patch_model_runner_extend_guard),
        ("sglang.srt.models.qwen2_moe", qwen4_thor_quant_v2.patch_qwen2_moe_mlp),
        ("sglang.srt.models.qwen3_5", qwen4_thor_quant_v2.patch_qwen3_5_gdn_norm_out),
        ("flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize", qwen4_thor_moe_v2.patch_flashinfer_moe_finalize),
        ("sglang.srt.speculative.dflash_utils", qwen4_thor_dflash_v2.patch_dflash_utils),
        ("sglang.srt.models.dflash", qwen4_thor_dflash_v2.patch_dflash_attention),
        ("sglang.srt.speculative.dflash_worker_v2", lambda m: (qwen4_thor_dflash_v2.patch_dflash_worker_aux_guard(m), qwen4_thor_dual_verify.patch_dflash_worker_dual_verify(m))),
        ("sglang.srt.model_executor.runner.decode_cuda_graph_runner", qwen4_thor_dual_verify.patch_decode_cuda_graph_runner),
        ("sglang.srt.layers.attention.qwen_sparse_attn_backend", qwen4_thor_dual_verify.patch_qsa_backend),
        ("sglang.srt.layers.attention.hybrid_linear_attn_backend", qwen4_thor_dual_verify.patch_hybrid_linear_attn),
        ("nvfp4_dense", lambda m: (qwen4_thor_quant_v2.patch_nvfp4_dense_quant(m), qwen4_thor_dflash_v2.patch_nvfp4_dense_dflash(m))),
    )
    if when_imported_fn is None:
        for modname, cb in hooks:
            if modname in sys.modules:
                cb(sys.modules[modname])
        return
    for modname, cb in hooks:
        when_imported_fn(modname, cb)
