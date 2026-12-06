import sys
sys.path.insert(0, "/work_root")
sys.path.insert(0, "/work_root/overlay")
import kernels_opt_v2
from kernels_opt_v2 import qwen4_thor_hc, qwen4_thor_quant_v2, qwen4_thor_moe_v2, qwen4_thor_dflash_v2
hc = qwen4_thor_hc.get_hc_module()
qm = qwen4_thor_quant_v2.get_quant_module()
fm = qwen4_thor_moe_v2.get_finalize_module()
print("hc:", {k: hasattr(hc, k) for k in ("hc_norm_mix", "hc_mix", "hc_boundary", "hc_boundary_apply")})
print("quant_v2:", {k: hasattr(qm, k) for k in ("rmsnorm_nvfp4_quant", "rmsnorm_add_nvfp4_quant", "rmsnorm_gated_nvfp4_quant", "swiglu_nvfp4_quant", "nvfp4_quant_static")})
print("moe_v2:", hasattr(fm, "moe_finalize_sm110"))
import nvfp4_dense, sglang.srt.layers.hyperconnection as hcm, sglang.srt.models.qwen2_moe as q2m, sglang.srt.models.qwen3_5 as q35, sglang.srt.models.dflash as df, sglang.srt.speculative.dflash_utils as dfu, flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize as mf
qwen4_thor_hc.patch_hyperconnection(hcm)
qwen4_thor_quant_v2.patch_nvfp4_dense_quant(nvfp4_dense)
qwen4_thor_quant_v2.patch_qwen2_moe_mlp(q2m)
qwen4_thor_quant_v2.patch_qwen3_5_gdn_norm_out(q35)
qwen4_thor_moe_v2.patch_flashinfer_moe_finalize(mf)
qwen4_thor_dflash_v2.patch_dflash_utils(dfu)
qwen4_thor_dflash_v2.patch_dflash_attention(df)
qwen4_thor_dflash_v2.patch_nvfp4_dense_dflash(nvfp4_dense)
print("ALL HOOKS ARMED OK, hotvocab=", qwen4_thor_dflash_v2.default_hotvocab_path())
