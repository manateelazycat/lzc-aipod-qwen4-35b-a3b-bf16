"""Thor SM110a PDL-enabled Fused NVFP4 Quantization & GDN/SharedExpert/QSA Hooks v2.

Includes critical Qwen4-35B-A3B decode fixes:
  1. Clears `linear_attn._fused_in_proj_weight = None` (and clones `in_proj_ba.weight`) so M <= 1024
     routes all 30 GDN `in_proj_qkvz` projections through NVFP4 instead of ~1.26 GB BF16 fallback!
  2. Fixes `_should_pack_target_dense` to match `.qkv_proj` / `.o_proj` on Qwen4ExpAttentionDecoderLayer
     (no `.self_attn.` prefix -> packs all 20 QSA linears, 140 -> 160 total target dense!).
  3. Sets `QWEN4_THOR_QUANT_STATIC_MIN_M=1` (1-kernel PDL nvfp4_quant_static for M<=128) AND routes
     `pack.dyn_xgs=True` (DFlash2 + lm_head) through `nvfp4_quant_dyn` (kills 7-kernel abs/amax glue).
  4. Fuses `RMSNormGated(core_attn_out, z) -> out_proj` across 30 GDN layers + `SwiGLU -> down_proj`
     across 40 shared_expert layers with Blackwell PDL.
"""
import functools
import os
import sys
import threading

_QUANT_MOD = None
_TLS = threading.local()

class _ThorFP4Tuple:
    __slots__ = ("xq", "xs", "n_tokens")
    def __init__(self, xq, xs, n_tokens: int):
        self.xq = xq
        self.xs = xs
        self.n_tokens = n_tokens

def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")

def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_thor_quant_v2 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()

def get_quant_module():
    global _QUANT_MOD
    if _QUANT_MOD is None:
        import tvm_ffi
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "fused_nvfp4_quant_v2_sm110.so")
        _QUANT_MOD = tvm_ffi.load_module(so_path)
    return _QUANT_MOD

def _alloc_fp4_out(rows: int, k: int, device):
    import torch
    rows_pad128 = ((rows + 127) // 128) * 128
    xq = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
    xs = torch.empty((rows_pad128, k // 16), dtype=torch.uint8, device=device)
    return xq, xs

def nvfp4_quant_static(x, x_gs):
    rows, k = int(x.shape[0]), int(x.shape[1])
    xq, xs = _alloc_fp4_out(rows, k, x.device)
    get_quant_module().nvfp4_quant_static(x, x_gs, xq, xs)
    return xq, xs

def nvfp4_quant_dyn(x, w_gs, scratch=None):
    import torch
    rows, k = int(x.shape[0]), int(x.shape[1])
    xq, xs = _alloc_fp4_out(rows, k, x.device)
    if scratch is None:
        scratch = torch.empty((32,), dtype=torch.float32, device=x.device)
    alpha_out = torch.empty((1,), dtype=torch.float32, device=x.device)
    get_quant_module().nvfp4_quant_dyn(x, w_gs, xq, xs, scratch, alpha_out)
    return xq, xs, alpha_out

def rmsnorm_nvfp4_quant(x, norm_w, x_gs, eps: float = 1e-6, gemma: bool = False):
    rows, k = int(x.shape[0]), int(x.shape[1])
    xq, xs = _alloc_fp4_out(rows, k, x.device)
    get_quant_module().rmsnorm_nvfp4_quant(x, norm_w, x_gs, xq, xs, float(eps), 1 if gemma else 0)
    return xq, xs

def rmsnorm_add_nvfp4_quant(x, residual, norm_w, x_gs, eps: float = 1e-6, gemma: bool = False):
    rows, k = int(x.shape[0]), int(x.shape[1])
    xq, xs = _alloc_fp4_out(rows, k, x.device)
    get_quant_module().rmsnorm_add_nvfp4_quant(x, residual, norm_w, x_gs, xq, xs, float(eps), 1 if gemma else 0)
    return xq, xs

def rmsnorm_gated_nvfp4_quant(x2d, z2d, norm_w, x_gs, eps: float = 1e-6, sigmoid_gate: bool = False):
    rows, k = int(x2d.shape[0]), int(x2d.shape[1])
    xq, xs = _alloc_fp4_out(rows, k, x2d.device)
    get_quant_module().rmsnorm_gated_nvfp4_quant(x2d, z2d, norm_w, x_gs, xq, xs, float(eps), 1 if sigmoid_gate else 0)
    return xq, xs

def swiglu_nvfp4_quant(gate_up, x_gs):
    rows, two_i = int(gate_up.shape[0]), int(gate_up.shape[1])
    i = two_i // 2
    xq, xs = _alloc_fp4_out(rows, i, gate_up.device)
    get_quant_module().swiglu_nvfp4_quant(gate_up, x_gs, xq, xs)
    return xq, xs

def _run_mm_fp4(xq, xs, pack, alpha, out_dtype, out=None):
    import flashinfer
    if out is not None and pack.n_pad == pack.n and out.is_contiguous() and out.dtype == out_dtype:
        flashinfer.mm_fp4(xq, pack.wq_t, xs, pack.ws_t, alpha, out_dtype, out=out, enable_pdl=True, backend="cutlass")
        return out
    y_pad = flashinfer.mm_fp4(xq, pack.wq_t, xs, pack.ws_t, alpha, out_dtype, enable_pdl=True, backend="cutlass")
    res = y_pad[:, : pack.n] if pack.n_pad != pack.n else y_pad
    if out is not None:
        out.copy_(res)
        return out
    return res

def _decouple_gdn_fused_in_proj(model) -> int:
    """Disable Qwen3_5GatedDeltaNet._fused_in_proj_weight BF16 fallback (M <= 1024) & free ~960 MB!"""
    import torch
    cleared = 0
    for _, mod in model.named_modules():
        fused = getattr(mod, "_fused_in_proj_weight", None)
        qkvz = getattr(mod, "in_proj_qkvz", None)
        if fused is not None and qkvz is not None and "_thor_nvfp4" in getattr(qkvz, "__dict__", {}):
            ba = getattr(mod, "in_proj_ba", None)
            if ba is not None and isinstance(getattr(ba, "weight", None), torch.Tensor):
                # Keep only the small 64-row ba weight; release the 8256-row BF16 fused storage!
                ba.weight = torch.nn.Parameter(ba.weight.data.clone(), requires_grad=False)
            mod._fused_in_proj_weight = None
            mod._fused_in_proj_sources = None
            cleared += 1
    return cleared

def patch_nvfp4_dense_quant(nvfp4_dense_mod):
    if not _on("QWEN4_THOR_FUSED_QUANT", "1"):
        return
    orig_mm = getattr(nvfp4_dense_mod, "_nvfp4_mm", None)
    if orig_mm is None or getattr(orig_mm, "_thor_fused_quant_v2", False):
        return
    min_m = int(os.environ.get("QWEN4_THOR_QUANT_STATIC_MIN_M", "1"))
    use_dyn_kernel = _on("QWEN4_THOR_FUSED_DYN_QUANT", "1")
    qmod = get_quant_module()

    def _nvfp4_mm(x2, pack, out_dtype, out=None):
        import torch
        if isinstance(x2, _ThorFP4Tuple):
            if x2.n_tokens == 0:
                return out if out is not None else torch.empty((0, pack.n), dtype=out_dtype, device=x2.xq.device)
            return _run_mm_fp4(x2.xq, x2.xs, pack, pack.alpha, out_dtype, out=out)
        m = int(x2.shape[0])
        if m == 0:
            return out if out is not None else torch.empty((0, pack.n), dtype=out_dtype, device=x2.device)
        if pack.k % 64 == 0 and x2.is_cuda and x2.dtype == torch.bfloat16 and not torch.compiler.is_compiling():
            xc = x2 if x2.is_contiguous() else x2.contiguous()
            if pack.dyn_xgs and use_dyn_kernel:
                xq, xs = _alloc_fp4_out(m, pack.k, xc.device)
                scr = getattr(pack, "_dyn_scr", None)
                if scr is None:
                    scr = torch.empty((32,), dtype=torch.float32, device=xc.device)
                    try:
                        pack._dyn_scr = scr
                    except AttributeError:
                        pass
                alpha_out = getattr(pack, "_dyn_alpha", None)
                if alpha_out is None:
                    alpha_out = torch.empty((1,), dtype=torch.float32, device=xc.device)
                    try:
                        pack._dyn_alpha = alpha_out
                    except AttributeError:
                        pass
                qmod.nvfp4_quant_dyn(xc, pack.w_gs, xq, xs, scr, alpha_out)
                return _run_mm_fp4(xq, xs, pack, alpha_out, out_dtype, out=out)
            if not pack.dyn_xgs and m >= min_m:
                xq, xs = _alloc_fp4_out(m, pack.k, xc.device)
                qmod.nvfp4_quant_static(xc, pack.x_gs, xq, xs)
                return _run_mm_fp4(xq, xs, pack, pack.alpha, out_dtype, out=out)
        return orig_mm(x2, pack, out_dtype, out=out)

    _nvfp4_mm._thor_fused_quant_v2 = True
    nvfp4_dense_mod._nvfp4_mm = _nvfp4_mm

    # Fix #2: match Qwen4ExpAttentionDecoderLayer `qkv_proj` / `o_proj` (no `self_attn.` prefix!)
    def _should_pack_target_dense(name: str) -> bool:
        if any(skip in name for skip in (
            "visual", "mtp", "ple", "hyper_connection", "indexer",
            "in_proj_ba", "shared_expert_gate", "embed_tokens", "lm_head", "draft",
        )):
            return False
        if name.endswith(".mlp.gate"):
            return False
        return (
            name.endswith(".in_proj_qkvz")
            or name.endswith(".out_proj")
            or name.endswith(".qkv_proj")
            or name.endswith(".o_proj")
            or name.endswith(".shared_expert.gate_up_proj")
            or name.endswith(".shared_expert.down_proj")
        )
    nvfp4_dense_mod._should_pack_target_dense = _should_pack_target_dense

    # Fix #1: decouple GDN _fused_in_proj_weight after target packing
    prev_apply = nvfp4_dense_mod._apply_to_model
    def _apply_to_model(model):
        res = prev_apply(model)
        if type(model).__name__ == "Qwen4ExpForConditionalGeneration":
            cleared = _decouple_gdn_fused_in_proj(model)
            if cleared:
                import torch
                torch.cuda.empty_cache()
                _log(f"decoupled {cleared} GDN _fused_in_proj_weight BF16 buffers (fixes M<=1024 BF16 fallback, frees ~960 MiB)")
        return res
    nvfp4_dense_mod._apply_to_model = _apply_to_model

    # Support _ThorFP4Tuple inside _method_class
    orig_mc = getattr(nvfp4_dense_mod, "_method_class", None)
    if orig_mc is not None and not getattr(orig_mc, "_thor_tuple_patched", False):
        def _method_class(base):
            sub = orig_mc(base)
            if not getattr(sub.apply, "_thor_tuple_apply", False):
                prev_app = sub.apply
                def apply(self, layer, x, bias=None):
                    if isinstance(x, _ThorFP4Tuple):
                        pack = layer.__dict__.get("_thor_nvfp4")
                        if pack is not None and bias is None:
                            import torch
                            return _nvfp4_mm(x, pack, torch.bfloat16)
                    return prev_app(self, layer, x, bias)
                apply._thor_tuple_apply = True
                sub.apply = apply
            return sub
        _method_class._thor_tuple_patched = True
        nvfp4_dense_mod._method_class = _method_class
        for cls in list(nvfp4_dense_mod._METHOD_CLASSES.values()):
            if not getattr(cls.apply, "_thor_tuple_apply", False):
                prev_app = cls.apply
                def apply(self, layer, x, bias=None, _prev=prev_app):
                    if isinstance(x, _ThorFP4Tuple):
                        pack = layer.__dict__.get("_thor_nvfp4")
                        if pack is not None and bias is None:
                            import torch
                            return _nvfp4_mm(x, pack, torch.bfloat16)
                    return _prev(self, layer, x, bias)
                apply._thor_tuple_apply = True
                cls.apply = apply

    _log(f"patched nvfp4_dense v2: static(min_m={min_m}) + dyn(single_kernel={use_dyn_kernel}) + QSA 20 linears + GDN _fused_in_proj_weight fix")

def patch_qwen2_moe_mlp(mod):
    if not _on("QWEN4_THOR_FUSED_SWIGLU", "1"):
        return
    cls = getattr(mod, "Qwen2MoeMLP", None)
    if cls is None or getattr(cls.forward, "_thor_swiglu_nvfp4", False):
        return
    import torch
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    qmod = get_quant_module()
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def forward(self, x):
        down = self.down_proj
        pack = down.__dict__.get("_thor_nvfp4")
        if (
            pack is not None
            and not pack.dyn_xgs
            and pack.k % 64 == 0
            and not hasattr(down, "base_layer")
            and getattr(down, "bias", None) is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            gate_up, _ = self.gate_up_proj(x)
            if (
                not isinstance(gate_up, tuple)
                and gate_up.dim() == 2
                and gate_up.is_cuda
                and gate_up.dtype == torch.bfloat16
                and gate_up.shape[1] == 2 * pack.k
            ):
                gu = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
                m = int(gu.shape[0])
                if m == 0:
                    return torch.empty((0, pack.n), dtype=torch.bfloat16, device=gu.device)
                xq, xs = _alloc_fp4_out(m, pack.k, gu.device)
                qmod.swiglu_nvfp4_quant(gu, pack.x_gs, xq, xs)
                out = _run_mm_fp4(xq, xs, pack, pack.alpha, torch.bfloat16)
                if getattr(down, "reduce_results", False) and getattr(down, "tp_size", 1) > 1:
                    out = tensor_model_parallel_all_reduce(out, parallel_group=getattr(down, "parallel_group", "tp"))
                return out
        return orig_forward(self, x)

    forward._thor_swiglu_nvfp4 = True
    cls.forward = forward
    _log("patched Qwen2MoeMLP.forward -> fused swiglu_nvfp4_quant (PDL) + mm_fp4")

def patch_qwen3_5_gdn_norm_out(mod):
    if not _on("QWEN4_THOR_FUSED_GDN_NORM", "1"):
        return
    orig_check = getattr(mod, "_fp8_tuple_input", None)
    orig_ln = getattr(mod, "_layer_norm_fwd", None)
    if orig_check is None or orig_ln is None or getattr(orig_check, "_thor_gdn_norm", False):
        return
    import torch
    qmod = get_quant_module()

    def _fp8_tuple_input(linear, m: int) -> bool:
        pack = linear.__dict__.get("_thor_nvfp4")
        if (
            pack is not None
            and not pack.dyn_xgs
            and pack.k % 128 == 0
            and m > 0
            and getattr(linear, "bias", None) is None
            and not hasattr(linear, "base_layer")
            and not torch.compiler.is_compiling()
        ):
            _TLS.pending_gdn_pack = (pack, int(m))
            return True
        _TLS.pending_gdn_pack = None
        return orig_check(linear, m)

    def _layer_norm_fwd(x, weight, bias, eps, z=None, is_rms_norm=True, activation="swish", quant_heads=32, **kw):
        pending = getattr(_TLS, "pending_gdn_pack", None)
        if pending is not None:
            _TLS.pending_gdn_pack = None
            pack, m = pending
            if (
                z is not None
                and bias is None
                and is_rms_norm
                and weight.shape[0] == 128
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and x.shape[0] == m * quant_heads
                and quant_heads * 128 == pack.k
                and activation in ("swish", "silu", "sigmoid")
            ):
                x2 = x.reshape(m, pack.k)
                if not x2.is_contiguous():
                    x2 = x2.contiguous()
                z2 = z.reshape(m, pack.k)
                if not z2.is_contiguous():
                    z2 = z2.contiguous()
                xq, xs = _alloc_fp4_out(m, pack.k, x2.device)
                qmod.rmsnorm_gated_nvfp4_quant(
                    x2, z2, weight, pack.x_gs, xq, xs, float(eps), 1 if activation == "sigmoid" else 0
                )
                return _ThorFP4Tuple(xq, xs, m), None, None
        return orig_ln(x, weight, bias, eps, z=z, is_rms_norm=is_rms_norm, activation=activation, quant_heads=quant_heads, **kw)

    _fp8_tuple_input._thor_gdn_norm = True
    mod._fp8_tuple_input = _fp8_tuple_input
    mod._layer_norm_fwd = _layer_norm_fwd
    _log("patched qwen3_5.{_fp8_tuple_input,_layer_norm_fwd} -> fused rmsnorm_gated_nvfp4_quant (PDL) for 30 GDN layers")
