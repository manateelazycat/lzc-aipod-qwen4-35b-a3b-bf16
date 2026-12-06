"""Thor SM110a fused HyperConnection (GatedResidual) runtime hook for Qwen4-35B-A3B.

Wraps build/hc_sm110.so (hc=4, hidden=2048, rank=256):
- FP8 weight path (`hc_fp8_sm110.cuh`): 32-row chunked kernel up to QWEN4_THOR_HC_FP8_MAX_M (default 96)
- BF16 fallback (`hc_mix_sm120.cuh`): M=1..16
"""
import functools
import os
import sys

_MOD = None
_THOR_GATE_TAG = "_thor_hc_gate_v1"
_IN_PREFILL_EXTEND = False
_FWD_BATCH_CTX_UNSET = object()
_FWD_BATCH_CTX = _FWD_BATCH_CTX_UNSET


def _is_prefill_extend() -> bool:
    if not _on("QWEN4_THOR_HC_FP8_DECODE_ONLY", "1"):
        return False
    if _IN_PREFILL_EXTEND:
        return True
    global _FWD_BATCH_CTX
    if _FWD_BATCH_CTX is _FWD_BATCH_CTX_UNSET:
        try:
            from sglang.srt.model_executor.runner_utils import forward_batch as _fb_mod
            _FWD_BATCH_CTX = getattr(_fb_mod, "_current_batch", None)
        except Exception:
            _FWD_BATCH_CTX = None
    if _FWD_BATCH_CTX is not None:
        fb = _FWD_BATCH_CTX.get()
        if fb is not None:
            fm = getattr(fb, "forward_mode", None)
            if fm is not None and fm.is_extend() and not fm.is_target_verify():
                return True
    return False


def patch_model_runner_extend_guard(mod) -> None:
    if not _on("QWEN4_THOR_HC_SM110", "1") or not _on("QWEN4_THOR_HC_FP8_DECODE_ONLY", "1"):
        return
    cls = getattr(mod, "ModelRunner", None)
    if cls is None or getattr(cls.forward, "_thor_hc_extend_guard", False):
        return
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def forward(self, forward_batch, *args, **kwargs):
        global _IN_PREFILL_EXTEND
        fm = getattr(forward_batch, "forward_mode", None)
        is_prefill = fm is not None and fm.is_extend() and not fm.is_target_verify()
        if not is_prefill:
            return orig_forward(self, forward_batch, *args, **kwargs)
        prev = _IN_PREFILL_EXTEND
        _IN_PREFILL_EXTEND = True
        try:
            return orig_forward(self, forward_batch, *args, **kwargs)
        finally:
            _IN_PREFILL_EXTEND = prev

    forward._thor_hc_extend_guard = True
    cls.forward = forward
    _log("patched ModelRunner.forward -> HC FP8 decode/target-verify only (prefill stays BF16)")

def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")

def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_thor_hc pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()

def get_hc_module():
    global _MOD
    if _MOD is None:
        import tvm_ffi
        so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build", "hc_sm110.so")
        _MOD = tvm_ffi.load_module(so_path)
    return _MOD

def patch_hyperconnection(mod):
    if not _on("QWEN4_THOR_HC_SM110", "1"):
        return
    cls = getattr(mod, "GatedResidual", None)
    if cls is None or getattr(cls.mix, "_thor_hc_sm110", False):
        return

    import torch
    hc = get_hc_module()
    use_fp8 = _on("QWEN4_THOR_HC_FP8", "1") and hasattr(hc, "hc_boundary_fp8")
    try:
        max_fp8_m = max(1, int(os.environ.get("QWEN4_THOR_HC_FP8_MAX_M", "96")))
    except ValueError:
        max_fp8_m = 96
    max_combine_m = max_fp8_m if use_fp8 else 128
    orig_mix = cls.mix
    orig_combine = cls.combine
    orig_combine_and_norm = cls.combine_and_normalize

    def _quantize_rowwise_fp8(w: torch.Tensor):
        wf = w.float()
        scale = (wf.abs().amax(dim=1).clamp(min=1e-6) / 448.0).contiguous()
        q = (wf / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        return q, scale

    def _get_fp8_weights(self):
        if not use_fp8:
            return None
        cached = self.__dict__.get("_thor_hc_fp8")
        if cached is not None:
            return cached
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.inference_mode(False):
            down_q, down_s = _quantize_rowwise_fp8(self.input_mix_weight_down.weight.data)
            up_q, up_s = _quantize_rowwise_fp8(self.input_mix_weight_up.weight.data)
        cached = (down_q, down_s, up_q, up_s)
        self.__dict__["_thor_hc_fp8"] = cached
        return cached

    def _get_fp8_ws(dev):
        ws_map = getattr(hc, "_thor_fp8_ws", None)
        if ws_map is None:
            ws_map = {}
            hc._thor_fp8_ws = ws_map
        ws = ws_map.get(dev)
        if ws is not None:
            return ws
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.inference_mode(False):
            xn_f16 = torch.empty((32, 8192), dtype=torch.float16, device=dev)
            part = torch.empty((5 * 32 * 256,), dtype=torch.float32, device=dev)
            t_f16 = torch.empty((32, 256), dtype=torch.float16, device=dev)
        ws = (xn_f16, part, t_f16)
        ws_map[dev] = ws
        return ws

    def _eligible(self, t: torch.Tensor, max_m: int) -> bool:
        return (
            self.hc_count == 4
            and self.hidden_size == 2048
            and self.config.hc_lowrank == 256
            and self.config.hc_per_branch_norm
            and self.params_dtype == torch.bfloat16
            and t.is_cuda
            and t.dtype == torch.bfloat16
            and t.dim() == 2
            and 1 <= t.shape[0] <= max_m
            and self.hc_norm.weight.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        )

    @functools.wraps(orig_mix)
    def mix(self, hyper_input: torch.Tensor, normalized_input=None):
        if _eligible(self, hyper_input, max_combine_m) and normalized_input is None:
            m = hyper_input.shape[0]
            dev = hyper_input.device
            allow_fp8 = not _is_prefill_extend()
            fp8_w = _get_fp8_weights(self) if allow_fp8 else None
            fp8_ws = _get_fp8_ws(dev) if fp8_w is not None else None
            use_fp8_now = allow_fp8 and fp8_w is not None and fp8_ws is not None and m <= max_fp8_m
            if not use_fp8_now and m > max_combine_m:
                return orig_mix(self, hyper_input, normalized_input=normalized_input)
            x = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
            norm_w = self.hc_norm.weight.data
            eps = float(self.hc_norm.variance_epsilon)
            normed = torch.empty((m, 8192), dtype=torch.bfloat16, device=dev)
            t = torch.empty((m, 256), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, 2048), dtype=torch.bfloat16, device=dev)
            if hasattr(self, "block_inject_weight"):
                inject_w = self.block_inject_weight.weight.data
                gate_out = torch.empty((m, 4), dtype=torch.float32, device=dev)
                if use_fp8_now:
                    down_q, down_s, up_q, up_s = fp8_w
                    xn_f16, part, t_f16 = fp8_ws
                    if m <= 32:
                        hc.hc_boundary_fp8(
                            x, out, gate_out, normed, norm_w,
                            down_q, down_s, up_q, up_s, inject_w,
                            normed, xn_f16[:m], part[:5 * m * 256], t_f16[:m], t,
                            gate_out, out, eps, 0, 1,
                        )
                    else:
                        for off in range(0, m, 32):
                            cm = min(32, m - off)
                            end = off + cm
                            hc.hc_boundary_fp8(
                                x[off:end], out[off:end], gate_out[off:end], normed[off:end], norm_w,
                                down_q, down_s, up_q, up_s, inject_w,
                                normed[off:end], xn_f16[:cm], part[:5 * cm * 256], t_f16[:cm], t[off:end],
                                gate_out[off:end], out[off:end], eps, 0, 1,
                            )
                else:
                    down_w = self.input_mix_weight_down.weight.data
                    up_w = self.input_mix_weight_up.weight.data
                    for off in range(0, m, 16):
                        end = min(m, off + 16)
                        hc.hc_boundary(
                            x[off:end], out[off:end], gate_out[off:end], normed[off:end], norm_w, down_w, up_w, inject_w,
                            normed[off:end], t[off:end], gate_out[off:end], out[off:end], eps, 0, 1,
                        )
                return out, (hyper_input, normed, (_THOR_GATE_TAG, gate_out))
            else:
                if use_fp8_now:
                    down_q, down_s, up_q, up_s = fp8_w
                    xn_f16, part, t_f16 = fp8_ws
                    if m <= 32:
                        hc.hc_norm_mix_fp8(
                            x, norm_w, down_q, down_s, up_q, up_s,
                            normed, xn_f16[:m], part[:5 * m * 256], t_f16[:m], t, out, eps,
                        )
                    else:
                        for off in range(0, m, 32):
                            cm = min(32, m - off)
                            end = off + cm
                            hc.hc_norm_mix_fp8(
                                x[off:end], norm_w, down_q, down_s, up_q, up_s,
                                normed[off:end], xn_f16[:cm], part[:5 * cm * 256], t_f16[:cm], t[off:end], out[off:end], eps,
                            )
                else:
                    down_w = self.input_mix_weight_down.weight.data
                    up_w = self.input_mix_weight_up.weight.data
                    for off in range(0, m, 16):
                        end = min(m, off + 16)
                        hc.hc_norm_mix(x[off:end], norm_w, down_w, up_w, normed[off:end], t[off:end], out[off:end], eps, 1, 1)
                return out, (hyper_input, normed, None)
        if _eligible(self, hyper_input, max_combine_m) and normalized_input is not None and normalized_input.is_cuda and normalized_input.dtype == torch.bfloat16:
            m = hyper_input.shape[0]
            dev = normalized_input.device
            allow_fp8 = not _is_prefill_extend()
            fp8_w = _get_fp8_weights(self) if allow_fp8 else None
            fp8_ws = _get_fp8_ws(dev) if fp8_w is not None else None
            use_fp8_now = allow_fp8 and fp8_w is not None and fp8_ws is not None and m <= max_fp8_m
            if not use_fp8_now and m > max_combine_m:
                return orig_mix(self, hyper_input, normalized_input=normalized_input)
            hn = normalized_input if normalized_input.is_contiguous() else normalized_input.contiguous()
            t = torch.empty((m, 256), dtype=torch.bfloat16, device=dev)
            out = torch.empty((m, 2048), dtype=torch.bfloat16, device=dev)
            if use_fp8_now:
                down_q, down_s, up_q, up_s = fp8_w
                xn_f16, part, t_f16 = fp8_ws
                if m <= 32:
                    hc.hc_mix_fp8(
                        hn, down_q, down_s, up_q, up_s,
                        xn_f16[:m], part[:5 * m * 256], t_f16[:m], t, out,
                    )
                else:
                    for off in range(0, m, 32):
                        cm = min(32, m - off)
                        end = off + cm
                        hc.hc_mix_fp8(
                            hn[off:end], down_q, down_s, up_q, up_s,
                            xn_f16[:cm], part[:5 * cm * 256], t_f16[:cm], t[off:end], out[off:end],
                        )
            else:
                down_w = self.input_mix_weight_down.weight.data
                up_w = self.input_mix_weight_up.weight.data
                if hasattr(self, "block_inject_weight") and hasattr(hc, "hc_mix_inject"):
                    gate_out = torch.empty((m, 4), dtype=torch.float32, device=dev)
                    inj_w = self.block_inject_weight.weight.data
                    for off in range(0, m, 16):
                        end = min(m, off + 16)
                        hc.hc_mix_inject(hn[off:end], down_w, up_w, inj_w, t[off:end], gate_out[off:end], out[off:end])
                    return out, (hyper_input, hn, (_THOR_GATE_TAG, gate_out))
                for off in range(0, m, 16):
                    end = min(m, off + 16)
                    hc.hc_mix(hn[off:end], down_w, up_w, t[off:end], out[off:end], 1)
            if hasattr(self, "block_inject_weight"):
                gate_out = F_linear_gate(hn, self.block_inject_weight.weight.data)
                return out, (hyper_input, hn, (_THOR_GATE_TAG, gate_out))
            return out, (hyper_input, hn, None)
        if (
            hyper_input.is_cuda
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.dim() == 2
            and hyper_input.shape[0] > max_combine_m
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.config.hc_lowrank == 256
            and self.config.hc_per_branch_norm
            and hasattr(self, "block_inject_weight")
            and not torch.compiler.is_compiling()
        ):
            import torch.nn.functional as F
            import triton
            from thor_qwen4_opt.hc_opt import _hc_up_gate_prefill_kernel
            if normalized_input is not None:
                hn = normalized_input if normalized_input.is_contiguous() else normalized_input.contiguous()
            else:
                hn = self.hc_norm(hyper_input)
                if not hn.is_contiguous():
                    hn = hn.contiguous()
            w_di = self.__dict__.get("_thor_w_down_inj")
            if w_di is None:
                with torch.inference_mode(False):
                    w_di = torch.cat([self.input_mix_weight_down.weight.data, self.block_inject_weight.weight.data, torch.zeros((12, 8192), dtype=torch.bfloat16, device=hn.device)], dim=0).contiguous()
                self.__dict__["_thor_w_down_inj"] = w_di
            ti = F.linear(hn, w_di)
            t = F.silu(ti[:, :256] * 0.25).to(torch.bfloat16).contiguous()
            gate_out = ti[:, 256:260].float().contiguous()
            rows = hn.shape[0]
            out = torch.empty((rows, 2048), dtype=torch.bfloat16, device=hn.device)
            bm, bj = 128, 32
            _hc_up_gate_prefill_kernel[(triton.cdiv(rows, bm), triton.cdiv(2048, bj))](
                hn, t, self.input_mix_weight_up.weight.data, hn, out,
                rows, 256, 2048, 0.25, HC=4, BM=bm, BJ=bj, BR=64, IS_FP8=False,
                num_warps=8, num_stages=3,
            )
            return out, (hyper_input, hn, (_THOR_GATE_TAG, gate_out))
        return orig_mix(self, hyper_input, normalized_input=normalized_input)

    @functools.wraps(orig_combine)
    def combine(self, block_output: torch.Tensor, residuals):
        hyper_input, hyper_input_normed, partials = residuals
        if (
            isinstance(partials, tuple)
            and len(partials) == 2
            and partials[0] == _THOR_GATE_TAG
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and block_output.shape[0] >= 1
        ):
            y = block_output if block_output.is_contiguous() else block_output.contiguous()
            r = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
            out = torch.empty_like(r)
            g_in = partials[1]
            hc.hc_boundary_apply(y, r, g_in, out)
            return out
        return orig_combine(self, block_output, residuals)

    @functools.wraps(orig_combine_and_norm)
    def combine_and_normalize(self, block_output: torch.Tensor, residuals, next_norm):
        hyper_input, hyper_input_normed, partials = residuals
        if (
            isinstance(partials, tuple)
            and len(partials) == 2
            and partials[0] == _THOR_GATE_TAG
        ):
            if (
                next_norm is not None
                and hasattr(hc, "hc_boundary_apply_norm")
                and getattr(next_norm, "group_size", None) == 2048
                and next_norm.weight.numel() == 8192
                and next_norm.weight.dtype == torch.bfloat16
                and block_output.is_cuda
                and block_output.dtype == torch.bfloat16
                and hyper_input.dtype == torch.bfloat16
                and block_output.shape[0] >= 1
            ):
                y = block_output if block_output.is_contiguous() else block_output.contiguous()
                r = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
                out = torch.empty_like(r)
                normed = torch.empty_like(r)
                g_in = partials[1]
                nw = next_norm.weight.data
                eps_f = float(next_norm.variance_epsilon)
                hc.hc_boundary_apply_norm(y, r, g_in, nw, out, normed, eps_f)
                return out, normed
            return combine(self, block_output, residuals), None
        return orig_combine_and_norm(self, block_output, residuals, next_norm)

    def F_linear_gate(hn, w):
        return torch.matmul(hn, w.t()).float()

    mix._thor_hc_sm110 = True
    cls.mix = mix
    cls.combine = combine
    cls.combine_and_normalize = combine_and_normalize
    _log(f"patched GatedResidual.{{mix,combine,combine_and_normalize}} -> hc_sm110.so (hc=4, H=2048, fp8={use_fp8}, max_m={max_combine_m})")
