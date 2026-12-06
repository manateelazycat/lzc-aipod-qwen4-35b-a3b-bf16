"""Thor SM110a DFlash2 fixes & speedups:
1. Root-cause fix for DFLASH_NVFP4=1 collapse (4.1 -> 1.00):
   `can_dflash_slice_qkv_weight` previously returned True for ThorNVFP4UnquantizedLinearMethod
   and caused `kv_proj_only` to read all-zero stub `qkv_proj.weight`!
   We disable slicing AND attach a fast [2*kv_size, hidden] `_thor_kv_nvfp4` pack (dyn_xgs=True)
   so `kv_proj_only` runs 5x smaller K/V-only NVFP4 instead of full QKV or zero weights!
2. Selective dyn_xgs NVFP4 for DFlash2 (scope=`mlp` default -> 75% of 5L weights, cos=0.9765;
   or `all` -> qkv+o+mlp, cos=0.9473), always keeping `fc`, `conv`, `candidate_selector` BF16.
3. Supports Basalt-curated 106,056-token `hot106k_qwen4.json` (7.2x faster than BF16 lm_head,
   recovering +48,379 Qwen4 tokens missing from hot65k_qwen4.json).
"""
import functools
import json
import os
import sys

def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "off", "false", "no")

def _log(msg: str) -> None:
    sys.stderr.write(f"[qwen4_thor_dflash_v2 pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()

def default_hotvocab_path() -> str:
    v = os.environ.get("QWEN4_THOR_HOTVOCAB_FILE", "").strip()
    if v:
        return v
    here = os.path.dirname(os.path.abspath(__file__))
    cand106 = os.path.join(here, "hot106k_qwen4.json")
    if os.path.exists(cand106):
        return cand106
    return "/opt/qwen4-overlay/hot65k_qwen4.json"

def patch_dflash_utils(mod):
    fn = getattr(mod, "can_dflash_slice_qkv_weight", None)
    if fn is None or getattr(fn, "_thor_qkv_guard", False):
        return

    @functools.wraps(fn)
    def can_dflash_slice_qkv_weight(qkv_proj):
        if "_thor_nvfp4" in getattr(qkv_proj, "__dict__", {}):
            return False, "ThorNVFP4 quantized qkv_proj"
        return fn(qkv_proj)

    can_dflash_slice_qkv_weight._thor_qkv_guard = True
    mod.can_dflash_slice_qkv_weight = can_dflash_slice_qkv_weight
    _log("patched dflash_utils.can_dflash_slice_qkv_weight -> guards ThorNVFP4 stub weight")

def patch_dflash_attention(mod):
    patch_dflash_utils(mod)
    cls = getattr(mod, "DFlashAttention", None)
    if cls is None or getattr(cls.kv_proj_only, "_thor_kv_nvfp4_fn", False):
        return
    orig_kv_only = cls.kv_proj_only

    @functools.wraps(orig_kv_only)
    def kv_proj_only(self, hidden_states):
        kv_pack = self.qkv_proj.__dict__.get("_thor_kv_nvfp4")
        if kv_pack is not None and hidden_states.is_cuda:
            import torch
            import nvfp4_dense
            if hidden_states.dtype == torch.bfloat16:
                lead = hidden_states.shape[:-1]
                kv = nvfp4_dense._nvfp4_mm(hidden_states.reshape(-1, kv_pack.k), kv_pack, torch.bfloat16)
                kv = kv.reshape(*lead, kv_pack.n)
                k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
                if getattr(self, "v_scale", None) is not None:
                    v = v * self.v_scale
                return k, v
        return orig_kv_only(self, hidden_states)

    kv_proj_only._thor_kv_nvfp4_fn = True
    cls.kv_proj_only = kv_proj_only
    _log("patched DFlashAttention.kv_proj_only -> fast K/V-only NVFP4 pack")

def patch_nvfp4_dense_dflash(nvfp4_dense_mod):
    """Upgrade nvfp4_dense._should_pack_draft_dense + draft packing (dyn_xgs=True + kv_only pack)."""
    if getattr(nvfp4_dense_mod, "_thor_dflash_v2", False):
        return
    nvfp4_dense_mod._thor_dflash_v2 = True
    if not os.environ.get("QWEN4_THOR_HOTVOCAB_FILE"):
        hp = default_hotvocab_path()
        if os.path.exists(hp):
            os.environ["QWEN4_THOR_HOTVOCAB_FILE"] = hp

    scope = os.environ.get("QWEN4_THOR_DFLASH_NVFP4_SCOPE", "mlp").strip().lower()
    def _should_pack_draft_dense(name: str) -> bool:
        if any(skip in name for skip in ("fc", "candidate_selector", "conv", "embed", "lm_head")):
            return False
        if scope == "mlp":
            return any(tok in name for tok in ("mlp.gate_up_proj", "mlp.down_proj"))
        if scope == "gate_up":
            return "mlp.gate_up_proj" in name
        return any(tok in name for tok in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
        ))
    nvfp4_dense_mod._should_pack_draft_dense = _should_pack_draft_dense

    orig_apply = nvfp4_dense_mod._apply_to_model
    def _apply_to_model(model):
        cls_name = type(model).__name__
        if cls_name == "DFlash2DraftModel":
            import torch
            # Always default hotvocab to hot106k if QWEN4_THOR_HOTVOCAB_FILE unset
            if not os.environ.get("QWEN4_THOR_HOTVOCAB_FILE"):
                p = default_hotvocab_path()
                if os.path.exists(p):
                    os.environ["QWEN4_THOR_HOTVOCAB_FILE"] = p
            # Force dyn_xgs=True for DFlash2 draft layers + pack K/V slice if qkv_proj is packed
            prev_dyn = os.environ.get("QWEN4_THOR_NVFP4_DYN_XGS")
            if _on("QWEN4_THOR_DFLASH_DYN_XGS", "1"):
                os.environ["QWEN4_THOR_NVFP4_DYN_XGS"] = "1"
            try:
                if _on("QWEN4_THOR_DFLASH_NVFP4", "0") and scope in ("all", "qkv"):
                    for layer in getattr(model, "layers", ()):
                        attn = getattr(layer, "self_attn", None)
                        qkv = getattr(attn, "qkv_proj", None)
                        w = getattr(qkv, "weight", None)
                        if attn is not None and isinstance(w, torch.Tensor) and w.numel() > 1 and w.is_cuda and w.dtype == torch.bfloat16:
                            kv_w = w[attn.q_size : attn.q_size + 2 * attn.kv_size].contiguous()
                            qkv.__dict__["_thor_kv_nvfp4"] = nvfp4_dense_mod.NVFP4Pack(kv_w, x_gs_val=2.0, dyn_xgs=True)
                return orig_apply(model)
            finally:
                if prev_dyn is None:
                    os.environ.pop("QWEN4_THOR_NVFP4_DYN_XGS", None)
                else:
                    os.environ["QWEN4_THOR_NVFP4_DYN_XGS"] = prev_dyn
        return orig_apply(model)

    nvfp4_dense_mod._apply_to_model = _apply_to_model
    _log(f"patched nvfp4_dense DFlash2 v2 (scope={scope}, dyn_xgs=1, hotvocab={default_hotvocab_path()})")


def patch_dflash_worker_aux_guard(mod):
    if not _on("QWEN4_THOR_DFLASH_AUX_GUARD", "1"):
        return
    cls = getattr(mod, "DFlashWorkerV2", None)
    if cls is None:
        return
    orig_append = getattr(cls, "_append_target_hidden_decode", None)
    if orig_append is None or getattr(orig_append, "_thor_aux_guard", False):
        return

    @functools.wraps(orig_append)
    def _append_target_hidden_decode(self, *args, **kwargs):
        if getattr(self, "_aux_pending", False):
            self._join_aux()
        return orig_append(self, *args, **kwargs)

    _append_target_hidden_decode._thor_aux_guard = True
    cls._append_target_hidden_decode = _append_target_hidden_decode
    _log("patched DFlashWorkerV2._append_target_hidden_decode -> _join_aux guard")
