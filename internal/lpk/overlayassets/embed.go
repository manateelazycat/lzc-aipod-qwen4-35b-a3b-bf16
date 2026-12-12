package overlayassets

import "embed"

//go:embed tmr_ar.py tmr_bf16_allreduce.so sitecustomize_nvfp4_tp2.py sitecustomize_bf16_tp2.py qwen4_think_guard.py
var Files embed.FS
