package overlayassets

import "embed"

//go:embed tmr_ar.py tmr_bf16_allreduce.so
var Files embed.FS
