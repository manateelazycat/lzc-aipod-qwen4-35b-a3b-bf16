#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include "hc_mix_sm120.cuh"
#include "hc_boundary_sm120.cuh"
#include "hc_fp8_sm110.cuh"

TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_norm_mix, sglang::hc_mix_sm120::hc_norm_mix);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_mix, sglang::hc_mix_sm120::hc_mix);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_boundary, sglang::hc_boundary_sm120::hc_boundary);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_boundary_apply, sglang::hc_boundary_sm120::hc_boundary_apply);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_norm_mix_fp8, sglang::hc_fp8_sm110::hc_norm_mix_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_mix_fp8, sglang::hc_fp8_sm110::hc_mix_fp8);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_boundary_fp8, sglang::hc_fp8_sm110::hc_boundary_fp8);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_mix_inject, sglang::hc_boundary_sm120::hc_mix_inject);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(hc_boundary_apply_norm, sglang::hc_boundary_sm120::hc_boundary_apply_norm);
