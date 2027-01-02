//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

_CLC_OVERLOAD _CLC_DEF __CLC_GENTYPE __clc_rsqrt_fast(__CLC_GENTYPE x) {
#if defined(__CLC_SCALAR) && __CLC_FPSIZE == 32
  return __builtin_amdgcn_rsqf(x);
#elif defined(__CLC_SCALAR) && __CLC_FPSIZE == 64
  return __builtin_amdgcn_rsq(x);
#else
  return __clc_recip_fast(__clc_sqrt_fast(x));
#endif
}
