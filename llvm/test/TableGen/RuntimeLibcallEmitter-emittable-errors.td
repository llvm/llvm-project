// RUN: not llvm-tblgen -gen-runtime-libcalls -I %p/../../include -DMIXED_LONG_DOUBLE %s 2>&1 | FileCheck -check-prefix=MIXED-LDBL %s
// RUN: not llvm-tblgen -gen-runtime-libcalls -I %p/../../include -DMIXED_NAME %s 2>&1 | FileCheck -check-prefix=MIXED-NAME %s
// RUN: not llvm-tblgen -gen-runtime-libcalls -I %p/../../include -DMIXED_MASKED %s 2>&1 | FileCheck -check-prefix=MIXED-MASKED %s

include "llvm/IR/RuntimeLibcallsImpl.td"

def IsTargetArch : LibcallPredicate<[{TT.isTargetArch()}]>;
def isTargetArch : RuntimeLibcallAvailability<(all_of IsTargetArch)>;

#ifdef MIXED_LONG_DOUBLE
def FABS_F80 : RuntimeLibcall<X86FP80, [X86FP80]>;
def FABS_F128 : RuntimeLibcall<FP128, [FP128]>;
let Emittable = false in
def FABS_PPCF128 : RuntimeLibcall<PPCFP128, [PPCFP128]>;

// MIXED-LDBL: :[[@LINE+1]]:5: error: long double libcall impl provides both emittable and non-emittable libcalls
def fabsl : LongDoubleLibcallImpl<"FABS">;
#endif

#ifdef MIXED_NAME
def FOO : RuntimeLibcall;
let Emittable = false in
def BAR : RuntimeLibcall;

// MIXED-NAME: :[[@LINE+3]]:5: error: function 'func' has both emittable and non-emittable libcall implementations
// MIXED-NAME: :[[@LINE+1]]:5: note: emittable implementation defined here
def func_foo : RuntimeLibcallImpl<FOO, "func">;
def func_bar : RuntimeLibcallImpl<BAR, "func">;
#endif

#ifdef MIXED_MASKED
// MIXED-MASKED: :[[@LINE+5]]:5: error: masked libcall and its unmasked libcall must both be emittable, or neither
// MIXED-MASKED: :[[@LINE+1]]:5: note: unmasked libcall defined here
def FOO : RuntimeLibcall<NXV2F64, [NXV2F64]>;

let Emittable = false in
def FOO_MASKED : MaskedRuntimeLibcall<FOO, NXV2I1>;
#endif
