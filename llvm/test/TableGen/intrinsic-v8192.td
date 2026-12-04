// RUN: llvm-tblgen -gen-intrinsic-impl -I %p/../../include -DTEST_INTRINSICS_SUPPRESS_DEFS %s | FileCheck %s

include "llvm/IR/Intrinsics.td"

// CHECK: #ifdef GET_INTRINSIC_IITINFO
// CHECK: IIT_V8192 = 54,
// CHECK: #endif // GET_INTRINSIC_IITINFO

// CHECK-LABEL: static constexpr unsigned char IIT_LongEncodingTable[] = {
// CHECK-NEXT: /* 0 */ 54, 1, 0,
// CHECK-NEXT: /* 3 */ 53, 2, 0,
// CHECK-NEXT: /* 6 */ 54, 2, 0,
// CHECK-NEXT: 255
// CHECK-NEXT: };

def int_test_v4096i8 : Intrinsic<[llvm_v4096i8_ty], []>;
def int_test_v8192i1 : Intrinsic<[llvm_v8192i1_ty], []>;
def int_test_v8192i8 : Intrinsic<[llvm_v8192i8_ty], []>;
