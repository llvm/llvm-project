// RUN: not llvm-tblgen -gen-intrinsic-feature-checks \
// RUN:   -intrinsic-feature-prefix=test -intrinsic-feature-namespace=TestTarget \
// RUN:   -I %p/../../include \
// RUN:   %s 2>&1 | FileCheck %s

// CHECK: error: Duplicate overload type; each variant must specify distinct overload types

include "llvm/IR/Intrinsics.td"
include "llvm/Target/TargetSubtarget.td"

def FeatureExample : SubtargetFeature<"example", "Example", "true", "">;
def FeatureExample2 : SubtargetFeature<"example2", "Example2", "true", "">;

let TargetPrefix = "test" in
def int_test_mixed
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>], [IntrNoMem]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example">], [[llvm_i32_ty]]>,
                         GuardedVariant<[FeatureGuard<"example2">], [[llvm_i32_ty]]>];
}
