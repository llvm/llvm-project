// RUN: llvm-tblgen -gen-intrinsic-feature-checks \
// RUN:   -intrinsic-feature-prefix=test -intrinsic-feature-namespace=TestTarget \
// RUN:   -I %p/../../include %s | FileCheck %s

// A TargetGuard without overload types applies to every valid overload.
// A target can define its own feature enum namespace.
// The generated table is also compiled by IntrinsicFeatureEmitterTest.
// CHECK: static constexpr IntrinsicFeatureVariant TestTargetIntrinsicVariants[] = {
// CHECK: {6, 2, 1, 1}, {7, 2, 1, 1},
// CHECK: static constexpr GuardedIntrinsicEntry TestTargetIntrinsicEntries[] = {
// CHECK: {Intrinsic::test_signature_bitreverse, 1, 1},
// CHECK: {Intrinsic::test_signature_ctpop, 5, 2},
// CHECK: class TestTargetGuardedIntrinsicInfo final : public GuardedIntrinsicInfo {

include "llvm/IR/Intrinsics.td"
include "llvm/Target/TargetSubtarget.td"

def FeatureExample : SubtargetFeature<"example", "Example", "true", "">;
def FeatureOther : SubtargetFeature<"other", "Other", "true", "">;

class ConditionalGuard<string features> : FeatureGuard<features, "conditional"> {
  let Predicate = [{ST.Enabled}];
  let ImpliedFeatures = "other";
}

let TargetPrefix = "test" in
def int_test_one_guard
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let TargetGuards = [GuardedVariant<[FeatureGuard<"example">]>];
}

let TargetPrefix = "test" in
def int_test_two_guards
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let TargetGuards =
      [GuardedVariant<[FeatureGuard<"example">, ConditionalGuard<"other">]>];
}

let TargetPrefix = "test" in
def int_test_type_specific_guards
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let TargetGuards = [
      GuardedVariant<[FeatureGuard<"example">, FeatureGuard<"other", "conditional">],
                     [[llvm_i32_ty]]>,
      GuardedVariant<[ConditionalGuard<"other">, FeatureGuard<"example">],
                     [[llvm_i64_ty]]>];
}

let TargetPrefix = "test" in
def int_test_typed
    : GuardedDefaultIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem]> {
  let TargetGuards = [GuardedVariant<[FeatureGuard<"example">], [[]<LLVMType>]>];
}

// Use the signatures of the target-independent intrinsics in the C++ test.
let TargetPrefix = "test" in
def int_test_signature_ctpop
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let TargetGuards = [GuardedVariant<[FeatureGuard<"example", "conditional">],
                                   [[llvm_i32_ty], [llvm_i64_ty]]>];
}

let TargetPrefix = "test" in
def int_test_signature_bitreverse
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let TargetGuards = [GuardedVariant<[FeatureGuard<"example">]>];
}

// Use the overload slots of llvm.aarch64.sve.st2 in the unit test.
def llvm_test_ptr3_ty : LLVMQualPointerType<3>;
def llvm_test_nxv2p3_ty : LLVMVectorOfPointers<IIT_V2, 1, llvm_test_ptr3_ty>;

let TargetPrefix = "test" in
def int_test_z_pointer_overloads : GuardedDefaultIntrinsic<
    [], [llvm_anyvector_ty, LLVMMatchType<0>,
         LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>, llvm_anyptr_ty]> {
  let TargetGuards = [GuardedVariant<[FeatureGuard<"example">],
                                   [[llvm_test_nxv2p3_ty, llvm_test_ptr3_ty]]>];
}
