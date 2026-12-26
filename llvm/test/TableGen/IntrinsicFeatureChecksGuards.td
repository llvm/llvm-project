// RUN: llvm-tblgen -gen-intrinsic-feature-checks \
// RUN:   -intrinsic-feature-prefix=test -intrinsic-feature-namespace=TestTarget \
// RUN:   -I %p/../../include %s | FileCheck %s

// The generated tables are also compiled by IntrinsicFeatureEmitterTest.
//
// CHECK: static constexpr FeatureBitset TestTargetIntrinsicFeatureBits[] = {
// CHECK-NEXT: /* [[NO_FEATURES:[0-9]+]] */ {},
// CHECK-NEXT: /* [[FEATURE_EXAMPLE:[0-9]+]] */ {TestTarget::FeatureExample},
// CHECK-NEXT: /* [[FEATURE_OTHER:[0-9]+]] */ {TestTarget::FeatureOther},
//
// CHECK: static constexpr unsigned char TestTargetIntrinsicOverloadTypeEncodings[] = {
// CHECK-NEXT: /* [[POINTER_TYPES:[0-9]+]] */ 9, 35, 24, 3, 24, 3,
// CHECK-NEXT: /* [[I32_TYPE:[0-9]+]] */ 4,
// CHECK-NEXT: /* [[I64_TYPE:[0-9]+]] */ 5,
// CHECK-NEXT: };
//
// CHECK: static constexpr uint16_t TestTargetIntrinsicGuardIndices[] = {
// CHECK-NEXT: /* [[OTHER_THEN_EXAMPLE_GUARDS:[0-9]+]] */ 2, 0,
// CHECK-NEXT: /* [[EXAMPLE_GUARD:[0-9]+]] */ [[SINGLE_EXAMPLE_GUARD:[0-9]+]],
// CHECK-NEXT: /* [[EXAMPLE_THEN_OTHER_GUARDS:[0-9]+]] */ 0, 2,
// CHECK-NEXT: /* [[EXAMPLE_THEN_CONDITIONAL_GUARDS:[0-9]+]] */ 0, 3,
// CHECK-NEXT: };
//
// CHECK: static constexpr char TestTargetIntrinsicGuardStringsStorage[] =
// CHECK-NEXT: "\0"
// CHECK-NEXT: "example\0"
// CHECK-NEXT: "conditional\0"
// CHECK-NEXT: "other\0"
//
// CHECK: TestTargetIntrinsicGuardStrings = TestTargetIntrinsicGuardStringsStorage;
// CHECK: static constexpr IntrinsicFeatureGuard TestTargetIntrinsicFeatureGuards[] = {
// CHECK-NEXT: {1, 0, [[FEATURE_EXAMPLE]], [[NO_FEATURES]], 1, 0},
// CHECK-NEXT: {1, 9, [[FEATURE_EXAMPLE]], [[NO_FEATURES]], 1, 0},
// CHECK-NEXT: {21, 9, [[FEATURE_OTHER]], [[FEATURE_OTHER]], 1, 1},
// CHECK-NEXT: {21, 9, [[FEATURE_OTHER]], [[NO_FEATURES]], 1, 0},
// CHECK-NEXT: };
//
// CHECK: static constexpr GuardedIntrinsicVariant TestTargetIntrinsicVariants[] = {
// CHECK-NEXT: /* [[POINTER_VARIANT:[0-9]+]] */ {[[POINTER_TYPES]], [[SINGLE_EXAMPLE_GUARD]], 6, 1},
// CHECK-NEXT: /* [[BITREVERSE_VARIANT:[0-9]+]] */ {[[I32_TYPE]], [[SINGLE_EXAMPLE_GUARD]], 0, 1},
// CHECK-NEXT: /* [[TWO_GUARDS_VARIANT:[0-9]+]] */ {[[I32_TYPE]], [[EXAMPLE_THEN_OTHER_GUARDS]], 0, 2},
// CHECK-NEXT: /* [[TYPE_SPECIFIC_VARIANT:[0-9]+]] */ {[[I32_TYPE]], [[EXAMPLE_THEN_CONDITIONAL_GUARDS]], 1, 2}, {[[I64_TYPE]], [[OTHER_THEN_EXAMPLE_GUARDS]], 1, 2},
// CHECK-NEXT: /* [[CTPOP_VARIANT:[0-9]+]] */ {[[I32_TYPE]], [[EXAMPLE_GUARD]], 1, 1}, {[[I64_TYPE]], [[EXAMPLE_GUARD]], 1, 1},
// CHECK-NEXT: };
//
// CHECK: static constexpr GuardedIntrinsicEntry TestTargetIntrinsicEntries[] = {
// CHECK-NEXT: {Intrinsic::test_one_guard, [[BITREVERSE_VARIANT]], 1},
// CHECK-NEXT: {Intrinsic::test_signature_bitreverse, [[BITREVERSE_VARIANT]], 1},
// CHECK-NEXT: {Intrinsic::test_signature_ctpop, [[CTPOP_VARIANT]], 2},
// CHECK-NEXT: {Intrinsic::test_two_guards, [[TWO_GUARDS_VARIANT]], 1},
// CHECK-NEXT: {Intrinsic::test_type_specific_guards, [[TYPE_SPECIFIC_VARIANT]], 2},
// CHECK-NEXT: {Intrinsic::test_typed, [[BITREVERSE_VARIANT]], 1},
// CHECK-NEXT: {Intrinsic::test_z_pointer_overloads, [[POINTER_VARIANT]], 1},
// CHECK-NEXT: };

include "llvm/IR/Intrinsics.td"
include "llvm/Target/TargetSubtarget.td"

def FeatureExample : SubtargetFeature<"example", "Example", "true", "">;
def FeatureOther : SubtargetFeature<"other", "Other", "true", "">;

class ConditionalGuard<string features> : FeatureGuard<features, "conditional"> {
  let Predicate = [{ST.Enabled}];
  let ImpliedFeatures = "other";
}

// A TargetGuard without overload types applies to every valid overload.
// A target can define its own feature enum namespace.
let TargetPrefix = "test" in
def int_test_one_guard
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example">]>];
}

let TargetPrefix = "test" in
def int_test_two_guards
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let GuardedVariants =
      [GuardedVariant<[FeatureGuard<"example">, ConditionalGuard<"other">]>];
}

let TargetPrefix = "test" in
def int_test_type_specific_guards
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let GuardedVariants = [
      GuardedVariant<[FeatureGuard<"example">, FeatureGuard<"other", "conditional">],
                     [[llvm_i32_ty]]>,
      GuardedVariant<[ConditionalGuard<"other">, FeatureGuard<"example">],
                     [[llvm_i64_ty]]>];
}

let TargetPrefix = "test" in
def int_test_typed
    : GuardedDefaultIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example">], [[]<LLVMType>]>];
}

// Use the signatures of the target-independent intrinsics in the C++ test.
let TargetPrefix = "test" in
def int_test_signature_ctpop
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example", "conditional">],
                                   [[llvm_i32_ty], [llvm_i64_ty]]>];
}

let TargetPrefix = "test" in
def int_test_signature_bitreverse
    : GuardedDefaultIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrNoMem]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example">]>];
}

// Use the overload slots of llvm.aarch64.sve.st2 in the unit test.
def llvm_test_ptr3_ty : LLVMQualPointerType<3>;
def llvm_test_nxv2p3_ty : LLVMVectorOfPointers<IIT_V2, 1, llvm_test_ptr3_ty>;

let TargetPrefix = "test" in
def int_test_z_pointer_overloads : GuardedDefaultIntrinsic<
    [], [llvm_anyvector_ty, LLVMMatchType<0>,
         LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>, llvm_anyptr_ty]> {
  let GuardedVariants = [GuardedVariant<[FeatureGuard<"example">],
                                   [[llvm_test_nxv2p3_ty, llvm_test_ptr3_ty]]>];
}
