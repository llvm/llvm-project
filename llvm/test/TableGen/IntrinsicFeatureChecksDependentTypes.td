// RUN: llvm-tblgen -gen-intrinsic-feature-checks \
// RUN:   -intrinsic-feature-prefix=test -intrinsic-feature-namespace=TestTarget \
// RUN:   -I %p/../../include %s | FileCheck %s

// The v4i32 encoding is shared by the single and two-type overloads.
// CHECK: static constexpr unsigned char TestTargetIntrinsicOverloadTypeEncodings[] = {
// CHECK-NEXT:   /* 0 */ 9, 5, 10, 4,
// CHECK-NEXT:   /* 4 */ 10, 7,
// CHECK-NEXT:   /* 6 */ 10, 35, 7,
// CHECK-NEXT: };
// CHECK: static constexpr IntrinsicFeatureVariant TestTargetIntrinsicVariants[] = {
// CHECK-NEXT:   /* 0 */ {0, 4, 0, 1},
// CHECK-NEXT:   /* 1 */ {2, 2, 0, 1},
// CHECK-NEXT:   /* 2 */ {3, 1, 0, 1},
// CHECK-NEXT:   /* 3 */ {4, 2, 0, 1},
// CHECK-NEXT:   /* 4 */ {6, 3, 0, 1},
// CHECK-NEXT: };
// CHECK: static constexpr GuardedIntrinsicEntry TestTargetIntrinsicEntries[] = {
// CHECK-NEXT:   {Intrinsic::test_dependent_float, 3, 1},
// CHECK-NEXT:   {Intrinsic::test_dependent_scalable, 4, 1},
// CHECK-NEXT:   {Intrinsic::test_dependent_scalar, 2, 1},
// CHECK-NEXT:   {Intrinsic::test_dependent_second_overload, 0, 1},
// CHECK-NEXT:   {Intrinsic::test_dependent_vector, 1, 1},
// CHECK-NEXT: };

include "llvm/IR/Intrinsics.td"
include "llvm/Target/TargetSubtarget.td"

def FeatureExample : SubtargetFeature<"example", "Example", "true", "">;

def llvm_test_nxv4f32_ty : LLVMType<nxv4f32>;

let TargetPrefix = "test" in {
  def int_test_dependent_scalar
      : GuardedDefaultIntrinsic<
            [llvm_anyint_ty, LLVMMatchType<0>,
             LLVMScalarOrSameVectorWidth<0, llvm_i16_ty>],
            [LLVMExtendedType<0>, LLVMTruncatedType<0>]> {
    let TargetGuards = [GuardedVariant<[FeatureGuard<"example">], [[llvm_i32_ty]]>];
  }

  def int_test_dependent_vector
      : GuardedDefaultIntrinsic<
            [LLVMVectorElementType<0>, LLVMOneNthElementsVectorType<0, 2>,
             LLVMSubdivide2VectorType<0>, LLVMSubdivide4VectorType<0>],
            [llvm_anyvector_ty, LLVMExtendedType<0>, LLVMTruncatedType<0>]> {
    let TargetGuards = [GuardedVariant<[FeatureGuard<"example">], [[llvm_v4i32_ty]]>];
  }

  def int_test_dependent_float
      : GuardedDefaultIntrinsic<
            [LLVMVectorElementType<0>, LLVMVectorOfBitcastsToInt<0>,
             LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>,
             LLVMOneNthElementsVectorType<0, 2>,
             LLVMSubdivide2VectorType<0>],
            [llvm_anyvector_ty]> {
    let TargetGuards = [GuardedVariant<[FeatureGuard<"example">], [[llvm_v4f32_ty]]>];
  }

  def int_test_dependent_scalable
      : GuardedDefaultIntrinsic<
            [LLVMVectorOfBitcastsToInt<0>,
             LLVMOneNthElementsVectorType<0, 2>,
             LLVMSubdivide2VectorType<0>],
            [llvm_anyvector_ty]> {
    let TargetGuards =
        [GuardedVariant<[FeatureGuard<"example">], [[llvm_test_nxv4f32_ty]]>];
  }

  def int_test_dependent_second_overload
      : GuardedDefaultIntrinsic<
            [llvm_anyvector_ty, LLVMVectorElementType<1>],
            [llvm_anyvector_ty, LLVMExtendedType<1>]> {
    let TargetGuards = [GuardedVariant<[FeatureGuard<"example">],
                                       [[llvm_v2i64_ty, llvm_v4i32_ty]]>];
  }
}
