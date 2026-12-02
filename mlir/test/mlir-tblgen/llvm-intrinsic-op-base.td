// RUN: mlir-tblgen -gen-op-decls -I %S/../../include %s | FileCheck %s
// RUN: mlir-tblgen -gen-llvmir-conversions -I %S/../../include %s \
// RUN: | FileCheck %s --check-prefix=EXPORT
// RUN: mlir-tblgen -gen-intr-from-llvmir-conversions -I %S/../../include %s \
// RUN: | FileCheck %s --check-prefix=IMPORT
// RUN: not mlir-tblgen -gen-op-decls -I %S/../../include -DERROR %s 2>&1 \
// RUN: | FileCheck %s --check-prefix=ERROR

// This checks how LLVM_IntrOpBase composes the arguments, the traits and the
// conversion code of an intrinsic from the intrinsic's own parts and from the
// feature classes it inherits, and that it rejects an intrinsic that drops a
// part or lists a feature class where it has no effect. The generators emit
// the ops in alphabetical order.

include "mlir/Dialect/LLVMIR/LLVMEnums.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "::test";
}

class Test_IntrOp<string mnemonic, list<int> immArgPositions = [],
                  list<string> immArgAttrNames = []>
    : LLVM_IntrOpBase<Test_Dialect, mnemonic, "test_" # mnemonic, [], [], [],
                      /*numResults=*/1, immArgPositions, immArgAttrNames>;

// The arguments of a feature follow the intrinsic's own arguments. The
// intrinsic's own conversion code runs before the code of its features. The
// order of the feature arguments and of the feature code does not depend on
// the order of the feature classes.
def Test_FeatureOp : Test_IntrOp<"feature", [1], ["b"]>,
                     LLVM_IntrArgAndResultAttrs, LLVM_IntrAccessGroups {
  let args = (ins LLVM_Type:$a, I32Attr:$b);
  let extraLlvmBuilder = "ownExportCode(inst);";
  let extraMlirBuilder = "ownImportCode(op);";
}
// CHECK-LABEL: class FeatureOp :
// CHECK-SAME: ::mlir::LLVM::AccessGroupOpInterface::Trait
// CHECK-SAME: ::mlir::ArgAndResultAttrsOpInterface::Trait
// CHECK: static ::llvm::ArrayRef<::llvm::StringRef> getAttributeNames() {
// CHECK-NEXT: static ::llvm::StringRef attrNames[] = {::llvm::StringRef("access_groups"), ::llvm::StringRef("arg_attrs"), ::llvm::StringRef("b"), ::llvm::StringRef("res_attrs")};
// CHECK: build({{.*}}::mlir::Value a, ::mlir::IntegerAttr b, /*optional*/::mlir::ArrayAttr access_groups, /*optional*/::mlir::ArrayAttr arg_attrs, /*optional*/::mlir::ArrayAttr res_attrs);

// EXPORT-LABEL: test::FeatureOp
// EXPORT: createIntrinsicCall
// EXPORT: ownExportCode(inst);
// EXPORT: moduleTranslation.setAccessGroupsMetadata(op, inst);
// EXPORT: moduleTranslation.convertArgAndResultAttrs(
// The feature code names the immarg positions of the intrinsic.
// EXPORT: inst,
// EXPORT-NEXT: {1}))) {
// EXPORT: = inst;

// IMPORT-LABEL: llvm::Intrinsic::test_feature
// IMPORT: auto op = ::test::FeatureOp::create(
// IMPORT: ownImportCode(op);
// IMPORT: moduleImport.convertArgAndResultAttrs(
// IMPORT-NEXT: inst, op, {1});

// "argIndices" covers the intrinsic's own arguments. The arguments of the
// features map to no LLVM IR operand.
def Test_IndicesOp : Test_IntrOp<"indices">, LLVM_IntrAliasAnalysis {
  let args = (ins LLVM_Type:$a, I32Attr:$b, LLVM_Type:$c);
  let argIndices = [1, -1, 0];
  let mlirBuilder = "$res = createIndicesOp($a, $c);";
}
// EXPORT-LABEL: test::IndicesOp
// EXPORT: moduleTranslation.setAliasScopeMetadata(op, inst);
// EXPORT-NEXT: moduleTranslation.setTBAAMetadata(op, inst);

// IMPORT-LABEL: llvm::Intrinsic::test_indices
// IMPORT: _llvmir_gen_operand_a = moduleImport.convertValue(llvmOperands[1]);
// IMPORT: _llvmir_gen_operand_c = moduleImport.convertValue(llvmOperands[0]);
// IMPORT: createIndicesOp(

// A family class can list a feature, and a class derived from it can list
// another one.
class Test_MemIntrOp<string mnemonic>
    : Test_IntrOp<mnemonic>, LLVM_IntrAliasAnalysis {
  let args = (ins LLVM_Type:$ptr);
}
def Test_MemGroupsOp : Test_MemIntrOp<"mem_groups">, LLVM_IntrAccessGroups;
// CHECK-LABEL: class MemGroupsOp :
// CHECK-SAME: ::mlir::LLVM::AccessGroupOpInterface::Trait
// CHECK-SAME: ::mlir::LLVM::AliasAnalysisOpInterface::Trait
// CHECK: build({{.*}}::mlir::Value ptr, /*optional*/::mlir::ArrayAttr access_groups, /*optional*/::mlir::ArrayAttr alias_scopes, /*optional*/::mlir::ArrayAttr noalias_scopes, /*optional*/::mlir::ArrayAttr tbaa);

// The import of an intrinsic with operand bundles expects them.
def Test_OpBundlesOp : Test_IntrOp<"op_bundles">, LLVM_IntrOpBundles {
  let args = (ins I1:$cond);
}
// CHECK-LABEL: class OpBundlesOp :
// CHECK: build({{.*}}::mlir::Value cond, ::llvm::ArrayRef<::mlir::ValueRange> op_bundle_operands, /*optional*/::mlir::ArrayAttr op_bundle_tags);

// IMPORT-LABEL: llvm::Intrinsic::test_op_bundles
// IMPORT: llvmOpBundles,
// IMPORT-NEXT: true,

// An intrinsic without features can still set "arguments" directly. Its import
// expects no operand bundles.
def Test_PlainOp : Test_IntrOp<"plain">, Arguments<(ins LLVM_Type:$a)>;
// CHECK-LABEL: class PlainOp :
// CHECK: build({{.*}}::mlir::Value a);

// IMPORT-LABEL: llvm::Intrinsic::test_plain
// IMPORT: llvmOpBundles,
// IMPORT-NEXT: false,

// A derived class appends to the arguments and to the traits of its base
// class. The fast-math flags interface needs LLVM_IntrFastmath and the
// `fastmathFlags` argument.
class Test_UnaryIntrOp<string mnemonic> : Test_IntrOp<mnemonic> {
  let args = (ins LLVM_Type:$a);
}
def Test_UnaryFloatOp : Test_UnaryIntrOp<"unary_float">, LLVM_IntrFastmath {
  let append args = (ins
      DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
  let append traits = [Commutative];
}
// CHECK-LABEL: class UnaryFloatOp :
// CHECK-SAME: ::mlir::LLVM::FastmathFlagsInterface::Trait
// CHECK-SAME: ::mlir::OpTrait::IsCommutative
// CHECK: build({{.*}}::mlir::Value a, ::mlir::LLVM::FastmathFlagsAttr fastmathFlags

// IMPORT-LABEL: llvm::Intrinsic::test_unary_float
// IMPORT: moduleImport.setFastmathFlagsAttr(inst, op);

def Test_UnaryIntOp : Test_UnaryIntrOp<"unary_int">;
// CHECK-LABEL: class UnaryIntOp :
// CHECK-NOT: FastmathFlagsInterface
// CHECK: build(

#ifdef ERROR
// mlir-tblgen reports every intrinsic below and goes on to the next one.

// Setting "arguments" directly would drop the arguments of the feature.
def Test_LetOp : Test_IntrOp<"let">, LLVM_IntrAccessGroups {
  let arguments = (ins LLVM_Type:$a);
}
// ERROR: error: assertion failed: 'let' must list its arguments in `args`

// So would `Arguments<...>`.
def Test_MixinOp : Test_IntrOp<"mixin">, Arguments<(ins LLVM_Type:$a)>,
                   LLVM_IntrAliasAnalysis;
// ERROR: error: assertion failed: 'mixin' must list its arguments in `args`

// "args" under a class that sets "arguments" would be dropped.
class Test_ArgumentsOp<string mnemonic>
    : Test_IntrOp<mnemonic>, Arguments<(ins LLVM_Type:$a)>;
def Test_LostArgsOp : Test_ArgumentsOp<"lost_args"> {
  let append args = (ins LLVM_Type:$b);
}
// ERROR: error: assertion failed: 'lost_args' must list its arguments in `args`

// Replacing "traits" would drop the interface of the feature.
def Test_TraitsOp : Test_IntrOp<"traits">, LLVM_IntrAccessGroups {
  let args = (ins LLVM_Type:$a);
  let traits = [Commutative];
}
// ERROR: error: assertion failed: 'traits' must add traits with `let append traits`

// The fast-math flags argument without the interface.
def Test_NoFeatureOp : Test_IntrOp<"no_feature"> {
  let args = (ins LLVM_Type:$a,
      DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
}
// ERROR: error: assertion failed: 'no_feature' must inherit LLVM_IntrFastmath if and only if it has a `fastmathFlags` argument

// The fast-math flags interface without the argument. An argument whose name
// only starts with `fastmathFlags` is another argument.
def Test_NoArgOp : Test_IntrOp<"no_arg">, LLVM_IntrFastmath {
  let args = (ins LLVM_Type:$a, I32Attr:$fastmathFlagsMask);
}
// ERROR: error: assertion failed: 'no_arg' must inherit LLVM_IntrFastmath if and only if it has a `fastmathFlags` argument

// A replaced builder would drop the export code of the feature.
def Test_BuilderOp : Test_IntrOp<"builder">, LLVM_IntrAccessGroups {
  let args = (ins LLVM_Type:$a);
  let llvmBuilder = [{ $res = builder.CreateFreeze($a); }];
}
// ERROR: error: assertion failed: llvmBuilder of 'builder' must contain `extraLlvmBuilder` and `baseLlvmBuilderFeatures`

// A replaced builder would drop the import code of the feature.
def Test_ImportOp : Test_IntrOp<"import">, LLVM_IntrArgAndResultAttrs {
  let args = (ins LLVM_Type:$a);
  let mlirBuilder = "$res = createImportOp($a);";
}
// ERROR: error: assertion failed: mlirBuilder of 'import' must contain `extraMlirBuilder` and `baseMlirBuilderFeatures`

// A replaced builder would drop the code that a base class added.
class Test_ExtraIntrOp<string mnemonic> : Test_IntrOp<mnemonic> {
  let args = (ins LLVM_Type:$a);
  let extraLlvmBuilder = "ownExportCode(inst);";
  let extraMlirBuilder = "ownImportCode(op);";
}
def Test_LostExportOp : Test_ExtraIntrOp<"lost_export"> {
  let llvmBuilder = [{ $res = builder.CreateFreeze($a); }];
}
// ERROR: error: assertion failed: llvmBuilder of 'lost_export' must contain `extraLlvmBuilder` and `baseLlvmBuilderFeatures`
def Test_LostImportOp : Test_ExtraIntrOp<"lost_import"> {
  let mlirBuilder = "$res = createImportOp($a);";
}
// ERROR: error: assertion failed: mlirBuilder of 'lost_import' must contain `extraMlirBuilder` and `baseMlirBuilderFeatures`

// A feature class before the base class would have no effect. Each feature
// class reports that itself.
def Test_FrontOp : LLVM_IntrAccessGroups, LLVM_IntrAliasAnalysis,
                   LLVM_IntrFastmath, LLVM_IntrArgAndResultAttrs,
                   LLVM_IntrOpBundles, Test_IntrOp<"front"> {
  let args = (ins LLVM_Type:$a);
}
// ERROR: error: assertion failed: LLVM_IntrAccessGroups must follow the base class of the intrinsic
// ERROR: error: assertion failed: LLVM_IntrAliasAnalysis must follow the base class of the intrinsic
// ERROR: error: assertion failed: LLVM_IntrFastmath must follow the base class of the intrinsic
// ERROR: error: assertion failed: LLVM_IntrArgAndResultAttrs must follow the base class of the intrinsic
// ERROR: error: assertion failed: LLVM_IntrOpBundles must follow the base class of the intrinsic

// So would a feature class on an operation that is no intrinsic.
def Test_OtherBaseOp : LLVM_OpBase<Test_Dialect, "other_base", []>,
                       LLVM_IntrAccessGroups;
// ERROR: error: assertion failed: 'Test_OtherBaseOp' must derive from LLVM_IntrOpBase to inherit a feature class

#endif
