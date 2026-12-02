//===-- LLVMOpBase.td - LLVM IR dialect shared definitions -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains shared definitions for the LLVM IR dialect and its
// subdialects.
//
//===----------------------------------------------------------------------===//

#ifndef LLVMIR_OP_BASE
#define LLVMIR_OP_BASE

include "mlir/Dialect/LLVMIR/LLVMAttrDefs.td"
include "mlir/Dialect/LLVMIR/LLVMInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/CallInterfaces.td"

//===----------------------------------------------------------------------===//
// LLVM dialect type constraints.
//===----------------------------------------------------------------------===//

// LLVM dialect type.
def LLVM_Type : DialectType<LLVM_Dialect,
                            CPred<"::mlir::LLVM::isCompatibleOuterType($_self)">,
                            "LLVM dialect-compatible type">;

// Type constraint accepting LLVM metadata type.
def LLVM_MetadataType : Type<
  CPred<"::llvm::isa<::mlir::LLVM::LLVMMetadataType>($_self)">,
  "LLVM metadata type">,
  BuildableType<"::mlir::LLVM::LLVMMetadataType::get($_builder.getContext())">;

// Type constraint accepting LLVM primitive types, i.e. all types except void
// and function.
def LLVM_PrimitiveType : Type<
  And<[LLVM_Type.predicate,
       CPred<"!::llvm::isa<::mlir::LLVM::LLVMVoidType, "
                         "::mlir::LLVM::LLVMFunctionType>($_self)">]>,
  "primitive LLVM type">;

// Type constraint accepting any LLVM function type.
def LLVM_FunctionType : Type<CPred<"::llvm::isa<::mlir::LLVM::LLVMFunctionType>($_self)">,
                         "LLVM function type", "::mlir::LLVM::LLVMFunctionType">;

// Type constraint accepting any LLVM floating point type.
def LLVM_AnyFloat : Type<
  CPred<"::mlir::LLVM::isCompatibleFloatingPointType($_self)">,
  "floating point LLVM type">;

// Type constraint accepting any LLVM pointer type.
def LLVM_AnyPointer : Type<CPred<"::llvm::isa<::mlir::LLVM::LLVMPointerType>($_self)">,
                          "LLVM pointer type", "::mlir::LLVM::LLVMPointerType">;

// Pointer in a given address space.
class LLVM_PointerInAddressSpace<int addressSpace> : Type<
  And<[LLVM_AnyPointer.predicate,
      CPred<
        "::llvm::cast<::mlir::LLVM::LLVMPointerType>($_self).getAddressSpace() == "
        # addressSpace>]>,
  "LLVM pointer in address space " # addressSpace,
  "::mlir::LLVM::LLVMPointerType"> {
  let builderCall = "$_builder.getType<::mlir::LLVM::LLVMPointerType>("
    # addressSpace # ")";
}

// Type constraint accepting an LLVM pointer type in address space 0.
def LLVM_DefaultPointer : LLVM_PointerInAddressSpace<0>;

// Type constraint accepting any LLVM structure type.
def LLVM_AnyStruct : Type<CPred<"::llvm::isa<::mlir::LLVM::LLVMStructType>($_self)">,
                         "LLVM structure type">;

// Type constraint accepting opaque LLVM structure type.
def LLVM_OpaqueStruct : Type<
  And<[LLVM_AnyStruct.predicate,
       CPred<"::llvm::cast<::mlir::LLVM::LLVMStructType>($_self).isOpaque()">]>>;

// Type constraint accepting any LLVM target extension type.
def LLVM_AnyTargetExt : Type<CPred<"::llvm::isa<::mlir::LLVM::LLVMTargetExtType>($_self)">,
                            "LLVM target extension type">;

// Type constraint accepting LLVM target extension types with no support for
// memory operations such as alloca, load and store.
def LLVM_NonLoadableTargetExtType : Type<
  And<[LLVM_AnyTargetExt.predicate,
        CPred<"!::llvm::cast<::mlir::LLVM::LLVMTargetExtType>($_self).supportsMemOps()">]
        >>;

// Type constraint accepting any LLVM type that can be loaded or stored, i.e. a
// type that has size (not void, function, opaque struct type or target
// extension type which does not support memory operations).
def LLVM_LoadableType : Type<
  Or<[CPred<"mlir::LLVM::isLoadableType($_self)">,
      LLVM_PointerElementTypeInterface.predicate]>,
  "LLVM type with size">;

// Type constraint accepting any LLVM aggregate type, i.e. structure or array.
def LLVM_AnyAggregate : Type<
  CPred<"::llvm::isa<::mlir::LLVM::LLVMStructType, "
                   "::mlir::LLVM::LLVMArrayType>($_self)">,
  "LLVM aggregate type">;

// Type constraint accepting any LLVM non-aggregate type, i.e. not structure or
// array.
def LLVM_AnyNonAggregate : Type<And<[LLVM_Type.predicate,
                                     Neg<LLVM_AnyAggregate.predicate>]>,
                               "LLVM-compatible non-aggregate type">;

// Type constraint accepting any LLVM vector type.
def LLVM_AnyVector : Type<CPred<"::mlir::LLVM::isCompatibleVectorType($_self)">,
                         "LLVM dialect-compatible vector type",
                         "::mlir::VectorType">;

// Type constraint accepting any LLVM fixed-length vector type.
def LLVM_AnyFixedVector : Type<CPred<
                                "!::mlir::LLVM::isScalableVectorType($_self)">,
                                "LLVM dialect-compatible fixed-length vector type",
                                "::mlir::VectorType">;

// Type constraint accepting any LLVM scalable vector type.
def LLVM_AnyScalableVector : Type<CPred<
                                "::mlir::LLVM::isScalableVectorType($_self)">,
                                "LLVM dialect-compatible scalable vector type",
                                "::mlir::VectorType">;

// Type constraint accepting an LLVM vector type with an additional constraint
// on the vector element type.
class LLVM_VectorOf<Type element> : Type<
  And<[LLVM_AnyVector.predicate,
       SubstLeaves<
         "$_self",
         "::llvm::cast<::mlir::VectorType>($_self).getElementType()",
         element.predicate>]>,
  "LLVM dialect-compatible vector of " # element.summary,
  "::mlir::VectorType">;

// Type constraint accepting a constrained type, or a vector of such types.
class LLVM_ScalarOrVectorOf<Type element> :
    AnyTypeOf<[element, LLVM_VectorOf<element>]>;

//===----------------------------------------------------------------------===//
// LLVM dialect op partitions, by section of https://llvm.org/docs/LangRef.html.
//===----------------------------------------------------------------------===//

// "Aggregate Operations".
def LLVM_AggregatePartition : Partition<"Aggregate">;
// "Unary Operations", "Binary Operations", "Bitwise Binary Operations", and
// icmp, fcmp, select and freeze of "Other Operations".
def LLVM_ArithPartition : Partition<"Arith">;
// call and landingpad of "Other Operations", invoke of "Terminator
// Instructions", "Inline Assembler Expressions", and the MLIR-specific
// call_intrinsic op.
def LLVM_CallPartition : Partition<"Call">;
// "Constants".
def LLVM_ConstantPartition : Partition<"Constant">;
// "Conversion Operations".
def LLVM_ConversionPartition : Partition<"Conversion">;
// "Memory Access and Addressing Operations".
def LLVM_MemoryPartition : Partition<"Memory">;
// "High Level Structure".
def LLVM_ModulePartition : Partition<"Module">;
// "Terminator Instructions".
def LLVM_TerminatorPartition : Partition<"Terminator">;
// "Variable Argument Handling Intrinsics", and va_arg of "Other Operations".
def LLVM_VarArgPartition : Partition<"VarArg">;
// "Vector Operations".
def LLVM_VectorPartition : Partition<"Vector">;

// "Code Generator Intrinsics".
def LLVM_CodeGenIntrinsicPartition : Partition<"CodeGenIntrinsic">;
// "Constrained Floating-Point Intrinsics", "Constrained libm-equivalent
// Intrinsics".
def LLVM_ConstrainedIntrinsicPartition : Partition<"ConstrainedIntrinsic">;
// "Intrinsics" of https://llvm.org/docs/Coroutines.html.
def LLVM_CoroIntrinsicPartition : Partition<"CoroIntrinsic">;
// "Debugger Intrinsics".
def LLVM_DebugIntrinsicPartition : Partition<"DebugIntrinsic">;
// "Standard C/C++ Library Intrinsics" on floating-point values, fmuladd of
// "Specialized Arithmetic Intrinsics", "Floating-Point Test Intrinsics".
def LLVM_FloatIntrinsicPartition : Partition<"FloatIntrinsic">;
// "General Intrinsics", "Exception Handling Intrinsics".
def LLVM_GeneralIntrinsicPartition : Partition<"GeneralIntrinsic">;
// "Standard C/C++ Library Intrinsics" on integers, "Bit Manipulation
// Intrinsics", "Arithmetic with Overflow Intrinsics", "Saturation Arithmetic
// Intrinsics", smulh and umulh of "Specialized Arithmetic Intrinsics".
def LLVM_IntegerIntrinsicPartition : Partition<"IntegerIntrinsic">;
// memcpy, memmove and memset of "Standard C/C++ Library Intrinsics", "Memory
// Use Markers".
def LLVM_MemoryIntrinsicPartition : Partition<"MemoryIntrinsic">;
// "Vector Predication Intrinsics".
def LLVM_VPIntrinsicPartition : Partition<"VPIntrinsic">;
// "Vector Reduction Intrinsics", "Vector Manipulation Intrinsics", "Vector
// Mask Intrinsics", "Matrix Intrinsics", "Masked Vector Load and Store
// Intrinsics", "Masked Vector Gather and Scatter Intrinsics", "Masked Vector
// Expanding Load and Compressing Store Intrinsics".
def LLVM_VectorIntrinsicPartition : Partition<"VectorIntrinsic">;

// Base class for LLVM operations. Defines the interface to the llvm::IRBuilder
// used to translate to proper LLVM IR and the interface to the mlir::OpBuilder
// used to import from LLVM IR.
class LLVM_OpBase<Dialect dialect, string mnemonic, list<Trait> traits = []> :
    Op<dialect, mnemonic, traits> {
  // A pattern for constructing the LLVM IR Instruction (or other Value) that
  // corresponds to this op.  This pattern can use `builder` to refer to an
  // `llvm::IRBuilder<>` instance, $-names of arguments and results and the
  // following special variable names:
  //   - $_resultType - substituted with the LLVM IR type of the result;
  //   - $_numOperands - substituted with the number of operands (including
  //                     the variadic ones);
  //   - $_hasResult - substituted with a check that a variadic-result op does
  //                   have a result (LLVM ops can have 0 or 1 result);
  //   - $_location - mlir::Location object of the instruction.
  // Additionally, `$$` can be used to produce the dollar character.
  string llvmBuilder = "";

  // A builder to construct the MLIR LLVM dialect operation given the matching
  // LLVM IR instruction `inst` and its operands `llvmOperands`. The
  // following $-variables exist:
  //   - $name - substituted by the remapped `inst` operand value at the index
  //             of the MLIR operation argument with the given name, or if the
  //             name matches the result name, by a reference to store the
  //             result of the newly created MLIR operation to;
  //   - $_op - substituted by a reference to store the newly created MLIR
  //            operation (only for MLIR operations that return no result);
  //   - $_int_attr - substituted by a call to an integer attribute matcher;
  //   - $_float_attr - substituted by a call to a float attribute matcher;
  //   - $_var_attr - substituted by a call to a variable attribute matcher;
  //   - $_label_attr - substituted by a call to a label attribute matcher;
  //   - $_roundingMode_attr - substituted by a call to a rounding mode
  //     attribute matcher;
  //   - $_fpExceptionBehavior_attr - substituted by a call to a FP exception
  //     behavior attribute matcher;
  //   - $_resultType - substituted with the MLIR result type;
  //   - $_location - substituted with the MLIR location;
  //   - $_builder - substituted with the MLIR builder;
  //   - $_qualCppClassName - substitiuted with the MLIR operation class name.
  // Always either store a reference to the result of the newly created
  // operation, or to the operation itself if it does not return a result.
  // Additionally, `$$` can be used to produce the dollar character.
  string mlirBuilder = "";

  // An array that specifies a mapping from MLIR argument indices to LLVM IR
  // operand indices. The mapping is necessary since argument and operand
  // indices do not always match. If not defined, the array is set to the
  // identity permutation. An operation may define any custom index permutation
  // and set a specific argument index to -1 if it does not map to an LLVM IR
  // operand.
  list<int> llvmArgIndices = [];
}

//===----------------------------------------------------------------------===//
// Patterns for LLVM dialect operations.
//===----------------------------------------------------------------------===//

// The export code for access groups and for alias analysis metadata. It is
// defined outside a class, because LLVM_MemOpPatterns and the feature classes
// of the intrinsics both name it.
defvar LLVM_SetAccessGroupsMetadataCode = [{
    moduleTranslation.setAccessGroupsMetadata(op, inst);
  }];
defvar LLVM_SetAliasAnalysisMetadataCode = [{
    moduleTranslation.setAliasScopeMetadata(op, inst);
    moduleTranslation.setTBAAMetadata(op, inst);
  }];

// Patterns with code to set flags and metadata of memory operations after their
// translation to LLVM IR instructions. Operations may use the patterns to
// implement their "llvmBuilder". The patterns assume the `op` and `inst`
// variables exist and refer to the original MLIR operation and the translated
// LLVM IR instruction, respectively.
class LLVM_MemOpPatterns {
  code setAlignmentCode = [{
    if ($alignment.has_value()) {
      auto align = *$alignment;
      if (align != 0)
        inst->setAlignment(llvm::Align(align));
    }
  }];
  code setVolatileCode = [{
    inst->setVolatile($volatile_);
  }];
  code setIgnoreDenormalModeCode = [{
    if ($ignore_denormal_mode) {
      llvm::MDNode *metadata = llvm::MDNode::get(inst->getContext(), {});
      inst->setMetadata(llvm::LLVMContext::MD_atomic_ignore_denormal_mode,
                        metadata);
    }
  }];
  code setSyncScopeCode = [{
    if ($syncscope.has_value()) {
      llvm::LLVMContext &llvmContext = builder.getContext();
      inst->setSyncScopeID(llvmContext.getOrInsertSyncScopeID(*$syncscope));
    }
  }];
  code setOrderingCode = [{
    inst->setAtomic(convertAtomicOrderingToLLVM($ordering));
  }];
  code setNonTemporalMetadataCode = [{
    if ($nontemporal) {
      llvm::MDNode *metadata = llvm::MDNode::get(
          inst->getContext(), llvm::ConstantAsMetadata::get(
              builder.getInt32(1)));
      inst->setMetadata(llvm::LLVMContext::MD_nontemporal, metadata);
    }
  }];
  code setInvariantGroupCode = [{
    if ($invariantGroup) {
      llvm::MDNode *metadata = llvm::MDNode::get(inst->getContext(), {});
      inst->setMetadata(llvm::LLVMContext::MD_invariant_group, metadata);
    }
  }];
  code setRangeCode = [{
    if ($range) {
      llvm::MDNode *metadata = llvm::MDBuilder(inst->getContext())
          .createRange($range->getLower(), $range->getUpper());
      inst->setMetadata(llvm::LLVMContext::MD_range, metadata);
    }
  }];
  code setAccessGroupsMetadataCode = LLVM_SetAccessGroupsMetadataCode;
  code setAliasAnalysisMetadataCode = LLVM_SetAliasAnalysisMetadataCode;
  code setTBAAStructMetadataCode = [{
    moduleTranslation.setTBAAStructMetadata(op.getTbaaStructAttr(), inst);
  }];
}

//===----------------------------------------------------------------------===//
// Base classes for LLVM dialect operations.
//===----------------------------------------------------------------------===//

// Base class for LLVM operations. All operations get an "llvm." prefix in
// their name automatically and should either have zero or one result.
class LLVM_Op<string mnemonic, list<Trait> traits = []> :
    LLVM_OpBase<LLVM_Dialect, mnemonic, traits>;

// Base class for LLVM memory access operations that implement the access group
// and alias analysis interfaces. A derived operation states its own arguments
// in "args". This class appends "aliasAttrs", the arguments required by the
// two interfaces.
class LLVM_MemAccessOpBase<string mnemonic, list<Trait> traits = []> :
    LLVM_Op<mnemonic, traits>, LLVM_MemOpPatterns {
  let prepend traits = [DeclareOpInterfaceMethods<AccessGroupOpInterface>,
                        DeclareOpInterfaceMethods<AliasAnalysisOpInterface>];
  dag args = (ins);
  dag aliasAttrs = (ins OptionalAttr<LLVM_AccessGroupArrayAttr>:$access_groups,
                    OptionalAttr<LLVM_AliasScopeArrayAttr>:$alias_scopes,
                    OptionalAttr<LLVM_AliasScopeArrayAttr>:$noalias_scopes,
                    OptionalAttr<LLVM_TBAATagArrayAttr>:$tbaa);
  let arguments = args;
  let append arguments = aliasAttrs;
}

// Base class for LLVM intrinsics operation. It is similar to LLVM_Op, but
// provides the "llvmBuilder" field for constructing the intrinsic.
// The builder relies on the contents of "overloadedResults" and
// "overloadedOperands" lists that contain the positions of intrinsic results
// and operands that are overloadable in the LLVM sense, that is their types
// must be passed in during the construction of the intrinsic declaration to
// differentiate between differently-typed versions of the intrinsic.
// If the intrinsic has multiple results, this will eventually be packed into a
// single struct result. In this case, the types of any overloaded results need
// to be accessed via the LLVMStructType, instead of directly via the result.
// "opName" contains the name of the operation to be associated with the
// intrinsic and "enumName" contains the name of the intrinsic as appears in
// `llvm::Intrinsic` enum; one usually wants these to be related. Additionally,
// the base class also defines the "mlirBuilder" field to support the inverse
// translation starting from an LLVM IR intrinsic.
//
// An intrinsic states its own parts in four fields: "args" (its operands and
// attributes), "argIndices", "extraLlvmBuilder" and "extraMlirBuilder" (its
// conversion code beyond the call itself). A derived class adds to what its
// base class stated with `let append`, for example
// `let append args = (ins ...)`.
//
// A feature adds an interface, arguments and conversion code. It is a class,
// such as LLVM_IntrAccessGroups below, that an intrinsic or one of its base
// classes lists after its own base class:
//
//    def LLVM_Name : LLVM_OneResultIntrOp<"name">, LLVM_IntrAccessGroups {
//      let args = (ins LLVM_Type:$a);
//    }
//
// This class composes "arguments", "traits", "llvmBuilder", "mlirBuilder" and
// "llvmArgIndices" from the parts of the intrinsic and the parts of its
// features, and checks that a derived class did not drop a part. An intrinsic
// that replaces "llvmBuilder" names the created call `inst` and still splices
// "extraLlvmBuilder", if a base class set it, and "baseLlvmBuilderFeatures".
// One that replaces "mlirBuilder" names the created operation `op` and still
// splices "extraMlirBuilder" and "baseMlirBuilderFeatures".
//
// LLVM `immargs` can be represented as MLIR attributes by providing both
// the `immArgPositions` and `immArgAttrNames` lists. These two lists should
// have equal length, with `immArgPositions` containing the argument
// positions on the LLVM IR attribute that are `immargs`, and
// `immArgAttrNames` mapping these to corresponding MLIR attributes.
class LLVM_IntrOpBase<Dialect dialect, string opName, string enumName,
                      list<int> overloadedResults, list<int> overloadedOperands,
                      list<Trait> traits, int numResults,
                      list<int> immArgPositions = [],
                      list<string> immArgAttrNames = []>
    : LLVM_OpBase<dialect, opName, traits>,
      LLVM_MemOpPatterns,
      Results<!if(!gt(numResults, 0), (outs LLVM_Type:$res), (outs))> {
  string llvmEnumName = enumName;
  string overloadedResultsCpp =  "{" # !interleave(overloadedResults, ", ") # "}";
  string overloadedOperandsCpp =  "{" # !interleave(overloadedOperands, ", ") # "}";
  string immArgPositionsCpp = "{" # !interleave(immArgPositions, ", ") # "}";
  string immArgAttrNamesCpp = "{" # !interleave(!foreach(name, immArgAttrNames,
    "StringLiteral(\"" # name # "\")"), ", ") # "}";

  // The parts that the intrinsic states itself.
  //
  // Its operands and attributes.
  dag args = (ins);
  // The LLVM IR operand index of each entry of "args", in the manner of
  // "llvmArgIndices". Empty means that the indices match. The arguments of the
  // features map to no operand and are not listed.
  list<int> argIndices = [];
  // More export code. It runs on the created call `inst`.
  string extraLlvmBuilder = "";
  // More import code. It runs on the created operation `op`.
  string extraMlirBuilder = "";

  // What the features add: interfaces, arguments, export code that runs on
  // `inst` and import code that runs on `op`. Each group below belongs to one
  // feature class. It declares the parts of that feature, which stay empty
  // unless the intrinsic inherits the class, and appends them. A new feature
  // needs both, the class and its group here. The order of the groups fixes
  // the order of the feature arguments in the generated builders, whatever the
  // order of the feature classes in a class list.
  list<Trait> baseTraits = [];
  dag baseArgs = (ins);
  string baseLlvmBuilderFeatures = "";
  string baseMlirBuilderFeatures = "";

  // LLVM_IntrAccessGroups.
  list<Trait> accessGroupsTraits = [];
  dag accessGroupsArgs = (ins);
  string accessGroupsLlvmBuilder = "";
  let append baseTraits = accessGroupsTraits;
  let append baseArgs = accessGroupsArgs;
  let append baseLlvmBuilderFeatures = accessGroupsLlvmBuilder;

  // LLVM_IntrAliasAnalysis.
  list<Trait> aliasAnalysisTraits = [];
  dag aliasAnalysisArgs = (ins);
  string aliasAnalysisLlvmBuilder = "";
  let append baseTraits = aliasAnalysisTraits;
  let append baseArgs = aliasAnalysisArgs;
  let append baseLlvmBuilderFeatures = aliasAnalysisLlvmBuilder;

  // LLVM_IntrFastmath. It adds no argument: the intrinsic spells
  // `$fastmathFlags` itself in "args".
  list<Trait> fastmathTraits = [];
  string fastmathMlirBuilder = "";
  let append baseTraits = fastmathTraits;
  let append baseMlirBuilderFeatures = fastmathMlirBuilder;

  // LLVM_IntrArgAndResultAttrs. Its code names the immarg positions of the
  // intrinsic by a placeholder, because a feature class cannot see them.
  list<Trait> argAndResultAttrsTraits = [];
  dag argAndResultAttrsArgs = (ins);
  string argAndResultAttrsLlvmBuilder = "";
  string argAndResultAttrsMlirBuilder = "";
  let append baseTraits = argAndResultAttrsTraits;
  let append baseArgs = argAndResultAttrsArgs;
  let append baseLlvmBuilderFeatures = !subst("$_immArgPositions",
      immArgPositionsCpp, argAndResultAttrsLlvmBuilder);
  let append baseMlirBuilderFeatures = !subst("$_immArgPositions",
      immArgPositionsCpp, argAndResultAttrsMlirBuilder);

  // LLVM_IntrOpBundles. "baseLlvmBuilder" and "baseMlirBuilder" convert the
  // bundles together with the operands, so there is no code to append. The
  // import only has to know whether to expect bundles.
  dag opBundlesArgs = (ins);
  string importOpBundlesCpp = "false";
  let append baseArgs = opBundlesArgs;

  // The arguments of the features follow the intrinsic's own arguments. Their
  // interfaces precede its traits. "composedArgs" names the composed value for
  // the check below.
  dag composedArgs = args;
  let append composedArgs = baseArgs;
  let arguments = composedArgs;
  let prepend traits = baseTraits;

  // Export: create the call `inst`, run the code of the intrinsic and of the
  // features, map the result.
  string baseLlvmBuilder = [{
    auto *inst = LLVM::detail::createIntrinsicCall(
      builder, moduleTranslation, &opInst, llvm::Intrinsic::}] # !interleave([
        enumName, "" # numResults, overloadedResultsCpp, overloadedOperandsCpp,
        immArgPositionsCpp, immArgAttrNamesCpp], ",") # [{);
    (void) inst;
    }];
  string baseLlvmBuilderCoda = !if(!gt(numResults, 0), "$res = inst;", "");
  let llvmBuilder = baseLlvmBuilder;
  let append llvmBuilder = extraLlvmBuilder;
  let append llvmBuilder = baseLlvmBuilderFeatures;
  let append llvmBuilder = baseLlvmBuilderCoda;

  // Import: create the operation `op`, run the code of the intrinsic and of
  // the features, map the result.
  string baseMlirBuilder = [{
    SmallVector<Value> mlirOperands;
    SmallVector<NamedAttribute> mlirAttrs;
    if (failed(moduleImport.convertIntrinsicArguments(
        llvmOperands,
        llvmOpBundles,
        }] # importOpBundlesCpp # [{,
        }] # immArgPositionsCpp # [{,
        }] # immArgAttrNamesCpp # [{,
        mlirOperands,
        mlirAttrs))) {
      return failure();
    }
    SmallVector<Type> resultTypes =
    }] # !if(!gt(numResults, 0), "{$_resultType};", "{};") # [{
    $_qualCppClassName::Properties properties{};
    $_qualCppClassName::populateDefaultProperties(
      OperationName($_qualCppClassName::getOperationName(),
                    $_builder.getContext()), properties);
    if (failed($_qualCppClassName::setPropertiesFromAttr(
          properties, $_builder.getDictionaryAttr(mlirAttrs),
          [&]() { return emitError($_location); }))) {
      return failure();
    }
    auto op = $_qualCppClassName::create($_builder,
      $_location, resultTypes, mlirOperands, properties, {});
    }];
  string baseMlirBuilderCoda = !if(!gt(numResults, 0), "$res = op;", "$_op = op;");
  let mlirBuilder = baseMlirBuilder;
  let append mlirBuilder = extraMlirBuilder;
  let append mlirBuilder = baseMlirBuilderFeatures;
  let append mlirBuilder = baseMlirBuilderCoda;

  // The arguments of the features map to no LLVM IR operand. An empty list
  // stays empty, which means that the indices match.
  let llvmArgIndices = !if(!empty(argIndices), [],
      argIndices # !listsplat(-1, !size(baseArgs)));

  // The checks below turn a part that a derived class dropped into an error.
  //
  // `let arguments = ...` and `Arguments<...>` replace the composed arguments.
  // That is accepted only while "args" and "baseArgs" are empty.
  assert !or(!empty(composedArgs),
             !eq(!repr(arguments), !repr(composedArgs))),
         "'" # opName # "' must list its arguments in `args`; "
         "LLVM_IntrOpBase sets `arguments` to `args` followed by `baseArgs`";
  // `let traits = ...` replaces the interfaces of the features.
  assert !empty(!listremove(baseTraits, traits)),
         "'" # opName # "' must add traits with `let append traits`; "
         "`let traits` drops the interfaces of its features";
  // The fast-math interface and the `fastmathFlags` argument go together.
  // `!repr` makes the name of an unnamed argument comparable.
  assert !eq(!empty(fastmathTraits),
             !empty(!filter(i, !range(!size(arguments)),
                            !eq(!repr(!getdagname(arguments, i)),
                                !repr("fastmathFlags"))))),
         "'" # opName # "' must inherit LLVM_IntrFastmath if and only if it "
         "has a `fastmathFlags` argument";
  // A replaced builder still has to run the code of the intrinsic and of its
  // features.
  assert !and(!ne(!find(llvmBuilder, extraLlvmBuilder), -1),
              !ne(!find(llvmBuilder, baseLlvmBuilderFeatures), -1)),
         "llvmBuilder of '" # opName # "' must contain `extraLlvmBuilder` and "
         "`baseLlvmBuilderFeatures`";
  assert !and(!ne(!find(mlirBuilder, extraMlirBuilder), -1),
              !ne(!find(mlirBuilder, baseMlirBuilderFeatures), -1)),
         "mlirBuilder of '" # opName # "' must contain `extraMlirBuilder` and "
         "`baseMlirBuilderFeatures`";

  // Code for handling a `range` attribute that holds the constant range of the
  // intrinsic's result (if one is specified at the call site). This is intended
  // for GPU IDs and other calls where range() is meaningful. It expects
  // an optional LLVM_ConstantRangeAttr named `range` to be present on the
  // operation. These are included to abstract out common code in several
  // dialects.
  string setRangeRetAttrCode = [{
    if ($range) {
      inst->addRangeRetAttr(::llvm::ConstantRange(
        $range->getLower(), $range->getUpper()));
    }
  }];
  string importRangeRetAttrCode = [{
    // Note: we don't want to look in to the declaration here.
    auto rangeAttr = inst->getAttributes().getRetAttr(::llvm::Attribute::Range);
    if (rangeAttr.isValid()) {
      const ::llvm::ConstantRange& value = rangeAttr.getValueAsConstantRange();
      op.setRangeAttr(::mlir::LLVM::ConstantRangeAttr::get($_builder.getContext(), value.getLower(), value.getUpper()));
    }
  }];
}

// Features of intrinsics. A feature class sets the parts that LLVM_IntrOpBase
// declares for it. It has to be listed after the base class of the intrinsic.
// Before it, the empty parts of LLVM_IntrOpBase would replace the parts of the
// feature; the assert in each class reports that.

// Base class of the feature classes. Only LLVM_IntrOpBase composes the parts
// of a feature. On any other operation a feature class would have no effect;
// the assert reports that.
class LLVM_IntrFeature {
  assert !isa<LLVM_IntrOpBase>(!cast<LLVM_IntrFeature>(NAME)),
         "'" # NAME # "' must derive from LLVM_IntrOpBase to inherit a "
         "feature class";
}

// Adds access groups to an intrinsic. Loads and stores export them with the
// same pattern.
class LLVM_IntrAccessGroups : LLVM_IntrFeature {
  list<Trait> accessGroupsTraits =
      [DeclareOpInterfaceMethods<AccessGroupOpInterface>];
  dag accessGroupsArgs =
      (ins OptionalAttr<LLVM_AccessGroupArrayAttr>:$access_groups);
  string accessGroupsLlvmBuilder = LLVM_SetAccessGroupsMetadataCode;
  assert !not(!empty(accessGroupsArgs)),
         "LLVM_IntrAccessGroups must follow the base class of the intrinsic";
}

// Adds alias scopes and TBAA tags to an intrinsic. Loads and stores export
// them with the same pattern.
class LLVM_IntrAliasAnalysis : LLVM_IntrFeature {
  list<Trait> aliasAnalysisTraits =
      [DeclareOpInterfaceMethods<AliasAnalysisOpInterface>];
  dag aliasAnalysisArgs =
      (ins OptionalAttr<LLVM_AliasScopeArrayAttr>:$alias_scopes,
           OptionalAttr<LLVM_AliasScopeArrayAttr>:$noalias_scopes,
           OptionalAttr<LLVM_TBAATagArrayAttr>:$tbaa);
  string aliasAnalysisLlvmBuilder = LLVM_SetAliasAnalysisMetadataCode;
  assert !not(!empty(aliasAnalysisArgs)),
         "LLVM_IntrAliasAnalysis must follow the base class of the intrinsic";
}

// Adds the fast-math flags interface to an intrinsic. The intrinsic spells the
// `$fastmathFlags` argument itself in "args", at the position it wants.
class LLVM_IntrFastmath : LLVM_IntrFeature {
  list<Trait> fastmathTraits =
      [DeclareOpInterfaceMethods<FastmathFlagsInterface>];
  string fastmathMlirBuilder = "moduleImport.setFastmathFlagsAttr(inst, op);";
  assert !not(!empty(fastmathTraits)),
         "LLVM_IntrFastmath must follow the base class of the intrinsic";
}

// Adds argument and result attributes to an intrinsic. LLVM_IntrOpBase puts
// the immarg positions of the intrinsic in the place of "$_immArgPositions".
class LLVM_IntrArgAndResultAttrs : LLVM_IntrFeature {
  list<Trait> argAndResultAttrsTraits =
      [DeclareOpInterfaceMethods<ArgAndResultAttrsOpInterface>];
  dag argAndResultAttrsArgs =
      (ins OptionalAttr<DictArrayAttr>:$arg_attrs,
           OptionalAttr<DictArrayAttr>:$res_attrs);
  string argAndResultAttrsLlvmBuilder = [{
    if (failed(moduleTranslation.convertArgAndResultAttrs(
        op,
        inst,
        $_immArgPositions))) {
      return failure();
    }
  }];
  string argAndResultAttrsMlirBuilder = [{
    moduleImport.convertArgAndResultAttrs(
      inst, op, $_immArgPositions);
    }];
  assert !not(!empty(argAndResultAttrsArgs)),
         "LLVM_IntrArgAndResultAttrs must follow the base class of the "
         "intrinsic";
}

// Adds operand bundles to an intrinsic.
class LLVM_IntrOpBundles : LLVM_IntrFeature {
  dag opBundlesArgs =
      (ins VariadicOfVariadic<LLVM_Type, "op_bundle_sizes">:$op_bundle_operands,
           DenseI32ArrayAttr:$op_bundle_sizes,
           OptionalAttr<ArrayAttr>:$op_bundle_tags);
  // Makes "baseMlirBuilder" convert the operand bundles of the call.
  string importOpBundlesCpp = "true";
  assert !not(!empty(opBundlesArgs)),
         "LLVM_IntrOpBundles must follow the base class of the intrinsic";
}

// Base class for LLVM intrinsic operations, should not be used directly. Places
// the intrinsic into the LLVM dialect and prefixes its name with "intr.".
class LLVM_IntrOp<string mnem, list<int> overloadedResults,
                  list<int> overloadedOperands, list<Trait> traits,
                  int numResults, list<int> immArgPositions = [],
                  list<string> immArgAttrNames = []>
    : LLVM_IntrOpBase<LLVM_Dialect, "intr." # mnem, !subst(".", "_", mnem),
                      overloadedResults, overloadedOperands, traits,
                      numResults, immArgPositions, immArgAttrNames>;

// Base class for LLVM intrinsic operations returning no results. Places the
// intrinsic into the LLVM dialect and prefixes its name with "intr.".
//
// Sample use: derive an entry from this class and populate the fields.
//
//    def LLVM_Name : LLVM_ZeroResultIntrOp<"name", [0], [Pure]> {
//      let args = (ins LLVM_Type, LLVM_Type);
//    }
//
// The mnemonic will be prefixed with "llvm.intr.", where the "llvm." part comes
// from the LLVM dialect. The overloadedOperands list contains the indices of
// the operands the type of which will be passed in the LLVM IR intrinsic
// builder. In the example above, the Op has two arguments, but only the first
// one (as indicated by `[0]`) is necessary to resolve the overloaded intrinsic.
// The Op has no results.
class LLVM_ZeroResultIntrOp<string mnem, list<int> overloadedOperands = [],
                            list<Trait> traits = [],
                            list<int> immArgPositions = [],
                            list<string> immArgAttrNames = []>
    : LLVM_IntrOp<mnem, [], overloadedOperands, traits, /*numResults=*/0,
                  immArgPositions, immArgAttrNames>;

// Base class for LLVM intrinsic operations returning one result. Places the
// intrinsic into the LLVM dialect and prefixes its name with "intr.". This is
// similar to LLVM_ZeroResultIntrOp but allows one to define Ops returning one
// result, called "res". Additionally, the overloadedResults list should contain
// "0" if the result must be used to resolve overloaded intrinsics, or remain
// empty otherwise.
class LLVM_OneResultIntrOp<string mnem, list<int> overloadedResults = [],
                           list<int> overloadedOperands = [],
                           list<Trait> traits = [],
                           list<int> immArgPositions = [],
                           list<string> immArgAttrNames = []>
    : LLVM_IntrOp<mnem, overloadedResults, overloadedOperands, traits, 1,
                  immArgPositions, immArgAttrNames>;

// Base class for LLVM intrinsic operations returning two results. Places the
// intrinsic into the LLVM dialect and prefixes its name with "intr.". This is
// similar to LLVM_ZeroResultIntrOp but allows one to define Ops returning two
// results. Additionally, the overloadedResults list should contain "0", "1"
// if the result must be used to resolve overloaded intrinsics, or remain
// empty otherwise.
class LLVM_TwoResultIntrOp<string mnem, list<int> overloadedResults = [],
                           list<int> overloadedOperands = [],
                           list<Trait> traits = [],
                           list<int> immArgPositions = [],
                           list<string> immArgAttrNames = []>
    : LLVM_IntrOp<mnem, overloadedResults, overloadedOperands, traits, 2,
                  immArgPositions, immArgAttrNames>;

def LLVM_OneResultOpBuilder :
  OpBuilder<(ins "Type":$resultType, "ValueRange":$operands,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes),
  [{
    if (resultType) $_state.addTypes(resultType);
    $_state.addOperands(operands);
    for (auto namedAttr : attributes)
      $_state.addAttribute(namedAttr.getName(), namedAttr.getValue());
  }]>;

def LLVM_ZeroResultOpBuilder :
  OpBuilder<(ins "ValueRange":$operands,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes),
  [{
    $_state.addOperands(operands);
    for (auto namedAttr : attributes)
      $_state.addAttribute(namedAttr.getName(), namedAttr.getValue());
  }]>;

// Compatibility builder that takes an instance of wrapped llvm::VoidType
// to indicate no result.
def LLVM_VoidResultTypeOpBuilder :
  OpBuilder<(ins "Type":$resultType, "ValueRange":$operands,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes),
  [{
    assert(isCompatibleType(resultType) && "result must be an LLVM type");
    assert(::llvm::isa<LLVMVoidType>(resultType) &&
           "for zero-result operands, only 'void' is accepted as result type");
    build($_builder, $_state, operands, attributes);
  }]>;


// Opaque builder used for terminator operations that contain successors.
def LLVM_TerminatorPassthroughOpBuilder :
  OpBuilder<(ins "ValueRange":$operands, "SuccessorRange":$destinations,
    CArg<"ArrayRef<NamedAttribute>", "{}">:$attributes),
  [{
    $_state.addOperands(operands);
    $_state.addSuccessors(destinations);
    $_state.addAttributes(attributes);
  }]>;


#endif  // LLVMIR_OP_BASE
