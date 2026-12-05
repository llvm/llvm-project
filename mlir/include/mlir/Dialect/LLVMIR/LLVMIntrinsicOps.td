#ifndef LLVM_INTRINSIC_OPS
#define LLVM_INTRINSIC_OPS

include "mlir/IR/OpBase.td"
include "mlir/Dialect/LLVMIR/LLVMAttrDefs.td"
include "mlir/Dialect/LLVMIR/LLVMEnums.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"

// Operations that correspond to LLVM intrinsics. With MLIR operation set being
// extendable, there is no reason to introduce a hard boundary between "core"
// operations and intrinsics. However, we systematically prefix them with
// "intr." to avoid potential name clashes.

class LLVM_UnaryIntrOpBase<string func, Type element,
                           list<Trait> traits = [], bit requiresFastmath = 0> :
    LLVM_OneResultIntrOp<func, [], [0],
           !listconcat([Pure, SameOperandsAndResultType], traits),
           /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
           requiresFastmath> {
  dag commonArgs = (ins LLVM_ScalarOrVectorOf<element>:$in);
  let assemblyFormat = "`(` operands `)` attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_UnaryIntrOpI<string func, list<Trait> traits = []> :
    LLVM_UnaryIntrOpBase<func, AnySignlessInteger, traits> {
  let arguments = commonArgs;
}

class LLVM_UnaryIntrOpF<string func, list<Trait> traits = []> :
    LLVM_UnaryIntrOpBase<func, LLVM_AnyFloat, traits, /*requiresFastmath=*/1>,
    LLVM_IntrStrictfp {
  dag fmfArg = (
    ins DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
  let arguments = !con(commonArgs, fmfArg, (ins UnitAttr:$strictfp));
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_BinarySameArgsIntrOpBase<string func, Type element,
              list<Trait> traits = [], bit requiresFastmath = 0> :
    LLVM_OneResultIntrOp<func, [], [0],
           !listconcat([Pure, SameOperandsAndResultType], traits),
           /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
           requiresFastmath> {
  dag commonArgs = (ins LLVM_ScalarOrVectorOf<element>:$a,
                        LLVM_ScalarOrVectorOf<element>:$b);
  let assemblyFormat = "`(` operands `)` attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_BinarySameArgsIntrOpI<string func, list<Trait> traits = []> :
    LLVM_BinarySameArgsIntrOpBase<func, AnySignlessInteger, traits> {
  let arguments = commonArgs;
}

class LLVM_BinarySameArgsIntrOpF<string func, list<Trait> traits = []> :
    LLVM_BinarySameArgsIntrOpBase<func, LLVM_AnyFloat, traits,
                                  /*requiresFastmath=*/1>,
    LLVM_IntrStrictfp {
  dag fmfArg = (
    ins DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
  let arguments = !con(commonArgs, fmfArg, (ins UnitAttr:$strictfp));
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_TernarySameArgsIntrOpBase<string func, Type element,
              list<Trait> traits = [], bit requiresFastmath = 0> :
    LLVM_OneResultIntrOp<func, [], [0],
           !listconcat([Pure, SameOperandsAndResultType], traits),
           /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
           requiresFastmath> {
  dag commonArgs = (ins LLVM_ScalarOrVectorOf<element>:$a,
                       LLVM_ScalarOrVectorOf<element>:$b,
                       LLVM_ScalarOrVectorOf<element>:$c);
  let assemblyFormat = "`(` operands `)` attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_TernarySameArgsIntrOpI<string func, list<Trait> traits = []> :
    LLVM_TernarySameArgsIntrOpBase<func, AnySignlessInteger, traits> {
  let arguments = commonArgs;
}

class LLVM_TernarySameArgsIntrOpF<string func, list<Trait> traits = []> :
    LLVM_TernarySameArgsIntrOpBase<func, LLVM_AnyFloat, traits,
                                  /*requiresFastmath=*/1>,
    LLVM_IntrStrictfp {
  dag fmfArg = (
    ins DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
  let arguments = !con(commonArgs, fmfArg, (ins UnitAttr:$strictfp));
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_CountZerosIntrOp<string func, list<Trait> traits = []> :
    LLVM_OneResultIntrOp<func, [], [0],
           !listconcat([Pure, SameOperandsAndResultType], traits),
            /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
            /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
            /*immArgPositions=*/[1], /*immArgAttrNames=*/["is_zero_poison"]> {
  let arguments = (ins LLVM_ScalarOrVectorOf<AnySignlessInteger>:$in,
                   I1Attr:$is_zero_poison);
}

def LLVM_AbsOp : LLVM_OneResultIntrOp<"abs", [], [0], [Pure],
    /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
    /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
    /*immArgPositions=*/[1], /*immArgAttrNames=*/["is_int_min_poison"]> {
  let partition = LLVM_IntegerIntrinsicPartition;
  let arguments = (ins LLVM_ScalarOrVectorOf<AnySignlessInteger>:$in,
                   I1Attr:$is_int_min_poison);
}

// Do not use LLVM_UnaryIntrOpF here: arithmetic.fence operates on floating
// types, but the fence itself should not carry fastmath flags.
def LLVM_ArithmeticFenceOp
    : LLVM_UnaryIntrOpBase<"arithmetic.fence", LLVM_AnyFloat> {
  let partition = LLVM_GeneralIntrinsicPartition;
  let arguments = commonArgs;
}

let partition = LLVM_FloatIntrinsicPartition in {
def LLVM_IsFPClass : LLVM_OneResultIntrOp<"is.fpclass", [], [0], [Pure],
  /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
  /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
  /*immArgPositions=*/[1], /*immArgAttrNames=*/["bit"]>, LLVM_IntrStrictfp {
  let arguments = (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$in, I32Attr:$bit,
                       UnitAttr:$strictfp);
}

def LLVM_CopySignOp : LLVM_BinarySameArgsIntrOpF<"copysign">;
def LLVM_ExpOp : LLVM_UnaryIntrOpF<"exp">;
def LLVM_Exp2Op : LLVM_UnaryIntrOpF<"exp2">;
def LLVM_Exp10Op : LLVM_UnaryIntrOpF<"exp10">;
def LLVM_LoadExpOp : LLVM_OneResultIntrOp<"ldexp", [], [0,1],
    [Pure, SameOperandsShape], /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
        /*requiresFastmath=*/1>, LLVM_IntrStrictfp {
    let arguments =
        (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$val,
            LLVM_ScalarOrVectorOf<AnySignlessInteger>:$exp,
            DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
            UnitAttr:$strictfp);
    let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
            "(`strictfp` $strictfp^)? attr-dict `:` "
            "functional-type(operands, results)";
}
def LLVM_FractionExpOp : LLVM_TwoResultIntrOp<"frexp", [0, 1], [],
    [Pure], /*requiresFastmath=*/1>, LLVM_IntrStrictfp {
    let arguments =
        (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$val,
        DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
        UnitAttr:$strictfp);
    let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
        "(`strictfp` $strictfp^)? attr-dict `:` "
        "functional-type(operands, results)";
}
def LLVM_FAbsOp : LLVM_UnaryIntrOpF<"fabs">;
def LLVM_FCeilOp : LLVM_UnaryIntrOpF<"ceil">;
def LLVM_FFloorOp : LLVM_UnaryIntrOpF<"floor">;
def LLVM_FMAOp : LLVM_TernarySameArgsIntrOpF<"fma">;
def LLVM_FMulAddOp : LLVM_TernarySameArgsIntrOpF<"fmuladd">;
def LLVM_Log10Op : LLVM_UnaryIntrOpF<"log10">;
def LLVM_Log2Op : LLVM_UnaryIntrOpF<"log2">;
def LLVM_LogOp : LLVM_UnaryIntrOpF<"log">;
} // let partition = LLVM_FloatIntrinsicPartition
def LLVM_Prefetch : LLVM_ZeroResultIntrOp<"prefetch", [0],
  /*traits=*/[], /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
  /*requiresArgAndResultAttrs=*/0, /*requiresOpBundles=*/0,
  /*immArgPositions=*/[1, 2, 3], /*immArgAttrNames=*/["rw", "hint", "cache"]
> {
  let partition = LLVM_CodeGenIntrinsicPartition;
  let arguments = (ins LLVM_AnyPointer:$addr, I32Attr:$rw, I32Attr:$hint, I32Attr:$cache);
}
let partition = LLVM_FloatIntrinsicPartition in {
def LLVM_RoundEvenOp : LLVM_UnaryIntrOpF<"roundeven">;
def LLVM_RoundOp : LLVM_UnaryIntrOpF<"round">;
def LLVM_FTruncOp : LLVM_UnaryIntrOpF<"trunc">;
def LLVM_SqrtOp : LLVM_UnaryIntrOpF<"sqrt">;
def LLVM_PowOp : LLVM_BinarySameArgsIntrOpF<"pow">;
def LLVM_PowIOp : LLVM_OneResultIntrOp<"powi", [], [0,1],
    [Pure], /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
            /*requiresFastmath=*/1>, LLVM_IntrStrictfp {
    let arguments =
      (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$val,
           AnySignlessInteger:$power,
           DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
           UnitAttr:$strictfp);
    let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
        "(`strictfp` $strictfp^)? attr-dict `:` "
        "functional-type(operands, results)";
}
def LLVM_RintOp : LLVM_UnaryIntrOpF<"rint">;
def LLVM_NearbyintOp : LLVM_UnaryIntrOpF<"nearbyint">;
class LLVM_IntRoundIntrOpBase<string func, Type element = LLVM_AnyFloat> :
        LLVM_OneResultIntrOp<func, [0], [0], [Pure]>, LLVM_IntrStrictfp {
  let arguments = (ins element:$val, UnitAttr:$strictfp);
  let assemblyFormat = "`(` operands `)` (`strictfp` $strictfp^)? "
      "attr-dict `:` functional-type(operands, results)";
}
class LLVM_ScalarOrVectorIntRoundIntrOpBase<string func> :
  LLVM_IntRoundIntrOpBase<func, LLVM_ScalarOrVectorOf<LLVM_AnyFloat>>;
def LLVM_LroundOp : LLVM_ScalarOrVectorIntRoundIntrOpBase<"lround">;
def LLVM_LlroundOp : LLVM_IntRoundIntrOpBase<"llround">;
def LLVM_LrintOp : LLVM_ScalarOrVectorIntRoundIntrOpBase<"lrint">;
def LLVM_LlrintOp : LLVM_ScalarOrVectorIntRoundIntrOpBase<"llrint">;
} // let partition = LLVM_FloatIntrinsicPartition
let partition = LLVM_IntegerIntrinsicPartition in {
def LLVM_BitReverseOp : LLVM_UnaryIntrOpI<"bitreverse">;
def LLVM_ByteSwapOp : LLVM_UnaryIntrOpI<"bswap">;
def LLVM_CountLeadingZerosOp : LLVM_CountZerosIntrOp<"ctlz">;
def LLVM_CountTrailingZerosOp : LLVM_CountZerosIntrOp<"cttz">;
def LLVM_CtPopOp : LLVM_UnaryIntrOpI<"ctpop">;
def LLVM_FshlOp : LLVM_TernarySameArgsIntrOpI<"fshl">;
def LLVM_FshrOp : LLVM_TernarySameArgsIntrOpI<"fshr">;
def LLVM_ClmulOp : LLVM_BinarySameArgsIntrOpI<"clmul">;
def LLVM_PdepOp : LLVM_BinarySameArgsIntrOpI<"pdep">;
def LLVM_PextOp : LLVM_BinarySameArgsIntrOpI<"pext">;
def LLVM_SMulHOp : LLVM_BinarySameArgsIntrOpI<"smulh">;
def LLVM_UMulHOp : LLVM_BinarySameArgsIntrOpI<"umulh">;
} // let partition = LLVM_IntegerIntrinsicPartition
let partition = LLVM_FloatIntrinsicPartition in {
def LLVM_MaxNumOp : LLVM_BinarySameArgsIntrOpF<"maxnum">;
def LLVM_MinNumOp : LLVM_BinarySameArgsIntrOpF<"minnum">;
def LLVM_MaximumOp : LLVM_BinarySameArgsIntrOpF<"maximum">;
def LLVM_MinimumOp : LLVM_BinarySameArgsIntrOpF<"minimum">;
def LLVM_MaximumNumOp : LLVM_BinarySameArgsIntrOpF<"maximumnum">;
def LLVM_MinimumNumOp : LLVM_BinarySameArgsIntrOpF<"minimumnum">;
} // let partition = LLVM_FloatIntrinsicPartition
let partition = LLVM_IntegerIntrinsicPartition in {
def LLVM_SMaxOp : LLVM_BinarySameArgsIntrOpI<"smax">;
def LLVM_SMinOp : LLVM_BinarySameArgsIntrOpI<"smin">;
def LLVM_UMaxOp : LLVM_BinarySameArgsIntrOpI<"umax">;
def LLVM_UMinOp : LLVM_BinarySameArgsIntrOpI<"umin">;

class LLVM_CmpIntrOp<string func>
    : LLVM_OneResultIntrOp<func, [0], [0], [Pure, SameTypeOperands]> {
  let arguments = (ins LLVM_ScalarOrVectorOf<AnySignlessInteger>:$a,
      LLVM_ScalarOrVectorOf<AnySignlessInteger>:$b);
  let results = (outs LLVM_ScalarOrVectorOf<AnySignlessInteger>:$res);
  let assemblyFormat = "`(` operands `)` attr-dict `:` "
                       "functional-type(operands, results)";
}

def LLVM_SCmpOp : LLVM_CmpIntrOp<"scmp">;
def LLVM_UCmpOp : LLVM_CmpIntrOp<"ucmp">;
} // let partition = LLVM_IntegerIntrinsicPartition

let partition = LLVM_FloatIntrinsicPartition in {
def LLVM_SinOp : LLVM_UnaryIntrOpF<"sin">;
def LLVM_CosOp : LLVM_UnaryIntrOpF<"cos">;
def LLVM_TanOp : LLVM_UnaryIntrOpF<"tan">;
def LLVM_SincosOp : LLVM_TwoResultIntrOp<"sincos", [], [0],
  [Pure], /*requiresFastmath=*/1>, LLVM_IntrStrictfp {
  let arguments =
      (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$val,
      DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
      UnitAttr:$strictfp);
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
  let hasVerifier = 1;
}
def LLVM_ModfOp : LLVM_TwoResultIntrOp<"modf", [], [0],
  [Pure], /*requiresFastmath=*/1>, LLVM_IntrStrictfp {
  let arguments =
      (ins LLVM_ScalarOrVectorOf<LLVM_AnyFloat>:$val,
      DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
      UnitAttr:$strictfp);
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
  let hasVerifier = 1;
}

def LLVM_ASinOp : LLVM_UnaryIntrOpF<"asin">;
def LLVM_ACosOp : LLVM_UnaryIntrOpF<"acos">;
def LLVM_ATanOp : LLVM_UnaryIntrOpF<"atan">;
def LLVM_ATan2Op : LLVM_BinarySameArgsIntrOpF<"atan2">;

def LLVM_SinhOp : LLVM_UnaryIntrOpF<"sinh">;
def LLVM_CoshOp : LLVM_UnaryIntrOpF<"cosh">;
def LLVM_TanhOp : LLVM_UnaryIntrOpF<"tanh">;
} // let partition = LLVM_FloatIntrinsicPartition

let partition = LLVM_MemoryIntrinsicPartition in {
class LLVM_MemcpyIntrOpBase<string name> :
    LLVM_ZeroResultIntrOp<name, [0, 1, 2],
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
     DeclareOpInterfaceMethods<TBAAStructOpInterface>],
    /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1,
    /*requiresArgAndResultAttrs=*/1, /*requiresOpBundles=*/0,
    /*immArgPositions=*/[3], /*immArgAttrNames=*/["isVolatile"]> {
  dag args = (ins Arg<LLVM_AnyPointer,"",[MemWrite]>:$dst,
                  Arg<LLVM_AnyPointer,"",[MemRead]>:$src,
                  AnySignlessInteger:$len, I1Attr:$isVolatile,
                  OptionalAttr<LLVM_TBAAStructFieldArrayAttr>:$tbaa_struct);
  // Append the arguments defined by LLVM_IntrOpBase.
  let arguments = !con(args, baseArgs);
  let builders = [
    OpBuilder<(ins "Value":$dst, "Value":$src, "Value":$len,
                   "bool":$isVolatile), [{
      build($_builder, $_state, dst, src, len,
            $_builder.getBoolAttr(isVolatile));
    }]>,
    OpBuilder<(ins "Value":$dst, "Value":$src, "Value":$len,
                   "IntegerAttr":$isVolatile), [{
      build($_builder, $_state, dst, src, len, isVolatile,
            /*tbaa_struct=*/nullptr,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr,
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>
  ];

  // The generated builder writes the alias metadata; tbaa.struct is specific to
  // the aggregate-copy intrinsics, so it is appended here rather than in the
  // shared alias code, which also covers loads and stores.
  let llvmBuilder = baseLlvmBuilder # setTBAAStructMetadataCode
      # setAccessGroupsMetadataCode # setAliasAnalysisMetadataCode
      # baseLlvmBuilderArgAndResultAttrs # baseLlvmBuilderCoda;
}

def LLVM_MemcpyOp : LLVM_MemcpyIntrOpBase<"memcpy">;
def LLVM_MemmoveOp : LLVM_MemcpyIntrOpBase<"memmove">;

def LLVM_MemcpyInlineOp :
    LLVM_ZeroResultIntrOp<"memcpy.inline", [0, 1, 2],
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
     DeclareOpInterfaceMethods<TBAAStructOpInterface>],
    /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1,
    /*requiresArgAndResultAttrs=*/1, /*requiresOpBundles=*/0,
    /*immArgPositions=*/[2, 3], /*immArgAttrNames=*/["len", "isVolatile"]> {
  dag args = (ins Arg<LLVM_AnyPointer,"",[MemWrite]>:$dst,
                  Arg<LLVM_AnyPointer,"",[MemRead]>:$src,
                  APIntAttr:$len, I1Attr:$isVolatile,
                  OptionalAttr<LLVM_TBAAStructFieldArrayAttr>:$tbaa_struct);
  // Append the arguments defined by LLVM_IntrOpBase.
  let arguments = !con(args, baseArgs);
  let builders = [
    OpBuilder<(ins "Value":$dst, "Value":$src, "IntegerAttr":$len,
                   "bool":$isVolatile), [{
      build($_builder, $_state, dst, src, len,
            $_builder.getBoolAttr(isVolatile));
    }]>,
    OpBuilder<(ins "Value":$dst, "Value":$src, "IntegerAttr":$len,
                   "IntegerAttr":$isVolatile), [{
      build($_builder, $_state, dst, src, len, isVolatile,
            /*tbaa_struct=*/nullptr,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr,
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>
  ];

  // Same as the memcpy base: tbaa.struct is specific to the aggregate copies.
  let llvmBuilder = baseLlvmBuilder # setTBAAStructMetadataCode
      # setAccessGroupsMetadataCode # setAliasAnalysisMetadataCode
      # baseLlvmBuilderArgAndResultAttrs # baseLlvmBuilderCoda;
}

def LLVM_MemsetOp : LLVM_ZeroResultIntrOp<"memset", [0, 2],
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>],
    /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1,
    /*requiresArgAndResultAttrs=*/1, /*requiresOpBundles=*/0,
    /*immArgPositions=*/[3], /*immArgAttrNames=*/["isVolatile"]> {
  dag args = (ins Arg<LLVM_AnyPointer,"",[MemWrite]>:$dst,
                  I8:$val, AnySignlessInteger:$len, I1Attr:$isVolatile);
  // Append the arguments defined by LLVM_IntrOpBase.
  let arguments = !con(args, baseArgs);
  let builders = [
    OpBuilder<(ins "Value":$dst, "Value":$val, "Value":$len,
                    "bool":$isVolatile), [{
      build($_builder, $_state, dst, val, len,
            $_builder.getBoolAttr(isVolatile));
    }]>,
    OpBuilder<(ins "Value":$dst, "Value":$val, "Value":$len,
                    "IntegerAttr":$isVolatile), [{
      build($_builder, $_state, dst, val, len, isVolatile,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr,
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>
  ];
}

def LLVM_MemsetInlineOp : LLVM_ZeroResultIntrOp<"memset.inline", [0, 2],
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<DestructurableAccessorOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>],
    /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1,
    /*requiresArgAndResultAttrs=*/1, /*requiresOpBundles=*/0,
    /*immArgPositions=*/[2, 3], /*immArgAttrNames=*/["len", "isVolatile"]> {
  dag args = (ins Arg<LLVM_AnyPointer,"",[MemWrite]>:$dst,
                  I8:$val, APIntAttr:$len, I1Attr:$isVolatile);
  // Append the arguments defined by LLVM_IntrOpBase.
  let arguments = !con(args, baseArgs);
  let builders = [
    OpBuilder<(ins "Value":$dst, "Value":$val, "IntegerAttr":$len,
                    "bool":$isVolatile), [{
      build($_builder, $_state, dst, val, len,
            $_builder.getBoolAttr(isVolatile));
    }]>,
    OpBuilder<(ins "Value":$dst, "Value":$val, "IntegerAttr":$len,
                    "IntegerAttr":$isVolatile), [{
      build($_builder, $_state, dst, val, len, isVolatile,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr,
            /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    }]>
  ];
}
} // let partition = LLVM_MemoryIntrinsicPartition

let partition = LLVM_GeneralIntrinsicPartition in {
def LLVM_NoAliasScopeDeclOp
    : LLVM_ZeroResultIntrOp<"experimental.noalias.scope.decl"> {
  let arguments = (ins LLVM_AliasScopeAttr:$scope);
  string llvmBuilder = [{
    // Wrap the scope argument into a list since the LLVM IR intrinsic takes
    // a list containing exactly one scope rather than a scope itself.
    llvm::MDNode* node = moduleTranslation.getOrCreateAliasScopes({$scope});
    builder.CreateNoAliasScopeDeclaration(node);
  }];
  string mlirBuilder = [{
    FailureOr<SmallVector<LLVM::AliasScopeAttr>> scopeAttrs =
      moduleImport.matchAliasScopeAttrs(llvmOperands[0]);
    // Drop the intrinsic if the alias scope translation fails since the scope
    // is not used by an aliasing operation, such as a load or store, that is
    // used to convert the alias scope metadata.
    if (failed(scopeAttrs))
      return success();
    if (scopeAttrs->size() != 1)
      return failure();
    $_op = LLVM::NoAliasScopeDeclOp::create(
      $_builder, $_location, (*scopeAttrs)[0]);
  }];
  let assemblyFormat = "$scope attr-dict";
}

def LLVM_PtrMaskOp
  : LLVM_OneResultIntrOp<"ptrmask", [], [0, 1],
                          [Pure, AllTypesMatch<["ptr", "res"]>]> {
  let arguments = (ins LLVM_ScalarOrVectorOf<LLVM_AnyPointer>:$ptr,
                   LLVM_ScalarOrVectorOf<AnyInteger>:$mask);
  let results = (outs LLVM_ScalarOrVectorOf<LLVM_AnyPointer>:$res);

  let assemblyFormat = "$ptr `,` $mask attr-dict `:` functional-type(operands, results)";
}
} // let partition = LLVM_GeneralIntrinsicPartition

//
// Memory marker intrinsics.
//

let partition = LLVM_MemoryIntrinsicPartition in {
/// Base operation for lifetime markers.
class LLVM_LifetimeBaseOp<string opName> : LLVM_ZeroResultIntrOp<opName, [0],
    [DeclareOpInterfaceMethods<PromotableOpInterface>]> {
  let arguments = (ins LLVM_AnyPointer:$ptr);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}

def LLVM_LifetimeStartOp : LLVM_LifetimeBaseOp<"lifetime.start">;
def LLVM_LifetimeEndOp : LLVM_LifetimeBaseOp<"lifetime.end">;

def LLVM_InvariantStartOp : LLVM_OneResultIntrOp<"invariant.start", [], [1],
    [DeclareOpInterfaceMethods<PromotableOpInterface>],
    /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
    /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
    /*immArgPositions=*/[0], /*immArgAttrNames=*/["size"]> {
  let arguments = (ins I64Attr:$size, LLVM_AnyPointer:$ptr);
  let results = (outs LLVM_DefaultPointer:$res);
  let assemblyFormat = "$size `,` $ptr attr-dict `:` qualified(type($ptr))";
}

def LLVM_InvariantEndOp : LLVM_ZeroResultIntrOp<"invariant.end", [2],
    [DeclareOpInterfaceMethods<PromotableOpInterface>],
    /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
    /*requiresArgAndResultAttrs=*/0, /*requiresOpBundles=*/0,
    /*immArgPositions=*/[1], /*immArgAttrNames=*/["size"]> {
  let arguments = (ins LLVM_DefaultPointer:$start,
                       I64Attr:$size,
                       LLVM_AnyPointer:$ptr);
  let assemblyFormat = "$start `,` $size `,` $ptr attr-dict `:` "
      "qualified(type($ptr))";
}

def LLVM_LaunderInvariantGroupOp
    : LLVM_OneResultIntrOp<"launder.invariant.group", [], [0],
        [DeclareOpInterfaceMethods<PromotableOpInterface>,
         SameOperandsAndResultType]> {
  let arguments = (ins LLVM_AnyPointer:$ptr);
  let results = (outs LLVM_AnyPointer:$res);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}
} // let partition = LLVM_MemoryIntrinsicPartition

// Constrained Floating-Point Intrinsics.

let partition = LLVM_ConstrainedIntrinsicPartition in {
class LLVM_ConstrainedIntr<string mnem, int numArgs,
                           bit overloadedResult, list<int> overloadedOperands,
                           bit hasRoundingMode,
                           list<Trait> extraTraits = []>
    : LLVM_OneResultIntrOp<"experimental.constrained." # mnem,
                           /*overloadedResults=*/
                           !cond(!gt(overloadedResult, 0) : [0],
                                 true : []),
                           overloadedOperands,
                           /*traits=*/[Pure, DeclareOpInterfaceMethods<FPExceptionBehaviorOpInterface>]
                           # !cond(
                               !gt(hasRoundingMode, 0) : [DeclareOpInterfaceMethods<RoundingModeOpInterface>],
                               true : [])
                           # extraTraits,
                           /*requiresAccessGroup=*/0,
                           /*requiresAliasAnalysis=*/0,
                           /*requiresFastmath=*/1,
                           /*requiresArgAndResultAttrs=*/0,
                           /*immArgPositions=*/[],
                           /*immArgAttrNames=*/[]> {
  dag regularArgs = !dag(ins, !listsplat(LLVM_Type, numArgs), !foreach(i, !range(numArgs), "arg_" #i));
  dag attrArgs = !con(!cond(!gt(hasRoundingMode, 0) : (ins ValidRoundingModeAttr:$roundingmode),
                            true : (ins)),
                      (ins FPExceptionBehaviorAttr:$fpExceptionBehavior,
                           DefaultValuedAttr<LLVM_FastmathFlagsAttr,
                                             "{}">:$fastmathFlags));
  let arguments = !con(regularArgs, attrArgs);
  let llvmBuilder = [{
    SmallVector<llvm::Value *> args =
      moduleTranslation.lookupValues(opInst.getOperands());
    SmallVector<llvm::Type *> overloadedTypes; }] #
    !cond(!gt(overloadedResult, 0) : [{
    // Take into account overloaded result type.
    overloadedTypes.push_back($_resultType); }],
    // No overloaded result type.
          true : "") # [{
    llvm::transform(ArrayRef<unsigned>}] # overloadedOperandsCpp # [{,
                    std::back_inserter(overloadedTypes),
                    [&args](unsigned index) { return args[index]->getType(); });
    llvm::Module *module = builder.getModule();
    llvm::Function *callee =
      llvm::Intrinsic::getOrInsertDeclaration(module,
        llvm::Intrinsic::experimental_constrained_}] #
    mnem # [{, overloadedTypes); }] #
    !cond(!gt(hasRoundingMode, 0) : [{
    // Get rounding mode using interface.
    llvm::RoundingMode rounding =
        moduleTranslation.translateRoundingMode($roundingmode); }],
          true : [{
    // No rounding mode.
    std::optional<llvm::RoundingMode> rounding; }]) # [{
    llvm::fp::ExceptionBehavior except =
      moduleTranslation.translateFPExceptionBehavior($fpExceptionBehavior);
    $res = builder.CreateConstrainedFPCall(callee, args, "", rounding, except);
  }];
  let mlirBuilder = [{
    SmallVector<Value> mlirOperands;
    SmallVector<NamedAttribute> mlirAttrs;
    if (failed(moduleImport.convertIntrinsicArguments(
        llvmOperands.take_front( }] # numArgs # [{), {}, false,
        {}, {}, mlirOperands, mlirAttrs))) {
      return failure();
    }

    FPExceptionBehaviorAttr fpExceptionBehaviorAttr =
        $_fpExceptionBehavior_attr($fpExceptionBehavior);
    mlirAttrs.push_back(
        $_builder.getNamedAttr(
            $_qualCppClassName::getFPExceptionBehaviorAttrName(),
            fpExceptionBehaviorAttr)); }] #
    !cond(!gt(hasRoundingMode, 0) : [{
    RoundingModeAttr roundingModeAttr = $_roundingMode_attr($roundingmode);
    mlirAttrs.push_back(
        $_builder.getNamedAttr($_qualCppClassName::getRoundingModeAttrName(),
                               roundingModeAttr));
    }], true : "") # [{
    $_qualCppClassName::Properties properties{};
    $_qualCppClassName::populateDefaultProperties(
        OperationName($_qualCppClassName::getOperationName(),
                      $_builder.getContext()), properties);
    if (failed($_qualCppClassName::setPropertiesFromAttr(
          properties, $_builder.getDictionaryAttr(mlirAttrs),
          [&]() { return emitError($_location); }))) {
      return failure();
    }
    auto op = $_qualCppClassName::create($_builder, $_location,
      $_resultType, mlirOperands, properties, {});
    moduleImport.setFastmathFlagsAttr(inst, op);
    $res = op;
  }];
}

// Convenience base class for constrained intrinsics that take a single
// floating-point operand of the same type as the result and support a rounding
// mode (e.g. the transcendental math functions).
class LLVM_ConstrainedUnaryIntrRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

// Convenience base class for constrained intrinsics that take a single
// floating-point operand of the same type as the result and do not support a
// rounding mode (e.g. the rounding math functions such as `ceil`).
class LLVM_ConstrainedUnaryIntrNoRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/0, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

// Convenience base class for constrained intrinsics that take two
// floating-point operands of the same type as the result and support a rounding
// mode (e.g. `pow` and `atan2`).
class LLVM_ConstrainedBinaryIntrRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

// Convenience base class for constrained intrinsics that take two
// floating-point operands of the same type as the result and do not support a
// rounding mode (e.g. `maxnum` and `minnum`).
class LLVM_ConstrainedBinaryIntrNoRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/0, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

// Convenience base class for constrained FP-to-int conversions that support a
// rounding mode (e.g. `lrint`).
class LLVM_ConstrainedFPToIntIntrRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/1> {
  let assemblyFormat = [{
    $arg_0 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:`
    type($arg_0) `to` type(results)
  }];
}

// Convenience base class for constrained FP-to-int conversions that do not
// support a rounding mode (e.g. `lround` and `fptosi`).
class LLVM_ConstrainedFPToIntIntrNoRM<string mnem>
    : LLVM_ConstrainedIntr<mnem, /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/0> {
  let assemblyFormat = [{
    $arg_0 $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0) `to` type(results)
  }];
}

// Constrained floating-point comparisons. These take a predicate attribute
// instead of a rounding mode and lower via CreateConstrainedFPCmp.
class LLVM_ConstrainedFCmpIntrBase<string mnem>
    : LLVM_OneResultIntrOp<"experimental.constrained." # mnem,
        /*overloadedResults=*/[], /*overloadedOperands=*/[0],
        /*traits=*/[Pure, SameTypeOperands,
          TypesMatchWith<"result type has i1 element type and same shape as "
                         "operands", "arg_0", "res",
                         "::mlir::LLVM::getI1SameShape($_self)">,
          DeclareOpInterfaceMethods<FPExceptionBehaviorOpInterface>],
        /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
        /*requiresFastmath=*/1> {
  let arguments = (ins FCmpPredicate:$predicate,
                       LLVM_Type:$arg_0,
                       LLVM_Type:$arg_1,
                       FPExceptionBehaviorAttr:$fpExceptionBehavior,
                       DefaultValuedAttr<LLVM_FastmathFlagsAttr,
                                         "{}">:$fastmathFlags);
  // Predicate and fast-math flags are attributes (no matching LLVM operand);
  // the exception behavior metadata is the fourth LLVM operand.
  list<int> llvmArgIndices = [-1, 0, 1, 3, -1];
  let assemblyFormat = [{
    $predicate $arg_0 `,` $arg_1 $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
  let llvmBuilder = [{
    $res = builder.CreateConstrainedFPCmp(
        llvm::Intrinsic::experimental_constrained_}] # mnem # [{,
        convertFCmpPredicateToLLVM($predicate), $arg_0, $arg_1, "",
        moduleTranslation.translateFPExceptionBehavior(
            $fpExceptionBehavior));
  }];
  let mlirBuilder = [{
    auto *cmpInst = cast<llvm::ConstrainedFPCmpIntrinsic>(inst);
    auto op = $_qualCppClassName::create(
        $_builder, $_location, $_resultType,
        $_builder.getAttr<FCmpPredicateAttr>(
            convertFCmpPredicateFromLLVM(cmpInst->getPredicate())),
        $arg_0, $arg_1,
        $_fpExceptionBehavior_attr($fpExceptionBehavior));
    moduleImport.setFastmathFlagsAttr(inst, op);
    $res = op;
  }];
}

def LLVM_ConstrainedFAddIntr
    : LLVM_ConstrainedIntr<"fadd", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFSubIntr
    : LLVM_ConstrainedIntr<"fsub", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFMulIntr
    : LLVM_ConstrainedIntr<"fmul", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFDivIntr
    : LLVM_ConstrainedIntr<"fdiv", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFRemIntr
    : LLVM_ConstrainedIntr<"frem", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFMAIntr
    : LLVM_ConstrainedIntr<"fma", /*numArgs=*/3,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 `,` $arg_2 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

def LLVM_ConstrainedFMulAddIntr
    : LLVM_ConstrainedIntr<"fmuladd", /*numArgs=*/3,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1, [SameOperandsAndResultType]> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 `,` $arg_2 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0)
  }];
}

// Constrained intrinsics for math library functions. These correspond to the
// like-named operations in the Math dialect and are produced when the source
// operation carries a `#arith.fenv` floating-point environment attribute.

// Unary transcendental functions (support a rounding mode).
def LLVM_ConstrainedSqrtIntr  : LLVM_ConstrainedUnaryIntrRM<"sqrt">;
def LLVM_ConstrainedSinIntr   : LLVM_ConstrainedUnaryIntrRM<"sin">;
def LLVM_ConstrainedCosIntr   : LLVM_ConstrainedUnaryIntrRM<"cos">;
def LLVM_ConstrainedTanIntr   : LLVM_ConstrainedUnaryIntrRM<"tan">;
def LLVM_ConstrainedASinIntr  : LLVM_ConstrainedUnaryIntrRM<"asin">;
def LLVM_ConstrainedACosIntr  : LLVM_ConstrainedUnaryIntrRM<"acos">;
def LLVM_ConstrainedATanIntr  : LLVM_ConstrainedUnaryIntrRM<"atan">;
def LLVM_ConstrainedSinhIntr  : LLVM_ConstrainedUnaryIntrRM<"sinh">;
def LLVM_ConstrainedCoshIntr  : LLVM_ConstrainedUnaryIntrRM<"cosh">;
def LLVM_ConstrainedTanhIntr  : LLVM_ConstrainedUnaryIntrRM<"tanh">;
def LLVM_ConstrainedExpIntr   : LLVM_ConstrainedUnaryIntrRM<"exp">;
def LLVM_ConstrainedExp2Intr  : LLVM_ConstrainedUnaryIntrRM<"exp2">;
def LLVM_ConstrainedLogIntr   : LLVM_ConstrainedUnaryIntrRM<"log">;
def LLVM_ConstrainedLog10Intr : LLVM_ConstrainedUnaryIntrRM<"log10">;
def LLVM_ConstrainedLog2Intr  : LLVM_ConstrainedUnaryIntrRM<"log2">;
def LLVM_ConstrainedRIntIntr  : LLVM_ConstrainedUnaryIntrRM<"rint">;
def LLVM_ConstrainedNearbyIntIntr : LLVM_ConstrainedUnaryIntrRM<"nearbyint">;

// Unary rounding functions (do not support a rounding mode).
def LLVM_ConstrainedCeilIntr      : LLVM_ConstrainedUnaryIntrNoRM<"ceil">;
def LLVM_ConstrainedFloorIntr     : LLVM_ConstrainedUnaryIntrNoRM<"floor">;
def LLVM_ConstrainedRoundIntr     : LLVM_ConstrainedUnaryIntrNoRM<"round">;
def LLVM_ConstrainedRoundEvenIntr : LLVM_ConstrainedUnaryIntrNoRM<"roundeven">;
def LLVM_ConstrainedTruncIntr     : LLVM_ConstrainedUnaryIntrNoRM<"trunc">;

// Binary functions (support a rounding mode).
def LLVM_ConstrainedPowIntr   : LLVM_ConstrainedBinaryIntrRM<"pow">;
def LLVM_ConstrainedATan2Intr : LLVM_ConstrainedBinaryIntrRM<"atan2">;

// Binary min/max functions (do not support a rounding mode).
def LLVM_ConstrainedMaxNumIntr  : LLVM_ConstrainedBinaryIntrNoRM<"maxnum">;
def LLVM_ConstrainedMinNumIntr  : LLVM_ConstrainedBinaryIntrNoRM<"minnum">;
def LLVM_ConstrainedMaximumIntr : LLVM_ConstrainedBinaryIntrNoRM<"maximum">;
def LLVM_ConstrainedMinimumIntr : LLVM_ConstrainedBinaryIntrNoRM<"minimum">;

def LLVM_ConstrainedPowIIntr
    : LLVM_ConstrainedIntr<"powi", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[],
        /*hasRoundingMode=*/1> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:`
    functional-type(operands, results)
  }];
}

def LLVM_ConstrainedLdexpIntr
    : LLVM_ConstrainedIntr<"ldexp", /*numArgs=*/2,
        /*overloadedResult=*/1, /*overloadedOperands=*/[1],
        /*hasRoundingMode=*/1> {
  let assemblyFormat = [{
    $arg_0 `,` $arg_1 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:`
    functional-type(operands, results)
  }];
}

// FP-to-int rounding conversions.
def LLVM_ConstrainedLRintIntr  : LLVM_ConstrainedFPToIntIntrRM<"lrint">;
def LLVM_ConstrainedLLRintIntr : LLVM_ConstrainedFPToIntIntrRM<"llrint">;
def LLVM_ConstrainedLRoundIntr  : LLVM_ConstrainedFPToIntIntrNoRM<"lround">;
def LLVM_ConstrainedLLRoundIntr : LLVM_ConstrainedFPToIntIntrNoRM<"llround">;

// FP-to-int conversions (do not support a rounding mode).
def LLVM_ConstrainedFPToSIIntr : LLVM_ConstrainedFPToIntIntrNoRM<"fptosi">;
def LLVM_ConstrainedFPToUIIntr : LLVM_ConstrainedFPToIntIntrNoRM<"fptoui">;

// Constrained floating-point comparisons.
def LLVM_ConstrainedFCmpIntr  : LLVM_ConstrainedFCmpIntrBase<"fcmp">;
def LLVM_ConstrainedFCmpSIntr : LLVM_ConstrainedFCmpIntrBase<"fcmps">;

def LLVM_ConstrainedUIToFP
    : LLVM_ConstrainedIntr<"uitofp", /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/1> {
    let assemblyFormat = [{
        $arg_0 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0) `to` type(results)
    }];
}

def LLVM_ConstrainedSIToFP
    : LLVM_ConstrainedIntr<"sitofp", /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/1> {
    let assemblyFormat = [{
        $arg_0 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0) `to` type(results)
    }];
}

def LLVM_ConstrainedFPTruncIntr
    : LLVM_ConstrainedIntr<"fptrunc", /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/1> {
  let assemblyFormat = [{
    $arg_0 $roundingmode $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0) `to` type(results)
  }];
}

def LLVM_ConstrainedFPExtIntr
    : LLVM_ConstrainedIntr<"fpext", /*numArgs=*/1,
        /*overloadedResult=*/1, /*overloadedOperands=*/[0],
        /*hasRoundingMode=*/0> {
  let assemblyFormat = [{
    $arg_0 $fpExceptionBehavior (`fastmath` `` $fastmathFlags^)? attr-dict `:` type($arg_0) `to` type(results)
  }];
}
} // let partition = LLVM_ConstrainedIntrinsicPartition

// Intrinsics with multiple returns.

let partition = LLVM_IntegerIntrinsicPartition in {
class LLVM_ArithWithOverflowOp<string mnem>
    : LLVM_IntrOp<mnem, [0], [], [Pure, SameOperandsElementType], 2>,
      Arguments<(ins LLVM_ScalarOrVectorOf<AnySignlessInteger>,
                 LLVM_ScalarOrVectorOf<AnySignlessInteger>)>;

def LLVM_SAddWithOverflowOp : LLVM_ArithWithOverflowOp<"sadd.with.overflow">;
def LLVM_UAddWithOverflowOp : LLVM_ArithWithOverflowOp<"uadd.with.overflow">;
def LLVM_SSubWithOverflowOp : LLVM_ArithWithOverflowOp<"ssub.with.overflow">;
def LLVM_USubWithOverflowOp : LLVM_ArithWithOverflowOp<"usub.with.overflow">;
def LLVM_SMulWithOverflowOp : LLVM_ArithWithOverflowOp<"smul.with.overflow">;
def LLVM_UMulWithOverflowOp : LLVM_ArithWithOverflowOp<"umul.with.overflow">;

//
// Saturation Arithmetic Intrinsics.
//

def LLVM_SAddSat : LLVM_BinarySameArgsIntrOpI<"sadd.sat">;
def LLVM_UAddSat : LLVM_BinarySameArgsIntrOpI<"uadd.sat">;
def LLVM_SSubSat : LLVM_BinarySameArgsIntrOpI<"ssub.sat">;
def LLVM_USubSat : LLVM_BinarySameArgsIntrOpI<"usub.sat">;
def LLVM_SSHLSat : LLVM_BinarySameArgsIntrOpI<"sshl.sat">;
def LLVM_USHLSat : LLVM_BinarySameArgsIntrOpI<"ushl.sat">;
} // let partition = LLVM_IntegerIntrinsicPartition

//
// Optimization hint intrinsics.
//

let partition = LLVM_GeneralIntrinsicPartition in {
def LLVM_FakeUseOp : LLVM_ZeroResultIntrOp<"fake.use"> {
  let arguments = (ins Variadic<LLVM_Type>:$args);
  let assemblyFormat = "$args attr-dict `:` type($args)";
}

def LLVM_AssumeOp
    : LLVM_ZeroResultIntrOp<"assume", /*overloadedOperands=*/[], /*traits=*/[],
                            /*requiresAccessGroup=*/0,
                            /*requiresAliasAnalysis=*/0,
                            /*requiresArgAndResultAttrs=*/0,
                            /*requiresOpBundles=*/1> {
  dag args = (ins I1:$cond);
  let arguments = !con(args, baseArgs);

  let assemblyFormat = [{
    $cond
    ( custom<OpBundles>($op_bundle_operands, type($op_bundle_operands),
                        $op_bundle_tags)^ )?
    `:` type($cond) attr-dict
  }];

  let builders = [
    OpBuilder<(ins "Value":$cond)>,
    OpBuilder<(ins "Value":$cond, "llvm::StringRef":$tag, "ValueRange":$args)>,
    OpBuilder<(ins "Value":$cond, "AssumeAlignTag":$tag, "Value":$ptr,
                   "Value":$align)>,
    OpBuilder<(ins "Value":$cond, "AssumeSeparateStorageTag":$tag,
                   "Value":$ptr1, "Value":$ptr2)>
  ];

  let hasVerifier = 1;
}

def LLVM_SSACopyOp : LLVM_OneResultIntrOp<"ssa.copy", [], [0],
                                            [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyType:$operand);

  let assemblyFormat = "$operand attr-dict `:` type($operand)";
}

def LLVM_IsConstantOp : LLVM_IntrOp<"is.constant", [], [0], [Pure], 1> {
  let arguments = (ins LLVM_Type:$val);
  let results = (outs I1:$res);
}

def LLVM_ExpectOp
  : LLVM_OneResultIntrOp<"expect", [], [0],
                         [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnySignlessInteger:$val,
                       AnySignlessInteger:$expected);
  let assemblyFormat = "$val `,` $expected attr-dict `:` type($val)";
}

def LLVM_ExpectWithProbabilityOp
  : LLVM_OneResultIntrOp<"expect.with.probability", [], [0],
                         [Pure, AllTypesMatch<["val", "expected", "res"]>],
                         /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
                         /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
                         /*immArgPositions=*/[2], /*immArgAttrNames=*/["prob"]> {
  let arguments = (ins AnySignlessInteger:$val,
                       AnySignlessInteger:$expected,
                       F64Attr:$prob);
  let assemblyFormat = "$val `,` $expected `,` $prob attr-dict `:` type($val)";
}

def LLVM_ThreadlocalAddressOp : LLVM_OneResultIntrOp<"threadlocal.address", [],
                                [0], [Pure]> {
  let arguments = (ins LLVM_AnyPointer:$global);
}
} // let partition = LLVM_GeneralIntrinsicPartition

//
// Coroutine intrinsics.
//

let partition = LLVM_CoroIntrinsicPartition in {
def LLVM_CoroIdOp : LLVM_IntrOp<"coro.id", [], [], [TokenProducerTrait], 1> {
  let arguments = (ins I32:$align,
                       LLVM_AnyPointer:$promise,
                       LLVM_AnyPointer:$coroaddr,
                       LLVM_AnyPointer:$fnaddrs);
  let assemblyFormat = "$align `,` $promise `,` $coroaddr `,` $fnaddrs"
    " attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroBeginOp
    : LLVM_IntrOp<"coro.begin", [], [], [], 1> {
  let arguments = (ins Token:$token,
                       LLVM_AnyPointer:$mem);
  let assemblyFormat = "$token `,` $mem attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroAllocOp
    : LLVM_IntrOp<"coro.alloc", [], [], [], 1> {
  let arguments = (ins Token:$id);
  let assemblyFormat = "$id attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroSizeOp : LLVM_IntrOp<"coro.size", [0], [], [], 1> {
  let assemblyFormat = "attr-dict `:` type($res)";
}

def LLVM_CoroAlignOp : LLVM_IntrOp<"coro.align", [0], [], [], 1> {
  let assemblyFormat = "attr-dict `:` type($res)";
}

def LLVM_CoroSaveOp
    : LLVM_IntrOp<"coro.save", [], [], [TokenProducerTrait], 1> {
  let arguments = (ins LLVM_AnyPointer:$handle);
  let assemblyFormat = "$handle attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroSuspendOp
    : LLVM_IntrOp<"coro.suspend", [], [], [], 1> {
  let arguments = (ins Token:$save,
                       I1:$final);
  let assemblyFormat = "$save `,` $final attr-dict `:` type($res)";
}

def LLVM_CoroEndOp
    : LLVM_IntrOp<"coro.end", [], [], [], 1> {
  let arguments = (ins LLVM_AnyPointer:$handle,
                       I1:$unwind,
                       Token:$retvals);
  let assemblyFormat = "$handle `,` $unwind `,` $retvals attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroFreeOp
    : LLVM_IntrOp<"coro.free", [], [], [], 1> {
  let arguments = (ins Token:$id,
                       LLVM_AnyPointer:$handle);
  let assemblyFormat = "$id `,` $handle attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroResumeOp : LLVM_IntrOp<"coro.resume", [], [], [], 0> {
  let arguments = (ins LLVM_AnyPointer:$handle);
  let assemblyFormat = "$handle attr-dict `:` qualified(type($handle))";
}

def LLVM_CoroPromiseOp : LLVM_IntrOp<"coro.promise", [], [], [], 1> {
  let arguments = (ins LLVM_AnyPointer:$handle,
                       I32:$align,
                       I1:$from);
  let results = (outs LLVM_AnyPointer:$res);
  let assemblyFormat = "$handle `,` $align `,` $from attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroFrameOp : LLVM_IntrOp<"coro.frame", [], [], [], 1> {
  let results = (outs LLVM_AnyPointer:$res);
  let assemblyFormat = "attr-dict `:` type($res)";
}

def LLVM_CoroNoopOp : LLVM_IntrOp<"coro.noop", [], [], [], 1> {
  let results = (outs LLVM_AnyPointer:$res);
  let assemblyFormat = "attr-dict `:` type($res)";
}

def LLVM_CoroDestroyOp : LLVM_IntrOp<"coro.destroy", [], [], [], 0> {
  let arguments = (ins LLVM_AnyPointer:$handle);
  let assemblyFormat = "$handle attr-dict `:` qualified(type($handle))";
}

def LLVM_CoroDoneOp : LLVM_IntrOp<"coro.done", [], [], [], 1> {
  let arguments = (ins LLVM_AnyPointer:$handle);
  let assemblyFormat = "$handle attr-dict `:` functional-type(operands, results)";
}

def LLVM_CoroIsInRampOp : LLVM_IntrOp<"coro.is_in_ramp", [], [], [], 1> {
  let assemblyFormat = "attr-dict `:` type($res)";
}

def LLVM_CoroDeadOp : LLVM_IntrOp<"coro.dead", [], [], [], 0> {
  let arguments = (ins LLVM_AnyPointer:$handle);
  let assemblyFormat = "$handle attr-dict `:` qualified(type($handle))";
}

def LLVM_CoroAwaitSuspendVoidOp
    : LLVM_IntrOp<"coro.await.suspend.void", [], [], [], 0> {
  let arguments = (ins LLVM_AnyPointer:$awaiter,
                       LLVM_AnyPointer:$frame,
                       LLVM_AnyPointer:$wrapper);
  let assemblyFormat = [{
    $awaiter `,` $frame `,` $wrapper attr-dict `:`
      qualified(type($awaiter)) `,` qualified(type($frame)) `,`
      qualified(type($wrapper))
  }];
}

def LLVM_CoroAwaitSuspendBoolOp
    : LLVM_IntrOp<"coro.await.suspend.bool", [], [], [], 1> {
  let arguments = (ins LLVM_AnyPointer:$awaiter,
                       LLVM_AnyPointer:$frame,
                       LLVM_AnyPointer:$wrapper);
  let assemblyFormat = [{
    $awaiter `,` $frame `,` $wrapper attr-dict `:`
      functional-type(operands, results)
  }];
}

def LLVM_CoroAwaitSuspendHandleOp
    : LLVM_IntrOp<"coro.await.suspend.handle", [], [], [], 0> {
  let arguments = (ins LLVM_AnyPointer:$awaiter,
                       LLVM_AnyPointer:$frame,
                       LLVM_AnyPointer:$wrapper);
  let assemblyFormat = [{
    $awaiter `,` $frame `,` $wrapper attr-dict `:`
      qualified(type($awaiter)) `,` qualified(type($frame)) `,`
      qualified(type($wrapper))
  }];
}
} // let partition = LLVM_CoroIntrinsicPartition

//
// Debug function intrinsics.
//

let partition = LLVM_DebugIntrinsicPartition in {
class LLVM_DbgIntrOp<string name, string argName, list<Trait> traits = []>
    : LLVM_IntrOp<name, [], [], traits, 0> {
  let mlirBuilder = [{
    // Add debug intrindic to the list of intrinsics that need to be converted once the
    // full function was converted.
    moduleImport.addDebugIntrinsic(inst);
    return success();
  }];
  let assemblyFormat = [{
    qualified($varInfo) (qualified($locationExpr)^)? `=` $}] # argName #
      [{ `:` qualified(type($}] # argName # [{)) attr-dict
  }];
}

def LLVM_DbgDeclareOp : LLVM_DbgIntrOp<"dbg.declare", "addr", [
    DeclareOpInterfaceMethods<PromotableOpInterface, [
      "requiresReplacedValues", "visitReplacedValues"
    ]>]> {
  let summary = "Describes how the address relates to a source language variable.";
  let arguments = (ins
    LLVM_AnyPointer:$addr,
    LLVM_DILocalVariableAttr:$varInfo,
    DefaultValuedAttr<LLVM_DIExpressionAttr, "{}">:$locationExpr
  );
  let llvmBuilder = [{
    // Debug records without debug locations are invalid.
    if(!builder.getCurrentDebugLocation())
      return success();
    llvm::DILocalScope *scope = getLocalScopeFromLoc(builder, opInst.getLoc(),
                                                     moduleTranslation);

    llvm::Module *module = builder.getModule();
    llvm::DIBuilder debugInfoBuilder(*module);
    debugInfoBuilder.insertDeclare(moduleTranslation.lookupValue(opInst.getOperand(0)),
                     llvm::cast<llvm::DILocalVariable>(
                         moduleTranslation.translateDebugInfo($varInfo)),
                     moduleTranslation.translateExpression($locationExpr),
                     moduleTranslation.translateLoc(opInst.getLoc(), scope),
                     builder.GetInsertPoint());
  }];
}

def LLVM_DbgValueOp : LLVM_DbgIntrOp<"dbg.value", "value",
    [DeclareOpInterfaceMethods<PromotableOpInterface>]> {
  let summary = "Describes how the value relates to a source language variable.";
  let arguments = (ins
    LLVM_Type:$value,
    LLVM_DILocalVariableAttr:$varInfo,
    DefaultValuedAttr<LLVM_DIExpressionAttr, "{}">:$locationExpr
  );
  let llvmBuilder = [{
    // Debug records without debug locations are invalid.
    if(!builder.getCurrentDebugLocation())
      return success();
    llvm::DILocalScope *scope = getLocalScopeFromLoc(builder, opInst.getLoc(),
                                                     moduleTranslation);

    llvm::Module *module = builder.getModule();
    llvm::DIBuilder debugInfoBuilder(*module);
    debugInfoBuilder.insertDbgValue(
        moduleTranslation.lookupValue(opInst.getOperand(0)),
        llvm::cast<llvm::DILocalVariable>(
            moduleTranslation.translateDebugInfo($varInfo)),
        moduleTranslation.translateExpression($locationExpr),
        moduleTranslation.translateLoc(opInst.getLoc(), scope),
        builder.GetInsertPoint());
  }];
}

def LLVM_DbgLabelOp : LLVM_IntrOp<"dbg.label", [], [], [], 0> {
  let summary = "Relates the program to a debug information label.";
  let arguments = (ins LLVM_DILabelAttr:$label);
  let llvmBuilder = [{
    // Debug records without debug locations are invalid.
    if(!builder.getCurrentDebugLocation())
      return success();
    llvm::DILocalScope *scope = getLocalScopeFromLoc(builder, opInst.getLoc(),
                                                     moduleTranslation);

    llvm::Module *module = builder.getModule();
    llvm::DIBuilder debugInfoBuilder(*module);
    debugInfoBuilder.insertLabel(
        llvm::cast<llvm::DILabel>(moduleTranslation.translateDebugInfo($label)),
        moduleTranslation.translateLoc(opInst.getLoc(), scope),
        builder.GetInsertPoint());
  }];
  let mlirBuilder = [{
    DILabelAttr labelAttr = $_label_attr($label);
    // Drop the intrinsic if the label translation fails due to cylic metadata.
    if (!labelAttr)
      return success();
    $_op = $_qualCppClassName::create($_builder, $_location, labelAttr);
  }];
  let assemblyFormat = "$label attr-dict";
}
} // let partition = LLVM_DebugIntrinsicPartition

//
// Variadic function intrinsics.
//

let partition = LLVM_VarArgPartition in {
def LLVM_VaStartOp : LLVM_ZeroResultIntrOp<"vastart", [0]>,
                     Arguments<(ins LLVM_AnyPointer:$arg_list)> {
  let assemblyFormat = "$arg_list attr-dict `:` qualified(type($arg_list))";
  let summary = "Initializes `arg_list` for subsequent variadic argument extractions.";
}

def LLVM_VaCopyOp : LLVM_ZeroResultIntrOp<"vacopy", [0]>,
                    Arguments<(ins LLVM_AnyPointer:$dest_list, LLVM_AnyPointer:$src_list)> {
  let assemblyFormat = "$src_list `to` $dest_list attr-dict `:` type(operands)";
  let summary = "Copies the current argument position from `src_list` to `dest_list`.";
}

def LLVM_VaEndOp : LLVM_ZeroResultIntrOp<"vaend", [0]>,
                   Arguments<(ins LLVM_AnyPointer:$arg_list)> {
  let assemblyFormat = "$arg_list attr-dict `:` qualified(type($arg_list))";
  let summary = "Destroys `arg_list`, which has been initialized by `intr.vastart` or `intr.vacopy`.";
}
} // let partition = LLVM_VarArgPartition

//
// Exception handling intrinsics.
//

def LLVM_EhTypeidForOp : LLVM_OneResultIntrOp<"eh.typeid.for", [], [0]> {
    let partition = LLVM_GeneralIntrinsicPartition;
    let arguments = (ins LLVM_AnyPointer:$type_info);
    let assemblyFormat = "$type_info attr-dict `:` functional-type(operands, results)";
}

//
// Stack save/restore intrinsics.
//

let partition = LLVM_CodeGenIntrinsicPartition in {
def LLVM_StackSaveOp : LLVM_OneResultIntrOp<"stacksave", [0]> {
  let assemblyFormat = "attr-dict `:` qualified(type($res))";
}

def LLVM_StackRestoreOp : LLVM_ZeroResultIntrOp<"stackrestore", [0]> {
  let arguments = (ins LLVM_AnyPointer:$ptr);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
}
} // let partition = LLVM_CodeGenIntrinsicPartition

//
// Vector Reductions.
//

let partition = LLVM_VectorIntrinsicPartition in {
// LLVM vector reduction over a single vector.
class LLVM_VecReductionBase<string mnem, Type element, bit requiresFastmath=0>
    : LLVM_OneResultIntrOp<"vector.reduce." # mnem, [], [0],
                           [Pure, SameOperandsAndResultElementType],
                           /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
                           requiresFastmath> {
      dag commonArgs = (ins LLVM_VectorOf<element>:$in);
}

class LLVM_VecReductionF<string mnem>
    : LLVM_VecReductionBase<mnem, AnyFloat, /*requiresFastmath=*/1>,
      LLVM_IntrStrictfp {
  dag fmfArg = (
    ins DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags);
  let arguments = !con(commonArgs, fmfArg, (ins UnitAttr:$strictfp));

  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_VecReductionI<string mnem>
    : LLVM_VecReductionBase<mnem, AnySignlessInteger> {
      let arguments = commonArgs;
}

// LLVM vector reduction over a single vector, with an initial value,
// and with permission to reassociate the reduction operations.
class LLVM_VecReductionAccBase<string mnem, Type element>
    : LLVM_OneResultIntrOp</*mnem=*/"vector.reduce." # mnem,
                           /*overloadedResults=*/[],
                           /*overloadedOperands=*/[1],
                           /*traits=*/[Pure, SameOperandsAndResultElementType],
                           /*requiresAccessGroup=*/0,
                           /*requiresAliasAnalysis=*/0,
                           /*requiresFastmath=*/1>,
      Arguments<(ins element:$start_value,
                     LLVM_VectorOf<element>:$input,
                     DefaultValuedAttr<LLVM_FastmathFlagsAttr, "{}">:$fastmathFlags,
                     UnitAttr:$strictfp)>,
      LLVM_IntrStrictfp {
  let assemblyFormat = "`(` operands `)` (`fastmath` `` $fastmathFlags^)? "
      "(`strictfp` $strictfp^)? attr-dict `:` "
      "functional-type(operands, results)";
}

class LLVM_VecReductionAccF<string mnem>
    : LLVM_VecReductionAccBase<mnem, AnyFloat>;

def LLVM_vector_reduce_add : LLVM_VecReductionI<"add">;
def LLVM_vector_reduce_and : LLVM_VecReductionI<"and">;
def LLVM_vector_reduce_mul : LLVM_VecReductionI<"mul">;
def LLVM_vector_reduce_or : LLVM_VecReductionI<"or">;
def LLVM_vector_reduce_smax : LLVM_VecReductionI<"smax">;
def LLVM_vector_reduce_smin : LLVM_VecReductionI<"smin">;
def LLVM_vector_reduce_umax : LLVM_VecReductionI<"umax">;
def LLVM_vector_reduce_umin : LLVM_VecReductionI<"umin">;
def LLVM_vector_reduce_xor : LLVM_VecReductionI<"xor">;

def LLVM_vector_reduce_fmax : LLVM_VecReductionF<"fmax">;
def LLVM_vector_reduce_fmin : LLVM_VecReductionF<"fmin">;
def LLVM_vector_reduce_fmaximum : LLVM_VecReductionF<"fmaximum">;
def LLVM_vector_reduce_fminimum : LLVM_VecReductionF<"fminimum">;
def LLVM_vector_reduce_fmaximumnum : LLVM_VecReductionF<"fmaximumnum">;
def LLVM_vector_reduce_fminimumnum : LLVM_VecReductionF<"fminimumnum">;

def LLVM_vector_reduce_fadd : LLVM_VecReductionAccF<"fadd">;
def LLVM_vector_reduce_fmul : LLVM_VecReductionAccF<"fmul">;

//
// LLVM Matrix operations.
//

/// Create a column major, strided 2-D matrix load, as specified in the LLVM
/// MatrixBuilder.
/// data       - Start address of the matrix read
/// rows       - Number of rows in matrix (must be a constant)
/// isVolatile - True if the load operation is marked as volatile.
/// columns    - Number of columns in matrix (must be a constant)
/// stride     - Space between columns
def LLVM_MatrixColumnMajorLoadOp : LLVM_OneResultIntrOp<"matrix.column.major.load"> {
  let arguments = (ins LLVM_AnyPointer:$data, AnySignlessInteger:$stride, I1Attr:$isVolatile,
                   I32Attr:$rows, I32Attr:$columns);
  let results = (outs LLVM_AnyVector:$res);
  let builders = [LLVM_OneResultOpBuilder];
  let assemblyFormat = "$data `,` `<` `stride` `=` $stride `>` `,` "
    "`is_volatile` `=` $isVolatile `,` `rows` `=` $rows `,` "
    "`columns` `=` $columns attr-dict `:` type($res) `from` "
    "qualified(type($data)) `stride` type($stride)";

  string llvmBuilder = [{
    llvm::MatrixBuilder mb(builder);
    const llvm::DataLayout &dl = builder.getDataLayout();
    llvm::Type *ElemTy = moduleTranslation.convertType(
        op.getType().getElementType());
    llvm::Align align = dl.getABITypeAlign(ElemTy);
    $res = mb.CreateColumnMajorLoad(
      ElemTy, $data, align, $stride, $isVolatile, $rows,
      $columns);
  }];
  string mlirBuilder = [{
    $res = LLVM::MatrixColumnMajorLoadOp::create($_builder,
      $_location, $_resultType, $data, $stride,
      $_int_attr($isVolatile), $_int_attr($rows), $_int_attr($columns));
  }];
}

/// Create a column major, strided 2-D matrix store, as specified in the LLVM
/// MatrixBuilder.
/// matrix     - Matrix to store
/// ptr        - Pointer to write back to
/// isVolatile - True if the load operation is marked as volatile.
/// rows       - Number of rows in matrix (must be a constant)
/// columns    - Number of columns in matrix (must be a constant)
/// stride     - Space between columns
def LLVM_MatrixColumnMajorStoreOp : LLVM_ZeroResultIntrOp<"matrix.column.major.store"> {
  let arguments = (ins LLVM_AnyVector:$matrix, LLVM_AnyPointer:$data,
                   AnySignlessInteger:$stride, I1Attr:$isVolatile, I32Attr:$rows,
                   I32Attr:$columns);
  let builders = [LLVM_VoidResultTypeOpBuilder, LLVM_ZeroResultOpBuilder];
  let assemblyFormat = "$matrix `,` $data `,` `<` `stride` `=` $stride `>` `,` "
    "`is_volatile` `=` $isVolatile `,` `rows` `=` $rows `,` "
    "`columns` `=` $columns attr-dict `:` type($matrix) `to` "
    "qualified(type($data)) `stride` type($stride)";

  string llvmBuilder = [{
    llvm::MatrixBuilder mb(builder);
    const llvm::DataLayout &dl = builder.getDataLayout();
    Type elementType = op.getMatrix().getType().getElementType();
    llvm::Align align = dl.getABITypeAlign(
      moduleTranslation.convertType(elementType));
    mb.CreateColumnMajorStore(
      $matrix, $data, align, $stride, $isVolatile,
      $rows, $columns);
  }];
  string mlirBuilder = [{
    $_op = LLVM::MatrixColumnMajorStoreOp::create($_builder,
      $_location, $matrix, $data, $stride,
      $_int_attr($isVolatile), $_int_attr($rows), $_int_attr($columns));
  }];
}

/// Create a llvm.matrix.multiply call, multiplying 2-D matrices LHS and RHS, as
/// specified in the LLVM MatrixBuilder.
def LLVM_MatrixMultiplyOp
    : LLVM_OneResultIntrOp<"matrix.multiply", [], [], [Pure]> {
  let arguments = (ins LLVM_AnyVector:$lhs, LLVM_AnyVector:$rhs, I32Attr:$lhs_rows,
                   I32Attr:$lhs_columns, I32Attr:$rhs_columns);
  let results = (outs LLVM_AnyVector:$res);
  let builders = [LLVM_OneResultOpBuilder];
  let assemblyFormat = "$lhs `,` $rhs `,` "
    "`lhs_rows` `=` $lhs_rows `,` `lhs_columns` `=` $lhs_columns `,` "
    "`rhs_columns` `=` $rhs_columns attr-dict "
    "`:` `(` type($lhs) `,` type($rhs) `)` `->` type($res)";

  string llvmBuilder = [{
    llvm::MatrixBuilder mb(builder);
    $res = mb.CreateMatrixMultiply(
      $lhs, $rhs, $lhs_rows, $lhs_columns,
      $rhs_columns);
  }];
  string mlirBuilder = [{
    $res = LLVM::MatrixMultiplyOp::create($_builder,
      $_location, $_resultType, $lhs, $rhs,
      $_int_attr($lhs_rows), $_int_attr($lhs_columns), $_int_attr($rhs_columns));
  }];
}

/// Create a llvm.matrix.transpose call, transposing a `rows` x `columns` 2-D
/// `matrix`, as specified in the LLVM MatrixBuilder.
def LLVM_MatrixTransposeOp
    : LLVM_OneResultIntrOp<"matrix.transpose", [], [], [Pure]> {
  let arguments = (ins LLVM_AnyVector:$matrix, I32Attr:$rows, I32Attr:$columns);
  let results = (outs LLVM_AnyVector:$res);
  let builders = [LLVM_OneResultOpBuilder];
  let assemblyFormat = "$matrix `,` `rows` `=` $rows `,` `columns` `=` $columns "
    "attr-dict `:` type($matrix) `into` type($res)";

  string llvmBuilder = [{
    llvm::MatrixBuilder mb(builder);
    $res = mb.CreateMatrixTranspose(
      $matrix, $rows, $columns);
  }];
  string mlirBuilder = [{
    $res = LLVM::MatrixTransposeOp::create($_builder,
      $_location, $_resultType, $matrix,
      $_int_attr($rows), $_int_attr($columns));
  }];
}

//
// LLVM masked operations.
//

/// Create a llvm.get.active.lane.mask to set a mask up to a given position.
def LLVM_GetActiveLaneMaskOp
    : LLVM_OneResultIntrOp<"get.active.lane.mask", [0], [0], [Pure]> {
  let arguments = (ins AnySignlessInteger:$base, AnySignlessInteger:$n);
  let assemblyFormat = "$base `,` $n attr-dict `:` "
    "type($base) `,` type($n) `to` type($res)";
}

/// Create a call to Masked Load intrinsic.
def LLVM_MaskedLoadOp
    : LLVM_OneResultIntrOp<"masked.load", /*overloadedResults=*/[],
      /*overloadedOperands=*/[], /*traits=*/[],
      /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1> {
  dag args = (ins LLVM_AnyPointer:$data, LLVM_VectorOf<I1>:$mask,
                  Optional<LLVM_AnyVector>:$pass_thru,
                  OptionalAttr<I64Attr>:$alignment, UnitAttr:$nontemporal);
  let arguments = !con(args, baseArgs);
  let results = (outs LLVM_AnyVector:$res);
  let builders = [
    OpBuilder<(ins "Type":$res, "Value":$data, "Value":$mask,
                   "Value":$pass_thru, "uint64_t":$alignment,
                   CArg<"bool", "false">:$nontemporal), [{
      build($_builder, $_state, res, data, mask, pass_thru,
            $_builder.getI64IntegerAttr(alignment),
            nontemporal ? $_builder.getUnitAttr() : nullptr,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
    }]>
  ];
  let assemblyFormat =
    "`(` operands `)` (`,` `alignment` `(` $alignment^ `)`)? "
    "prop-dict attr-dict `:` functional-type(operands, results)";

  string llvmBuilder = [{
    // An absent alignment attribute means the ABI alignment of the type, which
    // LLVM spells as an absent align parameter attribute. The IRBuilder helper
    // always attaches one, so remove it again in that case.
    llvm::Align alignment =
        $alignment ? llvm::Align(*$alignment) : llvm::Align(1);
    auto *inst = $pass_thru ? builder.CreateMaskedLoad(
        $_resultType, $data, alignment, $mask, $pass_thru) :
      builder.CreateMaskedLoad(
        $_resultType, $data, alignment, $mask);
    if (!$alignment)
      inst->removeParamAttr(0, llvm::Attribute::Alignment);
    $res = inst;
  }] # setNonTemporalMetadataCode
     # setAccessGroupsMetadataCode
     # setAliasAnalysisMetadataCode;
  string mlirBuilder = [{
    auto *intrinInst = dyn_cast<llvm::IntrinsicInst>(inst);
    bool nontemporal = intrinInst->hasMetadata(llvm::LLVMContext::MD_nontemporal);
    llvm::MaybeAlign alignment = intrinInst->getParamAlign(0);
    $res = LLVM::MaskedLoadOp::create($_builder, $_location,
      $_resultType, $data, $mask, $pass_thru,
      alignment ? $_builder.getI64IntegerAttr(alignment->value())
                : ::mlir::IntegerAttr(),
      nontemporal ? $_builder.getUnitAttr() : nullptr,
      /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
      /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
  }];
  list<int> llvmArgIndices = [0, 1, 2, -1, -1, -1, -1, -1, -1];
}

/// Create a call to Masked Store intrinsic.
def LLVM_MaskedStoreOp
    : LLVM_ZeroResultIntrOp<"masked.store", /*overloadedOperands=*/[],
      /*traits=*/[], /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1> {
  dag args = (ins LLVM_AnyVector:$value, LLVM_AnyPointer:$data,
                  LLVM_VectorOf<I1>:$mask, OptionalAttr<I64Attr>:$alignment,
                  UnitAttr:$nontemporal);
  let arguments = !con(args, baseArgs);
  let builders = [
    LLVM_VoidResultTypeOpBuilder, LLVM_ZeroResultOpBuilder,
    OpBuilder<(ins "Value":$value, "Value":$data, "Value":$mask,
                   "uint64_t":$alignment,
                   CArg<"bool", "false">:$nontemporal), [{
      build($_builder, $_state, value, data, mask,
            $_builder.getI64IntegerAttr(alignment),
            nontemporal ? $_builder.getUnitAttr() : nullptr,
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
    }]>
  ];
  let assemblyFormat = "`(` $value `,` $data `,` $mask `)` "
    "(`,` `alignment` `(` $alignment^ `)`)? "
    "prop-dict attr-dict `:` "
    "type($value) `,` type($mask) `into` qualified(type($data))";

  string llvmBuilder = [{
    // An absent alignment attribute means the ABI alignment of the type, which
    // LLVM spells as an absent align parameter attribute. The IRBuilder helper
    // always attaches one, so remove it again in that case.
    llvm::Align alignment =
        $alignment ? llvm::Align(*$alignment) : llvm::Align(1);
    auto *inst = builder.CreateMaskedStore($value, $data, alignment, $mask);
    if (!$alignment)
      inst->removeParamAttr(1, llvm::Attribute::Alignment);
  }] # setNonTemporalMetadataCode
     # setAccessGroupsMetadataCode
     # setAliasAnalysisMetadataCode;
  string mlirBuilder = [{
    auto *intrinInst = dyn_cast<llvm::IntrinsicInst>(inst);
    llvm::MaybeAlign alignment = intrinInst->getParamAlign(1);
    bool nontemporal = intrinInst->hasMetadata(llvm::LLVMContext::MD_nontemporal);
    $_op = LLVM::MaskedStoreOp::create($_builder, $_location,
      $value, $data, $mask,
      alignment ? $_builder.getI64IntegerAttr(alignment->value())
                : ::mlir::IntegerAttr(),
      nontemporal ? $_builder.getUnitAttr() : nullptr,
      /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
      /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
  }];
  list<int> llvmArgIndices = [0, 1, 2, -1, -1, -1, -1, -1, -1];
}

/// Create a call to Masked Gather intrinsic.
def LLVM_masked_gather
    : LLVM_OneResultIntrOp<"masked.gather", /*overloadedResults=*/[],
      /*overloadedOperands=*/[], /*traits=*/[],
      /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1> {
  dag args = (ins LLVM_VectorOf<LLVM_AnyPointer>:$ptrs,
                  LLVM_VectorOf<I1>:$mask, Variadic<LLVM_AnyVector>:$pass_thru,
                  OptionalAttr<I64Attr>:$alignment);
  let arguments = !con(args, baseArgs);
  let results = (outs LLVM_AnyVector:$res);
  let builders = [
    LLVM_OneResultOpBuilder,
    OpBuilder<(ins "Type":$res, "Value":$ptrs, "Value":$mask,
                   "ValueRange":$pass_thru, "uint64_t":$alignment), [{
      build($_builder, $_state, res, ptrs, mask, pass_thru,
            $_builder.getI64IntegerAttr(alignment),
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
    }]>
  ];
  let assemblyFormat =
    "`(` operands `)` (`,` `alignment` `(` $alignment^ `)`)? prop-dict attr-dict `:` "
    "functional-type(operands, results)";

  string llvmBuilder = [{
    // An absent alignment attribute means the ABI alignment of the type, which
    // LLVM spells as an absent align parameter attribute. The IRBuilder helper
    // always attaches one, so remove it again in that case.
    llvm::Align alignment =
        $alignment ? llvm::Align(*$alignment) : llvm::Align(1);
    auto *inst = $pass_thru.empty() ? builder.CreateMaskedGather(
        $_resultType, $ptrs, alignment, $mask) :
      builder.CreateMaskedGather(
        $_resultType, $ptrs, alignment, $mask, $pass_thru[0]);
    if (!$alignment)
      inst->removeParamAttr(0, llvm::Attribute::Alignment);
    $res = inst;
  }] # setAccessGroupsMetadataCode
     # setAliasAnalysisMetadataCode;
  string mlirBuilder = [{
    auto *intrinInst = dyn_cast<llvm::IntrinsicInst>(inst);
    llvm::MaybeAlign alignment = intrinInst->getParamAlign(0);
    $res = LLVM::masked_gather::create($_builder, $_location,
      $_resultType, $ptrs, $mask, $pass_thru,
      alignment ? $_builder.getI64IntegerAttr(alignment->value())
                : ::mlir::IntegerAttr(),
      /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
      /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
  }];
  list<int> llvmArgIndices = [0, 1, 2, -1, -1, -1, -1, -1];

  let hasVerifier = 1;
}

/// Create a call to Masked Scatter intrinsic.
def LLVM_masked_scatter
    : LLVM_ZeroResultIntrOp<"masked.scatter", /*overloadedOperands=*/[],
      /*traits=*/[], /*requiresAccessGroup=*/1, /*requiresAliasAnalysis=*/1> {
  dag args = (ins LLVM_AnyVector:$value,
                  LLVM_VectorOf<LLVM_AnyPointer>:$ptrs,
                  LLVM_VectorOf<I1>:$mask, OptionalAttr<I64Attr>:$alignment);
  let arguments = !con(args, baseArgs);
  let builders = [
    LLVM_VoidResultTypeOpBuilder, LLVM_ZeroResultOpBuilder,
    OpBuilder<(ins "Value":$value, "Value":$ptrs, "Value":$mask,
                   "uint64_t":$alignment), [{
      build($_builder, $_state, value, ptrs, mask,
            $_builder.getI64IntegerAttr(alignment),
            /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
            /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
    }]>
  ];
  let assemblyFormat = "`(` $value `,` $ptrs `,` $mask `)` "
    "(`,` `alignment` `(` $alignment^ `)`)? prop-dict attr-dict `:` "
    "type($value) `,` type($mask) `into` type($ptrs)";

  string llvmBuilder = [{
    // An absent alignment attribute means the ABI alignment of the type, which
    // LLVM spells as an absent align parameter attribute. The IRBuilder helper
    // always attaches one, so remove it again in that case.
    llvm::Align alignment =
        $alignment ? llvm::Align(*$alignment) : llvm::Align(1);
    auto *inst = builder.CreateMaskedScatter($value, $ptrs, alignment, $mask);
    if (!$alignment)
      inst->removeParamAttr(1, llvm::Attribute::Alignment);
  }] # setAccessGroupsMetadataCode
     # setAliasAnalysisMetadataCode;
  string mlirBuilder = [{
    auto *intrinInst = dyn_cast<llvm::IntrinsicInst>(inst);
    llvm::MaybeAlign alignment = intrinInst->getParamAlign(1);
    $_op = LLVM::masked_scatter::create($_builder, $_location,
      $value, $ptrs, $mask,
      alignment ? $_builder.getI64IntegerAttr(alignment->value())
                : ::mlir::IntegerAttr(),
      /*access_groups=*/nullptr, /*alias_scopes=*/nullptr,
      /*noalias_scopes=*/nullptr, /*tbaa=*/nullptr);
  }];
  list<int> llvmArgIndices = [0, 1, 2, -1, -1, -1, -1, -1];

  let hasVerifier = 1;
}

/// Create a call to Masked Expand Load intrinsic.
def LLVM_masked_expandload
  : LLVM_OneResultIntrOp<"masked.expandload", [0], [0],
  /*traits=*/[], /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
  /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/1,
  /*immArgPositions=*/[], /*immArgAttrNames=*/[]> {
  dag args = (ins LLVM_AnyPointer:$ptr,
                       LLVM_VectorOf<I1>:$mask,
                       LLVM_AnyVector:$passthru);

  let arguments = !con(args, baseArgs);

  let builders = [
    OpBuilder<(ins "TypeRange":$resTy, "Value":$ptr, "Value":$mask, "Value":$passthru, CArg<"uint64_t", "1">:$align)>
  ];
}

/// Create a call to Masked Compress Store intrinsic.
def LLVM_masked_compressstore
    : LLVM_ZeroResultIntrOp<"masked.compressstore", [0, 1],
  /*traits=*/[], /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
  /*requiresArgAndResultAttrs=*/1, /*requiresOpBundles=*/0,
  /*immArgPositions=*/[], /*immArgAttrNames=*/[]> {
  dag args = (ins LLVM_AnyVector:$value,
                       LLVM_AnyPointer:$ptr,
                       LLVM_VectorOf<I1>:$mask);

  let arguments = !con(args, baseArgs);

  let builders = [
    OpBuilder<(ins "Value":$value, "Value":$ptr, "Value":$mask, CArg<"uint64_t", "1">:$align)>
  ];
}
} // let partition = LLVM_VectorIntrinsicPartition

//
// Annotate intrinsics.
//

let partition = LLVM_GeneralIntrinsicPartition in {
def LLVM_VarAnnotation
    : LLVM_ZeroResultIntrOp<"var.annotation", [0, 1],
        [AllTypesMatch<["annotation", "fileName", "attr"]>]> {
  let arguments = (ins LLVM_AnyPointer:$val,
                       LLVM_AnyPointer:$annotation,
                       LLVM_AnyPointer:$fileName,
                       I32:$line,
                       LLVM_AnyPointer:$attr);
}

def LLVM_PtrAnnotation
    : LLVM_OneResultIntrOp<"ptr.annotation", [0], [2],
        [AllTypesMatch<["res", "ptr"]>,
         AllTypesMatch<["annotation", "fileName", "attr"]>]> {
  let arguments = (ins LLVM_AnyPointer:$ptr,
                       LLVM_AnyPointer:$annotation,
                       LLVM_AnyPointer:$fileName,
                       I32:$line,
                       LLVM_AnyPointer:$attr);
  let results = (outs LLVM_AnyPointer:$res);
}

def LLVM_Annotation
    : LLVM_OneResultIntrOp<"annotation", [0], [2],
        [AllTypesMatch<["res", "integer"]>,
         AllTypesMatch<["annotation", "fileName"]>]> {
  let arguments = (ins AnySignlessInteger:$integer,
                       LLVM_AnyPointer:$annotation,
                       LLVM_AnyPointer:$fileName,
                       I32:$line);
  let results = (outs AnySignlessInteger:$res);
}

//
// Trap intrinsics.
//

def LLVM_Trap : LLVM_ZeroResultIntrOp<"trap"> {
  let assemblyFormat = "attr-dict";
}

def LLVM_DebugTrap : LLVM_ZeroResultIntrOp<"debugtrap"> {
  let assemblyFormat = "attr-dict";
}

def LLVM_UBSanTrap : LLVM_ZeroResultIntrOp<"ubsantrap",
  /*overloadedOperands=*/[], /*traits=*/[],
  /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
  /*requiresArgAndResultAttrs=*/0, /*requiresOpBundles=*/0,
  /*immArgPositions=*/[0], /*immArgAttrNames=*/["failureKind"]> {
  let arguments = (ins I8Attr:$failureKind);

  let assemblyFormat = "`failureKind` `=` $failureKind attr-dict";
}
} // let partition = LLVM_GeneralIntrinsicPartition

//
// Vector intrinsics.
//

/// Create a call to vscale intrinsic.
def LLVM_vscale : LLVM_IntrOp<"vscale", [0], [], [], 1> {
  let partition = LLVM_GeneralIntrinsicPartition;
}

let partition = LLVM_VectorIntrinsicPartition in {
/// Create a call to stepvector intrinsic.
def LLVM_StepVectorOp
    : LLVM_IntrOp<"stepvector", [0], [], [Pure], 1> {
  let arguments = (ins);
  let results = (outs LLVM_VectorOf<AnySignlessInteger>:$res);
  let assemblyFormat = "attr-dict `:` type($res)";
}

/// Create a call to vector.insert intrinsic
def LLVM_vector_insert
    : LLVM_OneResultIntrOp<"vector.insert",
                  /*overloadedResults=*/[0], /*overloadedOperands=*/[1],
                  /*traits=*/[Pure, AllTypesMatch<["dstvec", "res"]>,
                  PredOpTrait<"vectors are not bigger than 2^17 bits.", And<[
                    CPred<"getSrcVectorBitWidth() <= 131072">,
                    CPred<"getDstVectorBitWidth() <= 131072">
                  ]>>,
                  PredOpTrait<"it is not inserting scalable into fixed-length vectors.",
                    CPred<"!isScalableVectorType($srcvec.getType()) || "
                          "isScalableVectorType($dstvec.getType())">>],
                  /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
                  /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
                  /*immArgPositions=*/[2], /*immArgAttrNames=*/["pos"]> {
  let arguments = (ins LLVM_AnyVector:$dstvec, LLVM_AnyVector:$srcvec,
                       I64Attr:$pos);
  let results = (outs LLVM_AnyVector:$res);
  let assemblyFormat = "$srcvec `,` $dstvec `[` $pos `]` attr-dict `:` "
    "type($srcvec) `into` type($res)";
  let extraClassDeclaration = [{
    /// Returns the vector bit width. For scalable vectors, the dimension is the
    /// known minimum element count. Returns the maximum uint64_t on overflow.
    uint64_t getVectorBitWidth(Type vector) {
      auto vectorType = ::llvm::cast<VectorType>(vector);
      uint64_t minNumElements = vectorType.getDimSize(0);
      uint64_t elementBitWidth =
          vectorType.getElementType().getIntOrFloatBitWidth();
      if (minNumElements >
          std::numeric_limits<uint64_t>::max() / elementBitWidth)
        return std::numeric_limits<uint64_t>::max();
      return minNumElements * elementBitWidth;
    }
    uint64_t getSrcVectorBitWidth() {
      return getVectorBitWidth(getSrcvec().getType());
    }
    uint64_t getDstVectorBitWidth() {
      return getVectorBitWidth(getDstvec().getType());
    }
  }];
}

/// Create a call to vector.extract intrinsic
def LLVM_vector_extract
    : LLVM_OneResultIntrOp<"vector.extract",
                 /*overloadedResults=*/[0], /*overloadedOperands=*/[0],
                 /*traits=*/[Pure,
                  PredOpTrait<"vectors are not bigger than 2^17 bits.", And<[
                    CPred<"getSrcVectorBitWidth() <= 131072">,
                    CPred<"getResVectorBitWidth() <= 131072">
                  ]>>,
                  PredOpTrait<"it is not extracting scalable from fixed-length vectors.",
                    CPred<"!isScalableVectorType($res.getType()) || "
                          "isScalableVectorType($srcvec.getType())">>],
                  /*requiresAccessGroup=*/0, /*requiresAliasAnalysis=*/0,
                  /*requiresFastmath=*/0, /*requiresArgAndResultAttrs=*/0,
                  /*immArgPositions=*/[1], /*immArgAttrNames=*/["pos"]> {
  let arguments = (ins LLVM_AnyVector:$srcvec, I64Attr:$pos);
  let results = (outs LLVM_AnyVector:$res);
  let assemblyFormat = "$srcvec `[` $pos `]` attr-dict `:` "
    "type($res) `from` type($srcvec)";
  let extraClassDeclaration = [{
    /// Returns the vector bit width. For scalable vectors, the dimension is the
    /// known minimum element count. Returns the maximum uint64_t on overflow.
    uint64_t getVectorBitWidth(Type vector) {
      auto vectorType = ::llvm::cast<VectorType>(vector);
      uint64_t minNumElements = vectorType.getDimSize(0);
      uint64_t elementBitWidth =
          vectorType.getElementType().getIntOrFloatBitWidth();
      if (minNumElements >
          std::numeric_limits<uint64_t>::max() / elementBitWidth)
        return std::numeric_limits<uint64_t>::max();
      return minNumElements * elementBitWidth;
    }
    uint64_t getSrcVectorBitWidth() {
      return getVectorBitWidth(getSrcvec().getType());
    }
    uint64_t getResVectorBitWidth() {
      return getVectorBitWidth(getRes().getType());
    }
  }];
}

/// Interleave2
def LLVM_vector_interleave2
    : LLVM_OneResultIntrOp<"vector.interleave2",
        /*overloadedResults=*/[0], /*overloadedOperands=*/[],
        /*traits=*/[
          Pure, AllTypesMatch<["vec1", "vec2"]>,
          PredOpTrait<
            "result has twice as many elements as 'vec1'",
            And<[CPred<"getVectorNumElements($res.getType()) == "
                       "getVectorNumElements($vec1.getType()) * 2">,
                 CPred<"::llvm::cast<VectorType>($vec1.getType()).getElementType() == "
                       "::llvm::cast<VectorType>($res.getType()).getElementType()">]>>,
        ]>,
        Arguments<(ins LLVM_AnyVector:$vec1, LLVM_AnyVector:$vec2)>;

/// Deinterleave2
def LLVM_vector_deinterleave2
    : LLVM_OneResultIntrOp<"vector.deinterleave2",
        /*overloadedResults=*/[], /*overloadedOperands=*/[0],
        /*traits=*/[Pure]>,
        Arguments<(ins LLVM_AnyVector:$vec)>;

/// Repeat
def LLVM_vector_repeat
    : LLVM_OneResultIntrOp<"vector.repeat",
        /*overloadedResults=*/[0], /*overloadedOperands=*/[0],
        /*traits=*/[Pure]>,
        Arguments<(ins LLVM_AnyVector:$vec)> {
  let assemblyFormat = "`(` operands `)` attr-dict `:` "
                       "functional-type(operands, results)";
}
} // let partition = LLVM_VectorIntrinsicPartition

//
// LLVM Vector Predication operations.
//

let partition = LLVM_VPIntrinsicPartition in {
class LLVM_VPBinaryBase<string mnem, Type element>
    : LLVM_OneResultIntrOp<"vp." # mnem, [0], [], [Pure]>,
      Arguments<(ins LLVM_VectorOf<element>:$lhs, LLVM_VectorOf<element>:$rhs,
                     LLVM_VectorOf<I1>:$mask, I32:$evl)>;

class LLVM_VPBinaryI<string mnem> : LLVM_VPBinaryBase<mnem, AnySignlessInteger>;

class LLVM_VPReductionBase<string mnem, Type element>
    : LLVM_OneResultIntrOp<"vp.reduce." # mnem, [], [1], [Pure]>,
      Arguments<(ins element:$satrt_value, LLVM_VectorOf<element>:$val,
                     LLVM_VectorOf<I1>:$mask, I32:$evl)>;

class LLVM_VPReductionI<string mnem> : LLVM_VPReductionBase<mnem, AnySignlessInteger>;

class LLVM_VPReductionF<string mnem> : LLVM_VPReductionBase<mnem, AnyFloat>;

class LLVM_VPSelectBase<string mnem>
    : LLVM_OneResultIntrOp<"vp." # mnem, [], [1], [Pure]>,
      Arguments<(ins LLVM_VectorOf<I1>:$cond, LLVM_AnyVector:$true_val,
                     LLVM_AnyVector:$false_val, I32:$evl)>;

// Integer Binary
def LLVM_VPSDivOp : LLVM_VPBinaryI<"sdiv">;
def LLVM_VPUDivOp : LLVM_VPBinaryI<"udiv">;
def LLVM_VPSRemOp : LLVM_VPBinaryI<"srem">;
def LLVM_VPURemOp : LLVM_VPBinaryI<"urem">;

// Integer Reduction
def LLVM_VPReduceAddOp  : LLVM_VPReductionI<"add">;
def LLVM_VPReduceMulOp  : LLVM_VPReductionI<"mul">;
def LLVM_VPReduceAndOp  : LLVM_VPReductionI<"and">;
def LLVM_VPReduceOrOp   : LLVM_VPReductionI<"or">;
def LLVM_VPReduceXorOp  : LLVM_VPReductionI<"xor">;
def LLVM_VPReduceSMaxOp : LLVM_VPReductionI<"smax">;
def LLVM_VPReduceSMinOp : LLVM_VPReductionI<"smin">;
def LLVM_VPReduceUMaxOp : LLVM_VPReductionI<"umax">;
def LLVM_VPReduceUMinOp : LLVM_VPReductionI<"umin">;

// Float Reduction
def LLVM_VPReduceFAddOp : LLVM_VPReductionF<"fadd">;
def LLVM_VPReduceFMulOp : LLVM_VPReductionF<"fmul">;
def LLVM_VPReduceFMaxOp : LLVM_VPReductionF<"fmax">;
def LLVM_VPReduceFMinOp : LLVM_VPReductionF<"fmin">;
def LLVM_VPReduceFMaximumOp : LLVM_VPReductionF<"fmaximum">;
def LLVM_VPReduceFMinimumOp : LLVM_VPReductionF<"fminimum">;

def LLVM_VPMergeMinOp  : LLVM_VPSelectBase<"merge">;

// Load/store
def LLVM_VPLoadOp
    : LLVM_OneResultIntrOp<"vp.load", [0], [0], []>,
      Arguments<(ins LLVM_AnyPointer:$ptr,
                     LLVM_VectorOf<I1>:$mask, I32:$evl)>;

def LLVM_VPStoreOp
    : LLVM_ZeroResultIntrOp<"vp.store", [0, 1], []>,
      Arguments<(ins LLVM_AnyVector:$val,
                     LLVM_AnyPointer:$ptr,
                     LLVM_VectorOf<I1>:$mask, I32:$evl)>;

// Strided load/store
def LLVM_VPStridedLoadOp
    : LLVM_OneResultIntrOp<"experimental.vp.strided.load", [0], [0, 1], []>,
      Arguments<(ins LLVM_AnyPointer:$ptr, AnySignlessInteger:$stride,
                     LLVM_VectorOf<I1>:$mask, I32:$evl)>;

def LLVM_VPStridedStoreOp
    : LLVM_ZeroResultIntrOp<"experimental.vp.strided.store",[0, 1, 2], []>,
      Arguments<(ins LLVM_AnyVector:$val, LLVM_AnyPointer:$ptr,
                     AnySignlessInteger:$stride, LLVM_VectorOf<I1>:$mask, I32:$evl)>;
} // let partition = LLVM_VPIntrinsicPartition

#endif // LLVM_INTRINSIC_OP
