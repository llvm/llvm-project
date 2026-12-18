// RUN: mlir-tblgen -gen-op-decls -I %S/../../include %s | FileCheck %s --check-prefix=DECL
// RUN: mlir-tblgen -gen-op-defs -I %S/../../include %s | FileCheck %s --check-prefix=DEF
// RUN: mlir-tblgen -gen-op-doc -I %S/../../include %s | FileCheck %s --check-prefix=DOC
// RUN: mlir-tblgen -gen-op-doc -allow-hugo-specific-features -I %S/../../include %s | FileCheck %s --check-prefix=HUGO

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/OpRules.td"

def Test_Dialect : Dialect {
  let name = "test";
  let cppNamespace = "foobar";
}
class NS_Op<string mnemonic, list<Trait> traits = []> :
    Op<Test_Dialect, mnemonic, traits>;

def RndNone : I32EnumAttrCase<"NONE", 0, "none">;
def RndRN : I32EnumAttrCase<"RN", 1, "rn">;
def RndRZ : I32EnumAttrCase<"RZ", 2, "rz">;
def RndRS : I32EnumAttrCase<"RS", 3, "rs">;
def Rnd : I32EnumAttr<"Rnd", "rounding mode", [RndNone, RndRN, RndRZ, RndRS]> {
  let genSpecializedAttr = 0;
  let cppNamespace = "::foobar";
}
def RndAttr : EnumAttr<Test_Dialect, Rnd, "rnd">;

def ParamsAttr : AttrDef<Test_Dialect, "Params"> {
  let mnemonic = "params";
  let hasCustomAssemblyFormat = 1;
  let parameters = (ins "int":$width);
}

def ArithOp : NS_Op<"arith"> {
  let arguments = (ins
    DefaultValuedAttr<RndAttr, "Rnd::NONE">:$rnd,
    DefaultValuedAttr<BoolAttr, "false">:$ftz,
    UnitAttr:$relu,
    OptionalAttr<I32Attr>:$width,
    Optional<I32>:$seed
  );
  let results = (outs AnyType:$res);
  let rules = [
    Require<Neg<AttrOf<"rnd", ["none"]>>, "rounding mode must be specified">,
    When<HasType<"res", [F16, BF16]>, AttrOf<"rnd", ["rn", "rz"]>>,
    When<IsSet<"relu">, And<[HasType<"res", [F16]>, Neg<IsSet<"ftz">>]>>,
    When<AttrOf<"rnd", ["rs"]>, IsSet<"seed">>,
    When<IsSet<"width">, AttrOf<"width", ["8", "16", "32"]>>,
    When<AttrOf<"rnd", ["rz"]>,
         Or<[IsSet<"relu">, And<[IsSet<"ftz">, IsSet<"seed">]>]>>,
  ];
}

// DEF-LABEL: ::llvm::LogicalResult ArithOp::verifyInvariantsImpl() {
// DEF:      if (getRnd() == ::foobar::Rnd::NONE)
// DEF-NEXT:   return emitOpError("rounding mode must be specified");
// DEF-NEXT: if ((((getRes().getType().isF16())) || ((::llvm::isa<::mlir::BFloat16Type>(getRes().getType())))) && !((getRnd() == ::foobar::Rnd::RN || getRnd() == ::foobar::Rnd::RZ)))
// DEF-NEXT:   return emitOpError("'rnd' must be rn or rz when the type of 'res' is 16-bit float or bfloat16 type, but got ") << "'rnd' = " << ::foobar::stringifyRnd(getRnd());
// Each conjunct of a requirement is checked separately.
// DEF-NEXT: if (getRelu() && !(((getRes().getType().isF16()))))
// DEF-NEXT:   return emitOpError("the type of 'res' must be 16-bit float when 'relu' is set, but got ") << "'res' of type " << getRes().getType();
// DEF-NEXT: if (getRelu() && getFtz())
// DEF-NEXT:   return emitOpError("'ftz' must not be set when 'relu' is set");
// DEF-NEXT: if (getRnd() == ::foobar::Rnd::RS && !(static_cast<bool>(getSeed())))
// DEF-NEXT:   return emitOpError("'seed' must be present when 'rnd' is rs");
// DEF-NEXT: if (static_cast<bool>(getWidthAttr()) && !((getWidthAttr() && (static_cast<int64_t>((*getWidth())) == 8 || static_cast<int64_t>((*getWidth())) == 16 || static_cast<int64_t>((*getWidth())) == 32))))
// DEF-NEXT:   return emitOpError("'width' must be 8, 16, or 32 when 'width' is present");
// DEF-NEXT: if (getRnd() == ::foobar::Rnd::RZ && !((getRelu() || (getFtz() && static_cast<bool>(getSeed())))))
// DEF-NEXT:   return emitOpError("'relu' must be set or ('ftz' must be set and 'seed' must be present) when 'rnd' is rz");
// DEF-NEXT: return ::mlir::success();

// DOC-LABEL: ### `test.arith`
// DOC:      <details><summary>Verification rules (6)</summary>
// DOC-EMPTY:
// DOC-NEXT: - `rnd` must not be none.
// DOC-NEXT: - `rnd` must be rn or rz when the type of `res` is 16-bit float or bfloat16 type.
// DOC-NEXT: - The type of `res` must be 16-bit float and `ftz` must not be set when `relu` is set.
// DOC-NEXT: - `seed` must be present when `rnd` is rs.
// DOC-NEXT: - `width` must be 8, 16, or 32 when `width` is present.
// DOC-NEXT: - `relu` must be set or (`ftz` must be set and `seed` must be present) when `rnd` is rz.
// DOC-EMPTY:
// DOC-NEXT: </details>

// HUGO-LABEL: ### `test.arith`
// HUGO:      <details><summary>Verification rules (6)</summary>
// HUGO-NEXT: {{.*}}% markdown %{{.*}}
// HUGO-NEXT: - `rnd` must not be none.
// HUGO:      - `relu` must be set or (`ftz` must be set and `seed` must be present) when `rnd` is rz.
// HUGO-EMPTY:
// HUGO-NEXT: {{.*}}% /markdown %{{.*}}
// HUGO-NEXT: </details>

def SliceOp : NS_Op<"slice"> {
  let arguments = (ins Variadic<Index>:$offsets, TypeAttr:$elem,
                       DenseI64ArrayAttr:$dims, ParamsAttr:$params);
  let rules = [
    Require<SizeInRange<"offsets", 1, 3>>,
    Require<SizeInRange<"dims", 2, 2>>,
    Require<HasType<"elem", [F16, F32]>>,
    Require<AttrOf<"params.width", ["1", "2", "4"]>>,
  ];
}

// DEF-LABEL: ::llvm::LogicalResult SliceOp::verifyInvariantsImpl() {
// DEF:      if (!((static_cast<int64_t>(getOffsets().size()) >= 1 && static_cast<int64_t>(getOffsets().size()) <= 3)))
// DEF-NEXT:   return emitOpError("the size of 'offsets' must be between 1 and 3, but got ") << "'offsets' with " << static_cast<int64_t>(getOffsets().size()) << " elements";
// DEF-NEXT: if (!(static_cast<int64_t>(getDimsAttr().size()) == 2))
// DEF-NEXT:   return emitOpError("the size of 'dims' must be 2, but got ") << "'dims' with " << static_cast<int64_t>(getDimsAttr().size()) << " elements";
// DEF-NEXT: if (!((((getElem().isF16())) || ((getElem().isF32())))))
// DEF-NEXT:   return emitOpError("'elem' must be 16-bit float or 32-bit float, but got ") << "'elem' = " << getElem();
// DEF-NEXT: if (!((static_cast<int64_t>(getParamsAttr().getWidth()) == 1 || static_cast<int64_t>(getParamsAttr().getWidth()) == 2 || static_cast<int64_t>(getParamsAttr().getWidth()) == 4)))
// DEF-NEXT:   return emitOpError("'params.width' must be 1, 2, or 4, but got ") << "'params.width' = " << getParamsAttr().getWidth();
// DEF-NEXT: return ::mlir::success();

def BoundsOrdered : RuleLeaf<"$lowerBound <= $upperBound",
    "`lowerBound` is at most `upperBound`",
    "expected `lowerBound` ({{$lowerBound}}) to be at most `upperBound` "
    "({{$upperBound}})">;
def DimsSorted : RuleLeaf<"::llvm::is_sorted($dims)", "`dims` is sorted">;

def TileOp : NS_Op<"tile"> {
  let arguments = (ins I64Attr:$lowerBound, I64Attr:$upperBound,
                       UnitAttr:$vectorize, DenseI64ArrayAttr:$dims);
  let rules = [
    When<IsSet<"vectorize">, BoundsOrdered>,
    When<Neg<DimsSorted>, Neg<IsSet<"vectorize">>>,
    Require<Or<[IsSet<"vectorize">, DimsSorted]>>,
  ];
}

// DEF-LABEL: ::llvm::LogicalResult TileOp::verifyInvariantsImpl() {
// DEF:      if (getVectorize() && !((getLowerBound() <= getUpperBound())))
// DEF-NEXT:   return emitOpError("expected 'lowerBound' (") << getLowerBound() << ") to be at most 'upperBound' (" << getUpperBound() << ") when 'vectorize' is set";
// DEF-NEXT: if (!((::llvm::is_sorted(getDims()))) && getVectorize())
// DEF-NEXT:   return emitOpError("'vectorize' must not be set when not ('dims' is sorted)");
// DEF-NEXT: if (!((getVectorize() || (::llvm::is_sorted(getDims())))))
// DEF-NEXT:   return emitOpError("failed to verify that 'vectorize' is set or 'dims' is sorted");
// DEF-NEXT: return ::mlir::success();

// DOC-LABEL: ### `test.tile`
// DOC:      <details><summary>Verification rules (3)</summary>
// DOC-EMPTY:
// DOC-NEXT: - `lowerBound` is at most `upperBound` when `vectorize` is set.
// DOC-NEXT: - `vectorize` must not be set when not (`dims` is sorted).
// DOC-NEXT: - `vectorize` is set or `dims` is sorted.
// DOC-EMPTY:
// DOC-NEXT: </details>

def BodyMatchesResults : RuleLeaf<
    "$body.front().getTerminator()->getNumOperands() == $_op.getNumResults()",
    "the terminator yields one value per result"> {
  let verifyMethodName = "verifyBodyRules";
}
class DeviceLimit<code pred, string desc, string msg = "">
    : RuleLeaf<pred, desc, msg> {
  let verifyMethodName = "verifyDeviceLimits";
  let verifyMethodArgs = (ins "uint64_t":$maxSharedMemory,
                              "uint64_t":$maxAlignment);
}
def FitsSharedMemory : DeviceLimit<"$size <= $maxSharedMemory",
    "`size` fits in shared memory",
    "requested {{$size}} bytes of shared memory, but the device has "
    "{{$maxSharedMemory}}">;
def AlignmentSupported : DeviceLimit<"$alignment <= $maxAlignment",
    "`alignment` is supported by the device">;

def WorkgroupOp : NS_Op<"workgroup"> {
  let arguments = (ins I64Attr:$size, I64Attr:$alignment, UnitAttr:$fast);
  let results = (outs Variadic<AnyType>:$res);
  let regions = (region AnyRegion:$body);
  let rules = [
    Require<AttrOf<"alignment", ["1", "2", "4", "8", "16"]>>,
    Require<BodyMatchesResults>,
    Require<FitsSharedMemory>,
    When<IsSet<"fast">, AlignmentSupported,
         "fast allocations need an alignment of at most {{$maxAlignment}}">,
  ];
}

// DECL-LABEL: class WorkgroupOp :
// DECL:      ::llvm::LogicalResult verifyBodyRules();
// DECL-NEXT: ::llvm::LogicalResult verifyDeviceLimits(uint64_t maxSharedMemory, uint64_t maxAlignment);

// Rules that use deferred leaves are not checked in verifyInvariantsImpl.
// DEF-LABEL: ::llvm::LogicalResult WorkgroupOp::verifyInvariantsImpl() {
// DEF:      if (!((static_cast<int64_t>(getAlignment()) == 1 || static_cast<int64_t>(getAlignment()) == 2 || static_cast<int64_t>(getAlignment()) == 4 || static_cast<int64_t>(getAlignment()) == 8 || static_cast<int64_t>(getAlignment()) == 16)))
// DEF-NEXT:   return emitOpError("'alignment' must be 1, 2, 4, 8, or 16, but got ") << "'alignment' = " << getAlignment();
// DEF-NOT:  maxSharedMemory
// DEF:      return ::mlir::success();

// DEF-LABEL: ::llvm::LogicalResult WorkgroupOp::verifyBodyRules() {
// DEF-NEXT:   if (!((getBody().front().getTerminator()->getNumOperands() == (*this->getOperation()).getNumResults())))
// DEF-NEXT:     return emitOpError("failed to verify that the terminator yields one value per result");
// DEF-NEXT:   return ::mlir::success();
// DEF-NEXT: }

// DEF-LABEL: ::llvm::LogicalResult WorkgroupOp::verifyDeviceLimits(uint64_t maxSharedMemory, uint64_t maxAlignment) {
// DEF-NEXT:   if (!((getSize() <= maxSharedMemory)))
// DEF-NEXT:     return emitOpError("requested ") << getSize() << " bytes of shared memory, but the device has " << maxSharedMemory;
// DEF-NEXT:   if (getFast() && !((getAlignment() <= maxAlignment)))
// DEF-NEXT:     return emitOpError("fast allocations need an alignment of at most ") << maxAlignment;
// DEF-NEXT:   return ::mlir::success();
// DEF-NEXT: }
