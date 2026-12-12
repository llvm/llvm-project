//===- X86LutGatherToPermute.cpp - Fold LUT gathers to permutes -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DAG combine for ISD::MGATHER: rewrite a masked gather from a small
// compile-time global LUT as a variable permute (ISD::VECTOR_SHUFFLE_VAR,
// lowered to VPERMD / VPERMPS / VPERMILPS / VPERMQ / ...).
//
//   gather lane i:  mask[i] ? LUT[idx[i]] : passthru[i]
//   permute:        select(mask, permute(pad(LUT), idx), passthru)
//
// Called from combineGatherScatter. Matches a compile-time global LUT base
// and rewrites Index*Scale into a permute index.
//
// Fold when the variable permute is expected to beat gather: v4x32/v2x64
// with AVX, v8x32 with AVX2, v16x32 and v4/v8 x64 with AVX512. X86 has no
// MGATHER for i8/i16. The table must not be wider than the gather VF.
//
//===----------------------------------------------------------------------===//

#include "X86ISelLowering.h"
#include "X86Subtarget.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/KnownBits.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

namespace llvm {

static cl::opt<bool> EnableLutGatherPermuteISel(
    "x86-enable-lut-gather-permute-isel", cl::init(true), cl::Hidden,
    cl::desc("Enable folding small LUT masked gathers to VPERMV in ISel"));

static std::optional<uint64_t> getConstantScale(SDValue Scale) {
  ConstantSDNode *C = isConstOrConstSplat(Scale);
  if (!C)
    return std::nullopt;
  const APInt &V = C->getAPIntValue();
  if (V.getActiveBits() > 64)
    return std::nullopt;
  return V.getZExtValue();
}

static bool constantToLutSDValue(Constant *Elt, MVT EltVT, SelectionDAG &DAG,
                                 const SDLoc &DL, SDValue &Out) {
  if (!Elt || isa<UndefValue>(Elt))
    return false;
  if (auto *CI = dyn_cast<ConstantInt>(Elt)) {
    Out = DAG.getConstant(*CI, DL, EltVT);
    return true;
  }
  if (auto *CFP = dyn_cast<ConstantFP>(Elt)) {
    Out = DAG.getConstantFP(*CFP, DL, EltVT);
    return true;
  }
  if (Elt->isNullValue()) {
    if (EltVT.isFloatingPoint())
      Out = DAG.getConstantFP(APFloat::getZero(EltVT.getFltSemantics()), DL,
                              EltVT);
    else
      Out = DAG.getConstant(APInt(EltVT.getSizeInBits(), 0), DL, EltVT);
    return true;
  }
  return false;
}

static bool getConstantTableNumElements(const GlobalValue *GV, MVT EltVT,
                                        SelectionDAG &DAG, unsigned &NumElts) {
  const auto *GVar = dyn_cast<GlobalVariable>(GV);
  if (!GVar)
    return false;
  Type *EltTy = EVT(EltVT).getTypeForEVT(*DAG.getContext());
  Type *Ty = GVar->getValueType();
  if (auto *AT = dyn_cast<ArrayType>(Ty)) {
    if (AT->getElementType() != EltTy)
      return false;
    NumElts = AT->getNumElements();
    return NumElts != 0;
  }
  if (auto *FVT = dyn_cast<FixedVectorType>(Ty)) {
    if (FVT->getElementType() != EltTy)
      return false;
    NumElts = FVT->getNumElements();
    return NumElts != 0;
  }
  return false;
}

static bool getSmallConstantTable(const GlobalValue *GV, MVT EltVT,
                                  SelectionDAG &DAG, const SDLoc &DL,
                                  SmallVectorImpl<SDValue> &Out) {
  auto *GVar = dyn_cast<GlobalVariable>(GV);
  if (!GVar)
    return false;

  unsigned NumElts = 0;
  if (!getConstantTableNumElements(GV, EltVT, DAG, NumElts))
    return false;

  Type *EltTy = EVT(EltVT).getTypeForEVT(*DAG.getContext());
  const DataLayout &DLRef = DAG.getDataLayout();
  TypeSize EltAlloc = DLRef.getTypeAllocSize(EltTy);
  if (EltAlloc.isScalable() ||
      EltAlloc.getFixedValue() != EltVT.getStoreSize().getFixedValue())
    return false;
  uint64_t EltBytes = EltAlloc.getFixedValue();

  unsigned IndexBits = DLRef.getIndexTypeSizeInBits(GVar->getType());
  Out.clear();
  Out.reserve(NumElts);
  for (unsigned I = 0; I < NumElts; ++I) {
    APInt Offset(IndexBits, I * EltBytes);
    Constant *Elt = ConstantFoldLoadFromConstPtr(
        const_cast<GlobalVariable *>(GVar), EltTy, Offset, DLRef);
    SDValue Val;
    if (!constantToLutSDValue(Elt, EltVT, DAG, DL, Val))
      return false;
    Out.push_back(Val);
  }
  return !Out.empty();
}

// Recognize MGATHER base as a compile-time global LUT (+ element-aligned off).
// MGATHER: ptr[lane] = Base + Index[lane] * Scale.
static bool matchLutGatherBase(SDValue Base, uint64_t GatherEltBytes,
                               SelectionDAG &DAG, const GlobalValue *&GV,
                               uint64_t &TableElemOff) {
  TableElemOff = 0;
  int64_t BaseByteOff = 0;
  if (!DAG.getTargetLoweringInfo().isGAPlusOffset(Base.getNode(), GV,
                                                  BaseByteOff))
    return false;
  if (BaseByteOff < 0)
    return false;
  if (static_cast<uint64_t>(BaseByteOff) % GatherEltBytes != 0)
    return false;
  TableElemOff = static_cast<uint64_t>(BaseByteOff) / GatherEltBytes;
  return true;
}

static SDValue buildPaddedTableVector(ArrayRef<SDValue> Table, MVT VT,
                                      SelectionDAG &DAG, const SDLoc &DL) {
  unsigned VF = VT.getVectorNumElements();
  MVT EltVT = VT.getVectorElementType();
  SmallVector<SDValue, 16> Elts;
  Elts.reserve(VF);
  for (unsigned K = 0; K < VF; ++K) {
    if (K < Table.size())
      Elts.push_back(Table[K]);
    else if (EltVT.isFloatingPoint())
      Elts.push_back(DAG.getConstantFP(
          APFloat::getZero(EltVT.getFltSemantics()), DL, EltVT));
    else
      Elts.push_back(
          DAG.getConstant(APInt(EltVT.getSizeInBits(), 0), DL, EltVT));
  }
  return DAG.getBuildVector(VT, DL, Elts);
}

// Rewrite an index to the integer element type VECTOR_SHUFFLE_VAR expects.
// An MGATHER index is always a vector with the same lane count as the result.
static SDValue canonicalizeIndexVector(SDValue Idx, MVT VT, SelectionDAG &DAG,
                                       const SDLoc &DL, bool IndexSigned) {
  MVT IdxVT = VT.changeVectorElementTypeToInteger();

  if (Idx.getOpcode() == ISD::ANY_EXTEND)
    Idx = DAG.getNode(IndexSigned ? ISD::SIGN_EXTEND : ISD::ZERO_EXTEND, DL,
                      Idx.getValueType(), Idx.getOperand(0));
  else if (Idx.getOpcode() == ISD::ANY_EXTEND_VECTOR_INREG)
    Idx = DAG.getNode(IndexSigned ? ISD::SIGN_EXTEND_VECTOR_INREG
                                  : ISD::ZERO_EXTEND_VECTOR_INREG,
                      DL, Idx.getValueType(), Idx.getOperand(0));

  return IndexSigned ? DAG.getSExtOrTrunc(Idx, DL, IdxVT)
                     : DAG.getZExtOrTrunc(Idx, DL, IdxVT);
}

static bool gatherOffsetsAreElementAligned(SDValue Index, uint64_t Scale,
                                           uint64_t EltBytes, Align GatherAlign,
                                           Align GVAlign, SelectionDAG &DAG) {
  if (Scale % EltBytes == 0)
    return true;
  if (EltBytes % Scale != 0)
    return false;
  if (GatherAlign >= EltBytes && GVAlign >= EltBytes)
    return true;
  return DAG.computeKnownBits(Index).countMinTrailingZeros() >=
         Log2_64(EltBytes / Scale);
}

// True if mulIndexByConstant can scale an index of BitWidth bits by Mul.
// Checked before any node is created so a rejected fold leaves no dead nodes.
static bool isIndexMulLegal(uint64_t Mul, unsigned BitWidth) {
  if (Mul == 1)
    return true;
  if (isPowerOf2_64(Mul))
    return Log2_64(Mul) < BitWidth;
  return isUIntN(BitWidth, Mul);
}

// Requires isIndexMulLegal(Mul, IdxVT.getScalarSizeInBits()).
static SDValue mulIndexByConstant(SDValue Elem, uint64_t Mul, MVT IdxVT,
                                  SelectionDAG &DAG, const SDLoc &DL) {
  if (Mul == 1)
    return Elem;
  if (isPowerOf2_64(Mul))
    return DAG.getNode(ISD::SHL, DL, IdxVT, Elem,
                       DAG.getShiftAmountConstant(Log2_64(Mul), IdxVT, DL));
  return DAG.getNode(ISD::MUL, DL, IdxVT, Elem,
                     DAG.getConstant(Mul, DL, IdxVT));
}

// Element of the table that lane L reads: TableElemOff + (Index[L] * Scale) /
// EltBytes. The table is the whole global, so TableElemOff is added here.
static SDValue makePermuteIndexFromGatherIndex(
    SDValue Index, uint64_t Scale, uint64_t EltBytes, uint64_t TableElemOff,
    MVT VT, bool IsIndexSigned, Align GatherAlign, Align GVAlign,
    SelectionDAG &DAG, const SDLoc &DL) {
  if (EltBytes == 0)
    return SDValue();

  if (!gatherOffsetsAreElementAligned(Index, Scale, EltBytes, GatherAlign,
                                      GVAlign, DAG))
    return SDValue();

  // Validate every step before creating any node.
  MVT IdxVT = VT.changeVectorElementTypeToInteger();
  unsigned BitWidth = IdxVT.getScalarSizeInBits();
  uint64_t Mul = 0;
  bool NeedShift = false;
  unsigned ShiftAmt = 0;
  if (Scale % EltBytes == 0) {
    Mul = Scale / EltBytes;
  } else {
    if (!isPowerOf2_64(EltBytes))
      return SDValue();
    Mul = Scale;
    NeedShift = true;
    ShiftAmt = Log2_64(EltBytes);
    if (ShiftAmt >= BitWidth)
      return SDValue();
  }
  if (!isIndexMulLegal(Mul, BitWidth))
    return SDValue();

  SDValue Elem = canonicalizeIndexVector(Index, VT, DAG, DL, IsIndexSigned);
  Elem = mulIndexByConstant(Elem, Mul, IdxVT, DAG, DL);
  if (NeedShift)
    Elem = DAG.getNode(IsIndexSigned ? ISD::SRA : ISD::SRL, DL, IdxVT, Elem,
                       DAG.getShiftAmountConstant(ShiftAmt, IdxVT, DL));
  if (TableElemOff != 0)
    Elem = DAG.getNode(ISD::ADD, DL, IdxVT, Elem,
                       DAG.getConstant(TableElemOff, DL, IdxVT));
  return Elem;
}

static bool isLutGatherVectorType(MVT VT) {
  if (!VT.isVector() || VT.isScalableVector())
    return false;
  if (!VT.isInteger() && !VT.isFloatingPoint())
    return false;
  unsigned ScalarBits = VT.getScalarSizeInBits();
  // X86 only forms ISD::MGATHER for 32- and 64-bit elements.
  if (ScalarBits != 32 && ScalarBits != 64)
    return false;
  return true;
}

// True if LUT->permute is expected to beat gather. Only VF shapes that the X86
// VECTOR_SHUFFLE_VAR lowering handles with a single permute are accepted;
// oversize pre-legalize vectors are rejected.
static bool isLutGatherFoldableOnSubtarget(MVT VT,
                                           const X86Subtarget &Subtarget) {
  unsigned ScalarBits = VT.getScalarSizeInBits();
  unsigned NumElts = VT.getVectorNumElements();

  if (ScalarBits == 32) {
    if (NumElts == 4)
      return Subtarget.hasAVX();
    if (NumElts == 8)
      return Subtarget.hasAVX2();
    if (NumElts == 16)
      return Subtarget.hasAVX512();
    return false;
  }

  if (ScalarBits == 64) {
    if (NumElts == 2)
      return Subtarget.hasAVX();
    if (NumElts == 4 || NumElts == 8)
      return Subtarget.hasAVX512();
    return false;
  }

  return false;
}

// Convert the gather mask to a SELECT condition.
static SDValue normalizeGatherMaskForFold(SDValue Mask, const SDLoc &DL,
                                          SelectionDAG &DAG) {
  if (Mask.getScalarValueSizeInBits() == 1)
    return Mask;

  EVT MaskVT = Mask.getValueType();
  if (!MaskVT.isInteger())
    return SDValue();

  const TargetLowering &TLI = DAG.getTargetLoweringInfo();
  EVT BoolVT =
      TLI.getSetCCResultType(DAG.getDataLayout(), *DAG.getContext(), MaskVT);
  return DAG.getSetCC(DL, BoolVT, Mask, DAG.getConstant(0, DL, MaskVT),
                      ISD::SETLT);
}

static SDValue applyGatherMask(SDValue Value, SDValue SelectMask,
                               SDValue PassThru, const SDLoc &DL,
                               SelectionDAG &DAG) {
  if (ISD::isConstantSplatVectorAllOnes(SelectMask))
    return Value;
  return DAG.getSelect(DL, Value.getValueType(), SelectMask, Value, PassThru);
}

/// Fold a masked MGATHER from a small compile-time global LUT into a variable
/// permute. Every check that can reject the fold runs before the permute
/// index, padded table, and mask SETCC nodes are created; a rejection can only
/// leave behind uniqued table constants.
SDValue tryCombineLutGatherToPermute(SDNode *N, SelectionDAG &DAG,
                                     const X86Subtarget &Subtarget) {
  if (!EnableLutGatherPermuteISel)
    return SDValue();

  if (N->getOpcode() != ISD::MGATHER)
    return SDValue();

  auto *G = cast<MaskedGatherSDNode>(N);
  // Nontemporal gathers keep gather semantics; do not rewrite to permute.
  if (G->isNonTemporal())
    return SDValue();

  EVT RawVT = G->getValueType(0);
  if (!RawVT.isSimple() || !RawVT.isVector())
    return SDValue();
  MVT VT = RawVT.getSimpleVT();
  if (!isLutGatherVectorType(VT))
    return SDValue();
  if (!isLutGatherFoldableOnSubtarget(VT, Subtarget))
    return SDValue();
  const TargetLowering &TLI = DAG.getTargetLoweringInfo();
  if (!TLI.isTypeLegal(VT) ||
      !TLI.isOperationCustom(ISD::VECTOR_SHUFFLE_VAR, VT))
    return SDValue();

  if (G->getExtensionType() != ISD::NON_EXTLOAD)
    return SDValue();

  if (G->getMemoryVT().getScalarType() != VT.getVectorElementType())
    return SDValue();

  unsigned GatherLanes = VT.getVectorNumElements();
  uint64_t EltBytes = VT.getScalarSizeInBits() / 8;
  MVT EltVT = VT.getVectorElementType();

  auto ScaleVal = getConstantScale(G->getScale());
  if (!ScaleVal || *ScaleVal == 0)
    return SDValue();
  uint64_t Scale = *ScaleVal;

  const GlobalValue *GV = nullptr;
  uint64_t TableElemOff = 0;
  SDLoc DL(N);

  if (!matchLutGatherBase(G->getBasePtr(), EltBytes, DAG, GV, TableElemOff))
    return SDValue();

  if (G->getAddressSpace() != GV->getAddressSpace())
    return SDValue();

  unsigned TableNumElts = 0;
  if (!getConstantTableNumElements(GV, EltVT, DAG, TableNumElts))
    return SDValue();
  if (TableElemOff >= TableNumElts)
    return SDValue();
  if (TableNumElts > GatherLanes)
    return SDValue();

  SDValue Mask = G->getMask();
  // i1 is already a select mask; anything else must be integer (MSB test).
  if (Mask.getScalarValueSizeInBits() != 1 && !Mask.getValueType().isInteger())
    return SDValue();

  SmallVector<SDValue, 16> Table;
  if (!getSmallConstantTable(GV, EltVT, DAG, DL, Table))
    return SDValue();

  SDValue Index = G->getIndex();
  bool IsIndexSigned = G->isIndexSigned();
  Align GatherAlign = G->getAlign();
  Align GVAlign = GV->getPointerAlignment(DAG.getDataLayout());
  SDValue PermIdx = makePermuteIndexFromGatherIndex(
      Index, Scale, EltBytes, TableElemOff, VT, IsIndexSigned, GatherAlign,
      GVAlign, DAG, DL);
  if (!PermIdx)
    return SDValue();

  SDValue SelectMask = normalizeGatherMaskForFold(Mask, DL, DAG);
  if (!SelectMask)
    return SDValue();

  SDValue TableVec = buildPaddedTableVector(Table, VT, DAG, DL);
  SDValue Perm =
      DAG.getNode(ISD::VECTOR_SHUFFLE_VAR, DL, VT, TableVec, PermIdx);

  Perm = applyGatherMask(Perm, SelectMask, G->getPassThru(), DL, DAG);

  return DAG.getMergeValues({Perm, G->getChain()}, DL);
}

} // namespace llvm
