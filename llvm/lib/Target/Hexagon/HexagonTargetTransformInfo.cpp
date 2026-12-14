//===- HexagonTargetTransformInfo.cpp - Hexagon specific TTI pass ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
/// \file
/// This file implements a TargetTransformInfo analysis pass specific to the
/// Hexagon target machine. It uses the target's detailed information to provide
/// more precise answers to certain TTI queries, while letting the target
/// independent and default TTI implementations handle the rest.
///
//===----------------------------------------------------------------------===//

#include "HexagonTargetTransformInfo.h"
#include "HexagonSubtarget.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/ValueTypes.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/User.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Transforms/Utils/UnrollLoop.h"

using namespace llvm;

#define DEBUG_TYPE "hexagontti"

static cl::opt<bool> HexagonAutoHVX("hexagon-autohvx", cl::init(false),
    cl::Hidden, cl::desc("Enable loop vectorizer for HVX"));

cl::opt<bool> HexagonAllowScatterGatherHVX(
    "hexagon-allow-scatter-gather-hvx", cl::init(false), cl::Hidden,
    cl::desc("Allow auto-generation of HVX scatter-gather"));

static cl::opt<bool> EnableV68FloatAutoHVX(
    "force-hvx-float", cl::Hidden,
    cl::desc("Enable auto-vectorization of floatint point types on v68."));

static cl::opt<bool> EmitLookupTables("hexagon-emit-lookup-tables",
    cl::init(true), cl::Hidden,
    cl::desc("Control lookup table emission on Hexagon target"));

static cl::opt<bool> HexagonMaskedVMem("hexagon-masked-vmem", cl::init(true),
    cl::Hidden, cl::desc("Enable masked loads/stores for HVX"));

static cl::opt<bool> HexagonEnableMemmove(
    "hexagon-enable-memmove", cl::init(false), cl::Hidden,
    cl::desc("Always promote safe loop access to memmove"));

// Constant "cost factor" to make floating point operations more expensive
// in terms of vectorization cost. This isn't the best way, but it should
// do. Ultimately, the cost should use cycles.
static const unsigned FloatFactor = 4;

bool HexagonTTIImpl::useHVX() const {
  return ST.useHVXOps() && HexagonAutoHVX && !IsHMX;
}

bool HexagonTTIImpl::isHVXVectorType(Type *Ty) const {
  auto *VecTy = dyn_cast<VectorType>(Ty);
  if (!VecTy)
    return false;
  if (!ST.isTypeForHVX(VecTy))
    return false;
  if (ST.useHVXV69Ops() || !VecTy->getElementType()->isFloatingPointTy())
    return true;
  return ST.useHVXV68Ops() && EnableV68FloatAutoHVX;
}

bool HexagonTTIImpl::isScalarSIMDFloatVectorType(Type *Ty) const {
  auto *VecTy = dyn_cast<FixedVectorType>(Ty);
  return VecTy && ST.hasV83WithAudioOps() && VecTy->getNumElements() == 2 &&
         VecTy->getElementType()->isFloatTy() &&
         getTLI()->isTypeLegal(MVT::v2f32);
}

unsigned HexagonTTIImpl::getTypeNumElements(Type *Ty) const {
  if (auto *VTy = dyn_cast<FixedVectorType>(Ty))
    return VTy->getNumElements();
  assert((Ty->isIntegerTy() || Ty->isFloatingPointTy()) &&
         "Expecting scalar type");
  return 1;
}

// Partial unrolling is enabled only at -O3. Runtime unrolling is disabled.
void HexagonTTIImpl::getUnrollingPreferences(
    Loop *L, ScalarEvolution &SE, TTI::UnrollingPreferences &UP,
    OptimizationRemarkEmitter *ORE) const {
  if (OptLevel == CodeGenOptLevel::Aggressive) {
    UP.Runtime = false;
    UP.Partial = true;
  } else {
    UP.Threshold = 30;
    UP.Runtime = UP.Partial = false;
  }
}

void HexagonTTIImpl::getPeelingPreferences(Loop *L, ScalarEvolution &SE,
                                           TTI::PeelingPreferences &PP) const {
  if (OptLevel != CodeGenOptLevel::Aggressive)
    return;
  BaseT::getPeelingPreferences(L, SE, PP);
}

TTI::AddressingModeKind
HexagonTTIImpl::getPreferredAddressingMode(const Loop *L,
                                           ScalarEvolution *SE) const {
  return TTI::AMK_PostIndexed;
}

bool HexagonTTIImpl::isLegalAddressingMode(Type *Ty, GlobalValue *BaseGV,
                                           int64_t BaseOffset, bool HasBaseReg,
                                           int64_t Scale, unsigned AddrSpace,
                                           Instruction *I,
                                           int64_t ScalableOffset) const {
  if (I && BaseOffset != 0) {
    Align Alignment;
    if (auto *LI = dyn_cast<LoadInst>(I))
      Alignment = LI->getAlign();
    else if (auto *SI = dyn_cast<StoreInst>(I))
      Alignment = SI->getAlign();

    // Ensure the offset in (Base+Offset) is aligned to load/store alignment.
    // On Hexagon, we can not generate a "memd" instruction with offset 4.
    if (Alignment > 1 && BaseOffset % (int64_t)Alignment.value() != 0)
      return false;
  }

  return BaseT::isLegalAddressingMode(Ty, BaseGV, BaseOffset, HasBaseReg, Scale,
                                      AddrSpace, I, ScalableOffset);
}

bool HexagonTTIImpl::LSRWithInstrQueries() const { return true; }

/// --- Vector TTI begin ---

unsigned HexagonTTIImpl::getNumberOfRegisters(unsigned ClassID) const {
  bool Vector = ClassID == 1;
  if (Vector) {
    if (useHVX())
      return 32;
    // Without HVX, the scalar core still has SIMD instructions on 32-bit
    // (v4i8, v2i16) and 64-bit (v8i8, v4i16, v2i32, and v2f32 with the audio
    // extension) vectors held in general purpose registers.
    return ST.useScalarSIMD() ? 32 : 0;
  }
  return 32;
}

unsigned
HexagonTTIImpl::getMaxInterleaveFactor(ElementCount VF,
                                       bool HasUnorderedReductions) const {
  return useHVX() ? 2 : 1;
}

TypeSize
HexagonTTIImpl::getRegisterBitWidth(TargetTransformInfo::RegisterKind K) const {
  switch (K) {
  case TargetTransformInfo::RGK_Scalar:
    return TypeSize::getFixed(32);
  case TargetTransformInfo::RGK_FixedWidthVector:
    return TypeSize::getFixed(getMinVectorRegisterBitWidth());
  case TargetTransformInfo::RGK_ScalableVector:
    return TypeSize::getScalable(0);
  }

  llvm_unreachable("Unsupported register kind");
}

unsigned HexagonTTIImpl::getMinVectorRegisterBitWidth() const {
  if (useHVX())
    return ST.getVectorLength() * 8;
  // A scalar-SIMD vector lives in a 64-bit register pair.
  return ST.useScalarSIMD() ? 64 : 32;
}

ElementCount HexagonTTIImpl::getMinimumVF(unsigned ElemWidth,
                                          bool IsScalable) const {
  assert(!IsScalable && "Scalable VFs are not supported for Hexagon");
  // The narrowest scalar-SIMD vector is a 32-bit register.
  if (!useHVX() && ST.useScalarSIMD())
    return ElementCount::getFixed(32 / ElemWidth);
  return ElementCount::getFixed((8 * ST.getVectorLength()) / ElemWidth);
}

InstructionCost
HexagonTTIImpl::getCallInstrCost(Function *F, Type *RetTy, ArrayRef<Type *> Tys,
                                 TTI::TargetCostKind CostKind) const {
  return BaseT::getCallInstrCost(F, RetTy, Tys, CostKind);
}

InstructionCost
HexagonTTIImpl::getIntrinsicInstrCost(const IntrinsicCostAttributes &ICA,
                                      TTI::TargetCostKind CostKind) const {
  if (ICA.getID() == Intrinsic::bswap) {
    std::pair<InstructionCost, MVT> LT =
        getTypeLegalizationCost(ICA.getReturnType());
    return LT.first + 2;
  }
  return BaseT::getIntrinsicInstrCost(ICA, CostKind);
}

InstructionCost
HexagonTTIImpl::getAddressComputationCost(Type *PtrTy, ScalarEvolution *SE,
                                          const SCEV *S,
                                          TTI::TargetCostKind CostKind) const {
  return 0;
}

InstructionCost HexagonTTIImpl::getMemoryOpCost(unsigned Opcode, Type *Src,
                                                Align Alignment,
                                                unsigned AddressSpace,
                                                TTI::TargetCostKind CostKind,
                                                TTI::OperandValueInfo OpInfo,
                                                const Instruction *I) const {
  assert(Opcode == Instruction::Load || Opcode == Instruction::Store);

  // FIXME: Load latency isn't handled here
  if (Opcode == Instruction::Load && CostKind == TTI::TCK_Latency)
    return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                  CostKind, OpInfo, I);

  // TODO: Handle other cost kinds.
  if (CostKind != TTI::TCK_RecipThroughput)
    return 1;

  if (Opcode == Instruction::Store)
    return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                  CostKind, OpInfo, I);

  if (Src->isVectorTy()) {
    VectorType *VecTy = cast<VectorType>(Src);
    // Scalable vectors have no fixed size to reason about, and Hexagon never
    // produces them; leave them to the generic cost.
    if (isa<ScalableVectorType>(VecTy))
      return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                    CostKind, OpInfo, I);
    unsigned VecWidth = VecTy->getPrimitiveSizeInBits().getFixedValue();
    if (isHVXVectorType(VecTy)) {
      unsigned RegWidth =
          getRegisterBitWidth(TargetTransformInfo::RGK_FixedWidthVector)
              .getFixedValue();
      assert(RegWidth && "Non-zero vector register width expected");
      // Cost of HVX loads.
      if (VecWidth % RegWidth == 0)
        return VecWidth / RegWidth;
      // Cost of constructing HVX vector from scalar loads
      const Align RegAlign(RegWidth / 8);
      if (Alignment > RegAlign)
        Alignment = RegAlign;
      unsigned AlignWidth = 8 * Alignment.value();
      unsigned NumLoads = alignTo(VecWidth, AlignWidth) / AlignWidth;
      return 3 * NumLoads;
    }

    // Non-HVX vectors.
    // Add extra cost for floating point types, unless the type is legal: a
    // legal v2f32 is loaded into a register pair exactly like v2i32.
    unsigned Cost = VecTy->getElementType()->isFloatingPointTy() &&
                            !getTLI()->isTypeLegal(
                                getTLI()->getValueType(getDataLayout(), VecTy))
                        ? FloatFactor
                        : 1;

    // At this point unspecified alignment is considered as Align(1).
    const Align BoundAlignment = std::min(Alignment, Align(8));
    unsigned AlignWidth = 8 * BoundAlignment.value();
    unsigned NumLoads = alignTo(VecWidth, AlignWidth) / AlignWidth;
    if (Alignment == Align(4) || Alignment == Align(8))
      return Cost * NumLoads;
    // Loads of less than 32 bits will need extra inserts to compose a vector.
    assert(BoundAlignment <= Align(8));
    unsigned LogA = Log2(BoundAlignment);
    return (3 - LogA) * Cost * NumLoads;
  }

  return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace, CostKind,
                                OpInfo, I);
}

// Do not promote loop access to memmove if the source or destination cannot be
// aligned to an 8-byte boundary. Memmove is beneficial only if both pointers
// are 8-byte aligned or if memmove supports unaligned accesses. For example:
//
//   char a[100];
//   for (i = n; i > 0; i--)
//     a[i] = a[i - 1];
//
// The source and destination can never be aligned simultaneously at an
// 8-byte boundary. If this loop is converted to memmove, memmove performs
// alignment checks and eventually copies byte by byte. As a result, memmove
// is relatively slow due to call overhead and checks compared with the loop's
// unaligned accesses.

bool HexagonTTIImpl::isMemmoveProfitable(
    Align DstAlign, Align SrcAlign, const std::optional<APInt> &PtrDiff) const {
  if (HexagonEnableMemmove)
    return true;

  const Align RequiredAlign(8);
  bool DstAligned = DstAlign >= RequiredAlign;
  bool SrcAligned = SrcAlign >= RequiredAlign;
  if (DstAligned && SrcAligned)
    return true;

  if (!PtrDiff || PtrDiff->countTrailingZeros() < Log2(RequiredAlign))
    return false;

  // A multiple-of-8 difference preserves 8-byte alignment. It proves the
  // other pointer aligned only when one pointer is already known aligned.
  return DstAligned || SrcAligned;
}

InstructionCost HexagonTTIImpl::getShuffleCost(
    TTI::ShuffleKind Kind, VectorType *DstTy, VectorType *SrcTy,
    TTI::TargetCostKind CostKind, ArrayRef<int> Mask, int Index,
    VectorType *SubTp, ArrayRef<const Value *> Args, const Instruction *CtxI,
    TTI::VectorInstrContext VIC) const {
  return 1;
}

InstructionCost HexagonTTIImpl::getInterleavedMemoryOpCost(
    unsigned Opcode, Type *VecTy, unsigned Factor, ArrayRef<unsigned> Indices,
    Align Alignment, unsigned AddressSpace, TTI::TargetCostKind CostKind,
    bool UseMaskForCond, bool UseMaskForGaps) const {
  if (Indices.size() != Factor || UseMaskForCond || UseMaskForGaps)
    return BaseT::getInterleavedMemoryOpCost(Opcode, VecTy, Factor, Indices,
                                             Alignment, AddressSpace,
                                             CostKind,
                                             UseMaskForCond, UseMaskForGaps);
  return getMemoryOpCost(Opcode, VecTy, Alignment, AddressSpace, CostKind);
}

InstructionCost HexagonTTIImpl::getCmpSelInstrCost(
    unsigned Opcode, Type *ValTy, Type *CondTy, CmpInst::Predicate VecPred,
    TTI::TargetCostKind CostKind, TTI::OperandValueInfo Op1Info,
    TTI::OperandValueInfo Op2Info, const Instruction *I) const {
  if (ValTy->isVectorTy() && CostKind == TTI::TCK_RecipThroughput) {
    if (!isHVXVectorType(ValTy) && ValTy->isFPOrFPVectorTy())
      return InstructionCost::getMax();
    std::pair<InstructionCost, MVT> LT = getTypeLegalizationCost(ValTy);
    if (Opcode == Instruction::FCmp)
      return LT.first + FloatFactor * getTypeNumElements(ValTy);
  }
  return BaseT::getCmpSelInstrCost(Opcode, ValTy, CondTy, VecPred, CostKind,
                                   Op1Info, Op2Info, I);
}

InstructionCost HexagonTTIImpl::getArithmeticInstrCost(
    unsigned Opcode, Type *Ty, TTI::TargetCostKind CostKind,
    TTI::OperandValueInfo Op1Info, TTI::OperandValueInfo Op2Info,
    ArrayRef<const Value *> Args, const Instruction *CtxI,
    const TargetLibraryInfo *TLibInfo, ArrayRef<const Value *> Scalars) const {
  // TODO: Handle more cost kinds.
  if (CostKind != TTI::TCK_RecipThroughput)
    return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info, Op2Info,
                                         Args, CtxI, TLibInfo, Scalars);

  if (Ty->isVectorTy()) {
    if (!isHVXVectorType(Ty)) {
      // Without HVX, vectors are only formed on the scalar-SIMD path.
      if (!ST.useScalarSIMD())
        return InstructionCost::getMax();
      // The only floating-point vector the scalar core has instructions for
      // is v2f32, with the V83 audio extension.
      if (Ty->isFPOrFPVectorTy() && !isScalarSIMDFloatVectorType(Ty))
        return InstructionCost::getMax();
    }
    std::pair<InstructionCost, MVT> LT = getTypeLegalizationCost(Ty);
    if (LT.second.isFloatingPoint()) {
      // A v2f32 operation that the audio extension provides (vsfadd, vsfsub,
      // vsfmpy, ...) is a single instruction.
      if (!isHVXVectorType(Ty) &&
          getTLI()->isOperationLegal(getTLI()->InstructionOpcodeToISD(Opcode),
                                     LT.second))
        return LT.first;
      return LT.first + FloatFactor * getTypeNumElements(Ty);
    }
  }
  return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info, Op2Info,
                                       Args, CtxI, TLibInfo, Scalars);
}

InstructionCost HexagonTTIImpl::getCastInstrCost(unsigned Opcode, Type *DstTy,
                                                 Type *SrcTy,
                                                 TTI::CastContextHint CCH,
                                                 TTI::TargetCostKind CostKind,
                                                 const Instruction *I) const {
  auto isNonHVXFP = [this] (Type *Ty) {
    return Ty->isVectorTy() && !isHVXVectorType(Ty) && Ty->isFPOrFPVectorTy();
  };
  if (isNonHVXFP(SrcTy) || isNonHVXFP(DstTy))
    return InstructionCost::getMax();

  if (SrcTy->isFPOrFPVectorTy() || DstTy->isFPOrFPVectorTy()) {
    unsigned SrcN = SrcTy->isFPOrFPVectorTy() ? getTypeNumElements(SrcTy) : 0;
    unsigned DstN = DstTy->isFPOrFPVectorTy() ? getTypeNumElements(DstTy) : 0;

    std::pair<InstructionCost, MVT> SrcLT = getTypeLegalizationCost(SrcTy);
    std::pair<InstructionCost, MVT> DstLT = getTypeLegalizationCost(DstTy);
    InstructionCost Cost =
        std::max(SrcLT.first, DstLT.first) + FloatFactor * (SrcN + DstN);
    // TODO: Allow non-throughput costs that aren't binary.
    if (CostKind != TTI::TCK_RecipThroughput)
      return Cost == 0 ? 0 : 1;
    return Cost;
  }
  return 1;
}

InstructionCost HexagonTTIImpl::getVectorInstrCost(
    unsigned Opcode, Type *Val, TTI::TargetCostKind CostKind, unsigned Index,
    const Value *Op0, const Value *Op1, TTI::VectorInstrContext VIC) const {
  Type *ElemTy = Val->isVectorTy() ? cast<VectorType>(Val)->getElementType()
                                   : Val;
  if (Opcode == Instruction::InsertElement) {
    // Need two rotations for non-zero index.
    unsigned Cost = (Index != 0) ? 2 : 0;
    if (ElemTy->isIntegerTy(32))
      return Cost;
    // If it's not a 32-bit value, there will need to be an extract.
    return Cost + getVectorInstrCost(Instruction::ExtractElement, Val, CostKind,
                                     Index, Op0, Op1, VIC);
  }

  if (Opcode == Instruction::ExtractElement)
    return 2;

  return 1;
}

bool HexagonTTIImpl::shouldExpandReduction(const IntrinsicInst *II) const {
  switch (II->getIntrinsicID()) {
  case Intrinsic::vector_reduce_add:
    return false;
  }
  return true;
}

bool HexagonTTIImpl::isLegalMaskedStore(Type *DataType, Align /*Alignment*/,
                                        unsigned /*AddressSpace*/,
                                        TTI::MaskKind /*MaskKind*/) const {
  // This function is called from scalarize-masked-mem-intrin, which runs
  // in pre-isel. Use ST directly instead of calling isHVXVectorType.
  return HexagonMaskedVMem &&
         (ST.isTypeForHVX(DataType) || ST.isTypeForHLX(DataType));
}

bool HexagonTTIImpl::isLegalMaskedLoad(Type *DataType, Align /*Alignment*/,
                                       unsigned /*AddressSpace*/,
                                       TTI::MaskKind /*MaskKind*/) const {
  // This function is called from scalarize-masked-mem-intrin, which runs
  // in pre-isel. Use ST directly instead of calling isHVXVectorType.
  return HexagonMaskedVMem &&
         (ST.isTypeForHVX(DataType) || ST.isTypeForHLX(DataType));
}

bool HexagonTTIImpl::isLegalMaskedGather(Type *Ty, Align Alignment) const {
  // For now assume we can not deal with all HVX datatypes.
  if (!Ty->isVectorTy() || !ST.isTypeForHVX(Ty) ||
      !HexagonAllowScatterGatherHVX)
    return false;
  // This must be in sync with HexagonVectorCombine pass.
  switch (Ty->getScalarSizeInBits()) {
  case 8:
    return (getTypeNumElements(Ty) == 128);
  case 16:
    if (getTypeNumElements(Ty) == 64 || getTypeNumElements(Ty) == 32)
      return (Alignment >= 2);
    break;
  case 32:
    if (getTypeNumElements(Ty) == 32)
      return (Alignment >= 4);
    break;
  default:
    break;
  }
  return false;
}

bool HexagonTTIImpl::isLegalMaskedScatter(Type *Ty, Align Alignment) const {
  if (!Ty->isVectorTy() || !ST.isTypeForHVX(Ty) ||
      !HexagonAllowScatterGatherHVX)
    return false;
  // This must be in sync with HexagonVectorCombine pass.
  switch (Ty->getScalarSizeInBits()) {
  case 8:
    return (getTypeNumElements(Ty) == 128);
  case 16:
    if (getTypeNumElements(Ty) == 64)
      return (Alignment >= 2);
    break;
  case 32:
    if (getTypeNumElements(Ty) == 32)
      return (Alignment >= 4);
    break;
  default:
    break;
  }
  return false;
}

bool HexagonTTIImpl::forceScalarizeMaskedGather(VectorType *VTy,
                                                Align Alignment) const {
  return !isLegalMaskedGather(VTy, Alignment);
}

bool HexagonTTIImpl::forceScalarizeMaskedScatter(VectorType *VTy,
                                                 Align Alignment) const {
  return !isLegalMaskedScatter(VTy, Alignment);
}

/// --- Vector TTI end ---

unsigned HexagonTTIImpl::getPrefetchDistance() const {
  return ST.getL1PrefetchDistance();
}

unsigned HexagonTTIImpl::getCacheLineSize() const {
  return ST.getL1CacheLineSize();
}

InstructionCost
HexagonTTIImpl::getInstructionCost(const User *U,
                                   ArrayRef<const Value *> Operands,
                                   TTI::TargetCostKind CostKind) const {
  auto isCastFoldedIntoLoad = [this](const CastInst *CI) -> bool {
    if (!CI->isIntegerCast())
      return false;
    // Only extensions from an integer type shorter than 32-bit to i32
    // can be folded into the load.
    const DataLayout &DL = getDataLayout();
    unsigned SBW = DL.getTypeSizeInBits(CI->getSrcTy());
    unsigned DBW = DL.getTypeSizeInBits(CI->getDestTy());
    if (DBW != 32 || SBW >= DBW)
      return false;

    const LoadInst *LI = dyn_cast<const LoadInst>(CI->getOperand(0));
    // Technically, this code could allow multiple uses of the load, and
    // check if all the uses are the same extension operation, but this
    // should be sufficient for most cases.
    return LI && LI->hasOneUse();
  };

  if (const CastInst *CI = dyn_cast<const CastInst>(U))
    if (isCastFoldedIntoLoad(CI))
      return TargetTransformInfo::TCC_Free;
  return BaseT::getInstructionCost(U, Operands, CostKind);
}

bool HexagonTTIImpl::shouldBuildLookupTables() const {
  return EmitLookupTables;
}

bool HexagonTTIImpl::areInlineCompatible(const Function *Caller,
                                         const Function *Callee) const {
  // HVX contexts are a fixed hardware resource, held by threads dedicated to
  // HVX. HVX reaching a thread without one stalls, and deadlocks if the two
  // then meet at a barrier.
  if (Caller->hasFnAttribute("hexagon_hmx") !=
      Callee->hasFnAttribute("hexagon_hmx"))
    return false;
  if (Callee->hasFnAttribute("hexagon_hvx") &&
      !Caller->hasFnAttribute("hexagon_hvx"))
    return false;
  return BaseT::areInlineCompatible(Caller, Callee);
}
