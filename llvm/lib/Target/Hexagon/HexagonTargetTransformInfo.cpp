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
#include "llvm/Transforms/Utils/UnrollLoop.h"

using namespace llvm;

#define DEBUG_TYPE "hexagontti"

// Constant "cost factor" to make floating point operations more expensive
// in terms of vectorization cost. This isn't the best way, but it should
// do. Ultimately, the cost should use cycles.
static const unsigned FloatFactor = 4;

bool HexagonTTIImpl::useHVX() const {
  return ST.useHVXOps() && ST.getCLOpts().autohvx && !IsHMX;
}

bool HexagonTTIImpl::isHVXVectorType(Type *Ty) const {
  auto *VecTy = dyn_cast<VectorType>(Ty);
  if (!VecTy)
    return false;
  if (!ST.isTypeForHVX(VecTy))
    return false;
  if (ST.useHVXV69Ops() || !VecTy->getElementType()->isFloatingPointTy())
    return true;
  return ST.useHVXV68Ops() && ST.getCLOpts().enable_v68_float_autohvx;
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

  // Scalar stores keep the generic cost; only vector stores are refined below,
  // and only on the scalar-SIMD path.
  if (Opcode == Instruction::Store && !Src->isVectorTy())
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
    // A vector of pointers has no primitive size, and a zero width would make
    // the piece counts below collapse to 0, i.e. report a free load.  Use the
    // store size for those instead.
    if (VecWidth == 0)
      VecWidth = getDataLayout().getTypeStoreSizeInBits(VecTy);
    if (isHVXVectorType(VecTy)) {
      // HVX store costs are not refined here.
      if (Opcode == Instruction::Store)
        return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                      CostKind, OpInfo, I);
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
    unsigned NumPieces = alignTo(VecWidth, AlignWidth) / AlignWidth;

    if (Opcode == Instruction::Store) {
      // A non-HVX vector store is only refined on the scalar-SIMD path.
      if (!ST.useScalarSIMD())
        return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace,
                                      CostKind, OpInfo, I);
      // Hexagon has no unaligned scalar store, so a vector store whose
      // alignment is narrower than the vector is expanded into one store per
      // naturally-aligned piece: memd/memw/memh/memb as the alignment allows.
      //
      // A vector narrower than a 32-bit register is not held packed; its lanes
      // live in separate registers, so each lane is one store and nothing has
      // to be extracted.  <2 x i8> is 2 memb at every alignment.
      unsigned NumElts = cast<FixedVectorType>(VecTy)->getNumElements();
      if (VecWidth < 32)
        return NumElts;
      if (NumPieces == 1)
        return 1;
      // Halfword-or-wider pieces come straight out of a register's .l/.h
      // halves, which are free operands, so each piece is a single store.
      if (AlignWidth >= 16)
        return NumPieces;
      // A uniform constant needs no extract: every piece is stored from the
      // same register, or as an immediate.
      if (OpInfo.isConstant() && OpInfo.isUniform())
        return NumPieces;
      // Byte pieces are one memb each, plus a shift to extract every byte
      // except the low byte of each register holding the vector: a 32-bit
      // vector at align 1 is 4 memb + 3 shifts, a 64-bit one 8 memb + 6.
      unsigned NumRegs = VecWidth / 32;
      return NumPieces + (NumPieces - NumRegs);
    }

    unsigned NumLoads = NumPieces;
    if (Alignment == Align(4) || Alignment == Align(8))
      return Cost * NumLoads;
    // Loads of less than 32 bits will need extra inserts to compose a vector.
    // This deliberately charges more than the instruction count (a <4 x i8>
    // align-1 load is 8 instructions, priced 12): the premium stands for the
    // serial asl/or/combine chain that assembles the lanes.
    assert(BoundAlignment <= Align(8));
    unsigned LogA = Log2(BoundAlignment);
    return (3 - LogA) * Cost * NumLoads;
  }

  return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace, CostKind,
                                OpInfo, I);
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
      // The scalar core's vector datapath is a single 64-bit register pair.  A
      // wider vector legalizes into several pairs whose lanes have to be
      // assembled with combine/vtrunewh, and which spill.  On an HVX target
      // such a type is also narrower than what HVX widens, so without this it
      // would fall to the scalar path and show up as, e.g., a <8 x i32> loop
      // tail beside the HVX main loop.  Keep it unrepresentable, so only
      // vectors that fit one register pair are vectorized on the scalar core.
      if (getTypeLegalizationCost(Ty).first != 1)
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
    if (!isHVXVectorType(Ty)) {
      // Integer multiply has no single-instruction form for any vector type
      // that fits the scalar core's 64-bit register pair.  Every available
      // form widens its lanes, so the result has to be repacked:
      //
      //   v2i32  ->  2  two scalar M2_mpyi
      //   v2i16  ->  2  M2_vmpy2s_s0 + S2_vtrunewh
      //   v4i16  ->  3  two M2_vmpy2s_s0 + S2_vtrunewh
      //   v4i8   ->  2  M5_vmpybuu + S2_vtrunehb
      //   v8i8   ->  4  two M5_vmpybuu + two S2_vtrunehb
      if (Opcode == Instruction::Mul) {
        unsigned MulCost = 0;
        switch (LT.second.SimpleTy) {
        case MVT::v2i32:
        case MVT::v2i16:
        case MVT::v4i8:
          MulCost = 2;
          break;
        case MVT::v4i16:
          MulCost = 3;
          break;
        case MVT::v8i8:
          MulCost = 4;
          break;
        default:
          break;
        }
        if (MulCost)
          return LT.first * MulCost;
      }
      // Vector shifts.  vaslh/vasrh/vlsrh/vaslw/vasrw/vlsrw take one shift
      // amount for the whole vector, so only a splat amount is a single
      // instruction, and only for halfword-or-wider lanes: there is no
      // byte-lane vector shift, so those widen, shift and narrow (3 per 32-bit
      // half).  A per-lane amount has no vector form and is scalarized into
      // extract/shift/insert per lane, which the generic cost does not see
      // because the type itself is legal.  The per-lane model below rounds the
      // two-lane cases up.
      if (Opcode == Instruction::Shl || Opcode == Instruction::LShr ||
          Opcode == Instruction::AShr) {
        if (auto *VTy = dyn_cast<FixedVectorType>(Ty)) {
          unsigned NumElts = VTy->getNumElements();
          unsigned EltBits = VTy->getScalarSizeInBits();
          unsigned VecWidth = NumElts * EltBits;
          if (Op2Info.isUniform()) {
            if (EltBits >= 16)
              return LT.first;
            return LT.first * 3 * std::max(1u, VecWidth / 32);
          }
          if (EltBits >= 32)
            return LT.first * NumElts;
          return LT.first * (EltBits == 16 ? 4 : 5) * NumElts;
        }
      }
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
  // The scalar core has no floating-point vectors other than v2f32 with the
  // audio extension; a cast to or from any other non-HVX floating-point vector
  // is scalarized.
  auto isNonHVXFP = [this](Type *Ty) {
    return Ty->isVectorTy() && !isHVXVectorType(Ty) && Ty->isFPOrFPVectorTy() &&
           !isScalarSIMDFloatVectorType(Ty);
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
  // A narrow integer extension fed by a load, or a truncation that is only
  // stored, is absorbed into the memory instruction (memub/memb/memuh/memh)
  // and costs nothing.  getInstructionCost already reports that for the
  // extension, but the loop vectorizer prices cast recipes through
  // getCastInstrCost, so without this the scalar (VF=1) cost is inflated by
  // one for every such cast, which makes an unprofitable vector loop look
  // like a win.  A folded cast emits no instruction, so this holds for every
  // cost kind.  Only for scalar types: the vectorizer passes the scalar
  // instruction as I while asking about the vector type for VF>1, and a
  // widened extend or truncate (vzxtbh, vtrunehb, ...) is a real instruction.
  if (I && !SrcTy->isVectorTy() && !DstTy->isVectorTy() &&
      (isIntExtFoldedIntoLoad(I) || isIntTruncFoldedIntoStore(I)))
    return TTI::TCC_Free;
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
  case Intrinsic::vector_reduce_fadd:
  case Intrinsic::vector_reduce_fmul: {
    // A <2 x float> reduction is a single scalar operation; leave it to
    // SelectionDAG rather than expanding it into a shuffle here.
    auto *VecTy = dyn_cast<FixedVectorType>(II->getArgOperand(1)->getType());
    return !(VecTy && VecTy->getNumElements() == 2 &&
             VecTy->getElementType()->isFloatTy());
  }
  }
  return true;
}

bool HexagonTTIImpl::isLegalMaskedStore(Type *DataType, Align /*Alignment*/,
                                        unsigned /*AddressSpace*/,
                                        TTI::MaskKind /*MaskKind*/) const {
  // This function is called from scalarize-masked-mem-intrin, which runs
  // in pre-isel. Use ST directly instead of calling isHVXVectorType.
  return ST.getCLOpts().masked_vmem &&
         (ST.isTypeForHVX(DataType) || ST.isTypeForHLX(DataType));
}

bool HexagonTTIImpl::isLegalMaskedLoad(Type *DataType, Align /*Alignment*/,
                                       unsigned /*AddressSpace*/,
                                       TTI::MaskKind /*MaskKind*/) const {
  // This function is called from scalarize-masked-mem-intrin, which runs
  // in pre-isel. Use ST directly instead of calling isHVXVectorType.
  return ST.getCLOpts().masked_vmem &&
         (ST.isTypeForHVX(DataType) || ST.isTypeForHLX(DataType));
}

bool HexagonTTIImpl::isLegalMaskedGather(Type *Ty, Align Alignment) const {
  // For now assume we can not deal with all HVX datatypes.
  if (!Ty->isVectorTy() || !ST.isTypeForHVX(Ty) ||
      !ST.getCLOpts().allow_scatter_gather_hvx)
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
      !ST.getCLOpts().allow_scatter_gather_hvx)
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
  if (const CastInst *CI = dyn_cast<const CastInst>(U))
    if (isIntExtFoldedIntoLoad(CI) || isIntTruncFoldedIntoStore(CI))
      return TargetTransformInfo::TCC_Free;
  return BaseT::getInstructionCost(U, Operands, CostKind);
}

/// Hexagon's loads extend for free: memub/memb/memuh/memh deliver a zero- or
/// sign-extended value in a 32-bit register, so a narrow integer extension
/// whose only source is a load costs nothing of its own.  Widening past one
/// register is not free ("zext i8 to i64" still has to clear the high word),
/// so the destination has to fit one register.
bool HexagonTTIImpl::isIntExtFoldedIntoLoad(const Instruction *I) const {
  const auto *CI = dyn_cast<CastInst>(I);
  if (!CI || !CI->isIntegerCast())
    return false;
  // Only scalar casts fold into the memory instruction; a widened extend is a
  // real instruction (vzxtbh, vsxtbh, vzxthw, ...).
  if (CI->getSrcTy()->isVectorTy() || CI->getDestTy()->isVectorTy())
    return false;
  const DataLayout &DL = getDataLayout();
  unsigned SBW = DL.getTypeSizeInBits(CI->getSrcTy());
  unsigned DBW = DL.getTypeSizeInBits(CI->getDestTy());
  if (DBW > 32 || SBW >= DBW)
    return false;

  const LoadInst *LI = dyn_cast<const LoadInst>(CI->getOperand(0));
  // Technically, this code could allow multiple uses of the load, and
  // check if all the uses are the same extension operation, but this
  // should be sufficient for most cases.
  return LI && LI->hasOneUse();
}

/// The mirror image of isIntExtFoldedIntoLoad: memb/memh/memw store the low
/// 8/16/32 bits of a register, so a truncation that is only ever stored is
/// absorbed into the store.  This covers narrowing out of a register pair
/// too: "trunc i64 to i32" then store is one memw of the low register.
bool HexagonTTIImpl::isIntTruncFoldedIntoStore(const Instruction *I) const {
  const auto *TI = dyn_cast<TruncInst>(I);
  if (!TI)
    return false;
  // Scalar only; a widened truncate is a real vtrunehb/vtrunewh.
  if (TI->getSrcTy()->isVectorTy() || TI->getDestTy()->isVectorTy())
    return false;
  const DataLayout &DL = getDataLayout();
  unsigned SBW = DL.getTypeSizeInBits(TI->getSrcTy());
  unsigned DBW = DL.getTypeSizeInBits(TI->getDestTy());
  if (DBW >= SBW || (DBW != 8 && DBW != 16 && DBW != 32))
    return false;

  // Every use has to be a store of the truncated value itself; a truncation
  // that is also used arithmetically needs a real instruction.
  if (TI->use_empty())
    return false;
  for (const User *U : TI->users()) {
    const auto *SI = dyn_cast<StoreInst>(U);
    if (!SI || SI->getValueOperand() != TI)
      return false;
  }
  return true;
}

bool HexagonTTIImpl::shouldBuildLookupTables() const {
  return ST.getCLOpts().emit_lookup_tables;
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
