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
#include <numeric>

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
  // Only the scalar-SIMD path is refined here.  HVX and the configuration
  // without scalar SIMD keep the flat cost of 1.  On the scalar-SIMD path a
  // vector is a 32- or 64-bit GPR (pair) and a shuffle is whatever ALU op can
  // rearrange those bytes:
  //
  //   * 2-lane types (v2i16, v2i32, v2f32): with only two lanes every
  //     permutation is the identity, a same-register swap (combine(X.l,X.h);
  //     S6_rol_i_p on the 64-bit pair), or a two-source combine -- one
  //     instruction in all cases, so no mask inspection is needed.
  //   * Wider types: whether a shuffle collapses to a single
  //     S2_shuffe{b,h}/shuffo{b,h}/vtrune{w,o}{h,b}/packhl/bswap/combine
  //     depends on the exact mask, so compare the byte-level MaskIdx against
  //     the masks LowerVECTOR_SHUFFLE recognizes and charge that sequence.
  //   * Types wider than 64 bits are illegal here and legalize into 64-bit
  //     halves; they are costed slice by slice of the result.
  //   * SK_Broadcast: one S2_vsplatr{b,h} / combine.
  //
  // Anything else is an arbitrary permutation with no single-instruction form
  // and expands to a per-lane extract+insert chain.
  if (!DstTy || DstTy->isScalableTy() || !ST.useScalarSIMD() ||
      isHVXVectorType(DstTy))
    return 1;

  auto *FVTy = dyn_cast<FixedVectorType>(DstTy);
  if (!FVTy)
    return 1;

  // A vector of pointers is shuffled exactly like a vector of integers of the
  // pointer width; cost it as one.  Any other element type has no scalar-SIMD
  // form (and MVT::getVT cannot represent it), so it takes the per-lane cost.
  Type *ElemTy = FVTy->getElementType();
  if (ElemTy->isPointerTy()) {
    auto *IntTy = cast<VectorType>(getDataLayout().getIntPtrType(DstTy));
    auto ToInt = [this](VectorType *Ty) -> VectorType * {
      if (!Ty || !Ty->getElementType()->isPointerTy())
        return Ty;
      return cast<VectorType>(getDataLayout().getIntPtrType(Ty));
    };
    return getShuffleCost(Kind, IntTy, ToInt(SrcTy), CostKind, Mask, Index,
                          ToInt(SubTp), Args, CtxI, VIC);
  }
  if (!ElemTy->isIntegerTy() && !ElemTy->isFloatingPointTy())
    return getPerLaneShuffleCost(FVTy, CostKind);

  MVT VT = MVT::getVT(FVTy, /*HandleUnknown=*/true);
  unsigned NumElts = FVTy->getNumElements();
  unsigned ElemBits = FVTy->getElementType()->getPrimitiveSizeInBits();

  if (Kind == TTI::SK_Broadcast)
    return 1;

  // 2-lane types: every permutation (identity or swap) is one instruction.
  if (NumElts == 2 &&
      (VT == MVT::v2i16 || VT == MVT::v2i32 || VT == MVT::v2f32))
    return 1;

  // A wider-than-64-bit vector (e.g. v4i32/v4f32) is illegal on scalar-SIMD --
  // the widest register is the 64-bit pair -- so it type-legalizes into 64-bit
  // halves and the shuffle is carried out on those.  Cost it as the sum over
  // each legal-width slice of the *result* of the work needed to build that
  // slice, rather than treating the illegal wide type as one arbitrary
  // permute.  (The generic ShuffleVectorInst cost path in
  // TargetTransformInfoImpl.h reaches this with the original wide type via
  // SK_PermuteSingleSrc, then separately charges the narrowing extract.)
  if (ElemBits != 0 && NumElts * ElemBits > 64 && !Mask.empty() &&
      (64 % ElemBits) == 0) {
    unsigned LegalElts = 64 / ElemBits;
    if (LegalElts >= 2 && (Mask.size() % LegalElts) == 0) {
      auto *LegalTy = FixedVectorType::get(FVTy->getElementType(), LegalElts);
      InstructionCost Cost = 0;
      // Walk the result one legal register (LegalElts lanes) at a time.
      for (unsigned Base = 0; Base < Mask.size(); Base += LegalElts) {
        // Collect the distinct source legal-registers this slice reads.  A
        // slice that reads at most two of them maps to a single-register
        // permute/combine over those two inputs; classify it via a recursive
        // getShuffleCost on the legal sub-type.  More than two inputs (only
        // possible for >2-lane legal widths) has no single-instruction form,
        // so fall back to the per-lane extract/insert cost for that slice.
        SmallVector<int, 4> SrcRegs;
        bool AllUndef = true;
        for (unsigned I = 0; I != LegalElts; ++I) {
          int M = Mask[Base + I];
          if (M < 0)
            continue;
          AllUndef = false;
          unsigned Reg = (unsigned)M / LegalElts;
          if (!llvm::is_contained(SrcRegs, (int)Reg))
            SrcRegs.push_back((int)Reg);
        }
        if (AllUndef)
          continue; // Undefined slice is free.
        if (SrcRegs.size() <= 2) {
          // Build a two-input sub-mask: first referenced register -> lanes
          // [0,LegalElts), second -> [LegalElts,2*LegalElts).
          SmallVector<int, 4> SubMask;
          for (unsigned I = 0; I != LegalElts; ++I) {
            int M = Mask[Base + I];
            if (M < 0) {
              SubMask.push_back(-1);
              continue;
            }
            unsigned Reg = (unsigned)M / LegalElts;
            unsigned Lane = (unsigned)M % LegalElts;
            unsigned Which = SrcRegs[0] == (int)Reg ? 0 : 1;
            SubMask.push_back(Which * LegalElts + Lane);
          }
          Cost += getShuffleCost(TTI::SK_PermuteTwoSrc, LegalTy, LegalTy,
                                 CostKind, SubMask, 0, nullptr);
        } else {
          for (unsigned I = 0; I != LegalElts; ++I) {
            Cost += getVectorInstrCost(Instruction::ExtractElement, LegalTy,
                                       CostKind, I, nullptr, nullptr,
                                       TTI::VectorInstrContext::None);
            Cost += getVectorInstrCost(Instruction::InsertElement, LegalTy,
                                       CostKind, I, nullptr, nullptr,
                                       TTI::VectorInstrContext::None);
          }
        }
      }
      return Cost;
    }
  }

  // If a concrete mask is present, check it against the single-instruction
  // patterns recognized by LowerVECTOR_SHUFFLE.  Compute the byte-level
  // MaskIdx the same way that lowering does.
  if (!Mask.empty()) {
    unsigned ElemBytes = FVTy->getElementType()->getPrimitiveSizeInBits() / 8;
    if (ElemBytes != 0 && Mask.size() * ElemBytes <= 8) {
      uint64_t MaskIdx = 0;
      uint64_t MaskUnd = 0;
      SmallVector<int, 8> ByteMask;
      for (int M : Mask) {
        if (M < 0) {
          for (unsigned j = 0; j != ElemBytes; ++j)
            ByteMask.push_back(-1);
        } else {
          for (unsigned j = 0; j != ElemBytes; ++j)
            ByteMask.push_back(M * ElemBytes + j);
        }
      }
      for (unsigned i = 0, e = ByteMask.size(); i != e; ++i) {
        // Undef byte positions (encoded as -1 when building ByteMask) match
        // any pattern byte: record them in MaskUnd and set the same 0xFF
        // wildcard in MaskIdx.  Keying off the original < 0 signal rather than
        // re-deriving undef from a 0xFF byte value avoids misclassifying a
        // real source-byte index that happens to be 0xFF (reachable only for
        // very wide sources, but a latent cost misclassification either way).
        if (ByteMask[i] < 0) {
          uint64_t UndefByte = 0xFFULL;
          MaskUnd |= UndefByte << (8 * i);
          MaskIdx |= UndefByte << (8 * i);
        } else {
          uint64_t M = (uint64_t)(unsigned char)ByteMask[i];
          MaskIdx |= M << (8 * i);
        }
      }
      // MaskIdx values recognized by LowerVECTOR_SHUFFLE, with the actual
      // instruction count for each one.  Most masks collapse to a single ALU
      // op (cost 1), but a few need a small fixed prefix -- for example
      // bswap64 needs a per-half swiz plus a combine, and the vtrune "Concat01"
      // masks need an operand-order combine before the truncate.  Kept in
      // sync with HexagonISelLowering.cpp (LowerVECTOR_SHUFFLE).
      struct MaskCost {
        uint64_t Mask;
        unsigned Cost;
      };
      static const MaskCost MaskCost4[] = {
          {0x03020100ULL, 1}, // identity
          {0x00010203ULL, 1}, // bswap (single S2_swiz)
          {0x06040200ULL, 1},
          {0x07050301ULL, 1}, // vtrunehb/vtrunohb (Concat10)
          // Concat01 forms consume the two source i32s in reversed order, so
          // an extra combine(src0,src1) is required before the truncate.
          {0x02000604ULL, 2},
          {0x03010705ULL, 2}, // vtrunehb/vtrunohb (Concat01)
          {0x01000302ULL, 1}, // v2i16 swap  (A2_combine_lh)
          {0x01000706ULL, 1},
          {0x05040302ULL, 1}, // v2i16 halfword picks
      };
      static const MaskCost MaskCost8[] = {
          {0x0706050403020100ULL, 1}, // identity
          // bswap64 has no direct 64-bit instruction; it lowers to a per-half
          // S2_swiz on each i32 plus a combine to swap the halves (3 ops,
          // dual-issued into 2 packets, so cost 3 is the tighter upper bound).
          {0x0001020304050607ULL, 3}, // bswap64
          {0x0d0c050409080100ULL, 1}, // shuffeh
          {0x0f0e07060b0a0302ULL, 1}, // shuffoh
          {0x0d0c090805040100ULL, 1}, // vtrunewh
          {0x0f0e0b0a07060302ULL, 1}, // vtrunowh
          {0x0706030205040100ULL, 1}, // packhl
          {0x0e060c040a020800ULL, 1}, // shuffeb
          {0x0f070d050b030901ULL, 1}, // shuffob
          {0x0302010007060504ULL, 1}, // v2i32/v2f32 swap <1,0>   (S6_rol_i_p)
          {0x0B0A090803020100ULL, 1}, // v2i32/v2f32 pick <0,2>   (COMBINE)
          {0x0F0E0D0C07060504ULL, 1}, // v2i32/v2f32 pick <1,3>   (COMBINE)
      };
      ArrayRef<MaskCost> Table = (ByteMask.size() == 4)
                                     ? ArrayRef<MaskCost>(MaskCost4)
                                     : ArrayRef<MaskCost>(MaskCost8);
      for (const MaskCost &MC : Table) {
        if (MaskIdx == (MC.Mask | MaskUnd))
          return MC.Cost;
      }
    }
  }

  // A v4i16 (or v4f16) legalizes into a single 64-bit register pair whose
  // four halfwords are independently addressable through combine(X.l, X.h)
  // variants.  Any permutation of those halfwords is therefore at most
  // three combines (build the two i32 halves, then combine the pair), plus a
  // per-lane extractu on some masks, so four is an upper bound.  Use that
  // instead of the per-lane extract/insert chain, which is about ten times
  // too high for these shapes.
  if (NumElts == 4 && (VT == MVT::v4i16 || FVTy->getElementType()->isHalfTy()))
    return 4;

  // Fallback: model the shuffle as NumElts extract-element + insert-element
  // pairs, mirroring the generic per-lane expansion the default lowering
  // uses when no single-instruction pattern matches.  Use existing
  // getVectorInstrCost so the fallback matches the per-lane cost the rest of
  // the target reports.
  return getPerLaneShuffleCost(FVTy, CostKind);
}

InstructionCost
HexagonTTIImpl::getPerLaneShuffleCost(FixedVectorType *VecTy,
                                      TTI::TargetCostKind CostKind) const {
  // Model the shuffle as one extract-element and one insert-element per lane,
  // the generic expansion when no single-instruction pattern matches.  Use
  // getVectorInstrCost so this agrees with the per-lane cost the rest of the
  // target reports.
  InstructionCost Cost = 0;
  for (unsigned I = 0, E = VecTy->getNumElements(); I != E; ++I) {
    Cost += getVectorInstrCost(Instruction::ExtractElement, VecTy, CostKind, I,
                               nullptr, nullptr, TTI::VectorInstrContext::None);
    Cost += getVectorInstrCost(Instruction::InsertElement, VecTy, CostKind, I,
                               nullptr, nullptr, TTI::VectorInstrContext::None);
  }
  return Cost;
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
  InstructionCost Cost =
      getMemoryOpCost(Opcode, VecTy, Alignment, AddressSpace, CostKind);

  // On the scalar-SIMD path there is no strided/deinterleaving memory op: an
  // interleaved access has to be built from individual scalar loads that are
  // then shuffled into lanes with combine / vtrunewh / insert.  Charging only
  // the plain contiguous load cost (as the HVX path can, since it has real
  // deinterleave instructions) understates a factor-N group by that
  // lane-assembly work.
  //
  // How much it understates by depends on the element width, and the split
  // below follows the ISA rather than any particular workload:
  //
  //   * i32/f32 elements: the group's members are 64-bit register pairs after
  //     type legalization, so extracting member M is an EXTRACT_VECTOR_ELT
  //     from each half fed into one COMBINE -- a register-to-register op that
  //     LowerVECTOR_SHUFFLE already recognizes.  Price it with the
  //     ISA-derived getShuffleCost, mirroring the permute-then-extract
  //     decomposition TargetTransformInfoImpl.h itself uses for a
  //     non-contiguous shufflevector.
  //   * Narrower elements (i16, i8): there is no sub-word deinterleave, so
  //     each member must be repacked lane by lane out of scalar loads -- a
  //     pick-lane op per element plus a high-half insert for each pair, i.e.
  //     Factor * ((NumElts - 1) + NumElts / 2) on top of the loads (see the
  //     per-member note in the else branch below).  Using the register-level
  //     shuffle cost here instead would model a permute of values already in
  //     registers and miss the repacking entirely.
  if (!useHVX() && ST.useScalarSIMD() && Factor > 1 &&
      CostKind == TTI::TCK_RecipThroughput) {
    if (auto *VTy = dyn_cast<FixedVectorType>(VecTy)) {
      unsigned NumElts = VTy->getNumElements();
      Type *ElemTy = VTy->getElementType();
      bool IsWordDeinterleave =
          NumElts % Factor == 0 &&
          (ElemTy->isIntegerTy(32) || ElemTy->isFloatTy());
      if (IsWordDeinterleave) {
        unsigned NumSubElts = NumElts / Factor;
        auto *SubVTy = FixedVectorType::get(ElemTy, NumSubElts);
        for (unsigned M = 0; M != Factor; ++M) {
          SmallVector<int, 8> WideMask(NumElts, -1);
          for (unsigned I = 0; I != NumSubElts; ++I)
            WideMask[I] = M + I * Factor;
          Cost += getShuffleCost(TTI::SK_PermuteSingleSrc, VTy, VTy, CostKind,
                                 WideMask, 0, nullptr);
          SmallVector<int, 8> ExtractMask(NumSubElts);
          std::iota(ExtractMask.begin(), ExtractMask.end(), 0);
          Cost += getShuffleCost(TTI::SK_ExtractSubvector, SubVTy, VTy,
                                 CostKind, ExtractMask, 0, SubVTy);
        }
      } else if (NumElts > 1) {
        // Per member the scalar-SIMD path issues one sub-word load per
        // element (already priced by getMemoryOpCost above) plus a
        // combine/insert chain to pack those loads into the 64-bit register
        // pair.  Each pair takes one combine plus one insert to place the
        // high half, so the repack has (NumElts-1) shuffle-style ops for the
        // "pick lane" step and roughly NumElts/2 more ops for the
        // insert-high step, per member.
        unsigned PerMember = (NumElts - 1) + (NumElts / 2);
        Cost += Factor * PerMember;
      }
    }
  }
  return Cost;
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
