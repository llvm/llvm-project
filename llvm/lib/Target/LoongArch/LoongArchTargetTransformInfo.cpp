//===-- LoongArchTargetTransformInfo.cpp - LoongArch specific TTI ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This file implements a TargetTransformInfo analysis pass specific to the
/// LoongArch target machine. It uses the target's detailed information to
/// provide more precise answers to certain TTI queries, while letting the
/// target independent and default TTI implementations handle the rest.
///
//===----------------------------------------------------------------------===//

#include "LoongArchTargetTransformInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/CostTable.h"
#include "llvm/CodeGen/ISDOpcodes.h"
#include "llvm/CodeGenTypes/MachineValueType.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/InstructionCost.h"

using namespace llvm;

#define DEBUG_TYPE "loongarchtti"

using CostKindTblEntry = CostTblEntryT<CostKindCosts>;

TypeSize LoongArchTTIImpl::getRegisterBitWidth(
    TargetTransformInfo::RegisterKind K) const {
  TypeSize DefSize = TargetTransformInfoImplBase::getRegisterBitWidth(K);
  switch (K) {
  case TargetTransformInfo::RGK_Scalar:
    return TypeSize::getFixed(ST->is64Bit() ? 64 : 32);
  case TargetTransformInfo::RGK_FixedWidthVector:
    if (ST->hasExtLASX())
      return TypeSize::getFixed(256);
    if (ST->hasExtLSX())
      return TypeSize::getFixed(128);
    [[fallthrough]];
  case TargetTransformInfo::RGK_ScalableVector:
    return DefSize;
  }

  llvm_unreachable("Unsupported register kind");
}

unsigned LoongArchTTIImpl::getNumberOfRegisters(unsigned ClassID) const {
  switch (ClassID) {
  case LoongArchRegisterClass::GPRRC:
    // 30 = 32 GPRs - r0 (zero register) - r21 (non-allocatable)
    return 30;
  case LoongArchRegisterClass::FPRRC:
    return ST->hasBasicF() ? 32 : 0;
  case LoongArchRegisterClass::VRRC:
    return ST->hasExtLSX() ? 32 : 0;
  }
  llvm_unreachable("unknown register class");
}

unsigned LoongArchTTIImpl::getRegisterClassForType(bool Vector,
                                                   Type *Ty) const {
  if (Vector)
    return LoongArchRegisterClass::VRRC;
  if (!Ty)
    return LoongArchRegisterClass::GPRRC;

  Type *ScalarTy = Ty->getScalarType();
  if ((ScalarTy->isFloatTy() && ST->hasBasicF()) ||
      (ScalarTy->isDoubleTy() && ST->hasBasicD())) {
    return LoongArchRegisterClass::FPRRC;
  }

  return LoongArchRegisterClass::GPRRC;
}

unsigned
LoongArchTTIImpl::getMaxInterleaveFactor(ElementCount VF,
                                         bool HasUnorderedReductions) const {
  return ST->getMaxInterleaveFactor();
}

const char *LoongArchTTIImpl::getRegisterClassName(unsigned ClassID) const {
  switch (ClassID) {
  case LoongArchRegisterClass::GPRRC:
    return "LoongArch::GPRRC";
  case LoongArchRegisterClass::FPRRC:
    return "LoongArch::FPRRC";
  case LoongArchRegisterClass::VRRC:
    return "LoongArch::VRRC";
  }
  llvm_unreachable("unknown register class");
}

unsigned LoongArchTTIImpl::getCacheLineSize() const { return 64; }

bool LoongArchTTIImpl::shouldExpandReduction(const IntrinsicInst *II) const {
  switch (II->getIntrinsicID()) {
  default:
    return true;
  case Intrinsic::vector_reduce_add:
  case Intrinsic::vector_reduce_and:
  case Intrinsic::vector_reduce_or:
  case Intrinsic::vector_reduce_smax:
  case Intrinsic::vector_reduce_smin:
  case Intrinsic::vector_reduce_umax:
  case Intrinsic::vector_reduce_umin:
  case Intrinsic::vector_reduce_xor:
    return false;
  }
}

InstructionCost LoongArchTTIImpl::getMemoryOpCost(unsigned Opcode, Type *Src,
                                                  Align Alignment,
                                                  unsigned AddressSpace,
                                                  TTI::TargetCostKind CostKind,
                                                  TTI::OperandValueInfo OpInfo,
                                                  const Instruction *I) const {
  // Vectors narrower than 128 bits are widened, and on LA64 loading or storing
  // one takes a single instruction: FLD.{S/D} or VLDREPL.{B/H} for loads, and
  // VSTELM.{B/H/W/D} for stores. The generic model costs them as scalarized.
  // TODO: LA32 splits 64-bit loads and doesn't use VSTELM.{W/D} for stores.
  auto *VTy = dyn_cast<FixedVectorType>(Src);
  if (CostKind == TTI::TCK_RecipThroughput && ST->is64Bit() &&
      ST->hasExtLSX() && VTy && isPowerOf2_32(VTy->getNumElements())) {
    unsigned Size = VTy->getPrimitiveSizeInBits().getFixedValue();
    EVT VT = getTLI()->getValueType(DL, Src);
    if (Size >= 16 && Size < 128 &&
        getTLI()->getTypeAction(Src->getContext(), VT) ==
            TargetLowering::TypeWidenVector &&
        getTLI()->allowsMemoryAccessForAlignment(Src->getContext(), DL, VT,
                                                 AddressSpace, Alignment))
      return 1;
  }

  return BaseT::getMemoryOpCost(Opcode, Src, Alignment, AddressSpace, CostKind,
                                OpInfo, I);
}

LoongArchTTIImpl::TTI::MemCmpExpansionOptions
LoongArchTTIImpl::enableMemCmpExpansion(bool OptSize, bool IsZeroCmp) const {
  TTI::MemCmpExpansionOptions Options;

  if (!ST->hasUAL())
    return Options;

  Options.MaxNumLoads = TLI->getMaxExpandSizeMemcmp(OptSize);
  Options.NumLoadsPerBlock = IsZeroCmp ? Options.MaxNumLoads : 1;
  Options.AllowOverlappingLoads = true;

  if (IsZeroCmp && ST->hasExtLSX()) {
    if (ST->hasExtLASX())
      Options.LoadSizes.push_back(32);
    Options.LoadSizes.push_back(16);
  }

  if (ST->is64Bit()) {
    Options.LoadSizes.append({8, 4, 2, 1});
    Options.AllowedTailExpansions = {3, 5, 6};
  } else {
    Options.LoadSizes.append({4, 2, 1});
    Options.AllowedTailExpansions = {3};
  }

  return Options;
}

InstructionCost LoongArchTTIImpl::getArithmeticInstrCost(
    unsigned Opcode, Type *Ty, TTI::TargetCostKind CostKind,
    TTI::OperandValueInfo Op1Info, TTI::OperandValueInfo Op2Info,
    ArrayRef<const Value *> Args, const Instruction *CxtI,
    const TargetLibraryInfo *TLibInfo, ArrayRef<const Value *> Scalars) const {

  std::pair<InstructionCost, MVT> LT = getTypeLegalizationCost(Ty);
  int ISD = TLI->InstructionOpcodeToISD(Opcode);

  if (ISD == ISD::FREM) {
    if (isa<ScalableVectorType>(Ty))
      return InstructionCost::getInvalid();
    if (auto *VTy = dyn_cast<FixedVectorType>(Ty)) {
      InstructionCost ScalarCost =
          getArithmeticInstrCost(Opcode, VTy->getScalarType(), CostKind,
                                 Op1Info, Op2Info, Args, CxtI, TLibInfo);
      SmallVector<Type *> Tys(Args.size(), Ty);
      return getScalarizationOverhead(VTy, Args, Tys, CostKind) +
             VTy->getNumElements() * ScalarCost;
    }
    return getCallInstrCost(/*Function=*/nullptr, Ty, {Ty, Ty}, CostKind);
  }

  // Multiply by pow2 simplifies to a shift; multiply by -pow2 simplifies to
  // a shift plus negate (for scalars and uniform vectors). On LA32S/LA64,
  // scalar multiply by {3, 5, 9, 17} lowers to a single ALSL instruction.
  if (ISD == ISD::MUL) {
    const Value *Arg0 = nullptr;
    const Value *Arg1 = nullptr;
    if (Args.size() == 2) {
      Arg0 = Args[0];
      Arg1 = Args[1];
    } else if (CxtI && CxtI->getOpcode() == Instruction::Mul) {
      Arg0 = CxtI->getOperand(0);
      Arg1 = CxtI->getOperand(1);
    }
    auto CostConstMul =
        [&](TTI::OperandValueInfo ConstOp,
            const Value *ConstVal) -> std::optional<InstructionCost> {
      if (!ConstOp.isConstant())
        return std::nullopt;
      if (ConstOp.isPowerOf2() ||
          (ConstOp.isNegatedPowerOf2() &&
           (!LT.second.isVector() || ConstOp.isUniform()))) {
        InstructionCost Cost =
            getArithmeticInstrCost(Instruction::Shl, Ty, CostKind);
        if (ConstOp.isNegatedPowerOf2())
          Cost += getArithmeticInstrCost(Instruction::Sub, Ty, CostKind);
        return Cost;
      }
      if (!LT.second.isVector() && LT.first == 1 && ST->has32S()) {
        if (const auto *CI = dyn_cast_or_null<ConstantInt>(ConstVal)) {
          const APInt &Imm = CI->getValue();
          if (Imm == 3 || Imm == 5 || Imm == 9 || Imm == 17)
            return getArithmeticInstrCost(Instruction::Add, Ty, CostKind);
        }
      }
      return std::nullopt;
    };
    if (auto Cost = CostConstMul(Op2Info, Arg1))
      return *Cost;
    if (auto Cost = CostConstMul(Op1Info, Arg0))
      return *Cost;
  }

  // Signed division/remainder by power-of-two (or negated power-of-two)
  // constants expand to shift/add/mask sequences rather than hardware div/mod:
  //   sdiv X,  2^k -> SRA + SRL + ADD + SRA
  //   sdiv X, -2^k -> SRA + SRL + ADD + SRA + SUB (negate)
  //   srem X, +/-2^k -> SRA + SRL + ADD + AND + SUB
  if ((ISD == ISD::SDIV || ISD == ISD::SREM) && Op2Info.isConstant() &&
      (Op2Info.isPowerOf2() || Op2Info.isNegatedPowerOf2())) {
    InstructionCost AShrCost =
        getArithmeticInstrCost(Instruction::AShr, Ty, CostKind);
    InstructionCost LShrCost =
        getArithmeticInstrCost(Instruction::LShr, Ty, CostKind);
    InstructionCost AddCost =
        getArithmeticInstrCost(Instruction::Add, Ty, CostKind);
    if (ISD == ISD::SREM) {
      InstructionCost AndCost =
          getArithmeticInstrCost(Instruction::And, Ty, CostKind);
      InstructionCost SubCost =
          getArithmeticInstrCost(Instruction::Sub, Ty, CostKind);
      return AShrCost + LShrCost + AddCost + AndCost + SubCost;
    }
    InstructionCost Cost = 2 * AShrCost + LShrCost + AddCost;
    if (Op2Info.isNegatedPowerOf2())
      Cost += getArithmeticInstrCost(Instruction::Sub, Ty, CostKind);
    return Cost;
  }

  // Unsigned division/remainder by power-of-two constants simplify to
  // shifts/masks.
  if ((ISD == ISD::UDIV || ISD == ISD::UREM) && Op2Info.isConstant() &&
      Op2Info.isPowerOf2()) {
    return getArithmeticInstrCost(
        ISD == ISD::UDIV ? Instruction::LShr : Instruction::And, Ty, CostKind);
  }

  // Non-power-of-two uniform constant integer division/remainder lowers to a
  // magic-number multiply-high ([x]vmuh / mulh) plus shift/add fixups whenever
  // MULHS/MULHU is legal for the legalized type.
  if ((ISD == ISD::SDIV || ISD == ISD::UDIV || ISD == ISD::SREM ||
       ISD == ISD::UREM) &&
      Op2Info.isConstant() && (!Ty->isVectorTy() || Op2Info.isUniform()) &&
      (!Ty->isIntegerTy() || LT.first == 1)) {
    bool IsSigned = (ISD == ISD::SDIV || ISD == ISD::SREM);
    if (TLI->isOperationLegal(IsSigned ? ISD::MULHS : ISD::MULHU, LT.second)) {
      InstructionCost MulHCost =
          getArithmeticInstrCost(Instruction::Mul, Ty, CostKind);
      InstructionCost LShrCost =
          getArithmeticInstrCost(Instruction::LShr, Ty, CostKind);
      InstructionCost AddCost =
          getArithmeticInstrCost(Instruction::Add, Ty, CostKind);
      InstructionCost DivCost = MulHCost + LShrCost + AddCost;
      if (IsSigned)
        DivCost += getArithmeticInstrCost(Instruction::AShr, Ty, CostKind);
      // Vector magic-number division must also materialize and broadcast the
      // magic multiplier from GPR into a vector register (e.g. lu12i/ori +
      // [x]vreplgr2vr, which issues on the single-port FMov pipe).
      if (Ty->isVectorTy())
        DivCost += CostKind == TTI::TCK_RecipThroughput ? 4 : 3;
      if (ISD == ISD::SREM || ISD == ISD::UREM) {
        const Value *RemOps[2];
        ArrayRef<const Value *> MulArgs = Args;
        if (MulArgs.size() != 2 && CxtI && CxtI->getType() == Ty &&
            CxtI->getNumOperands() >= 2) {
          RemOps[0] = CxtI->getOperand(0);
          RemOps[1] = CxtI->getOperand(1);
          MulArgs = RemOps;
        }
        InstructionCost RemMulCost =
            getArithmeticInstrCost(Instruction::Mul, Ty, CostKind,
                                   Op1Info.getNoProps(), Op2Info, MulArgs);
        InstructionCost SubCost =
            getArithmeticInstrCost(Instruction::Sub, Ty, CostKind);
        return DivCost + RemMulCost + SubCost;
      }
      return DivCost;
    }
  }

  // Handle expanded wide scalar integer types (e.g. i128 on LA64, i64 on LA32)
  // that require multi-instruction carry chains, schoolbook multiply, or
  // runtime libcalls rather than LT.first independent operations.
  if (Ty->isIntegerTy() && LT.first.isValid() && LT.first > 1) {
    Type *PartTy = Type::getIntNTy(Ty->getContext(), ST->is64Bit() ? 64 : 32);
    switch (ISD) {
    case ISD::SDIV:
    case ISD::UDIV:
    case ISD::SREM:
    case ISD::UREM:
      return getCallInstrCost(/*Function=*/nullptr, Ty, {Ty, Ty}, CostKind);
    case ISD::ADD:
    case ISD::SUB: {
      // Carry/borrow chain across N parts: 3*N - 2 ALU ops (e.g. 4 for i128).
      InstructionCost PartCost =
          getArithmeticInstrCost(Opcode, PartTy, CostKind);
      return (3 * LT.first - 2) * PartCost;
    }
    case ISD::MUL: {
      if (LT.first == 2) {
        // mul + mulhu + 2*mul + 2*add.
        InstructionCost MulPart =
            getArithmeticInstrCost(Instruction::Mul, PartTy, CostKind);
        InstructionCost AddPart =
            getArithmeticInstrCost(Instruction::Add, PartTy, CostKind);
        return 4 * MulPart + 2 * AddPart;
      }
      return getCallInstrCost(/*Function=*/nullptr, Ty, {Ty, Ty}, CostKind);
    }
    default:
      break;
    }
  }

  static const CostKindTblEntry LSXCostTable[]{
      {ISD::ADD, MVT::v16i8, {1, 1, 1, 1}}, // vaddi.b/vadd.b
      {ISD::ADD, MVT::v8i16, {1, 1, 1, 1}}, // vaddi.h/vadd.h
      {ISD::ADD, MVT::v4i32, {1, 1, 1, 1}}, // vaddi.w/vadd.w
      {ISD::ADD, MVT::v2i64, {1, 1, 1, 1}}, // vaddi.d/vadd.d

      {ISD::SUB, MVT::v16i8, {1, 1, 1, 1}}, // vsubi.b/vsub.b
      {ISD::SUB, MVT::v8i16, {1, 1, 1, 1}}, // vsubi.h/vsub.h
      {ISD::SUB, MVT::v4i32, {1, 1, 1, 1}}, // vsubi.w/vsub.w
      {ISD::SUB, MVT::v2i64, {1, 1, 1, 1}}, // vsubi.d/vsub.d

      {ISD::MUL, MVT::v16i8, {2, 4, 1, 1}}, // vmul.b
      {ISD::MUL, MVT::v8i16, {2, 4, 1, 1}}, // vmul.h
      {ISD::MUL, MVT::v4i32, {2, 4, 1, 1}}, // vmul.w
      {ISD::MUL, MVT::v2i64, {2, 4, 1, 1}}, // vmul.d

      {ISD::SDIV, MVT::v16i8, {29, 62, 1, 4}}, // vdiv.b
      {ISD::SDIV, MVT::v8i16, {17, 34, 1, 4}}, // vdiv.h
      {ISD::SDIV, MVT::v4i32, {11, 22, 1, 4}}, // vdiv.w
      {ISD::SDIV, MVT::v2i64, {8, 16, 1, 4}},  // vdiv.d

      {ISD::UDIV, MVT::v16i8, {29, 66, 1, 4}}, // vdiv.bu
      {ISD::UDIV, MVT::v8i16, {17, 36, 1, 4}}, // vdiv.hu
      {ISD::UDIV, MVT::v4i32, {11, 22, 1, 4}}, // vdiv.wu
      {ISD::UDIV, MVT::v2i64, {8, 16, 1, 4}},  // vdiv.du

      {ISD::SREM, MVT::v16i8, {38, 76, 1, 4}}, // vmod.b
      {ISD::SREM, MVT::v8i16, {24, 44, 1, 4}}, // vmod.h
      {ISD::SREM, MVT::v4i32, {17, 27, 1, 4}}, // vmod.w
      {ISD::SREM, MVT::v2i64, {14, 19, 1, 4}}, // vmod.d

      {ISD::UREM, MVT::v16i8, {38, 76, 1, 4}}, // vmod.bu
      {ISD::UREM, MVT::v8i16, {24, 44, 1, 4}}, // vmod.hu
      {ISD::UREM, MVT::v4i32, {17, 28, 1, 4}}, // vmod.wu
      {ISD::UREM, MVT::v2i64, {14, 19, 1, 4}}, // vmod.du

      {ISD::SHL, MVT::v16i8, {1, 1, 1, 1}}, // vslli.b/vsll.b
      {ISD::SHL, MVT::v8i16, {1, 1, 1, 1}}, // vslli.h/vsll.h
      {ISD::SHL, MVT::v4i32, {1, 1, 1, 1}}, // vslli.w/vsll.w
      {ISD::SHL, MVT::v2i64, {1, 1, 1, 1}}, // vslli.d/vsll.d

      {ISD::SRL, MVT::v16i8, {1, 1, 1, 1}}, // vsrli.b/vsrl.b
      {ISD::SRL, MVT::v8i16, {1, 1, 1, 1}}, // vsrli.h/vsrl.h
      {ISD::SRL, MVT::v4i32, {1, 1, 1, 1}}, // vsrli.w/vsrl.w
      {ISD::SRL, MVT::v2i64, {1, 1, 1, 1}}, // vsrli.d/vsrl.d

      {ISD::SRA, MVT::v16i8, {1, 1, 1, 1}}, // vsrai.b/vsra.b
      {ISD::SRA, MVT::v8i16, {1, 1, 1, 1}}, // vsrai.h/vsra.h
      {ISD::SRA, MVT::v4i32, {1, 1, 1, 1}}, // vsrai.w/vsra.w
      {ISD::SRA, MVT::v2i64, {1, 1, 1, 1}}, // vsrai.d/vsra.d

      {ISD::AND, MVT::v16i8, {1, 1, 1, 1}}, // vand.b/vand.v
      {ISD::AND, MVT::v8i16, {1, 1, 1, 1}}, // vand.v
      {ISD::AND, MVT::v4i32, {1, 1, 1, 1}}, // vand.v
      {ISD::AND, MVT::v2i64, {1, 1, 1, 1}}, // vand.v

      {ISD::OR, MVT::v16i8, {1, 1, 1, 1}}, // vori.b/vor.v
      {ISD::OR, MVT::v8i16, {1, 1, 1, 1}}, // vor.v
      {ISD::OR, MVT::v4i32, {1, 1, 1, 1}}, // vor.v
      {ISD::OR, MVT::v2i64, {1, 1, 1, 1}}, // vor.v

      {ISD::XOR, MVT::v16i8, {1, 1, 1, 1}}, // vxori.b/vxor.v
      {ISD::XOR, MVT::v8i16, {1, 1, 1, 1}}, // vxor.v
      {ISD::XOR, MVT::v4i32, {1, 1, 1, 1}}, // vxor.v
      {ISD::XOR, MVT::v2i64, {1, 1, 1, 1}}, // vxor.v

      {ISD::FNEG, MVT::v4f32, {1, 1, 1, 1}}, // vbitrevi.w
      {ISD::FNEG, MVT::v2f64, {1, 1, 1, 1}}, // vbitrevi.d

      {ISD::FADD, MVT::v4f32, {1, 3, 1, 1}}, // vfadd.s
      {ISD::FADD, MVT::v2f64, {1, 3, 1, 1}}, // vfadd.d

      {ISD::FSUB, MVT::v4f32, {1, 3, 1, 1}}, // vfsub.s
      {ISD::FSUB, MVT::v2f64, {1, 3, 1, 1}}, // vfsub.d

      {ISD::FMUL, MVT::v4f32, {2, 5, 1, 1}}, // vfmul.s
      {ISD::FMUL, MVT::v2f64, {2, 5, 1, 1}}, // vfmul.d

      {ISD::FDIV, MVT::v4f32, {11, 22, 1, 4}}, // vfdiv.s
      {ISD::FDIV, MVT::v2f64, {8, 16, 1, 4}},  // vfdiv.d
  };

  if (ST->hasExtLSX()) {
    if (const auto *Entry = CostTableLookup(LSXCostTable, ISD, LT.second))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  static const CostKindTblEntry LASXCostTable[]{
      {ISD::ADD, MVT::v32i8, {1, 1, 1, 1}},  // xvaddi.b/xvadd.b
      {ISD::ADD, MVT::v16i16, {1, 1, 1, 1}}, // xvaddi.h/xvadd.h
      {ISD::ADD, MVT::v8i32, {1, 1, 1, 1}},  // xvaddi.w/xvadd.w
      {ISD::ADD, MVT::v4i64, {1, 1, 1, 1}},  // xvaddi.d/xvadd.d

      {ISD::SUB, MVT::v32i8, {1, 1, 1, 1}},  // xvsubi.b/xvsub.b
      {ISD::SUB, MVT::v16i16, {1, 1, 1, 1}}, // xvsubi.h/xvsub.h
      {ISD::SUB, MVT::v8i32, {1, 1, 1, 1}},  // xvsubi.w/xvsub.w
      {ISD::SUB, MVT::v4i64, {1, 1, 1, 1}},  // xvsubi.d/xvsub.d

      {ISD::MUL, MVT::v32i8, {2, 4, 1, 1}},  // xvmul.b
      {ISD::MUL, MVT::v16i16, {2, 4, 1, 1}}, // xvmul.h
      {ISD::MUL, MVT::v8i32, {2, 4, 1, 1}},  // xvmul.w
      {ISD::MUL, MVT::v4i64, {2, 4, 1, 1}},  // xvmul.d

      {ISD::SDIV, MVT::v32i8, {29, 62, 1, 4}},  // xvdiv.b
      {ISD::SDIV, MVT::v16i16, {17, 34, 1, 4}}, // xvdiv.h
      {ISD::SDIV, MVT::v8i32, {11, 22, 1, 4}},  // xvdiv.w
      {ISD::SDIV, MVT::v4i64, {8, 16, 1, 4}},   // xvdiv.d

      {ISD::UDIV, MVT::v32i8, {29, 66, 1, 4}},  // xvdiv.bu
      {ISD::UDIV, MVT::v16i16, {17, 36, 1, 4}}, // xvdiv.hu
      {ISD::UDIV, MVT::v8i32, {11, 22, 1, 4}},  // xvdiv.wu
      {ISD::UDIV, MVT::v4i64, {8, 16, 1, 4}},   // xvdiv.du

      {ISD::SREM, MVT::v32i8, {38, 76, 1, 4}},  // xvmod.b
      {ISD::SREM, MVT::v16i16, {24, 44, 1, 4}}, // xvmod.h
      {ISD::SREM, MVT::v8i32, {17, 27, 1, 4}},  // xvmod.w
      {ISD::SREM, MVT::v4i64, {14, 19, 1, 4}},  // xvmod.d

      {ISD::UREM, MVT::v32i8, {38, 76, 1, 4}},  // xvmod.bu
      {ISD::UREM, MVT::v16i16, {24, 44, 1, 4}}, // xvmod.hu
      {ISD::UREM, MVT::v8i32, {17, 28, 1, 4}},  // xvmod.wu
      {ISD::UREM, MVT::v4i64, {14, 19, 1, 4}},  // xvmod.du

      {ISD::SHL, MVT::v32i8, {1, 1, 1, 1}},  // xvslli.b/xvsll.b
      {ISD::SHL, MVT::v16i16, {1, 1, 1, 1}}, // xvslli.h/xvsll.h
      {ISD::SHL, MVT::v8i32, {1, 1, 1, 1}},  // xvslli.w/xvsll.w
      {ISD::SHL, MVT::v4i64, {1, 1, 1, 1}},  // xvslli.d/xvsll.d

      {ISD::SRL, MVT::v32i8, {1, 1, 1, 1}},  // xvsrli.b/xvsrl.b
      {ISD::SRL, MVT::v16i16, {1, 1, 1, 1}}, // xvsrli.h/xvsrl.h
      {ISD::SRL, MVT::v8i32, {1, 1, 1, 1}},  // xvsrli.w/xvsrl.w
      {ISD::SRL, MVT::v4i64, {1, 1, 1, 1}},  // xvsrli.d/xvsrl.d

      {ISD::SRA, MVT::v32i8, {1, 1, 1, 1}},  // xvsrai.b/xvsra.b
      {ISD::SRA, MVT::v16i16, {1, 1, 1, 1}}, // xvsrai.h/xvsra.h
      {ISD::SRA, MVT::v8i32, {1, 1, 1, 1}},  // xvsrai.w/xvsra.w
      {ISD::SRA, MVT::v4i64, {1, 1, 1, 1}},  // xvsrai.d/xvsra.d

      {ISD::AND, MVT::v32i8, {1, 1, 1, 1}},  // xvandi.b/xvand.v
      {ISD::AND, MVT::v16i16, {1, 1, 1, 1}}, // xvand.v
      {ISD::AND, MVT::v8i32, {1, 1, 1, 1}},  // xvand.v
      {ISD::AND, MVT::v4i64, {1, 1, 1, 1}},  // xvand.v

      {ISD::OR, MVT::v32i8, {1, 1, 1, 1}},  // xvori.b/xvor.v
      {ISD::OR, MVT::v16i16, {1, 1, 1, 1}}, // xvor.v
      {ISD::OR, MVT::v8i32, {1, 1, 1, 1}},  // xvor.v
      {ISD::OR, MVT::v4i64, {1, 1, 1, 1}},  // xvor.v

      {ISD::XOR, MVT::v32i8, {1, 1, 1, 1}},  // xvxori.b/xvxor.v
      {ISD::XOR, MVT::v16i16, {1, 1, 1, 1}}, // xvxor.v
      {ISD::XOR, MVT::v8i32, {1, 1, 1, 1}},  // xvxor.v
      {ISD::XOR, MVT::v4i64, {1, 1, 1, 1}},  // xvxor.v

      {ISD::FNEG, MVT::v8f32, {1, 1, 1, 1}}, // xvbitrevi.w
      {ISD::FNEG, MVT::v4f64, {1, 1, 1, 1}}, // xvbitrevi.d

      {ISD::FADD, MVT::v8f32, {1, 3, 1, 1}}, // xvfadd.s
      {ISD::FADD, MVT::v4f64, {1, 3, 1, 1}}, // xvfadd.d

      {ISD::FSUB, MVT::v8f32, {1, 3, 1, 1}}, // xvfsub.s
      {ISD::FSUB, MVT::v4f64, {1, 3, 1, 1}}, // xvfsub.d

      {ISD::FMUL, MVT::v8f32, {2, 5, 1, 1}}, // xvfmul.s
      {ISD::FMUL, MVT::v4f64, {2, 5, 1, 1}}, // xvfmul.d

      {ISD::FDIV, MVT::v8f32, {11, 22, 1, 4}}, // xvfdiv.s
      {ISD::FDIV, MVT::v4f64, {8, 16, 1, 4}},  // xvfdiv.d
  };

  if (ST->hasExtLASX()) {
    if (const auto *Entry = CostTableLookup(LASXCostTable, ISD, LT.second))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  static const CostKindTblEntry F64CostTable[]{
      {ISD::FNEG, MVT::f64, {1, 1, 1, 1}},  // fneg.d
      {ISD::FADD, MVT::f64, {1, 3, 1, 1}},  // fadd.d
      {ISD::FSUB, MVT::f64, {1, 3, 1, 1}},  // fsub.d
      {ISD::FMUL, MVT::f64, {2, 5, 1, 1}},  // fmul.d
      {ISD::FDIV, MVT::f64, {9, 12, 1, 4}}, // fdiv.d
  };

  if (ST->hasBasicD()) {
    if (const auto *Entry = CostTableLookup(F64CostTable, ISD, LT.second))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  static const CostKindTblEntry F32CostTable[]{
      {ISD::FNEG, MVT::f32, {1, 1, 1, 1}}, // fneg.s
      {ISD::FADD, MVT::f32, {1, 3, 1, 1}}, // fadd.s
      {ISD::FSUB, MVT::f32, {1, 3, 1, 1}}, // fsub.s
      {ISD::FMUL, MVT::f32, {2, 5, 1, 1}}, // fmul.s
      {ISD::FDIV, MVT::f32, {8, 9, 1, 4}}, // fdiv.s
  };

  if (ST->hasBasicF()) {
    if (const auto *Entry = CostTableLookup(F32CostTable, ISD, LT.second))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  static const CostKindTblEntry LA32CostTable[]{
      {ISD::ADD, MVT::i32, {1, 1, 1, 1}}, // addi.w/add.w
      {ISD::SUB, MVT::i32, {1, 1, 1, 1}}, // subi.w/sub.w
      {ISD::MUL, MVT::i32, {2, 4, 1, 1}}, // mul.w

      {ISD::SDIV, MVT::i32, {11, 24, 1, 4}}, // div.w
      {ISD::UDIV, MVT::i32, {12, 24, 1, 4}}, // div.wu
      {ISD::SREM, MVT::i32, {11, 24, 1, 4}}, // mod.w
      {ISD::UREM, MVT::i32, {12, 24, 1, 4}}, // mod.wu

      {ISD::SHL, MVT::i32, {1, 1, 1, 1}}, // slli.w/sll.w
      {ISD::SRL, MVT::i32, {1, 1, 1, 1}}, // srli.w/srl.w
      {ISD::SRA, MVT::i32, {1, 1, 1, 1}}, // srai.w/sra.w

      {ISD::AND, MVT::i32, {1, 1, 1, 1}}, // andi.w/and.w
      {ISD::OR, MVT::i32, {1, 1, 1, 1}},  // ori.w/or.w
      {ISD::XOR, MVT::i32, {1, 1, 1, 1}}, // xori.w/xor.w
  };

  // On LA64, i32 is promoted to i64 during type legalization, but 32-bit word
  // instructions (e.g. div.w/mod.w) are still selected rather than 64-bit
  // div.d/mod.d (whereas i8/i16 are promoted to i64 and use div.d/mod.d).
  if (LT.second == MVT::i32 || (ST->is64Bit() && Ty->isIntegerTy(32))) {
    if (const auto *Entry = CostTableLookup(LA32CostTable, ISD, MVT::i32))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  static const CostKindTblEntry LA64CostTable[]{
      {ISD::ADD, MVT::i64, {1, 1, 1, 1}}, // addi.d/add.d
      {ISD::SUB, MVT::i64, {1, 1, 1, 1}}, // subi.d/sub.d
      {ISD::MUL, MVT::i64, {2, 4, 1, 1}}, // mul.d

      {ISD::SDIV, MVT::i64, {18, 26, 1, 4}}, // div.d
      {ISD::UDIV, MVT::i64, {18, 26, 1, 4}}, // div.du
      {ISD::SREM, MVT::i64, {18, 26, 1, 4}}, // mod.d
      {ISD::UREM, MVT::i64, {18, 26, 1, 4}}, // mod.du

      {ISD::SHL, MVT::i64, {1, 1, 1, 1}}, // slli.d/sll.d
      {ISD::SRL, MVT::i64, {1, 1, 1, 1}}, // srli.d/srl.d
      {ISD::SRA, MVT::i64, {1, 1, 1, 1}}, // srai.d/sra.d

      {ISD::AND, MVT::i64, {1, 1, 1, 1}}, // andi.d/and.d
      {ISD::OR, MVT::i64, {1, 1, 1, 1}},  // ori.d/or.d
      {ISD::XOR, MVT::i64, {1, 1, 1, 1}}, // xori.d/xor.d
  };

  if (ST->is64Bit()) {
    if (const auto *Entry = CostTableLookup(LA64CostTable, ISD, LT.second))
      if (auto KindCost = Entry->Cost[CostKind])
        return LT.first * *KindCost;
  }

  // Fallback to the default implementation.
  return BaseT::getArithmeticInstrCost(Opcode, Ty, CostKind, Op1Info, Op2Info,
                                       Args, CxtI, TLibInfo, Scalars);
}

// Returns true if Ty is a fixed vector type held in a single LSX/LASX register.
static bool isSingleVRegType(const LoongArchSubtarget *ST, Type *Ty) {
  auto *VTy = dyn_cast<FixedVectorType>(Ty);
  if (!VTy)
    return false;
  unsigned Bits = VTy->getPrimitiveSizeInBits().getFixedValue();
  return (Bits == 128 && ST->hasExtLSX()) || (Bits == 256 && ST->hasExtLASX());
}

InstructionCost LoongArchTTIImpl::getVectorInstrCost(
    unsigned Opcode, Type *Val, TTI::TargetCostKind CostKind, unsigned Index,
    const Value *Op0, const Value *Op1, TTI::VectorInstrContext VIC) const {
  // Element 0 of a floating-point vector is the aliased FPR, so extracting it
  // is free.
  if (Opcode == Instruction::ExtractElement && Index == 0 &&
      Val->getScalarType()->isFloatingPointTy() && isSingleVRegType(ST, Val))
    return 0;
  return BaseT::getVectorInstrCost(Opcode, Val, CostKind, Index, Op0, Op1, VIC);
}

InstructionCost LoongArchTTIImpl::getShuffleCost(
    TTI::ShuffleKind Kind, VectorType *DstTy, VectorType *SrcTy,
    TTI::TargetCostKind CostKind, ArrayRef<int> Mask, int Index,
    VectorType *SubTp, ArrayRef<const Value *> Args, const Instruction *CxtI,
    TTI::VectorInstrContext VIC) const {
  if (isSingleVRegType(ST, SrcTy) && DstTy == SrcTy) {
    Kind = improveShuffleKindFromMask(Kind, Mask, SrcTy, Index, SubTp);
    unsigned EltBits = SrcTy->getScalarSizeInBits();
    bool Is128 = SrcTy->getPrimitiveSizeInBits().getFixedValue() == 128;
    switch (Kind) {
    case TTI::SK_Broadcast:
      // [x]vreplvei.{b/h/w/d}, xvreplve0.{b/h/w/d}, [x]vreplgr2vr.{b/h/w/d}.
      return 1;
    case TTI::SK_Reverse:
    case TTI::SK_PermuteSingleSrc:
      // vshuf4i.{w/d} handles any single-source permutation of 32/64-bit
      // elements within a 128-bit register.
      if (Is128 && EltBits >= 32)
        return 1;
      break;
    default:
      break;
    }
  }
  return BaseT::getShuffleCost(Kind, DstTy, SrcTy, CostKind, Mask, Index, SubTp,
                               Args, CxtI, VIC);
}

InstructionCost LoongArchTTIImpl::getPartialReductionCost(
    unsigned Opcode, Type *InputTypeA, Type *InputTypeB, Type *AccumType,
    ElementCount VF, TTI::PartialReductionExtendKind OpAExtend,
    TTI::PartialReductionExtendKind OpBExtend, std::optional<unsigned> BinOp,
    TTI::TargetCostKind CostKind, std::optional<FastMathFlags> FMF) const {
  InstructionCost Invalid = InstructionCost::getInvalid();

  if (CostKind != TTI::TCK_RecipThroughput)
    return Invalid;

  if (Opcode != Instruction::Add)
    return Invalid;

  // LoongArch only supports fixed-length vector now.
  if (!ST->hasExtLSX() || VF.isScalable())
    return Invalid;

  // We only support multiply binary operations for now, and for muls we
  // require the types being extended to be the same.
  if (InputTypeA != InputTypeB)
    return Invalid;

  if (!BinOp || *BinOp != Instruction::Mul)
    return Invalid;

  // Must be sext or zext, different extend type is allowed for SUMLA.
  if (OpAExtend == TTI::PR_None || OpBExtend == TTI::PR_None)
    return Invalid;

  unsigned Ratio =
      AccumType->getScalarSizeInBits() / InputTypeA->getScalarSizeInBits();
  if (VF.getKnownMinValue() <= Ratio)
    return Invalid;

  VectorType *InputVectorType = VectorType::get(InputTypeA, VF);
  VectorType *AccumVectorType =
      VectorType::get(AccumType, VF.divideCoefficientBy(Ratio));
  // We don't yet support all kinds of legalization.
  auto TC = TLI->getTypeConversion(AccumVectorType->getContext(),
                                   EVT::getEVT(AccumVectorType));
  switch (TC.first) {
  default:
    return Invalid;
  case TargetLowering::TypeLegal:
  case TargetLowering::TypePromoteInteger:
  case TargetLowering::TypeSplitVector:
    // The legalised type (e.g. after splitting) must be legal too.
    if (TLI->getTypeAction(AccumVectorType->getContext(), TC.second) !=
        TargetLowering::TypeLegal)
      return Invalid;
    break;
  }

  std::pair<InstructionCost, MVT> AccumLT =
      getTypeLegalizationCost(AccumVectorType);
  std::pair<InstructionCost, MVT> InputLT =
      getTypeLegalizationCost(InputVectorType);

  // A legal i8->i32 partial reduction will be lowered into:
  //   vmulwev.h.b[u] + vmulwod.h.b[u] + 2 x vhaddw.w[u].h[u] + 2 x vadd.w
  // The estimate recip-throughput is 10.
  InstructionCost Cost = InputLT.first * TTI::TCC_Basic * 10;
  unsigned Bits = AccumLT.second.getSizeInBits();
  if (AccumLT.second.getScalarType() == MVT::i32 &&
      InputLT.second.getScalarType() == MVT::i8)
    if ((ST->hasExtLASX() && Bits <= 256) || (ST->hasExtLSX() && Bits <= 128))
      return Cost;

  return BaseT::getPartialReductionCost(Opcode, InputTypeA, InputTypeB,
                                        AccumType, VF, OpAExtend, OpBExtend,
                                        BinOp, CostKind, FMF);
}

bool LoongArchTTIImpl::shouldTreatInstructionLikeSelect(const Instruction *I,
                                                        bool IsLeader) const {
  if (ST->getCLOpts().or_like_select) {
    // For the binary operators (e.g. or) we need to be more careful than
    // selects, here we only transform them if they are already at a natural
    // break point in the code - the end of a block with an unconditional
    // terminator - or join a group that is converted anyway.
    if (I->getOpcode() == Instruction::Or &&
        (!IsLeader || isa<UncondBrInst>(I->getNextNode())))
      return true;

    if (I->getOpcode() == Instruction::Add ||
        I->getOpcode() == Instruction::Sub)
      return true;
  }
  return BaseT::shouldTreatInstructionLikeSelect(I, IsLeader);
}
