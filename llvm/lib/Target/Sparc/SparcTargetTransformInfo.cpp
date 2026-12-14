//===-- SparcTargetTransformInfo.cpp - SPARC specific TTI -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SparcTargetTransformInfo.h"
#include "SparcMatInt.h"
#include <tuple>

using namespace llvm;

#define DEBUG_TYPE "sparctti"

bool SparcTTIImpl::isLSRCostLess(const TTI::LSRCost &C1,
                                 const TTI::LSRCost &C2) const {
  // Instruction count first. A base add needs a temporary register.
  unsigned C1NumRegs = C1.NumRegs + (C1.NumBaseAdds != 0);
  unsigned C2NumRegs = C2.NumRegs + (C2.NumBaseAdds != 0);
  return std::tie(C1.Insns, C1NumRegs, C1.AddRecCost, C1.NumIVMuls,
                  C1.NumBaseAdds, C1.ScaleCost, C1.ImmCost, C1.SetupCost) <
         std::tie(C2.Insns, C2NumRegs, C2.AddRecCost, C2.NumIVMuls,
                  C2.NumBaseAdds, C2.ScaleCost, C2.ImmCost, C2.SetupCost);
}

// Returns the number of instructions that form Imm. If HasSImm13, the user has
// a simm13 operand for each register-sized part. If HasNot, a 32-bit user can
// take the complement in a register (andn, orn).
static InstructionCost getImmCost(const APInt &Imm, bool Is64Bit,
                                  bool HasSImm13, bool HasNot) {
  unsigned BitWidth = Imm.getBitWidth();
  if (BitWidth > 64)
    return TTI::TCC_Free;
  int64_t Val = Imm.getSExtValue();
  auto IsFree = [HasSImm13](int64_t Part) {
    return Part == 0 || (HasSImm13 && isInt<13>(Part));
  };

  if (Is64Bit && BitWidth > 32)
    return IsFree(Val) ? 0 : SparcMatInt::generateInstSeq(Val).size();

  // Not SparcMatInt: a 32-bit value doesn't need its sign extended to 64 bits.
  unsigned Cost = 0;
  for (int64_t Part : {SignExtend64<32>(Val), BitWidth > 32 ? Val >> 32 : 0}) {
    if (IsFree(Part))
      continue;
    bool IsSETHI = (Part & 0x3ff) == 0 || (HasNot && (~Part & 0x3ff) == 0);
    Cost += isInt<13>(Part) || IsSETHI ? 1 : 2;
  }
  return Cost;
}

InstructionCost
SparcTTIImpl::getIntImmCost(const APInt &Imm, Type *Ty,
                            TTI::TargetCostKind CostKind) const {
  return getImmCost(Imm, ST->is64Bit(), /*HasSImm13=*/false,
                    /*HasNot=*/false);
}

InstructionCost SparcTTIImpl::getIntImmCostInst(unsigned Opcode, unsigned Idx,
                                                const APInt &Imm, Type *Ty,
                                                TTI::TargetCostKind CostKind,
                                                Instruction *Inst) const {
  bool HasSImm13 = Idx == 1;
  switch (Opcode) {
  default:
    return TTI::TCC_Free;
  case Instruction::And:
    // This is srl %reg, 0.
    if (Imm.getBitWidth() == 64 && Imm.isMask(32))
      return TTI::TCC_Free;
    break;
  case Instruction::Mul:
    // These are shifts, but only if the constant is visible.
    if (Imm.isPowerOf2() || Imm.isNegatedPowerOf2())
      return TTI::TCC_Free;
    break;
  case Instruction::Add:
  case Instruction::Sub:
  case Instruction::Or:
  case Instruction::Xor:
  case Instruction::Shl:
  case Instruction::LShr:
  case Instruction::AShr:
  case Instruction::ICmp:
    break;
  case Instruction::Load:
  case Instruction::Store:
  case Instruction::PHI:
  case Instruction::Select:
    HasSImm13 = false;
    break;
  }
  bool HasNot = Opcode == Instruction::And || Opcode == Instruction::Or;
  return getImmCost(Imm, ST->is64Bit(), HasSImm13, HasNot);
}

unsigned SparcTTIImpl::getRegisterClassForType(bool Vector, Type *Ty) const {
  if (Vector)
    return VRRC;
  if (Ty &&
      (Ty->getScalarType()->isFloatTy() || Ty->getScalarType()->isDoubleTy()))
    return FPRRC;
  if (Ty && (Ty->getScalarType()->isFP128Ty()))
    return FP128RRC;
  return GPRRC;
}

unsigned SparcTTIImpl::getNumberOfRegisters(unsigned ClassID) const {
  switch (ClassID) {
  case GPRRC:
    // %g0, %g6, %g7, %o6, %i6, and %i7 are used for special purposes so we
    // discount them here.
    return 26;
  case FPRRC:
    return 32;
  case FP128RRC:
    return 16;
  case VRRC:
    // TODO We have vector capabilities as part of the VIS extensions, but the
    // codegen doesn't currently use it. Revisit this when vector codegen is
    // ready.
    return 0;
  }

  llvm_unreachable("Unsupported register class");
}

TypeSize
SparcTTIImpl::getRegisterBitWidth(TargetTransformInfo::RegisterKind K) const {
  switch (K) {
  case TargetTransformInfo::RGK_Scalar:
    // TODO When targeting V8+ ABI, G and O registers are 64-bit.
    return TypeSize::getFixed(ST->is64Bit() ? 64 : 32);
  case TargetTransformInfo::RGK_FixedWidthVector:
    // TODO We have vector capabilities as part of the VIS extensions, but the
    // codegen doesn't currently use it. Revisit this when vector codegen is
    // ready.
    return TypeSize::getFixed(0);
  case TargetTransformInfo::RGK_ScalableVector:
    return TypeSize::getScalable(0);
  }

  llvm_unreachable("Unsupported register kind");
}
