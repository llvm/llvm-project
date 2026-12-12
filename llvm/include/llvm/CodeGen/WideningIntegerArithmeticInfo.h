//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the declaration of the WideningIntegerSolutionInfo class,
/// which is used to specify all the arguments that a solution of
/// WideningIntegerArithmetic class requires.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_WIDENINGINTEGERARITHMETICINFO_H
#define LLVM_CODEGEN_WIDENINGINTEGERARITHMETICINFO_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instruction.h"
#include "llvm/Support/InstructionCost.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm {

class Value;

enum class IntegerFillType { SIGN, ZEROS, ANYTHING, UNDEFINED, PENDING };

enum class WIAKind {
  WIAK_BINOP,
  WIAK_PHI,
  WIAK_UNOP,
  WIAK_FILL,
  WIAK_WIDEN,
  WIAK_WIDEN_GARBAGE,
  WIAK_NARROW,
  WIAK_DROP_EXT,
  WIAK_DROP_LOCOPY,
  WIAK_DROP_LOIGNORE,
  WIAK_EXTLO,
  WIAK_SUBSUME_FILL,
  WIAK_SUBSUME_INDEX,
  WIAK_NATURAL,
  WIAK_STORE,
  WIAK_CONSTANT,
  WIAK_LIT,
  WIAK_LOAD,
  WIAK_UNKNOWN,
  WIAK_ICMP,
  WIAK_NOOP,
  WIAK_SWITCH,
  WIAK_RET,
  WIAK_SELECT,
};

/// Describes a candidate solution for widening integer arithmetic,
/// including opcodes, widths, fills information and cost.
class WideningIntegerSolutionInfo {
public:
  // We care only about integer arithmetic instructions.
  unsigned Opcode;
  // The new Opcode that has *this* as an operand.
  unsigned NewOpcode;
  // Fill type for the upper bits of the expression,
  // it can be zero, one or garbage.
  IntegerFillType FillType;     // τ.
  unsigned short FillTypeWidth; // n, where τ[n] indicates
                                // the lower bits of the instruction
                                // with fillType τ.
  // The current width of the instruction's destination operand.
  unsigned short Width;
  // The updated width of the instruction's destination operand.
  unsigned short UpdatedWidth;
  // The cost of the solution.
  InstructionCost Cost;
  // Pointer to the Value/Value that mapped to this solutionInfo.
  Value *V;
  // The kind of this Solution.
  WIAKind Kind;
  SmallVector<WideningIntegerSolutionInfo *, 4> Operands;
  unsigned short UpdatedICmpWidth = 0;

  ~WideningIntegerSolutionInfo() = default;
  WideningIntegerSolutionInfo(unsigned Opc, unsigned NewOpc,
                              IntegerFillType FillTy,
                              unsigned short FillTyWidth, unsigned short W,
                              unsigned short UpdatedW, InstructionCost C,
                              WIAKind WKind, Value *NewV)
      : Opcode(Opc), NewOpcode(NewOpc), FillType(FillTy),
        FillTypeWidth(FillTyWidth), Width(W), UpdatedWidth(UpdatedW), Cost(C),
        V(NewV), Kind(WKind) {}

  // We don't need copy or move constructors we use BumpPtrAllocator
  // and we copy pointers into the collections, that's cheap.
  WideningIntegerSolutionInfo(WideningIntegerSolutionInfo const &) = delete;
  WideningIntegerSolutionInfo &
  operator=(WideningIntegerSolutionInfo const &) = delete;

  WideningIntegerSolutionInfo(WideningIntegerSolutionInfo &&) = delete;
  WideningIntegerSolutionInfo &
  operator=(WideningIntegerSolutionInfo &&) = delete;

  // For the ICmp instruction we only optimize for the compare width,
  // not the return width.
  unsigned short getEffectiveWidth() const {
    return Kind == WIAKind::WIAK_ICMP ? UpdatedICmpWidth : UpdatedWidth;
  }

}; // WideningIntegerSolutionInfo

inline raw_ostream &operator<<(raw_ostream &Out,
                               WideningIntegerSolutionInfo const &Sol) {
  constexpr unsigned FillInstOpcode = Instruction::OtherOpsEnd;
  constexpr unsigned ConstantIntOpcode = FillInstOpcode + 1;

  static constexpr StringRef WIAKindNames[] = {
      "WIAK_BINOP",         "WIAK_PHI",      "WIAK_UNOP",
      "WIAK_FILL",          "WIAK_WIDEN",    "WIAK_WIDEN_GARBAGE",
      "WIAK_NARROW",        "WIAK_DROP_EXT", "WIAK_DROP_LOCOPY",
      "WIAK_DROP_LOIGNORE", "WIAK_EXTLO",    "WIAK_SUBSUME_FILL",
      "WIAK_SUBSUME_INDEX", "WIAK_NATURAL",  "WIAK_STORE",
      "WIAK_CONSTANT",      "WIAK_LIT",      "WIAK_LOAD",
      "WIAK_UNKNOWN",       "WIAK_ICMP",     "WIAK_NOOP",
      "WIAK_SWITCH",        "WIAK_RET",      "WIAK_SELECT"};

  auto GetOpcodeName = [](unsigned Opcode) -> StringRef {
    switch (Opcode) {
    case FillInstOpcode:
      return "FillInst";
    case ConstantIntOpcode:
      return "ConstantInt";
    case 0:
      return "Empty Instr";
    default:
      if (Opcode >= Instruction::TermOpsBegin &&
          Opcode < Instruction::OtherOpsEnd)
        return Instruction::getOpcodeName(Opcode);
      return "UnknownOpc";
    }
  };

  Out << "\tOldOpcode: " << GetOpcodeName(Sol.Opcode) << '\n';
  Out << "\tOldOpcode in number: " << Sol.Opcode << '\n';
  Out << "\tNewOpcode: " << GetOpcodeName(Sol.NewOpcode) << '\n';
  Out << "\tWIA Kind : " << WIAKindNames[static_cast<unsigned>(Sol.Kind)]
      << '\n';
  Out << "\tFillType: " << static_cast<unsigned>(Sol.FillType) << '\n';
  Out << "\tFillTypeWidth: " << Sol.FillTypeWidth << '\n';
  Out << "\tOldWidth: " << Sol.Width << '\n';
  Out << "\tUpdatedWidth: " << Sol.UpdatedWidth << '\n';
  Out << "\tCost : " << Sol.Cost << '\n';
  if (Sol.Kind == WIAKind::WIAK_ICMP) {
    Out << "\tUpdatedIcmpWidth : " << Sol.UpdatedICmpWidth << '\n';
  }
  return Out;
}

} // namespace llvm

#endif // LLVM_CODEGEN_WIDENINGINTEGERARITHMETICINFO_H
