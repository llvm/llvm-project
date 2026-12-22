//===-- TargetMacroFusion.td - Target Macro Fusion ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the TableGen-based macro fusion classes.

// IsFirst selects which instruction owns the operand. Named references
// require the same single-slot layout for all opcodes matched on that side.
class FusionOperand<bit isFirst> {
  bit IsFirst = isFirst;
  int Index = ?;
  string Name = ?;
}
class FirstOp<int index> : FusionOperand<true> {
  let Index = index;
}
class SecondOp<int index> : FusionOperand<false> {
  let Index = index;
}
class FirstNamedOp<string name> : FusionOperand<true> {
  let Name = name;
}
class SecondNamedOp<string name> : FusionOperand<false> {
  let Name = name;
}

class FusionPredicate;

// Apply an MCInstPredicate to the instruction selected by IsFirst.
class FusionInstPredicate<bit isFirst, MCInstPredicate pred> : FusionPredicate {
  bit IsFirst = isFirst;
  MCInstPredicate Predicate = pred;
}
class FirstInstPredicate<MCInstPredicate pred>
  : FusionInstPredicate<true, pred>;
class SecondInstPredicate<MCInstPredicate pred>
  : FusionInstPredicate<false, pred>;

// Indicates that the destination register of `FirstMI` should have one use if
// it is a virtual register.
class OneUsePred : FusionPredicate;
def OneUse : OneUsePred;

class OneUseAt<FusionOperand operand> : FusionPredicate {
  FusionOperand Operand = operand;
}

// Compare registers within one instruction. Skip the comparison when the
// first operand is virtual.
class FirstInstHasSameReg<int firstOpIdx, int secondOpIdx> : FusionPredicate {
  int FirstOpIdx = firstOpIdx;
  int SecondOpIdx = secondOpIdx;
}
class SecondInstHasSameReg<int firstOpIdx, int secondOpIdx> : FusionPredicate {
  int FirstOpIdx = firstOpIdx;
  int SecondOpIdx = secondOpIdx;
}

// Compare register operands of the first and second instructions.
class TieReg<int firstOpIdx, int secondOpIdx> : FusionPredicate {
  int FirstOpIdx = firstOpIdx;
  int SecondOpIdx = secondOpIdx;
}

class FusionOperandComparison<FusionOperand lhs, FusionOperand rhs>
  : FusionPredicate {
  FusionOperand LHS = lhs;
  FusionOperand RHS = rhs;
}
class SameReg<FusionOperand lhs, FusionOperand rhs>
  : FusionOperandComparison<lhs, rhs>;
class DifferentReg<FusionOperand lhs, FusionOperand rhs>
  : FusionOperandComparison<lhs, rhs>;
class ImmLE<FusionOperand lhs, FusionOperand rhs>
  : FusionOperandComparison<lhs, rhs>;

// The function takes TII, STI, FirstMI and SecondMI by const reference, and
// Dep by pointer. It returns true if the pair satisfies the predicate.
class FusionPredicateWithFn<string name> : FusionPredicate {
  string Function = name;
}

class FusionAll<list<FusionPredicate> predicates> : FusionPredicate {
  list<FusionPredicate> Predicates = predicates;
}

// Apply the same MCInstPredicate to the first instruction, then the second.
class BothInstPredicate<MCInstPredicate pred>
  : FusionAll<[FirstInstPredicate<pred>, SecondInstPredicate<pred>]>;

class FusionAny<list<FusionPredicate> predicates> : FusionPredicate {
  list<FusionPredicate> Predicates = predicates;
}

// Try the whole group with the original operands and with one legal swap
// involving Operand. Only operand-based predicates may be used in the group.
class WithCommute<FusionOperand operand, list<FusionPredicate> predicates>
  : FusionPredicate {
  FusionOperand Operand = operand;
  list<FusionPredicate> Predicates = predicates;
}

// SecondPred is also used to probe a candidate when the first instruction
// is unknown. FirstPred and Predicates require both instructions.
// Anonymous definitions use the feature name. Name additional definitions
// explicitly to share the same feature.
class FusionFor<SubtargetFeature feature, MCInstPredicate firstPred,
                MCInstPredicate secondPred,
                list<FusionPredicate> predicates = []> {
  SubtargetFeature Feature = feature;
  MCInstPredicate FirstPred = firstPred;
  MCInstPredicate SecondPred = secondPred;
  list<FusionPredicate> Predicates = predicates;
  bit AllowNonDataDep = false;

  // Enable at least one scheduling stage. The generated matchers use the
  // NoVRegs machine function property to distinguish the two stages.
  bit RunPreRA = true;
  bit RunPostRA = true;
}
