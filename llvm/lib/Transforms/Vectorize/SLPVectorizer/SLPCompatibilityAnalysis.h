//===- SLPCompatibilityAnalysis.h - SLP same-opcode helpers ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Internal header used by SLPVectorizer.cpp. It declares the same-opcode
// compatibility primitives that decide whether a group of values can be
// treated as sharing the same (or an interchangeable/alternate) opcode. These
// do not depend on BoUpSLP or any other SLP-private type.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPCOMPATIBILITYANALYSIS_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPCOMPATIBILITYANALYSIS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitmaskEnum.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"

#include <cstdint>
#include <utility>

namespace llvm {
class APInt;
class BasicBlock;
class Constant;
class ConstantInt;
class DominatorTree;
class LoopInfo;
class TargetLibraryInfo;
class Value;
} // namespace llvm

namespace llvm::slpvectorizer {

/// \returns true if \p Opcode is allowed as part of the main/alternate
/// instruction for SLP vectorization.
///
/// Example of unsupported opcode is SDIV that can potentially cause UB if the
/// "shuffled out" lane would result in division by zero.
bool isValidForAlternation(unsigned Opcode);

/// Helper class that determines VL can use the same opcode.
/// Alternate instruction is supported. In addition, it supports interchangeable
/// instruction. An interchangeable instruction is an instruction that can be
/// converted to another instruction with same semantics. For example, x << 1 is
/// equal to x * 2. x * 1 is equal to x | 0.
class BinOpSameOpcodeHelper {
  using MaskType = std::uint_fast32_t;
  /// Sort SupportedOp because it is used by binary_search.
  constexpr static unsigned SupportedOp[] = {
      Instruction::Add, Instruction::FAdd, Instruction::Sub,  Instruction::FSub,
      Instruction::Mul, Instruction::Shl,  Instruction::AShr, Instruction::And,
      Instruction::Or,  Instruction::Xor};
  static_assert(llvm::is_sorted_constexpr(SupportedOp) &&
                "SupportedOp is not sorted.");
  enum : MaskType {
    ShlBIT = 1,
    AShrBIT = 1 << 1,
    MulBIT = 1 << 2,
    AddBIT = 1 << 3,
    SubBIT = 1 << 4,
    AndBIT = 1 << 5,
    OrBIT = 1 << 6,
    XorBIT = 1 << 7,
    FAddBIT = 1 << 8,
    FSubBIT = 1 << 9,
    MainOpBIT = 1 << 10,
    LLVM_MARK_AS_BITMASK_ENUM(MainOpBIT)
  };
  /// Return a non-nullptr if either operand of I is a ConstantInt (for the
  /// integer opcodes) or a ConstantFP (for FAdd/FSub).
  /// The second return value represents the operand position. We check the
  /// right-hand side first (1). If the right hand side is not a constant and
  /// the instruction is neither Sub, FSub, Shl, nor AShr, we then check the
  /// left hand side (0).
  static std::pair<Constant *, unsigned>
  isBinOpWithConstant(const Instruction *I);
  struct InterchangeableInfo {
    const Instruction *I = nullptr;
    /// The bit it sets represents whether MainOp can be converted to.
    MaskType Mask = MainOpBIT | XorBIT | OrBIT | AndBIT | SubBIT | AddBIT |
                    MulBIT | AShrBIT | ShlBIT | FSubBIT | FAddBIT;
    /// We cannot create an interchangeable instruction that does not exist in
    /// VL. For example, VL [x + 0, y * 1] can be converted to [x << 0, y << 0],
    /// but << does not exist in VL. In the end, we convert VL to [x * 1, y *
    /// 1]. SeenBefore is used to know what operations have been seen before.
    MaskType SeenBefore = 0;
    InterchangeableInfo(const Instruction *I) : I(I) {}
    /// Return false allows BinOpSameOpcodeHelper to find an alternate
    /// instruction. Directly setting the mask will destroy the mask state,
    /// preventing us from determining which instruction it should convert to.
    bool trySet(MaskType OpcodeInMaskForm, MaskType InterchangeableMask);
    bool equal(unsigned Opcode) {
      return Opcode == I->getOpcode() && trySet(MainOpBIT, MainOpBIT);
    }
    unsigned getOpcode() const;
    bool hasDefinedOpcode() const { return (Mask & SeenBefore) > 0; }
    /// Return true if the instruction can be converted to \p Opcode.
    bool hasCandidateOpcode(unsigned Opcode) const;
    SmallVector<Value *> getOperand(const Instruction *To) const;
  };
  InterchangeableInfo MainOp;
  InterchangeableInfo AltOp;
  bool isValidForAlternation(const Instruction *I) const;
  bool initializeAltOp(const Instruction *I);

public:
  BinOpSameOpcodeHelper(const Instruction *MainOp,
                        const Instruction *AltOp = nullptr)
      : MainOp(MainOp), AltOp(AltOp) {}
  bool add(const Instruction *I);
  unsigned getMainOpcode() const { return MainOp.getOpcode(); }
  bool hasDefinedMainOpcode() const { return MainOp.hasDefinedOpcode(); }
  /// Checks if the list of potential opcodes includes \p Opcode.
  bool hasCandidateOpcode(unsigned Opcode) const {
    return MainOp.hasCandidateOpcode(Opcode);
  }
  bool hasAltOp() const { return AltOp.I; }
  unsigned getAltOpcode() const {
    return hasAltOp() ? AltOp.getOpcode() : getMainOpcode();
  }
  bool hasDefinedAltOpcode() const {
    return !hasAltOp() || AltOp.hasDefinedOpcode();
  }
  SmallVector<Value *> getOperand(const Instruction *I) const {
    return MainOp.getOperand(I);
  }
};

/// Helper class that determines whether a list of integer comparisons can
/// share a single predicate. InstCombine canonicalizes single-element and
/// single-complement range comparisons to eq/ne at the type boundaries
/// (e.g. x <u 1 becomes x == 0); such lanes are interchangeable with the
/// rest of the list by adjusting the compared constant. InstCombine also
/// canonicalizes icmp ne (and X, 1), 0 to trunc X to i1, such lanes are
/// treated as the original comparison or as icmp eq (and X, 1), 1. An i1
/// constant lane is the comparison of constants with any predicate.
class CmpSamePredicateHelper {
  using MaskType = std::uint16_t;
  /// Bit i represents predicate ICMP_EQ + i.
  static constexpr unsigned NumPreds = CmpInst::ICMP_SLE - CmpInst::ICMP_EQ + 1;
  static constexpr MaskType AllPreds = (1 << NumPreds) - 1;
  /// Intersection of the per-lane convertible predicate sets.
  MaskType Mask = AllPreds;
  /// Predicates present in the list natively. The shared predicate must be
  /// one of them: the main op must be an actual instruction with this
  /// predicate.
  MaskType SeenBefore = 0;

  static constexpr MaskType getBit(CmpInst::Predicate P) {
    return static_cast<MaskType>(1) << (P - CmpInst::ICMP_EQ);
  }
  /// Returns the mask of the predicates that can express the comparison
  /// (Pred, X, C) with an adjusted constant C, including Pred itself.
  static MaskType getFormsMask(CmpInst::Predicate Pred, const APInt &C);
  /// Returns the constant of the (Pred, X, C') form equivalent to the
  /// boundary family (IsComplement, K). Pred must be in the family mask.
  static APInt getFamilyConstant(bool IsComplement, const APInt &K,
                                 CmpInst::Predicate Pred);
  /// Returns the mask of the predicates that can express the comparison
  /// lane \p V, or 0 if \p V is not a comparison lane.
  static MaskType getLaneMask(const Value *V);

public:
  /// Intersects the convertible predicate set of the comparison lane \p V
  /// (an icmp, a trunc to i1 or an i1 constant) with the running set.
  /// Returns false when the intersection becomes empty.
  bool add(const Value *V);
  /// Returns the shared predicate, preferring the predicate of
  /// \p Preferred when the whole list can use it, or BAD_ICMP_PREDICATE
  /// when the list cannot share a natively present predicate.
  CmpInst::Predicate getPredicate(const ICmpInst *Preferred) const;
  /// Returns the predicate the whole list can share, or BAD_ICMP_PREDICATE
  /// when it cannot share a natively present predicate.
  static CmpInst::Predicate getSharedPredicate(ArrayRef<Value *> VL,
                                               const ICmpInst *Preferred);
  /// Checks if the comparison lane \p I is the bit test of the single use
  /// and A, B != 0 or and A, B == 0, or trunc X to i1, which is
  /// and X, 1 != 0.
  static bool isBitTest(const Instruction *I);
  /// Checks if the comparison lane \p V can be expressed with the predicate
  /// \p Pred by adjusting its constant operand.
  static bool canConvertTo(const Value *V, CmpInst::Predicate Pred);
  /// Returns the adjusted constant operand expressing the comparison lane
  /// \p I with the predicate \p Pred, or nullptr if not convertible or if
  /// \p I is a compare already using \p Pred.
  static Constant *getAdjustedConstant(const Instruction *I,
                                       CmpInst::Predicate Pred);
  /// Returns the constant operands expressing the i1 constant lane \p V as
  /// the comparison \p Cmp.
  static SmallVector<Value *> getConstantLaneOperands(const Value *V,
                                                      const ICmpInst *Cmp);
};

/// Checks if \p I is a call to llvm.fma or llvm.fmuladd.
bool isFMAOrFMulAdd(const Instruction *I);

/// Checks if \p I is a call to llvm.sadd_sat or llvm.uadd_sat.
bool isSatAdd(const Instruction *I);

/// Checks if \p I is a call to llvm.usub_sat or llvm.ssub_sat.
bool isSatSub(const Instruction *I);

/// How the FP identity ops of the copyable lanes produce the lane values:
/// exactly, inexactly (a NaN may be quieted and a subnormal flushed, so the
/// vector is valid only for FP math) or with the original values blended in.
enum class FPCopyables { Exact, Inexact, Blended };

/// Main data required for vectorization of instructions.
class InstructionsState {
  /// MainOp and AltOp are primarily determined by getSameOpcode. Currently,
  /// only BinaryOperator, CastInst, and CmpInst support alternate instructions
  /// (i.e., AltOp is not equal to MainOp; this can be checked using
  /// isAltShuffle).
  /// A rare exception is TrySplitNode, where the InstructionsState is derived
  /// from getMainAltOpsNoStateVL.
  /// For those InstructionsState that use alternate instructions, the resulting
  /// vectorized output ultimately comes from a shufflevector. For example,
  /// given a vector list (VL):
  /// VL[0] = add i32 a, e
  /// VL[1] = sub i32 b, f
  /// VL[2] = add i32 c, g
  /// VL[3] = sub i32 d, h
  /// The vectorized result would be:
  /// intermediated_0 = add <4 x i32> <a, b, c, d>, <e, f, g, h>
  /// intermediated_1 = sub <4 x i32> <a, b, c, d>, <e, f, g, h>
  /// result = shufflevector <4 x i32> intermediated_0,
  ///                        <4 x i32> intermediated_1,
  ///                        <4 x i32> <i32 0, i32 5, i32 2, i32 7>
  /// Since shufflevector is used in the final result, when calculating the cost
  /// (getEntryCost), we must account for the usage of shufflevector in
  /// GetVectorCost.
  Instruction *MainOp = nullptr;
  Instruction *AltOp = nullptr;
  /// Whether the instruction state represents copyable instructions.
  bool HasCopyables = false;
  /// Maximal number of the operands modeling the copyable values.
  static constexpr unsigned MaxCopyableOps = 3;
  /// Bitmask of the operands modeling the copyable values: the addend for
  /// fma/fmuladd (retried with a multiplicand), the selected arm(s) for select,
  /// the first operand otherwise.
  uint8_t CopyableOpMask = 1u << 0;
  /// Whether copyable single-use fmuls/fadds are modeled as
  /// fmuladd(a, b, -0.0)/fmuladd(1.0, a, b), absorbing the binop instead of
  /// computing and gathering its result.
  bool AbsorbCopyableFMulOrFAdd = false;
  /// Or-like lanes contribute the condition and true value, not the select.
  bool HasOrLikeSelectCopyables = false;
  /// How the FP identity ops produce the values of the copyable lanes.
  FPCopyables FPCopyablesKind = FPCopyables::Exact;
  /// Whether the matching instructions are in different blocks of a region,
  /// so the instructions from other blocks are not copyable.
  bool IsRegion = false;

  /// Returns the initial operand mask of the copyable values for \p MainOp.
  static uint8_t getDefaultCopyableOpMask(const Instruction *MainOp) {
    if (isa<SelectInst>(MainOp) || isSatAdd(MainOp))
      return 1u << 1;
    if (isFMAOrFMulAdd(MainOp))
      return 1u << 2;
    return 1u << 0;
  }

public:
  Instruction *getMainOp() const {
    assert(valid() && "InstructionsState is invalid.");
    return MainOp;
  }

  Instruction *getAltOp() const {
    assert(valid() && "InstructionsState is invalid.");
    return AltOp;
  }

  /// The main/alternate opcodes for the list of instructions.
  unsigned getOpcode() const { return getMainOp()->getOpcode(); }

  unsigned getAltOpcode() const { return getAltOp()->getOpcode(); }

  /// Some of the instructions in the list have alternate opcodes.
  bool isAltShuffle() const { return getMainOp() != getAltOp(); }

  /// Checks if \p I is the same operation as \p Op, distinguishing calls by
  /// intrinsic ID (all calls share the Call opcode, so e.g. umax != smax).
  static bool isSameOperation(const Instruction *I, const Instruction *Op);

  /// Checks if the instruction matches either the main or alternate opcode.
  /// \returns
  /// - MainOp if \param I matches MainOp's opcode directly or can be converted
  /// to it
  /// - AltOp if \param I matches AltOp's opcode directly or can be converted to
  /// it
  /// - nullptr if \param I cannot be matched or converted to either opcode
  Instruction *getMatchingMainOpOrAltOp(Instruction *I) const;

  /// Checks if main/alt instructions are shift operations.
  bool isShiftOp() const {
    return getMainOp()->isShift() && getAltOp()->isShift();
  }

  /// Checks if main/alt instructions are bitwise logic operations.
  bool isBitwiseLogicOp() const {
    return getMainOp()->isBitwiseLogicOp() && getAltOp()->isBitwiseLogicOp();
  }

  /// Checks if main/alt instructions are mul/div/rem/fmul/fdiv/frem operations.
  bool isMulDivLikeOp() const;

  /// Checks if main/alt instructions are add/sub/fadd/fsub operations.
  bool isAddSubLikeOp() const;

  /// Checks for an add/sub-like operation or an fneg, which models a
  /// flattened fadd reduction chain link: the link is dropped and its
  /// operand joins a sign-flipped combine, which may form an fma as well.
  bool isAddSubOrFNegLikeOp() const;

  /// Checks if main/alt instructions are cmp operations.
  bool isCmpOp() const {
    return (getOpcode() == Instruction::ICmp ||
            getOpcode() == Instruction::FCmp) &&
           getAltOpcode() == getOpcode();
  }

  /// Checks if the current state is valid, i.e. has non-null MainOp
  bool valid() const { return MainOp && AltOp; }

  explicit operator bool() const { return valid(); }

  InstructionsState() = delete;
  InstructionsState(Instruction *MainOp, Instruction *AltOp,
                    bool HasCopyables = false, bool IsRegion = false)
      : MainOp(MainOp), AltOp(AltOp), HasCopyables(HasCopyables),
        CopyableOpMask(HasCopyables ? getDefaultCopyableOpMask(MainOp)
                                    : 1u << 0),
        IsRegion(IsRegion) {}
  static InstructionsState invalid() { return {nullptr, nullptr}; }

  /// Models or-like select(C, X, Y) lanes in \p VL as select(C, X, 0), where
  /// \p IsRdxOp identifies the reduction selects. Returns an invalid state if
  /// no compatible main select exists.
  static InstructionsState getOrLikeSelect(ArrayRef<Value *> VL,
                                           function_ref<bool(Value *)> IsRdxOp);

  /// Checks if the value is a copyable element.
  bool isCopyableElement(Value *V) const;

  /// Checks if the value \p V is a transformed instruction, compatible either
  /// with main or alternate ops.
  bool isExpandedBinOp(Value *V) const;

  /// Checks if the operand at index \p Idx of instruction \p I is an expanded
  /// operand.
  bool isExpandedOperand(Instruction *I, unsigned Idx) const;

  /// Checks if the value is non-schedulable.
  bool isNonSchedulable(Value *V) const;

  /// Checks if the state represents copyable instructions.
  bool areInstructionsWithCopyableElements() const {
    assert(valid() && "InstructionsState is invalid.");
    return HasCopyables;
  }

  /// Checks if the operand at index \p Idx models the copyable values.
  bool hasCopyableOp(unsigned Idx) const {
    assert(valid() && HasCopyables && !HasOrLikeSelectCopyables &&
           "Expected copyable InstructionsState.");
    return Idx < MaxCopyableOps && (CopyableOpMask & (1u << Idx)) != 0;
  }

  /// Sets the bitmask of the operands modeling the copyable values.
  void setCopyableOpMask(uint8_t Mask) {
    assert(!HasOrLikeSelectCopyables && Mask != 0 &&
           (Mask & ~((1u << MaxCopyableOps) - 1)) == 0 &&
           "Unexpected copyable operand mask.");
    CopyableOpMask = Mask;
  }

  /// Checks if the copyable lanes are links of an or reduction.
  bool hasOrLikeSelectCopyables() const {
    assert(valid() && "InstructionsState is invalid.");
    return HasOrLikeSelectCopyables;
  }

  /// Checks if copyable fmuls/fadds are absorbed as fmuladd(a, b, -0.0) or
  /// fmuladd(1.0, a, b).
  bool hasAbsorbedCopyableFMulOrFAdd() const {
    assert(valid() && "InstructionsState is invalid.");
    return AbsorbCopyableFMulOrFAdd;
  }

  /// Sets the absorbed-fmul/fadd modeling for copyable fmuls/fadds.
  void setAbsorbCopyableFMulOrFAdd(bool Absorb) {
    AbsorbCopyableFMulOrFAdd = Absorb;
  }

  /// Returns how the FP identity ops produce the values of the copyable lanes.
  FPCopyables getFPCopyables() const {
    assert(valid() && "InstructionsState is invalid.");
    return FPCopyablesKind;
  }

  /// Sets how the FP identity ops produce the values of the copyable lanes.
  void setFPCopyables(FPCopyables Kind) { FPCopyablesKind = Kind; }
};

/// Checks if \p V is a single-use fmul/fadd with operands outside \p VL.
bool isAbsorbableFMulOrFAdd(ArrayRef<Value *> VL, Value *V);

/// Checks if \p V is a copyable single-use fmul/fadd, absorbable as
/// fmuladd(a, b, -0.0) or fmuladd(1.0, a, b).
bool isAbsorbableCopyableFMulOrFAdd(const InstructionsState &S, Value *V);

/// Checks if every copyable in \p VL is an absorbable fmul/fadd: the binops
/// die instead of being computed and gathered. Operand order is normalized
/// when the operands are built.
bool hasOnlyAbsorbableCopyableFMulOrFAdds(ArrayRef<Value *> VL);

/// \returns analysis of the Instructions in \p VL described in
/// InstructionsState, the Opcode that we suppose the whole list
/// could be vectorized even if its structure is diverse.
InstructionsState getSameOpcode(ArrayRef<Value *> VL,
                                const TargetLibraryInfo &TLI);

/// Checks if the instructions in \p VL are in different reachable blocks of
/// the same loop (or all of them are out of loops), i.e. can be the scalars
/// of a region.
bool areRegionScalars(ArrayRef<Value *> VL, const DominatorTree &DT,
                      const LoopInfo &LI);

/// \returns the entry block of the region, if the non-schedulable
/// instructions \p VL with the state \p S, built for the region scalars, are
/// executed as often as the entry block and can be vectorized before the first
/// of them in the entry block, nullptr otherwise.
BasicBlock *getSESERegionEntry(ArrayRef<Value *> VL, const InstructionsState &S,
                               const DominatorTree &DT, const LoopInfo &LI);

/// \returns the main or alternate operation from \p S matching \p I, together
/// with the operands of \p I adjusted to the selected operation.
std::pair<Instruction *, SmallVector<Value *>>
convertTo(Instruction *I, const InstructionsState &S);

/// Operand indices of a binary operator and a select instruction.
enum BinOpIdx : unsigned { BinOpLHS = 0, BinOpRHS = 1 };
enum SelectOpIdx : unsigned { SelectCond = 0, SelectTrue = 1, SelectFalse = 2 };

/// Maps operand index \p OpIdx of a scalar instruction with \p InstOpcode to
/// its operand column in a tree entry with \p TreeOpcode.
inline unsigned mapInstToTreeOperandIdx(unsigned TreeOpcode,
                                        unsigned InstOpcode, unsigned OpIdx) {
  if (TreeOpcode == Instruction::Select && InstOpcode == Instruction::Or &&
      OpIdx == BinOpRHS)
    return SelectFalse;
  return OpIdx;
}

/// Maps operand column \p OpIdx in a tree entry with \p TreeOpcode back to the
/// operand index of a scalar instruction with \p InstOpcode.
inline unsigned mapTreeToInstOperandIdx(unsigned TreeOpcode,
                                        unsigned InstOpcode, unsigned OpIdx) {
  if (TreeOpcode == Instruction::Select && InstOpcode == Instruction::Or &&
      OpIdx == SelectFalse)
    return BinOpRHS;
  return OpIdx;
}

/// Checks if the specified instruction \p I is an alternate operation for
/// the given \p MainOp and \p AltOp instructions.
bool isAlternateInstruction(Instruction *I, Instruction *MainOp,
                            Instruction *AltOp, const TargetLibraryInfo &TLI);

/// Peel the per-lane associative chains of an alternate node into operand
/// columns. Lanes peel in lockstep and only chain links with the lane's own
/// opcode, so every combine level keeps the root's main/alt opcode pattern
/// and a subtract lane never becomes an add of a negated leaf. Only the
/// leading (running) column peels: peeling a subtracted subtract would flip
/// signs. \p SubLanes records the subtract lanes for the realignment sign
/// query. Returns the flattened columns, empty when no level peels.
SmallVector<SmallVector<Value *>> scanAltAssociativeOperands(
    const InstructionsState &S, const TargetLibraryInfo &TLI,
    ArrayRef<Value *> VL, ArrayRef<Value *> Op0, ArrayRef<Value *> Op1,
    SmallVectorImpl<Value *> &ReassocScalars, SmallBitVector &SubLanes);

/// Returns main/alternate instructions for the given \p VL. Unlike
/// getSameOpcode supports non-compatible instructions for better SplitVectorize
/// node support.
/// \returns first main/alt instructions, if only poisons and instruction with
/// only 2 opcodes exists. Returns pair of nullptr otherwise.
std::pair<Instruction *, Instruction *>
getMainAltOpsNoStateVL(ArrayRef<Value *> VL);

/// Detects an extractvalue bundle that can be widened by vectorizing the
/// underlying struct-returning calls.
///
/// \p VL is a bundle whose state \p S is Instruction::ExtractValue. The
/// bundle is acceptable for widening into one struct-of-vectors call only
/// when:
///   - every element of \p VL is an ExtractValueInst,
///   - every ExtractValueInst extracts the same struct field (its
///     getIndices() matches the main op's indices),
///   - the aggregate operands form a uniform set of CallInsts (per
///     getSameOpcode) that is not an alt-shuffle and whose return type is
///     a literal struct, and
///   - every user of every such call is itself an ExtractValueInst, so the
///     external-use extraction code can rebuild scalars via extractvalue +
///     extractelement without needing an insertvalue chain.
///
/// On success returns true and fills \p Indices with the common field
/// index path and \p Calls with the per-lane aggregate calls (in VL order),
/// for the caller to feed as the operand of the new tree entry. Otherwise
/// returns false and leaves the output parameters untouched.
bool checkEVsForVecCalls(ArrayRef<Value *> VL, const InstructionsState &S,
                         const TargetLibraryInfo &TLI,
                         SmallVectorImpl<unsigned> &Indices,
                         SmallVectorImpl<Value *> &Calls);
} // namespace llvm::slpvectorizer

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPCOMPATIBILITYANALYSIS_H
