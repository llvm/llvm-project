//===-- llvm/CodeGen/GlobalISel/CombinerHelper.h --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===--------------------------------------------------------------------===//
/// \file
/// This contains common combine transformations that may be used in a combine
/// pass,or by the target elsewhere.
/// Targets can pick individual opcode transformations from the helper or use
/// tryCombine which invokes all transformations. All of the transformations
/// return true if the MachineInstruction changed and false otherwise.
///
//===--------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_GLOBALISEL_COMBINERHELPER_H
#define LLVM_CODEGEN_GLOBALISEL_COMBINERHELPER_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/GlobalISel/GenericMachineInstrs.h"
#include "llvm/CodeGen/GlobalISel/Utils.h"
#include "llvm/CodeGen/Register.h"
#include "llvm/CodeGenTypes/LowLevelType.h"
#include "llvm/IR/InstrTypes.h"
#include <functional>

namespace llvm {

class GISelChangeObserver;
class APInt;
class ConstantFP;
class GPtrAdd;
class GZExtLoad;
class MachineIRBuilder;
class MachineInstrBuilder;
class MachineRegisterInfo;
class MachineInstr;
class MachineOperand;
class GISelValueTracking;
struct KnownBits;
class MachineDominatorTree;
class LegalizerInfo;
struct LegalityQuery;
class RegisterBank;
class RegisterBankInfo;
class TargetInstrInfo;
class TargetLowering;
class TargetRegisterInfo;

struct PreferredTuple {
  LLT Ty;                // The result type of the extend.
  unsigned ExtendOpcode; // G_ANYEXT/G_SEXT/G_ZEXT
  MachineInstr *MI;
};

struct IndexedLoadStoreMatchInfo {
  Register Addr;
  Register Base;
  Register Offset;
  bool RematOffset = false; // True if Offset is a constant that needs to be
                            // rematerialized before the new load/store.
  bool IsPre = false;
};

struct PtrAddChain {
  int64_t Imm;
  Register Base;
  const RegisterBank *Bank;
  unsigned Flags;
};

struct RegisterImmPair {
  Register Reg;
  int64_t Imm;
};

struct ShiftOfShiftedLogic {
  MachineInstr *Logic;
  MachineInstr *Shift2;
  Register LogicNonShiftReg;
  uint64_t ValSum;
};

struct LshrOfTruncOfLshr {
  bool Mask = false;
  APInt MaskVal;
  Register Src;
  APInt ShiftAmt;
  LLT ShiftAmtTy;
  LLT InnerShiftTy;
};

struct ShuffleRegsAndMask {
  Register Src1;
  Register Src2;
  SmallVector<int> Mask;
};

using BuildFnTy = std::function<void(MachineIRBuilder &)>;

using OperandBuildSteps =
    SmallVector<std::function<void(MachineInstrBuilder &)>, 4>;
struct InstructionBuildSteps {
  unsigned Opcode = 0;          /// The opcode for the produced instruction.
  OperandBuildSteps OperandFns; /// Operands to be added to the instruction.
  InstructionBuildSteps() = default;
  InstructionBuildSteps(unsigned Opcode, const OperandBuildSteps &OperandFns)
      : Opcode(Opcode), OperandFns(OperandFns) {}
};

struct InstructionStepsMatchInfo {
  /// Describes instructions to be built during a combine.
  SmallVector<InstructionBuildSteps, 2> InstrsToBuild;
  InstructionStepsMatchInfo() = default;
  InstructionStepsMatchInfo(
      std::initializer_list<InstructionBuildSteps> InstrsToBuild)
      : InstrsToBuild(InstrsToBuild) {}
};

class CombinerHelper {
protected:
  MachineIRBuilder &Builder;
  MachineRegisterInfo &MRI;
  GISelChangeObserver &Observer;
  GISelValueTracking *VT;
  MachineDominatorTree *MDT;
  bool IsPreLegalize;
  const LegalizerInfo *LI;
  const TargetInstrInfo *TII;
  const RegisterBankInfo *RBI;
  const TargetRegisterInfo *TRI;

public:
  LLVM_ABI CombinerHelper(GISelChangeObserver &Observer, MachineIRBuilder &B,
                          bool IsPreLegalize, GISelValueTracking *VT = nullptr,
                          MachineDominatorTree *MDT = nullptr,
                          const LegalizerInfo *LI = nullptr);

  GISelValueTracking *getValueTracking() const { return VT; }

  MachineIRBuilder &getBuilder() const {
    return Builder;
  }

  const TargetInstrInfo &getTII() const { return *TII; }

  const TargetRegisterInfo &getTRI() const { return *TRI; }

  const RegisterBankInfo &getRBI() const { return *RBI; }

  LLVM_ABI const TargetLowering &getTargetLowering() const;

  LLVM_ABI LLVMContext &getContext() const;

  /// \returns true if the combiner is running pre-legalization.
  LLVM_ABI bool isPreLegalize() const;

  /// \returns true if \p Query is legal on the target.
  LLVM_ABI bool isLegal(const LegalityQuery &Query) const;

  /// \return true if the combine is running prior to legalization, or if \p
  /// Query is legal on the target.
  LLVM_ABI bool isLegalOrBeforeLegalizer(const LegalityQuery &Query) const;

  /// \return true if \p Query is legal on the target, or if \p Query will
  /// perform WidenScalar action on the target.
  LLVM_ABI bool isLegalOrHasWidenScalar(const LegalityQuery &Query) const;

  /// \return true if \p Query is legal on the target, or if \p Query will
  /// perform a FewerElements action on the target.
  LLVM_ABI bool isLegalOrHasFewerElements(const LegalityQuery &Query) const;

  /// \return true if \p Query is legal on the target, or if its first
  /// legalization step narrows a scalar type into scalar pieces that evenly
  /// divide it. Later legalization steps are not checked.
  LLVM_ABI bool isLegalOrHasNarrowScalar(const LegalityQuery &Query) const;

  /// \return true if the combine is running prior to legalization, or if a
  /// scalar \p Ty G_CONSTANT is legal. For fixed vectors, also requires
  /// G_BUILD_VECTOR of those scalar constants to be legal. Scalable vectors are
  /// not constant folded and return false.
  LLVM_ABI bool isConstantLegalOrBeforeLegalizer(const LLT Ty) const;

  /// \return true if the combine is running prior to legalization, or if a
  /// scalar \p Ty G_FCONSTANT is legal. For fixed vectors, also requires
  /// G_BUILD_VECTOR of those scalar constants to be legal. Scalable vectors are
  /// not constant folded and return false.
  LLVM_ABI bool isFPConstantLegalOrBeforeLegalizer(const LLT Ty) const;

  /// MachineRegisterInfo::replaceRegWith() and inform the observer of the changes
  LLVM_ABI void replaceRegWith(MachineRegisterInfo &MRI, Register FromReg,
                               Register ToReg) const;

  /// Replace a single register operand with a new register and inform the
  /// observer of the changes.
  LLVM_ABI void replaceRegOpWith(MachineRegisterInfo &MRI,
                                 MachineOperand &FromRegOp,
                                 Register ToReg) const;

  /// Replace the opcode in instruction with a new opcode and inform the
  /// observer of the changes.
  LLVM_ABI void replaceOpcodeWith(MachineInstr &FromMI,
                                  unsigned ToOpcode) const;

  /// Get the register bank of \p Reg.
  /// If Reg has not been assigned a register, a register class,
  /// or a register bank, then this returns nullptr.
  ///
  /// \pre Reg.isValid()
  LLVM_ABI const RegisterBank *getRegBank(Register Reg) const;

  /// Set the register bank of \p Reg.
  /// Does nothing if the RegBank is null.
  /// This is the counterpart to getRegBank.
  LLVM_ABI void setRegBank(Register Reg, const RegisterBank *RegBank) const;

  LLVM_ABI bool matchCombineCopy(MachineInstr &MI) const;
  LLVM_ABI void applyCombineCopy(MachineInstr &MI) const;

  /// Returns true if \p DefMI precedes \p UseMI or they are the same
  /// instruction. Both must be in the same basic block.
  LLVM_ABI bool isPredecessor(const MachineInstr &DefMI,
                              const MachineInstr &UseMI) const;

  /// Returns true if \p DefMI dominates \p UseMI. By definition an
  /// instruction dominates itself.
  ///
  /// If we haven't been provided with a MachineDominatorTree during
  /// construction, this function returns a conservative result that tracks just
  /// a single basic block.
  LLVM_ABI bool dominates(const MachineInstr &DefMI,
                          const MachineInstr &UseMI) const;

  /// If \p MI is extend that consumes the result of a load, try to combine it.
  /// Returns true if MI changed.
  LLVM_ABI bool tryCombineExtendingLoads(MachineInstr &MI) const;
  LLVM_ABI bool matchCombineExtendingLoads(MachineInstr &MI,
                                           PreferredTuple &MatchInfo) const;
  LLVM_ABI void applyCombineExtendingLoads(MachineInstr &MI,
                                           PreferredTuple &MatchInfo) const;

  /// Match (and (load x), mask) -> zextload x
  LLVM_ABI bool matchCombineLoadWithAndMask(MachineInstr &MI,
                                            BuildFnTy &MatchInfo) const;

  /// Combine a G_EXTRACT_VECTOR_ELT of a load into a narrowed
  /// load.
  LLVM_ABI bool matchCombineExtractedVectorLoad(MachineInstr &MI,
                                                BuildFnTy &MatchInfo) const;

  LLVM_ABI bool
  matchCombineIndexedLoadStore(MachineInstr &MI,
                               IndexedLoadStoreMatchInfo &MatchInfo) const;
  LLVM_ABI void
  applyCombineIndexedLoadStore(MachineInstr &MI,
                               IndexedLoadStoreMatchInfo &MatchInfo) const;

  LLVM_ABI bool matchSextTruncSextLoad(MachineInstr &MI) const;

  /// Match sext_inreg(load p), imm -> sextload p
  LLVM_ABI bool
  matchSextInRegOfLoad(MachineInstr &MI,
                       std::tuple<Register, unsigned> &MatchInfo) const;
  LLVM_ABI void
  applySextInRegOfLoad(MachineInstr &MI,
                       std::tuple<Register, unsigned> &MatchInfo) const;

  /// Try to combine G_[SU]DIV and G_[SU]REM into a single G_[SU]DIVREM
  /// when their source operands are identical.
  LLVM_ABI bool matchCombineDivRem(MachineInstr &MI,
                                   MachineInstr *&OtherMI) const;
  LLVM_ABI void applyCombineDivRem(MachineInstr &MI,
                                   MachineInstr *&OtherMI) const;

  /// If a brcond's true block is not the fallthrough, make it so by inverting
  /// the condition and swapping operands.
  LLVM_ABI bool matchOptBrCondByInvertingCond(MachineInstr &MI,
                                              MachineInstr *&BrCond) const;
  LLVM_ABI void applyOptBrCondByInvertingCond(MachineInstr &MI,
                                              MachineInstr *&BrCond) const;

  /// If \p MI is G_CONCAT_VECTORS, try to combine it.
  /// Returns true if MI changed.
  /// Right now, we support:
  /// - concat_vector(undef, undef) => undef
  /// - concat_vector(build_vector(A, B), build_vector(C, D)) =>
  ///   build_vector(A, B, C, D)
  /// ==========================================================
  /// Check if the G_CONCAT_VECTORS \p MI is undef or if it
  /// can be flattened into a build_vector.
  /// In the first case \p Ops will be empty
  /// In the second case \p Ops will contain the operands
  /// needed to produce the flattened build_vector.
  ///
  /// \pre MI.getOpcode() == G_CONCAT_VECTORS.
  LLVM_ABI bool matchCombineConcatVectors(MachineInstr &MI,
                                          SmallVector<Register> &Ops) const;
  /// Replace \p MI with a flattened build_vector with \p Ops
  /// or an implicit_def if \p Ops is empty.
  LLVM_ABI void applyCombineConcatVectors(MachineInstr &MI,
                                          SmallVector<Register> &Ops) const;

  LLVM_ABI bool matchCombineShuffleConcat(MachineInstr &MI,
                                          SmallVector<Register> &Ops) const;
  /// Replace \p MI with a flattened build_vector with \p Ops
  /// or an implicit_def if \p Ops is empty.
  LLVM_ABI void applyCombineShuffleConcat(MachineInstr &MI,
                                          SmallVector<Register> &Ops) const;

  /// Replace shuffle \p MI with a build_vector.
  LLVM_ABI void applyCombineShuffleToBuildVector(MachineInstr &MI) const;
  /// Replace shuffle of build_vector with a build_vector.
  LLVM_ABI void applyCombineShuffleOfBuildVector(MachineInstr &MI) const;

  LLVM_ABI void applyCombineTruncOfShuffle(MachineInstr &MI) const;

  /// Combine G_BUILD_VECTOR(G_UNMERGE(G_BITCAST), Undef) to
  /// G_BITCAST(G_BUILD_VECTOR(..))
  LLVM_ABI bool
  matchCombineBuildVectorOfBitcast(MachineInstr &MI,
                                   SmallVector<Register> &Ops) const;
  LLVM_ABI void
  applyCombineBuildVectorOfBitcast(MachineInstr &MI,
                                   SmallVector<Register> &Ops) const;

  /// Check if the G_SHUFFLE_VECTOR \p MI can be replaced by a
  /// concat_vectors.
  /// \p Ops will contain the operands needed to produce the flattened
  /// concat_vectors.
  ///
  /// \pre MI.getOpcode() == G_SHUFFLE_VECTOR.
  LLVM_ABI bool matchCombineShuffleVector(MachineInstr &MI,
                                          SmallVectorImpl<Register> &Ops) const;
  /// Replace \p MI with a concat_vectors with \p Ops.
  LLVM_ABI void applyCombineShuffleVector(MachineInstr &MI,
                                          ArrayRef<Register> Ops) const;

  /// Optimize memcpy intrinsics et al, e.g. constant len calls.
  /// /p MaxLen if non-zero specifies the max length of a mem libcall to inline.
  ///
  /// For example (pre-indexed):
  ///
  ///     $addr = G_PTR_ADD $base, $offset
  ///     [...]
  ///     $val = G_LOAD $addr
  ///     [...]
  ///     $whatever = COPY $addr
  ///
  /// -->
  ///
  ///     $val, $addr = G_INDEXED_LOAD $base, $offset, 1 (IsPre)
  ///     [...]
  ///     $whatever = COPY $addr
  ///
  /// or (post-indexed):
  ///
  ///     G_STORE $val, $base
  ///     [...]
  ///     $addr = G_PTR_ADD $base, $offset
  ///     [...]
  ///     $whatever = COPY $addr
  ///
  /// -->
  ///
  ///     $addr = G_INDEXED_STORE $val, $base, $offset
  ///     [...]
  ///     $whatever = COPY $addr
  LLVM_ABI bool tryCombineMemCpyFamily(MachineInstr &MI,
                                       unsigned MaxLen = 0) const;
  LLVM_ABI bool matchCombineMemCpyFamily(MachineInstr &MI,
                                         MemCpyFamilyLoweringInfo &MatchInfo,
                                         unsigned MaxLen = 0) const;
  LLVM_ABI void
  applyCombineMemCpyFamily(MachineInstr &MI,
                           MemCpyFamilyLoweringInfo &MatchInfo) const;

  LLVM_ABI bool matchPtrAddImmedChain(MachineInstr &MI,
                                      PtrAddChain &MatchInfo) const;
  LLVM_ABI void applyPtrAddImmedChain(MachineInstr &MI,
                                      PtrAddChain &MatchInfo) const;

  /// Fold (shift (shift base, x), y) -> (shift base (x+y))
  LLVM_ABI bool matchShiftImmedChain(MachineInstr &MI,
                                     RegisterImmPair &MatchInfo) const;
  LLVM_ABI void applyShiftImmedChain(MachineInstr &MI,
                                     RegisterImmPair &MatchInfo) const;

  /// If we have a shift-by-constant of a bitwise logic op that itself has a
  /// shift-by-constant operand with identical opcode, we may be able to convert
  /// that into 2 independent shifts followed by the logic op.
  LLVM_ABI bool matchShiftOfShiftedLogic(MachineInstr &MI,
                                         ShiftOfShiftedLogic &MatchInfo) const;
  LLVM_ABI void applyShiftOfShiftedLogic(MachineInstr &MI,
                                         ShiftOfShiftedLogic &MatchInfo) const;

  /// \return true if the target's TargetLowering::isDesirableToCommuteWithShift
  /// hook approves of commuting \p MI (a G_SHL) with the binop feeding it.
  LLVM_ABI bool isDesirableToCommuteWithShift(const MachineInstr &MI) const;

  /// Fold (lshr (trunc (lshr x, C1)), C2) -> trunc (shift x, (C1 + C2))
  LLVM_ABI bool matchLshrOfTruncOfLshr(MachineInstr &MI,
                                       LshrOfTruncOfLshr &MatchInfo,
                                       MachineInstr &ShiftMI) const;
  LLVM_ABI void applyLshrOfTruncOfLshr(MachineInstr &MI,
                                       LshrOfTruncOfLshr &MatchInfo) const;

  /// Transform a multiply by a power-of-2 value to a left shift.
  LLVM_ABI bool matchCombineMulToShl(MachineInstr &MI,
                                     unsigned &ShiftVal) const;
  LLVM_ABI void applyCombineMulToShl(MachineInstr &MI,
                                     unsigned &ShiftVal) const;

  // Transform a G_SUB with constant on the RHS to G_ADD.
  LLVM_ABI bool matchCombineSubToAdd(MachineInstr &MI,
                                     BuildFnTy &MatchInfo) const;

  // Transform a G_SHL with an extended source into a narrower shift if
  // possible.
  LLVM_ABI bool matchCombineShlOfExtend(MachineInstr &MI,
                                        RegisterImmPair &MatchData) const;
  LLVM_ABI void applyCombineShlOfExtend(MachineInstr &MI,
                                        const RegisterImmPair &MatchData) const;

  /// Reduce a shift by a constant to an unmerge and a shift on a half sized
  /// type. This will not produce a shift smaller than \p TargetShiftSize.
  LLVM_ABI bool matchCombineShiftToUnmerge(MachineInstr &MI,
                                           unsigned TargetShiftSize,
                                           unsigned &ShiftVal) const;
  LLVM_ABI void applyCombineShiftToUnmerge(MachineInstr &MI,
                                           const unsigned &ShiftVal) const;
  LLVM_ABI bool tryCombineShiftToUnmerge(MachineInstr &MI,
                                         unsigned TargetShiftAmount) const;

  /// Transform <ty,...> G_UNMERGE(G_MERGE ty X, Y, Z) -> ty X, Y, Z.
  LLVM_ABI bool matchCombineUnmergeMergeToPlainValues(
      MachineInstr &MI, SmallVectorImpl<Register> &Operands) const;
  LLVM_ABI void applyCombineUnmergeMergeToPlainValues(
      MachineInstr &MI, SmallVectorImpl<Register> &Operands) const;

  /// Transform G_UNMERGE Constant -> Constant1, Constant2, ...
  LLVM_ABI bool matchCombineUnmergeConstant(MachineInstr &MI,
                                            SmallVectorImpl<APInt> &Csts) const;
  LLVM_ABI void applyCombineUnmergeConstant(MachineInstr &MI,
                                            SmallVectorImpl<APInt> &Csts) const;

  /// Transform G_UNMERGE G_IMPLICIT_DEF -> G_IMPLICIT_DEF, G_IMPLICIT_DEF, ...
  LLVM_ABI bool matchCombineUnmergeUndef(
      MachineInstr &MI,
      std::function<void(MachineIRBuilder &)> &MatchInfo) const;

  /// Transform X, Y<dead> = G_UNMERGE Z -> X = G_TRUNC Z.
  LLVM_ABI bool matchCombineUnmergeWithDeadLanesToTrunc(MachineInstr &MI) const;
  LLVM_ABI void applyCombineUnmergeWithDeadLanesToTrunc(MachineInstr &MI) const;

  /// Transform X, Y = G_UNMERGE(G_ZEXT(Z)) -> X = G_ZEXT(Z); Y = G_CONSTANT 0
  LLVM_ABI bool matchCombineUnmergeZExtToZExt(MachineInstr &MI) const;
  LLVM_ABI void applyCombineUnmergeZExtToZExt(MachineInstr &MI) const;

  /// Constant fold a unary integer op (G_CTLZ, G_CTTZ, G_CTPOP and their
  /// _ZERO_POISON variants, G_ABS, G_BSWAP, G_BITREVERSE) when the operand is
  /// a scalar constant or a G_BUILD_VECTOR of constants.
  LLVM_ABI bool matchConstantFoldUnaryIntOp(MachineInstr &MI,
                                            BuildFnTy &MatchInfo) const;

  /// Transform anyext(trunc(x)) to x.
  LLVM_ABI bool matchCombineAnyExtTrunc(MachineInstr &MI, Register &Reg) const;

  /// Transform zext(trunc(x)) to x.
  LLVM_ABI bool matchCombineZextTrunc(MachineInstr &MI, Register &Reg) const;

  /// Transform trunc (shl x, K) to shl (trunc x), K
  ///    if K < VT.getScalarSizeInBits().
  ///
  /// Transforms trunc ([al]shr x, K) to (trunc ([al]shr (MidVT (trunc x)), K))
  ///    if K <= (MidVT.getScalarSizeInBits() - VT.getScalarSizeInBits())
  /// MidVT is obtained by finding a legal type between the trunc's src and dst
  /// types.
  LLVM_ABI bool
  matchCombineTruncOfShift(MachineInstr &MI,
                           std::pair<MachineInstr *, LLT> &MatchInfo) const;
  LLVM_ABI void
  applyCombineTruncOfShift(MachineInstr &MI,
                           std::pair<MachineInstr *, LLT> &MatchInfo) const;

  /// Return true if all register explicit use operands on \p MI are defined by
  /// a G_IMPLICIT_DEF.
  LLVM_ABI bool matchAllExplicitUsesAreUndef(MachineInstr &MI) const;

  /// Return true if a G_SHUFFLE_VECTOR instruction \p MI has an undef mask.
  LLVM_ABI bool matchUndefShuffleVectorMask(MachineInstr &MI) const;

  /// Return true if a G_{EXTRACT,INSERT}_VECTOR_ELT has an out of range index.
  LLVM_ABI bool matchInsertExtractVecEltOutOfBounds(MachineInstr &MI) const;

  /// Replace an instruction with a G_FCONSTANT with value \p C.
  LLVM_ABI void replaceInstWithFConstant(MachineInstr &MI, double C) const;

  /// Replace an instruction with an G_FCONSTANT with value \p CFP.
  LLVM_ABI void replaceInstWithFConstant(MachineInstr &MI,
                                         ConstantFP *CFP) const;

  /// Replace an instruction with a G_CONSTANT with value \p C.
  LLVM_ABI void replaceInstWithConstant(MachineInstr &MI, int64_t C) const;

  /// Replace an instruction with a G_CONSTANT with value \p C.
  LLVM_ABI void replaceInstWithConstant(MachineInstr &MI, APInt C) const;

  /// Replace an instruction with a G_IMPLICIT_DEF.
  LLVM_ABI void replaceInstWithUndef(MachineInstr &MI) const;

  /// Delete \p MI and replace all of its uses with its \p OpIdx-th operand.
  LLVM_ABI void replaceSingleDefInstWithOperand(MachineInstr &MI,
                                                unsigned OpIdx) const;

  /// Delete \p MI and replace all of its uses with \p Replacement.
  LLVM_ABI void replaceSingleDefInstWithReg(MachineInstr &MI,
                                            Register Replacement) const;

  /// @brief Replaces the shift amount in \p MI with ShiftAmt % BW
  /// @param MI
  LLVM_ABI void applyFunnelShiftConstantModulo(MachineInstr &MI) const;

  /// Return true if \p MOP1 and \p MOP2 are register operands are defined by
  /// equivalent instructions.
  LLVM_ABI bool matchEqualDefs(const MachineOperand &MOP1,
                               const MachineOperand &MOP2) const;

  /// Return true if \p MOP is defined by a G_CONSTANT or splat with a value
  /// equal to \p C.
  LLVM_ABI bool matchConstantOp(const MachineOperand &MOP, int64_t C) const;

  /// Return true if \p MOP is defined by a G_FCONSTANT or splat with a value exactly
  /// equal to \p C.
  LLVM_ABI bool matchConstantFPOp(const MachineOperand &MOP, double C) const;

  /// @brief Checks if constant at \p ConstIdx is larger than \p MI 's bitwidth
  /// @param ConstIdx Index of the constant
  LLVM_ABI bool matchConstantLargerBitWidth(MachineInstr &MI,
                                            unsigned ConstIdx) const;

  /// Optimize (cond ? x : x) -> x
  LLVM_ABI bool matchSelectSameVal(MachineInstr &MI) const;

  /// Check if operand \p MO is known to be a power of 2. When \p OrNegative
  /// is true, also match operands whose negation is a power of 2 (i.e. whose
  /// absolute value is a power of 2). When \p OrZero is true, also match
  /// operands that may be zero (i.e. that are known to be either zero or a
  /// power of two).
  LLVM_ABI bool matchOperandIsKnownToBeAPowerOfTwo(const MachineOperand &MO,
                                                   bool OrNegative = false,
                                                   bool OrZero = false) const;

  /// Erase \p MI
  LLVM_ABI void eraseInst(MachineInstr &MI) const;

  /// Fold `a bitwiseop (~b +/- c)` -> `a bitwiseop ~(b -/+ c)`
  LLVM_ABI bool matchBinopWithNeg(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// Match (logic_op (op x...), (op y...)) -> (op (logic_op x, y))
  LLVM_ABI bool matchHoistLogicOpWithSameOpcodeHands(
      MachineInstr &MI, InstructionStepsMatchInfo &MatchInfo) const;

  /// Replace \p MI with a series of instructions described in \p MatchInfo.
  LLVM_ABI void
  applyBuildInstructionSteps(MachineInstr &MI,
                             InstructionStepsMatchInfo &MatchInfo) const;

  /// Match ashr (shl x, C), C -> sext_inreg (C)
  LLVM_ABI bool
  matchAshrShlToSextInreg(MachineInstr &MI,
                          std::tuple<Register, int64_t> &MatchInfo) const;
  LLVM_ABI void
  applyAshShlToSextInreg(MachineInstr &MI,
                         std::tuple<Register, int64_t> &MatchInfo) const;

  /// Fold and(and(x, C1), C2) -> C1&C2 ? and(x, C1&C2) : 0
  LLVM_ABI bool matchOverlappingAnd(MachineInstr &MI,
                                    BuildFnTy &MatchInfo) const;

  /// \return true if \p MI is a G_AND instruction whose operands are x and y
  /// where x & y == x or x & y == y. (E.g., one of operands is all-ones value.)
  ///
  /// \param [in] MI - The G_AND instruction.
  /// \param [out] Replacement - A register the G_AND should be replaced with on
  /// success.
  LLVM_ABI bool matchRedundantAnd(MachineInstr &MI,
                                  Register &Replacement) const;

  /// \return true if \p MI is a G_OR instruction whose operands are x and y
  /// where x | y == x or x | y == y. (E.g., one of operands is all-zeros
  /// value.)
  ///
  /// \param [in] MI - The G_OR instruction.
  /// \param [out] Replacement - A register the G_OR should be replaced with on
  /// success.
  LLVM_ABI bool matchRedundantOr(MachineInstr &MI, Register &Replacement) const;

  /// \return true if \p MI is a G_SEXT_INREG that can be erased.
  LLVM_ABI bool matchRedundantSExtInReg(MachineInstr &MI) const;

  /// Combine inverting a result of a compare into the opposite cond code.
  LLVM_ABI bool matchNotCmp(MachineInstr &MI,
                            SmallVectorImpl<Register> &RegsToNegate) const;
  LLVM_ABI void applyNotCmp(MachineInstr &MI,
                            SmallVectorImpl<Register> &RegsToNegate) const;

  /// Fold (xor (and x, y), y) -> (and (not x), y)
  ///{
  LLVM_ABI bool
  matchXorOfAndWithSameReg(MachineInstr &MI,
                           std::pair<Register, Register> &MatchInfo) const;
  LLVM_ABI void
  applyXorOfAndWithSameReg(MachineInstr &MI,
                           std::pair<Register, Register> &MatchInfo) const;
  ///}

  /// Combine a vector G_PTR_ADD with a zero splat to G_INTTOPTR.
  LLVM_ABI bool matchPtrAddZeroVector(MachineInstr &MI) const;

  /// Combine G_UREM x, (known power of 2) to an add and bitmasking.
  LLVM_ABI void applySimplifyURemByPow2(MachineInstr &MI) const;

  /// Push a binary operator through a select on constants.
  ///
  /// binop (select cond, K0, K1), K2 ->
  ///   select cond, (binop K0, K2), (binop K1, K2)
  LLVM_ABI bool matchFoldBinOpIntoSelect(MachineInstr &MI,
                                         unsigned &SelectOpNo) const;
  LLVM_ABI void applyFoldBinOpIntoSelect(MachineInstr &MI,
                                         const unsigned &SelectOpNo) const;

  LLVM_ABI bool
  matchCombineInsertVecElts(MachineInstr &MI,
                            SmallVectorImpl<Register> &MatchInfo) const;

  LLVM_ABI void
  applyCombineInsertVecElts(MachineInstr &MI,
                            SmallVectorImpl<Register> &MatchInfo) const;

  /// Match expression trees of the form
  ///
  /// \code
  ///  sN *a = ...
  ///  sM val = a[0] | (a[1] << N) | (a[2] << 2N) | (a[3] << 3N) ...
  /// \endcode
  ///
  /// And check if the tree can be replaced with a M-bit load + possibly a
  /// bswap.
  LLVM_ABI bool matchLoadOrCombine(MachineInstr &MI,
                                   BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchExtractElementThroughPhi(MachineInstr &MI) const;
  LLVM_ABI void applyExtractElementThroughPhi(MachineInstr &MI,
                                              MachineInstr &ExtrMI,
                                              MachineInstr &IdxMI) const;

  LLVM_ABI bool matchExtendThroughPhis(MachineInstr &MI,
                                       MachineInstr *&ExtMI) const;
  LLVM_ABI void applyExtendThroughPhis(MachineInstr &MI,
                                       MachineInstr *&ExtMI) const;

  LLVM_ABI bool matchExtractVecEltBuildVec(MachineInstr &MI,
                                           Register &Reg) const;
  LLVM_ABI void applyExtractVecEltBuildVec(MachineInstr &MI,
                                           Register &Reg) const;

  LLVM_ABI bool matchExtractAllEltsFromBuildVector(
      MachineInstr &MI,
      SmallVectorImpl<std::pair<Register, MachineInstr *>> &MatchInfo) const;
  LLVM_ABI void applyExtractAllEltsFromBuildVector(
      MachineInstr &MI,
      SmallVectorImpl<std::pair<Register, MachineInstr *>> &MatchInfo) const;

  /// Use a function which takes in a MachineIRBuilder to perform a combine.
  /// By default, it erases the instruction \p MI from the function.
  LLVM_ABI void applyBuildFn(MachineInstr &MI, BuildFnTy &MatchInfo) const;
  /// Use a function which takes in a MachineIRBuilder to perform a combine.
  /// This variant does not erase \p MI after calling the build function.
  LLVM_ABI void applyBuildFnNoErase(MachineInstr &MI,
                                    BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchOrShiftToFunnelShift(MachineInstr &MI,
                                          bool AllowScalarConstants,
                                          BuildFnTy &MatchInfo) const;
  LLVM_ABI bool matchRotateOutOfRange(MachineInstr &MI) const;
  LLVM_ABI void applyRotateOutOfRange(MachineInstr &MI) const;

  LLVM_ABI bool matchCombineBuildUnmerge(MachineInstr &MI,
                                         MachineRegisterInfo &MRI,
                                         Register &UnmergeSrc) const;
  LLVM_ABI void applyCombineBuildUnmerge(MachineInstr &MI,
                                         MachineRegisterInfo &MRI,
                                         MachineIRBuilder &B,
                                         Register &UnmergeSrc) const;

  LLVM_ABI bool
  matchCombineBuildUnmergeToShuffle(MachineInstr &MI, MachineRegisterInfo &MRI,
                                    ShuffleRegsAndMask &ShuffleInfo) const;
  LLVM_ABI void
  applyCombineBuildUnmergeToShuffle(MachineInstr &MI, MachineRegisterInfo &MRI,
                                    MachineIRBuilder &B,
                                    ShuffleRegsAndMask &ShuffleInfo) const;

  LLVM_ABI bool matchUseVectorTruncate(MachineInstr &MI,
                                       Register &MatchInfo) const;
  LLVM_ABI void applyUseVectorTruncate(MachineInstr &MI,
                                       Register &MatchInfo) const;

  /// \returns true if a G_ICMP instruction \p MI can be replaced with a true
  /// or false constant based off of KnownBits information.
  LLVM_ABI bool matchICmpToTrueFalseKnownBits(MachineInstr &MI,
                                              int64_t &MatchInfo) const;

  /// \returns true if a G_ICMP \p MI can be replaced with its LHS based off of
  /// KnownBits information.
  LLVM_ABI bool matchICmpToLHSKnownBits(MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  /// \returns true if (and (or x, c1), c2) can be replaced with (and x, c2)
  LLVM_ABI bool matchAndOrDisjointMask(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchBitfieldExtractFromSExtInReg(MachineInstr &MI,
                                                  BuildFnTy &MatchInfo) const;
  /// Match: and (lshr x, cst), mask -> ubfx x, cst, width
  LLVM_ABI bool matchBitfieldExtractFromAnd(MachineInstr &MI,
                                            BuildFnTy &MatchInfo) const;

  /// Match: shr (shl x, n), k -> sbfx/ubfx x, pos, width
  LLVM_ABI bool matchBitfieldExtractFromShr(MachineInstr &MI,
                                            BuildFnTy &MatchInfo) const;

  /// Match: shr (and x, n), k -> ubfx x, pos, width
  LLVM_ABI bool matchBitfieldExtractFromShrAnd(MachineInstr &MI,
                                               BuildFnTy &MatchInfo) const;

  // Helpers for reassociation:
  LLVM_ABI bool matchReassocConstantInnerRHS(GPtrAdd &MI, MachineInstr *RHS,
                                             BuildFnTy &MatchInfo) const;
  LLVM_ABI bool matchReassocFoldConstantsInSubTree(GPtrAdd &MI,
                                                   MachineInstr *LHS,
                                                   MachineInstr *RHS,
                                                   BuildFnTy &MatchInfo) const;
  LLVM_ABI bool matchReassocConstantInnerLHS(GPtrAdd &MI, MachineInstr *LHS,
                                             MachineInstr *RHS,
                                             BuildFnTy &MatchInfo) const;
  /// Reassociate pointer calculations with G_ADD involved, to allow better
  /// addressing mode usage.
  LLVM_ABI bool matchReassocPtrAdd(MachineInstr &MI,
                                   BuildFnTy &MatchInfo) const;

  /// Try to reassociate to reassociate operands of a commutative binop.
  LLVM_ABI bool tryReassocBinOp(unsigned Opc, Register DstReg, Register Op0,
                                Register Op1, BuildFnTy &MatchInfo) const;
  /// Reassociate commutative binary operations like G_ADD.
  LLVM_ABI bool matchReassocCommBinOp(MachineInstr &MI,
                                      BuildFnTy &MatchInfo) const;

  /// Do constant folding when opportunities are exposed after MIR building.
  LLVM_ABI bool matchConstantFoldCastOp(MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  /// Do constant folding when opportunities are exposed after MIR building.
  LLVM_ABI bool matchConstantFoldBinOp(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  /// Do constant FP folding when opportunities are exposed after MIR building.
  LLVM_ABI bool matchConstantFoldFPBinOp(MachineInstr &MI,
                                         BuildFnTy &MatchInfo) const;

  /// Constant fold a unary FP operation when the source is constant.
  LLVM_ABI bool matchConstantFoldFPUnary(MachineInstr &MI,
                                         BuildFnTy &MatchInfo) const;

  /// Constant fold G_FMA/G_FMAD.
  LLVM_ABI bool matchConstantFoldFMA(MachineInstr &MI,
                                     BuildFnTy &MatchInfo) const;

  /// \returns true if it is possible to narrow the width of a scalar binop
  /// feeding a G_AND instruction \p MI.
  LLVM_ABI bool matchNarrowBinopFeedingAnd(MachineInstr &MI,
                                           BuildFnTy &MatchInfo) const;

  /// Given an G_UDIV \p MI or G_UREM \p MI expressing a divide by constant,
  /// return an expression that implements it by multiplying by a magic number.
  /// Ref: "Hacker's Delight" or "The PowerPC Compiler Writer's Guide".
  LLVM_ABI MachineInstr *buildUDivOrURemUsingMul(MachineInstr &MI) const;
  /// Combine G_UDIV or G_UREM by constant into a multiply by magic constant.
  LLVM_ABI bool matchUDivOrURemByConst(MachineInstr &MI) const;
  LLVM_ABI void applyUDivOrURemByConst(MachineInstr &MI) const;

  /// Given an G_SDIV \p MI or G_SREM \p MI expressing a signed divide by
  /// constant, return an expression that implements it by multiplying by a
  /// magic number. Ref: "Hacker's Delight" or "The PowerPC Compiler Writer's
  /// Guide".
  LLVM_ABI MachineInstr *buildSDivOrSRemUsingMul(MachineInstr &MI) const;
  /// Combine G_SDIV or G_SREM by constant into a multiply by magic constant.
  LLVM_ABI bool matchSDivOrSRemByConst(MachineInstr &MI) const;
  LLVM_ABI void applySDivOrSRemByConst(MachineInstr &MI) const;

  /// Given an G_SDIV \p MI expressing a signed divided by a pow2 constant,
  /// return expressions that implements it by shifting.
  LLVM_ABI bool matchDivByPow2(MachineInstr &MI, bool IsSigned) const;
  LLVM_ABI void applySDivByPow2(MachineInstr &MI) const;
  /// Given an G_UDIV \p MI expressing an unsigned divided by a pow2 constant,
  /// return expressions that implements it by shifting.
  LLVM_ABI void applyUDivByPow2(MachineInstr &MI) const;

  /// Combine unsigned division by a shifted power of two into a right shift.
  LLVM_ABI bool matchUDivByShiftedPow2(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  /// Convert signed division or remainder of nonnegative operands to unsigned.
  LLVM_ABI bool matchSignedDivRemToUnsigned(MachineInstr &MI,
                                            unsigned UnsignedOpcode) const;

  /// Combine G_SREM x, (+/-2^k) to a bias-and-mask sequence.
  LLVM_ABI void applySimplifySRemByPow2(MachineInstr &MI) const;

  // G_UMULH x, (1 << c)) -> x >> (bitwidth - c)
  LLVM_ABI bool matchUMulHToLShr(MachineInstr &MI) const;
  LLVM_ABI void applyUMulHToLShr(MachineInstr &MI) const;

  // G_SMULL/G_UMULL
  LLVM_ABI bool
  matchExtMulToMULL(MachineInstr &MI, MachineRegisterInfo &MRI,
                    GISelValueTracking *KB,
                    std::tuple<bool, Register, Register> &MatchInfo) const;
  LLVM_ABI bool
  matchAggressiveExtMulToMULL(MachineInstr &MI, MachineRegisterInfo &MRI,
                              GISelValueTracking *KB,
                              std::tuple<bool, Register, Register> &MatchInfo,
                              std::function<bool(LLT)> Condition) const;
  LLVM_ABI void
  applyExtMulToMULL(MachineInstr &MI, MachineRegisterInfo &MRI,
                    MachineIRBuilder &B, GISelChangeObserver &Observer,
                    std::tuple<bool, Register, Register> &MatchInfo) const;

  // Combine trunc(smin(smax(x, C1), C2)) -> truncssat_s(x)
  // or      trunc(smax(smin(x, C2), C1)) -> truncssat_s(x).
  LLVM_ABI bool matchTruncSSatS(MachineInstr &MI, Register &MatchInfo) const;
  LLVM_ABI void applyTruncSSatS(MachineInstr &MI, Register &MatchInfo) const;

  // Combine trunc(smin(smax(x, 0), C)) -> truncssat_u(x)
  // or      trunc(smax(smin(x, C), 0)) -> truncssat_u(x)
  // or      trunc(umin(smax(x, 0), C)) -> truncssat_u(x)
  LLVM_ABI bool matchTruncSSatU(MachineInstr &MI, Register &MatchInfo) const;
  LLVM_ABI void applyTruncSSatU(MachineInstr &MI, Register &MatchInfo) const;

  // Combine trunc(umin(x, C)) -> truncusat_u(x).
  LLVM_ABI bool matchTruncUSatU(MachineInstr &MI, MachineInstr &MinMI) const;

  // Combine truncusat_u(fptoui(x)) -> fptoui_sat(x)
  LLVM_ABI bool matchTruncUSatUToFPTOUISat(MachineInstr &MI,
                                           MachineInstr &SrcMI) const;

  /// Match:
  /// (G_*MULO x, 0) -> 0 + no carry out
  LLVM_ABI bool matchMulOBy0(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchFsubToFneg(MachineInstr &MI) const;

  LLVM_ABI bool canCombineFMadOrFMA(MachineInstr &MI, bool &AllowFusionGlobally,
                                    bool &HasFMAD, bool &Aggressive,
                                    bool CanReassociate = false) const;

  /// Transform (fadd (fmul x, y), z) -> (fma x, y, z)
  ///           (fadd (fmul x, y), z) -> (fmad x, y, z)
  LLVM_ABI bool matchCombineFAddFMulToFMadOrFMA(MachineInstr &MI,
                                                BuildFnTy &MatchInfo) const;

  /// Transform (fadd (fpext (fmul x, y)), z) -> (fma (fpext x), (fpext y), z)
  ///           (fadd (fpext (fmul x, y)), z) -> (fmad (fpext x), (fpext y), z)
  LLVM_ABI bool
  matchCombineFAddFpExtFMulToFMadOrFMA(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  /// Transform (fadd (fma x, y, (fmul u, v)), z) -> (fma x, y, (fma u, v, z))
  ///          (fadd (fmad x, y, (fmul u, v)), z) -> (fmad x, y, (fmad u, v, z))
  LLVM_ABI bool matchCombineFAddFMAFMulToFMadOrFMA(MachineInstr &MI,
                                                   BuildFnTy &MatchInfo) const;

  // Transform (fadd (fma x, y, (fpext (fmul u, v))), z)
  //            -> (fma x, y, (fma (fpext u), (fpext v), z))
  //           (fadd (fmad x, y, (fpext (fmul u, v))), z)
  //            -> (fmad x, y, (fmad (fpext u), (fpext v), z))
  LLVM_ABI bool
  matchCombineFAddFpExtFMulToFMadOrFMAAggressive(MachineInstr &MI,
                                                 BuildFnTy &MatchInfo) const;

  /// Transform (fsub (fmul x, y), z) -> (fma x, y, -z)
  ///           (fsub (fmul x, y), z) -> (fmad x, y, -z)
  LLVM_ABI bool matchCombineFSubFMulToFMadOrFMA(MachineInstr &MI,
                                                BuildFnTy &MatchInfo) const;

  /// Transform (fsub (fneg (fmul, x, y)), z) -> (fma (fneg x), y, (fneg z))
  ///           (fsub (fneg (fmul, x, y)), z) -> (fmad (fneg x), y, (fneg z))
  LLVM_ABI bool matchCombineFSubFNegFMulToFMadOrFMA(MachineInstr &MI,
                                                    BuildFnTy &MatchInfo) const;

  /// Transform (fsub (fpext (fmul x, y)), z)
  ///           -> (fma (fpext x), (fpext y), (fneg z))
  ///           (fsub (fpext (fmul x, y)), z)
  ///           -> (fmad (fpext x), (fpext y), (fneg z))
  LLVM_ABI bool
  matchCombineFSubFpExtFMulToFMadOrFMA(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  /// Transform (fsub (fpext (fneg (fmul x, y))), z)
  ///           -> (fneg (fma (fpext x), (fpext y), z))
  ///           (fsub (fpext (fneg (fmul x, y))), z)
  ///           -> (fneg (fmad (fpext x), (fpext y), z))
  LLVM_ABI bool
  matchCombineFSubFpExtFNegFMulToFMadOrFMA(MachineInstr &MI,
                                           BuildFnTy &MatchInfo) const;

  LLVM_ABI bool
  matchRepeatedFPDivisor(MachineInstr &MI,
                         SmallVector<MachineInstr *> &MatchInfo) const;
  LLVM_ABI void
  applyRepeatedFPDivisor(SmallVector<MachineInstr *> &MatchInfo) const;

  LLVM_ABI bool matchBuildVectorIdentityFold(MachineInstr &MI,
                                             Register &MatchInfo) const;
  LLVM_ABI bool matchTruncBuildVectorFold(MachineInstr &MI,
                                          Register &MatchInfo) const;
  LLVM_ABI bool matchTruncLshrBuildVectorFold(MachineInstr &MI,
                                              Register &MatchInfo) const;

  /// True when \p A and \p B are the same register, including through copies,
  /// or different registers holding the same scalar or splat integer constant.
  LLVM_ABI bool matchSameRegOrICstOrSplat(Register A, Register B) const;

  LLVM_ABI bool isConstantNaN(Register Reg) const;

  /// \returns true if it is possible to simplify a select instruction \p MI
  /// to a min/max instruction of some sort.
  LLVM_ABI bool matchSimplifySelectToMinMax(MachineInstr &MI,
                                            BuildFnTy &MatchInfo) const;

  /// Transform:
  ///   (X + Y) == X -> Y == 0
  ///   (X - Y) == X -> Y == 0
  ///   (X ^ Y) == X -> Y == 0
  ///   (X + Y) != X -> Y != 0
  ///   (X - Y) != X -> Y != 0
  ///   (X ^ Y) != X -> Y != 0
  LLVM_ABI bool matchRedundantBinOpInEquality(MachineInstr &MI,
                                              BuildFnTy &MatchInfo) const;

  /// Match shifts greater or equal to the range (the bitwidth of the result
  /// datatype, or the effective bitwidth of the source value).
  LLVM_ABI bool matchShiftsTooBig(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// Match constant LHS ops that should be commuted.
  LLVM_ABI bool matchCommuteConstantToRHS(MachineInstr &MI) const;

  /// Combine sext of trunc.
  LLVM_ABI bool matchSextOfTrunc(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  /// Combine zext of trunc.
  LLVM_ABI bool matchZextOfTrunc(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  /// Combine zext nneg to sext.
  LLVM_ABI bool matchNonNegZext(const MachineOperand &MO,
                                BuildFnTy &MatchInfo) const;

  /// Match constant LHS FP ops that should be commuted.
  LLVM_ABI bool matchCommuteFPConstantToRHS(MachineInstr &MI) const;

  /// Combine select to integer min/max.
  LLVM_ABI bool matchSelectIMinMax(const MachineOperand &MO,
                                   BuildFnTy &MatchInfo) const;

  /// Tranform (neg (min/max x, (neg x))) into (max/min x, (neg x)).
  LLVM_ABI bool matchSimplifyNegMinMax(MachineInstr &MI,
                                       BuildFnTy &MatchInfo) const;

  /// Combine selects.
  LLVM_ABI bool matchSelect(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// Combine ands.
  LLVM_ABI bool matchAnd(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// Combine ors.
  LLVM_ABI bool matchOr(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// trunc (binop X, C) --> binop (trunc X, trunc C).
  LLVM_ABI bool matchNarrowBinop(const MachineInstr &TruncMI,
                                 const MachineInstr &BinopMI,
                                 BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchCastOfInteger(const MachineInstr &CastMI,
                                   BuildFnTy &MatchInfo) const;

  /// Combine addos.
  LLVM_ABI bool matchAddOverflow(MachineInstr &MI, BuildFnTy &MatchInfo) const;

  /// Combine extract vector element.
  LLVM_ABI bool matchExtractVectorElement(MachineInstr &MI) const;

  /// Combine extract vector element with a build vector on the vector register.
  LLVM_ABI bool
  matchExtractVectorElementWithBuildVector(const MachineInstr &MI,
                                           const MachineInstr &MI2,
                                           BuildFnTy &MatchInfo) const;

  /// Combine extract vector element with a build vector trunc on the vector
  /// register.
  LLVM_ABI bool
  matchExtractVectorElementWithBuildVectorTrunc(const MachineOperand &MO,
                                                BuildFnTy &MatchInfo) const;

  /// Combine extract vector element with a shuffle vector on the vector
  /// register.
  LLVM_ABI bool
  matchExtractVectorElementWithShuffleVector(const MachineInstr &MI,
                                             const MachineInstr &MI2,
                                             BuildFnTy &MatchInfo) const;

  /// Combine extract vector element with a insert vector element on the vector
  /// register and different indices.
  LLVM_ABI bool
  matchExtractVectorElementWithDifferentIndices(const MachineOperand &MO,
                                                BuildFnTy &MatchInfo) const;

  /// Remove references to rhs if it is undef
  LLVM_ABI bool matchShuffleUndefRHS(MachineInstr &MI,
                                     BuildFnTy &MatchInfo) const;

  /// Turn shuffle a, b, mask -> shuffle undef, b, mask iff mask does not
  /// reference a.
  LLVM_ABI bool matchShuffleDisjointMask(MachineInstr &MI,
                                         BuildFnTy &MatchInfo) const;

  /// \returns true if \p Reg is a fixed vector constant whose elements are all
  /// 0 or 1.
  LLVM_ABI bool isZeroOrOneVector(Register Reg) const;

  /// Use a function which takes in a MachineIRBuilder to perform a combine.
  /// By default, it erases the instruction def'd on \p MO from the function.
  LLVM_ABI void applyBuildFnMO(const MachineOperand &MO,
                               BuildFnTy &MatchInfo) const;

  /// Match FPOWI if it's safe to extend it into a series of multiplications.
  LLVM_ABI bool matchFPowIExpansion(MachineInstr &MI, int64_t Exponent) const;

  /// Expands FPOWI into a series of multiplications and a division if the
  /// exponent is negative.
  LLVM_ABI void applyExpandFPowI(MachineInstr &MI, int64_t Exponent) const;

  /// Combine insert vector element OOB.
  LLVM_ABI bool matchInsertVectorElementOOB(MachineInstr &MI) const;

  LLVM_ABI bool
  matchFreezeOfSingleMaybePoisonOperand(MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchAddOfVScale(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchMulOfVScale(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchSubOfVScale(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchShlOfVScale(const MachineOperand &MO,
                                 BuildFnTy &MatchInfo) const;

  /// Transform trunc ([asz]ext x) to x or ([asz]ext x) or (trunc x).
  LLVM_ABI bool matchTruncateOfExt(const MachineInstr &Root,
                                   const MachineInstr &ExtMI,
                                   BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchCastOfSelect(const MachineInstr &Cast,
                                  const MachineInstr &SelectMI,
                                  BuildFnTy &MatchInfo) const;
  LLVM_ABI bool matchFoldAPlusC1MinusC2(const MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchFoldC2MinusAPlusC1(const MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchFoldAMinusC1MinusC2(const MachineInstr &MI,
                                         BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchFoldC1Minus2MinusC2(const MachineInstr &MI,
                                         BuildFnTy &MatchInfo) const;

  // fold ((A-C1)+C2) -> (A+(C2-C1))
  LLVM_ABI bool matchFoldAMinusC1PlusC2(const MachineInstr &MI,
                                        BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchExtOfExt(const MachineInstr &FirstMI,
                              const MachineInstr &SecondMI,
                              BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchCastOfBuildVector(const MachineInstr &CastMI,
                                       const MachineInstr &BVMI,
                                       BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchCanonicalizeICmp(const MachineInstr &MI,
                                      BuildFnTy &MatchInfo) const;
  LLVM_ABI bool matchCanonicalizeFCmp(const MachineInstr &MI,
                                      BuildFnTy &MatchInfo) const;

  // unmerge_values(anyext(build vector)) -> build vector(anyext)
  LLVM_ABI bool matchUnmergeValuesAnyExtBuildVector(const MachineInstr &MI,
                                                    BuildFnTy &MatchInfo) const;

  // overflow sub
  LLVM_ABI bool matchSuboCarryOut(const MachineInstr &MI,
                                  BuildFnTy &MatchInfo) const;

  // (sext_inreg (sext_inreg x, K0), K1)
  LLVM_ABI bool matchRedundantSextInReg(MachineInstr &Root, MachineInstr &Other,
                                        BuildFnTy &MatchInfo) const;

  // (ctlz (xor x, (sra x, bitwidth-1))) -> (add (ctls x), 1) or
  // (ctlz (or (shl (xor x, (sra x, bitwidth-1)), 1), 1) -> (ctls x)
  LLVM_ABI bool matchCtls(MachineInstr &CtlzMI, BuildFnTy &MatchInfo) const;

  LLVM_ABI bool matchCountZeroToZeroPoison(MachineInstr &MI, unsigned Opc,
                                           unsigned ZeroPoisonOpc) const;

  /// Simplify a register use under \p DemandedBits and compute \p Known in
  /// the same walk. Partial-demand rewrites of shared values update only this
  /// use. With \p DoRewrite false, only check whether a simplification is
  /// possible, without changing MIR. Target hooks must pass Depth + 1 and
  /// forward \p DoRewrite.
  LLVM_ABI bool simplifyDemandedBits(MachineInstr &MI, unsigned OpNo,
                                     const APInt &DemandedBits,
                                     KnownBits &Known, unsigned Depth,
                                     bool DoRewrite) const;

  /// Match demanded-bits simplification of a root's register use.
  LLVM_ABI bool matchSimplifyDemandedBits(MachineInstr &MI,
                                          BuildFnTy &MatchInfo) const;

  /// Start demanded-bits analysis at a target instruction with all result bits
  /// demanded. Requires a single scalar result and value tracking. Target
  /// combine rules select the instructions to try; the target hook supplies
  /// operand demands. Probes without changing MIR and records the rewrite in
  /// \p MatchInfo on success.
  LLVM_ABI bool
  matchSimplifyDemandedBitsForTargetInstr(MachineInstr &MI,
                                          BuildFnTy &MatchInfo) const;

private:
  Register simplifyMultipleUseDemandedBits(Register R,
                                           const APInt &DemandedBits,
                                           unsigned Depth) const;

  /// Walk a use operand; \p DoRewrite false probes without changing MIR.
  bool simplifyDemandedBitsImpl(MachineInstr &MI, unsigned OpNo,
                                const APInt &DemandedBits, KnownBits &Known,
                                unsigned Depth, bool DoRewrite) const;

  /// Checks for legality of an indexed variant of \p LdSt.
  bool isIndexedLoadStoreLegal(GLoadStore &LdSt) const;

  /// \return true if the combine is running prior to legalization, or if a
  /// scalar \p Ty \p Opc (G_CONSTANT or G_FCONSTANT) is legal. For fixed
  /// vectors, also requires G_BUILD_VECTOR of those scalar constants to be
  /// legal. Scalable vectors are not constant folded and return false.
  bool isImmConstantLegalOrBeforeLegalizer(unsigned Opc, const LLT Ty) const;

  /// Helper function for matchBinopWithNeg: tries to match one commuted form
  /// of `a bitwiseop (~b +/- c)` -> `a bitwiseop ~(b -/+ c)`.
  bool matchBinopWithNegInner(Register MInner, Register Other, unsigned RootOpc,
                              Register Dst, LLT Ty, BuildFnTy &MatchInfo) const;
  /// Given a non-indexed load or store instruction \p MI, find an offset that
  /// can be usefully and legally folded into it as a post-indexing operation.
  ///
  /// \returns true if a candidate is found.
  bool findPostIndexCandidate(GLoadStore &MI, Register &Addr, Register &Base,
                              Register &Offset, bool &RematOffset) const;

  /// Given a non-indexed load or store instruction \p MI, find an offset that
  /// can be usefully and legally folded into it as a pre-indexing operation.
  ///
  /// \returns true if a candidate is found.
  bool findPreIndexCandidate(GLoadStore &MI, Register &Addr, Register &Base,
                             Register &Offset) const;

  /// Helper function for matchLoadOrCombine. Searches for Registers
  /// which may have been produced by a load instruction + some arithmetic.
  ///
  /// \param [in] Root - The search root.
  ///
  /// \returns The Registers found during the search.
  std::optional<SmallVector<Register, 8>>
  findCandidatesForLoadOrCombine(const MachineInstr *Root) const;

  /// Helper function for matchLoadOrCombine.
  ///
  /// Checks if every register in \p RegsToVisit is defined by a load
  /// instruction + some arithmetic.
  ///
  /// \param [out] MemOffset2Idx - Maps the byte positions each load ends up
  /// at to the index of the load.
  /// \param [in] MemSizeInBits - The number of bits each load should produce.
  ///
  /// \returns On success, a 3-tuple containing lowest-index load found, the
  /// lowest index, and the last load in the sequence.
  std::optional<std::tuple<GZExtLoad *, int64_t, GZExtLoad *>>
  findLoadOffsetsForLoadOrCombine(
      SmallDenseMap<int64_t, int64_t, 8> &MemOffset2Idx,
      const SmallVector<Register, 8> &RegsToVisit,
      const unsigned MemSizeInBits) const;

  /// Examines the G_PTR_ADD instruction \p PtrAdd and determines if performing
  /// a re-association of its operands would break an existing legal addressing
  /// mode that the address computation currently represents.
  bool reassociationCanBreakAddressingModePattern(MachineInstr &PtrAdd) const;

  /// Behavior when a floating point min/max is given one NaN and one
  /// non-NaN as input.
  enum class SelectPatternNaNBehaviour {
    NOT_APPLICABLE = 0, /// NaN behavior not applicable.
    RETURNS_NAN,        /// Given one NaN input, returns the NaN.
    RETURNS_OTHER,      /// Given one NaN input, returns the non-NaN.
    RETURNS_ANY /// Given one NaN input, can return either (or both operands are
                /// known non-NaN.)
  };

  /// \returns which of \p LHS and \p RHS would be the result of a non-equality
  /// floating point comparison where one of \p LHS and \p RHS may be NaN.
  ///
  /// If both \p LHS and \p RHS may be NaN, returns
  /// SelectPatternNaNBehaviour::NOT_APPLICABLE.
  SelectPatternNaNBehaviour
  computeRetValAgainstNaN(Register LHS, Register RHS,
                          bool IsOrderedComparison) const;

  /// Determines the floating point min/max opcode which should be used for
  /// a G_SELECT fed by a G_FCMP with predicate \p Pred.
  ///
  /// \returns 0 if this G_SELECT should not be combined to a floating point
  /// min or max. If it should be combined, returns one of
  ///
  /// * G_FMAXNUM
  /// * G_FMAXIMUM
  /// * G_FMINNUM
  /// * G_FMINIMUM
  ///
  /// Helper function for matchFPSelectToMinMax.
  unsigned getFPMinMaxOpcForSelect(CmpInst::Predicate Pred, LLT DstTy,
                                   SelectPatternNaNBehaviour VsNaNRetVal) const;

  /// Handle floating point cases for matchSimplifySelectToMinMax.
  ///
  /// E.g.
  ///
  /// select (fcmp uge x, 1.0) x, 1.0 -> fmax x, 1.0
  /// select (fcmp uge x, 1.0) 1.0, x -> fminnm x, 1.0
  bool matchFPSelectToMinMax(Register Dst, Register Cond, Register TrueVal,
                             Register FalseVal, BuildFnTy &MatchInfo) const;

  /// Try to fold selects to logical operations.
  bool tryFoldBoolSelectToLogic(GSelect *Select, BuildFnTy &MatchInfo) const;

  bool tryFoldSelectOfConstants(GSelect *Select, BuildFnTy &MatchInfo) const;

  bool isOneOrOneSplat(Register Src, bool AllowUndefs) const;
  bool isZeroOrZeroSplat(Register Src, bool AllowUndefs) const;
  bool isConstantSplatVector(Register Src, int64_t SplatValue,
                             bool AllowUndefs) const;
  bool isConstantOrConstantVectorI(Register Src) const;

  std::optional<APInt> getConstantOrConstantSplatVector(Register Src) const;

  /// Fold (icmp Pred1 V1, C1) && (icmp Pred2 V2, C2)
  /// or   (icmp Pred1 V1, C1) || (icmp Pred2 V2, C2)
  /// into a single comparison using range-based reasoning.
  bool tryFoldAndOrOrICmpsUsingRanges(GLogicalBinOp *Logic,
                                      BuildFnTy &MatchInfo) const;

  // Simplify (cmp cc0 x, y) (&& or ||) (cmp cc1 x, y) -> cmp cc2 x, y.
  bool tryFoldLogicOfFCmps(GLogicalBinOp *Logic, BuildFnTy &MatchInfo) const;

  bool isCastFree(unsigned Opcode, LLT ToTy, LLT FromTy) const;

  bool constantFoldICmp(const GICmp &ICmp, const GIConstant &LHSCst,
                        const GIConstant &RHSCst, BuildFnTy &MatchInfo) const;
  bool constantFoldFCmp(const GFCmp &FCmp, const GFConstant &LHSCst,
                        const GFConstant &RHSCst, BuildFnTy &MatchInfo) const;
};
} // namespace llvm

#endif
