//===- SLPUtils.h - SLP Vectorizer free utility helpers --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Internal header used by SLPVectorizer.cpp. It declares free helper
// functions that do not depend on BoUpSLP, InstructionsState, or any other
// SLP-private type. Splitting them out keeps SLPVectorizer.cpp focused on
// the build / legality / cost / codegen pipeline.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPUTILS_H
#define LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPUTILS_H

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/VFABIDemangler.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>

namespace llvm {
class AssumptionCache;
class BasicBlock;
class BatchAAResults;
class CallInst;
class Constant;
class DataLayout;
class DebugLoc;
class DominatorTree;
class Function;
class InsertElementInst;
class Instruction;
class IRBuilderBase;
class LoadInst;
class Loop;
class LoopInfo;
class PHINode;
class ScalarEvolution;
class SelectInst;
class TargetLibraryInfo;
class Type;
class Value;
} // namespace llvm

namespace llvm::slpvectorizer {

class SLPAnalysisCache;

/// Limit of the number of uses for potentially transformed instructions/values,
/// used in checks to avoid compile-time explode.
inline constexpr int UsesLimit = 64;

/// \returns True if the value is a constant (but not globals/constant
/// expressions).
bool isConstant(Value *V);

/// \returns the identity constant of type \p Ty for the operands of the
/// binary \p Opcode chain (e.g. 0 for add, 1 for mul, all-ones for and, -0.0
/// for fadd, 1.0 for fmul). If \p Negated, the identity of an operand
/// subtracted from the chain, which is +0.0 for fadd.
Constant *getReassocIdentity(unsigned Opcode, Type *Ty, bool Negated);

/// \returns True if \p V is the identity constant for the operands of the
/// binary \p Opcode chain, subtracted from the chain if \p Negated.
bool isBinOpIdentityConstant(const Value *V, unsigned Opcode,
                             bool Negated = false);

/// \returns True if \p V is an integer binary operator, which gives an undef
/// result for the undef operands: neither a shift nor a division.
bool isUndefTolerantBinOp(const Value *V);

/// \returns the load operand of the undef tolerant binary operator \p V, if
/// any.
const LoadInst *getLoadOfUndefTolerantBinOp(const Value *V);

/// \returns the opcode of the combines emitted for a reassociated node:
/// subtract chains regroup their positive and negative operand columns with
/// plain adds.
unsigned getReassocCombineOpcode(unsigned Opcode);

/// \returns True if \p I can be a link of a flattenable binary chain:
/// subtracts flatten as adds of a negated leaf, float subtracts need reassoc
/// to allow the regrouping.
bool isReassocChainLink(const Instruction *I);

/// Checks if \p V is one of vector-like instructions, i.e. undef,
/// insertelement/extractelement with constant indices for fixed vector type
/// or extractvalue instruction.
bool isVectorLikeInstWithConstOps(Value *V);

/// \returns the number of elements for Ty.
unsigned getNumElements(Type *Ty);

/// Returns power-of-2 number of elements in a single register (part), given
/// the total number of elements \p Size and number of registers (parts) \p
/// NumParts.
unsigned getPartNumElems(unsigned Size, unsigned NumParts);

/// Returns correct remaining number of elements, considering total amount
/// \p Size, (power-of-2 number) of elements in a single register
/// \p PartNumElems and current register (part) \p Part.
unsigned getNumElems(unsigned Size, unsigned PartNumElems, unsigned Part);

#if !defined(NDEBUG)
/// Print a short descriptor of the instruction bundle suitable for debug
/// output.
std::string shortBundleName(ArrayRef<Value *> VL, int Idx = -1);
#endif

/// \returns True if all of the instructions in \p VL are in the same block.
bool allSameBlock(ArrayRef<Value *> VL);

/// \returns True if all of the values in \p VL are constants (but not
/// globals/constant expressions).
bool allConstant(ArrayRef<Value *> VL);

/// \returns True if all of the values in \p VL are identical or some of them
/// are UndefValue.
bool isSplat(ArrayRef<Value *> VL);

/// Checks if \p LHS and \p RHS are the same intrinsic, or one is llvm.fma
/// and the other is llvm.fmuladd, since both lower to the same fused
/// vector operation.
/// \returns the intrinsic ID to use for the pair (\p RHS if the IDs match,
/// otherwise Intrinsic::fma), or Intrinsic::not_intrinsic if they are not
/// equivalent.
Intrinsic::ID isEquivalentIntrinsicID(Intrinsic::ID LHS, Intrinsic::ID RHS);

/// Returns true if \p CI accesses only the memory of its arguments and has the
/// vector variants or, for \p ReVec, calls the vector function.
bool isVectorizableArgMemCall(const CallInst *CI, const TargetLibraryInfo &TLI,
                              bool ReVec);

/// Returns the unmasked vector variant of \p CI for \p VF elements, none for
/// the nobuiltin or vararg call. For the known lane calls \p VL, the variant,
/// taking the trailing arguments as linear scalars of the first lane, is
/// preferred if \p AllowLinear is set and these arguments advance by the linear
/// steps across the lanes. Otherwise, the variant with all the arguments
/// vectorized is returned, which may be wider than \p VF for the non-power-of-2
/// \p VF of the calls without memory accesses. The calls of the vector function
/// use the vector function of the same scalar function, which processes all the
/// elements.
std::optional<VFInfo> getCallVectorVariant(const CallInst *CI, unsigned VF,
                                           ArrayRef<Value *> VL,
                                           ScalarEvolution &SE,
                                           const TargetLibraryInfo &TLI,
                                           bool AllowLinear = true);

/// Returns the number of the leading calls of \p VL, which form the widest
/// power-of-2 part with a vector variant, if the remaining calls are covered
/// by such parts of at least 2 calls too. Returns 0 otherwise.
unsigned getCallVariantPartVF(ArrayRef<Value *> VL, ScalarEvolution &SE,
                              const TargetLibraryInfo &TLI);

/// Returns the number of the leading arguments of the calls \p VL with the main
/// call \p CI, vectorized for the vector variant. The remaining linear
/// arguments are passed as the scalars of the first lane.
unsigned getNumVectorCallArgs(const CallInst *CI, ArrayRef<Value *> VL,
                              ScalarEvolution &SE,
                              const TargetLibraryInfo &TLI);

/// Returns true if the pointer arguments of the calls \p VL with the main call
/// \p CI may overlap in some of the writing calls. The vector function may
/// write the results in the order, different from the scalar function.
bool mayOverlapCallPointers(const CallInst *CI, ArrayRef<Value *> VL,
                            BatchAAResults &BatchAA,
                            const TargetLibraryInfo &TLI);

/// Returns the mask, widening \p VF lanes to \p PaddedVF lanes. The padded
/// lanes repeat the first lane, since the vector function may require
/// well-defined arguments.
SmallVector<int> createPaddingMask(unsigned VF, unsigned PaddedVF);

/// \returns True if \p I is commutative, handles CmpInst and BinaryOperator.
/// For BinaryOperator, it also checks if \p ValWithUses is used in specific
/// patterns that make it effectively commutative (like equality comparisons
/// with zero).
/// In most cases, users should not call this function directly (since \p I and
/// \p ValWithUses are the same). However, when analyzing interchangeable
/// instructions, we need to use the converted opcode along with the original
/// uses.
/// \param I The instruction to check for commutativity
/// \param ValWithUses The value whose uses are analyzed for special
/// patterns
bool isCommutative(const Instruction *I, const Value *ValWithUses,
                   bool IsCopyable = false);

/// This is a helper function to check whether \p I is commutative.
/// This is a convenience wrapper that calls the two-parameter version of
/// isCommutative with the same instruction for both parameters. This is
/// the common case where the instruction being checked for commutativity
/// is the same as the instruction whose uses are analyzed for special
/// patterns (see the two-parameter version above for details).
/// \param I The instruction to check for commutativity
/// \returns true if the instruction is commutative, false otherwise
bool isCommutative(const Instruction *I);

/// Checks if the operand is commutative. In commutative operations, not all
/// operands might commutable, e.g. for fmuladd only 2 first operands are
/// commutable.
bool isCommutableOperand(const Instruction *I, Value *ValWithUses, unsigned Op,
                         bool IsCopyable = false);

/// \returns number of operands of \p I, considering commutativity. Returns 2
/// for commutative intrinsics.
/// \param I The instruction to check for commutativity
unsigned getNumberOfPotentiallyCommutativeOps(Instruction *I);

/// \returns inserting or extracting index of InsertElement, ExtractElement
/// or InsertValue instruction, using \p Offset as base offset for index.
/// \returns std::nullopt if the index is not an immediate.
std::optional<unsigned> getElementIndex(const Value *Inst, unsigned Offset = 0);

/// \returns True if all of the values in \p VL use the same opcode.
/// For comparison instructions, also checks if predicates match.
/// PoisonValues are considered matching. Interchangeable instructions are
/// not considered.
bool allSameOpcode(ArrayRef<Value *> VL);

/// \returns Optional element Idx for Extract{Value,Element} instructions.
std::optional<unsigned> getExtractIndex(const Instruction *E);

/// Return the vector whose elements appear in order across all lanes.
Value *getFullWidthExtractSource(ArrayRef<Value *> Lanes);

/// Compute the inverse permutation \p Mask of \p Indices.
void inversePermutation(ArrayRef<unsigned> Indices, SmallVectorImpl<int> &Mask);

/// Reorders the list of scalars in accordance with the given \p Mask.
void reorderScalars(SmallVectorImpl<Value *> &Scalars, ArrayRef<int> Mask);

/// Reorders the given \p Reuses mask according to the given \p Mask. \p Reuses
/// contains original mask for the scalars reused in the node. Procedure
/// transform this mask in accordance with the given \p Mask.
void reorderReuses(SmallVectorImpl<int> &Reuses, ArrayRef<int> Mask);

/// Reorders the given \p Order according to the given \p Mask. \p Order - is
/// the original order of the scalars. Procedure transforms the provided order
/// in accordance with the given \p Mask. If the resulting \p Order is just an
/// identity order, \p Order is cleared.
void reorderOrder(SmallVectorImpl<unsigned> &Order, ArrayRef<int> Mask,
                  bool BottomOrder = false);

/// Check if \p Order represents reverse order.
bool isReverseOrder(ArrayRef<unsigned> Order);

/// Checks if the given mask is a "clustered" mask with the same clusters of
/// size \p Sz, which are not identity submasks.
bool isRepeatedNonIdentityClusteredMask(ArrayRef<int> Mask, unsigned Sz);

/// Fills unset elements of \p Order (marked with the sentinel value equal to
/// the order size) with the corresponding elements of \p SecondaryOrder,
/// skipping already used indices, or with the identity order if
/// \p SecondaryOrder is empty.
void combineOrders(MutableArrayRef<unsigned> Order,
                   ArrayRef<unsigned> SecondaryOrder);

/// \returns True iff every value in \p VL has the same Type as the first.
bool allSameType(ArrayRef<Value *> VL);

/// Checks if the provided value does not require scheduling. It does not
/// require scheduling if this is not an instruction or it is an instruction
/// that does not read/write memory and all operands are either not
/// instructions or phi nodes or instructions from different blocks.
bool areAllOperandsNonInsts(Value *V);

/// Checks if the provided value does not require scheduling. It does not
/// require scheduling if this is not an instruction or it is an instruction
/// that does not read/write memory and all users are phi nodes or
/// instructions from different blocks.
bool isUsedOutsideBlock(Value *V);

/// Checks if the specified value does not require scheduling. It does not
/// require scheduling if all operands and all users do not need to be
/// scheduled in the current basic block.
bool doesNotNeedToBeScheduled(Value *V);

/// Checks if the specified array of instructions does not require scheduling.
/// It is so if all either instructions have operands that do not require
/// scheduling or their users do not require scheduling since they are phis or
/// in other basic blocks.
bool doesNotNeedToSchedule(ArrayRef<Value *> VL);

/// \returns inserting or extracting index of InsertElement / ExtractElement
/// instruction, using \p Offset as base offset for index. Only instantiated
/// for InsertElementInst and ExtractElementInst (see SLPUtils.cpp).
template <typename T>
std::optional<unsigned> getInsertExtractIndex(const Value *Inst,
                                              unsigned Offset);

void transformScalarShuffleIndiciesToVector(unsigned VecTyNumElements,
                                            SmallVectorImpl<int> &Mask);

/// \returns the number of groups of shufflevector
/// A group has the following features
/// 1. All of value in a group are shufflevector.
/// 2. The mask of all shufflevector is isExtractSubvectorMask.
/// 3. The mask of all shufflevector uses all of the elements of the source.
/// e.g., it is 1 group (%0)
/// %1 = shufflevector <16 x i8> %0, <16 x i8> poison,
///    <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
/// %2 = shufflevector <16 x i8> %0, <16 x i8> poison,
///    <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
/// it is 2 groups (%3 and %4)
/// %5 = shufflevector <8 x i16> %3, <8 x i16> poison,
///    <4 x i32> <i32 0, i32 1, i32 2, i32 3>
/// %6 = shufflevector <8 x i16> %3, <8 x i16> poison,
///    <4 x i32> <i32 4, i32 5, i32 6, i32 7>
/// %7 = shufflevector <8 x i16> %4, <8 x i16> poison,
///    <4 x i32> <i32 0, i32 1, i32 2, i32 3>
/// %8 = shufflevector <8 x i16> %4, <8 x i16> poison,
///    <4 x i32> <i32 4, i32 5, i32 6, i32 7>
/// it is 0 group
/// %12 = shufflevector <8 x i16> %10, <8 x i16> poison,
///     <4 x i32> <i32 0, i32 1, i32 2, i32 3>
/// %13 = shufflevector <8 x i16> %11, <8 x i16> poison,
///     <4 x i32> <i32 0, i32 1, i32 2, i32 3>
unsigned getShufflevectorNumGroups(ArrayRef<Value *> VL);

/// \returns a shufflevector mask which is used to vectorize shufflevectors
/// e.g.,
/// %5 = shufflevector <8 x i16> %3, <8 x i16> poison,
///    <4 x i32> <i32 0, i32 1, i32 2, i32 3>
/// %6 = shufflevector <8 x i16> %3, <8 x i16> poison,
///    <4 x i32> <i32 4, i32 5, i32 6, i32 7>
/// %7 = shufflevector <8 x i16> %4, <8 x i16> poison,
///    <4 x i32> <i32 0, i32 1, i32 2, i32 3>
/// %8 = shufflevector <8 x i16> %4, <8 x i16> poison,
///    <4 x i32> <i32 4, i32 5, i32 6, i32 7>
/// the result is
/// <0, 1, 2, 3, 12, 13, 14, 15, 16, 17, 18, 19, 28, 29, 30, 31>
SmallVector<int> calculateShufflevectorMask(ArrayRef<Value *> VL);

/// Checks if the values in \p VL can be represented as a shuffle of at most
/// two vector operands (extractelement lanes). On success, \p Mask is the
/// equivalent shuffle mask.
std::optional<TargetTransformInfo::ShuffleKind>
isFixedVectorShuffle(ArrayRef<Value *> VL, SmallVectorImpl<int> &Mask,
                     AssumptionCache *AC, SLPAnalysisCache &Cache);

/// Creates subvector insert. Generates shuffle using \p Generator or
/// using default shuffle.
Value *createInsertVector(
    IRBuilderBase &Builder, Value *Vec, Value *V, unsigned Index,
    function_ref<Value *(Value *, Value *, ArrayRef<int>)> Generator = {});

/// Generates subvector extract.
Value *createExtractVector(IRBuilderBase &Builder, Value *Vec,
                           unsigned SubVecVF, unsigned Index);

/// \returns true if \p InsertPt dominates all the uses of \p I from the block
/// of \p InsertPt. Returns false if \p I precedes \p InsertPt and has too many
/// uses to check.
bool dominatesAllUses(const DominatorTree &DT, const Instruction &InsertPt,
                      const Instruction &I);

/// \returns the division of \p X by \p Y in the block \p BB, paired with the
/// remainder \p Opcode of the same operands, for which \p Pred holds, or
/// nullptr.
Instruction *findPairedDivision(unsigned Opcode, Value *X, Value *Y,
                                const BasicBlock *BB,
                                function_ref<bool(Instruction *)> Pred);

/// Specifies the way the mask should be analyzed for undefs/poisonous elements
/// in the shuffle mask.
enum class UseMask {
  FirstArg,  ///< The mask is expected to be for permutation of 1-2 vectors,
             ///< check for the mask elements for the first argument (mask
             ///< indices are in range [0:VF)).
  SecondArg, ///< The mask is expected to be for permutation of 2 vectors, check
             ///< for the mask elements for the second argument (mask indices
             ///< are in range [VF:2*VF))
  UndefsAsMask ///< Consider undef mask elements (-1) as placeholders for
               ///< future shuffle elements and mark them as ones as being used
               ///< in future. Non-undef elements are considered as unused since
               ///< they're already marked as used in the mask.
};

/// Prepares a use bitset for the given mask either for the first argument or
/// for the second.
SmallBitVector buildUseMask(int VF, ArrayRef<int> Mask, UseMask MaskArg);

/// Checks if the given value is actually an undefined constant vector.
/// Also, if the \p UseMask is not empty, tries to check if the non-masked
/// elements actually mask the insertelement buildvector, if any. Elements set
/// in \p UseMask are unused and always reported as undefined.
template <bool IsPoisonOnly = false>
SmallBitVector isUndefVector(const Value *V,
                             const SmallBitVector &UseMask = {});

/// \returns True if in-tree use also needs extract. This refers to
/// possible scalar operand in vectorized instruction, including the arguments
/// of the vector function call after the first \p NumVecArgs vectorized ones.
bool doesInTreeUserNeedToExtract(Value *Scalar, Instruction *UserInst,
                                 unsigned NumVecArgs, TargetLibraryInfo *TLI,
                                 const TargetTransformInfo *TTI);

/// \returns the AA location that is being access by the instruction.
MemoryLocation getLocation(Instruction *I);

/// \returns True if the instruction is not a volatile or atomic load/store.
bool isSimple(Instruction *I);

/// Checks if the loads with scalar type \p ScalarTy and pointer operands
/// \p PointerOps are each (optionally via a constant-offset GEP) a
/// `select Cond, A, B` picking between the same two base pointers A/B on
/// every lane - the shape a fully unrolled `x = cond ? A[i] : B[i]` takes. On
/// success \p TrueBase / \p FalseBase are the candidate bases and
/// \p Conditions holds each lane's `select` condition, used to build the
/// blend mask. Lane \p Idx must be at `Base + Idx * sizeof(ScalarTy)`; only
/// dense, natural lane order starting at the base is recognized (reordered or
/// partial groups fall back to Gather/Scatter).
bool isSelectedBaseLoad(Type *ScalarTy, ArrayRef<Value *> PointerOps,
                        const DataLayout &DL, Value *&TrueBase,
                        Value *&FalseBase,
                        SmallVectorImpl<Value *> &Conditions);

/// Returns the alignment of the shared base pointer of a blended load for
/// the loads \p VL.
Align computeBlendedLoadBaseAlignment(ArrayRef<Value *> VL,
                                      const DataLayout &DL);

/// Returns the select instruction picking between the candidate base pointers
/// of the blended loads \p VL.
SelectInst *getBlendedLoadSelect(ArrayRef<Value *> VL);

/// Track state for select operand alignment.
struct SelectOperandAlignment {
  /// Scalar conditions whose selects exchanged their true and false operands.
  /// Key by value so this decision follows each condition through reordering.
  SmallPtrSet<Value *, 4> InvertedConditions;

  /// Map \p OpIdx between scalar select \p SI and the aligned operand columns.
  /// If its arms were swapped, indices 1 (true) and 2 (false) map to each
  /// other in either direction.
  unsigned getSelectOperandIndex(const SelectInst &SI, unsigned OpIdx) const;

  /// Return the per-lane mask of swapped arms in \p Conditions order.
  Constant *getInversionMask(ArrayRef<Value *> Conditions) const;
};

/// Normalize the select arms to a common predicate before building their SLP
/// subtrees. An OEQ/UNE bundle uses OEQ regardless of how many UNE lanes need
/// their arms swapped. Return the alignment, or nullptr if the operands are
/// already aligned or cannot be aligned.
std::unique_ptr<SelectOperandAlignment>
alignSelectOperands(ArrayRef<Value *> VL, ArrayRef<Value *> Conditions,
                    MutableArrayRef<Value *> TrueVals,
                    MutableArrayRef<Value *> FalseVals,
                    const TargetTransformInfo &TTI,
                    TargetTransformInfo::TargetCostKind CostKind);

/// Return the condition before the XOR correction when it uses \p FlipMask.
Value *lookThroughSelectInversion(Value *Cond, Constant *FlipMask);

/// Return true if this call is only used in the arms of select instructions.
/// Vector library calls may take a slow path on inputs discarded by a select.
bool isCallUsedOnlyAsSelectArm(const CallInst &CI);

/// Returns the common type for the indices of the single-index GEP lanes of
/// a GEP node with the main op \p VL0, or nullptr if no such type exists.
/// \p IsGEPLane tells which lanes of \p VL are matching GEPs, whose index is
/// used as is; all other lanes (copyable, poison, non-GEP pointers) are
/// modeled as gep V, 0 and just take a zero index of the common type.
/// The common type is the index type of \p VL0 if all matching lanes share
/// it. Otherwise the constant indices are cast: to the pointer index type if
/// there are no non-constant indices (or the index type of \p VL0 already is
/// the pointer index type), or to the index type of \p VL0 if all the
/// non-constant indices have that type and all the constants are
/// representable in it (GEP indices are sign-extended to the pointer index
/// width, so the value must fit as a signed number). A non-constant index of
/// a different type cannot be cast without a new instruction, so no common
/// type exists.
Type *getCommonGEPIndexType(ArrayRef<Value *> VL, Instruction *VL0,
                            function_ref<bool(Value *)> IsGEPLane,
                            const DataLayout &DL);

/// Checks if the pointers \p PointerOps of the gathered loads, which are not
/// compatible in the usual sense (some of them are constant-offset pointers,
/// some have runtime indices), still form a cheap address vector as a
/// copyable GEP node: a splat of the common base and a vector of indices.
/// The constant-offset lanes are the base itself or single-index GEPs of the
/// base with a constant index (modeled as gep V, 0 or as matching lanes with
/// constant indices), the other lanes are single-index GEPs of the base of
/// the same shape, whose indices are affine in a single runtime value (the
/// stride): optionally cast (all with the same cast opcode) values, each of
/// which is the stride itself or a binary operation of the stride and a
/// constant, like b[i * S] or b[S + i]. Duplicate lanes are not accepted:
/// the node would be a shuffled non-full vector, gathering the loads is
/// cheaper then.
bool isCopyableGEPAddressVector(ArrayRef<Value *> PointerOps);

/// Shuffles \p Mask in accordance with the given \p SubMask.
/// \param ExtendingManyInputs Supports reshuffling of the mask with not only
/// one but two input vectors.
void addMask(SmallVectorImpl<int> &Mask, ArrayRef<int> SubMask,
             bool ExtendingManyInputs = false);

/// Order may have elements assigned special value (size) which is out of
/// bounds. Such indices only appear on places which correspond to undef values
/// (see canReuseExtract for details) and used in order to avoid undef values
/// have effect on operands ordering.
/// The first loop below simply finds all unused indices and then the next loop
/// nest assigns these indices for undef values positions.
/// As an example below Order has two undef positions and they have assigned
/// values 3 and 7 respectively:
/// before:  6 9 5 4 9 2 1 0
/// after:   6 3 5 4 7 2 1 0
void fixupOrderingIndices(MutableArrayRef<unsigned> Order);

/// \returns a bitset for selecting opcodes. false for Opcode0 and true for
/// Opcode1.
SmallBitVector getAltInstrMask(ArrayRef<Value *> VL, Type *ScalarTy,
                               unsigned Opcode0, unsigned Opcode1);

/// Replicates the given \p Val \p VF times.
SmallVector<Constant *> replicateMask(ArrayRef<Constant *> Val, unsigned VF);

/// \returns the masked division/remainder intrinsic corresponding to \p
/// Opcode. Disabled lanes of these intrinsics are poison rather than UB,
/// unlike the plain opcode.
Intrinsic::ID getMaskedDivRemIntrinsic(unsigned Opcode);

/// Returns true if \p I forms a vectorizable bundle on its own and its single
/// user does not tear the vector apart. Loads and addresses are excluded: the
/// tree is built without the users, so it does not pay off the extracts. A
/// cast, feeding a multi-used cast, is excluded for the same reason, such a
/// user stays scalar. The fp-to-int conversions move the result to the other
/// register domain, so the extracts are paid on top of the repacking. The
/// values, feeding the inserts, are vectorized together with them by the
/// dedicated attempt.
bool isOnceUsedSeed(const Instruction *I);

/// If \p V is a single-use fpext of a single-use fptrunc forming a round-trip
/// back to the type of \p V, returns the fptrunc; the round-trip source is its
/// operand, always an instruction of the same type as \p V. If
/// \p MustBeElidable, matches only when the intermediate rounding may be
/// removed: both casts must allow contraction and the widening cast cannot
/// produce nan/inf.
Instruction *lookThroughCastRoundTrip(Value *V, bool MustBeElidable);

/// Narrow reduction leaf: the value, the shift applied after widening and
/// the mask applied in the narrow type before widening, clearing the bits
/// the absorbed narrow shls shift out and applying the absorbed narrow
/// and-masks. Lossless narrow shls contribute their known-zero bits to the
/// mask so matching lanes can form a splat. All-ones mask means nothing
/// was absorbed and no 'and' is needed.
struct NarrowedLeafInfo {
  NarrowedLeafInfo(Value *V, unsigned Shift, APInt Mask)
      : V(V), Shift(Shift), Mask(std::move(Mask)) {}

  Value *V = nullptr;
  unsigned Shift = 0;
  APInt Mask;
  /// Set to false, if the or chain is not disjoint
  bool Disjoint = true;
};

/// Recursively collects the narrow leaves of the widened reduction value
/// \p V. zext is looked through directly, same-kind binops per operand,
/// shl of a zext - only if no bits are shifted out in the current type,
/// shls in narrower types fold into the shift and ands with a constant into
/// the mask applied in the narrow type. Also collects the looked-through
/// instructions into \p ChainInsts.
void collectNarrowedLeaves(Value *V, unsigned RdxOpcode, unsigned WideBW,
                           unsigned MaxDepth,
                           SmallVectorImpl<NarrowedLeafInfo> &Leaves,
                           SmallVectorImpl<Instruction *> &ChainInsts);

TargetTransformInfo::TargetCostKind getSLPCostKind(const Function *F);

/// Returns a saturating unsigned upper bound of the scalar V. The numeric
/// bound keeps precision on arithmetic carries, where bit-wise analysis
/// loses it.
APInt getScalarMaxValue(const Value *V, unsigned Depth = 0);

/// Checks if the values in \p VL are zero-extended sub-fields of the same
/// wider integer scalar. Returns the source scalar, the field width and the
/// field permutation mask. The extraction dual of the lane-packing layout.
/// The field-to-lane mapping of the bitcast to the field vector is defined
/// for little-endian targets only.
std::optional<std::tuple<Value *, unsigned, SmallVector<int>>>
matchGatheredExtractedFields(ArrayRef<Value *> VL, const DataLayout &DL);

/// Description of a bitfield packing of vector lanes into a scalar value:
/// every lane contributes a disjoint contiguous byte field of the result.
struct BitPackInfo {
  static constexpr unsigned NoLane = std::numeric_limits<unsigned>::max();
  unsigned FieldWidth = 0;
  /// Lane covering each field, NoLane if the field is always zero.
  SmallVector<unsigned, 8> LaneOfField;
  /// Per-lane right-shift amounts bringing the field content to the low bits.
  SmallVector<uint64_t, 8> LShrAmts;

  /// True if any lane needs a right shift to align its field content.
  bool needsShift() const {
    return any_of(LShrAmts, [](uint64_t A) { return A != 0; });
  }
};

/// Computes the bitfield packing layout from the per-lane possibly set bits
/// of the source values, the per-lane left-shift amounts and the per-lane
/// masks (all-ones for unmasked lanes).
std::optional<BitPackInfo> computeBitPackInfo(unsigned BitWidth,
                                              ArrayRef<APInt> PossibleBits,
                                              ArrayRef<uint64_t> ShlAmts,
                                              ArrayRef<APInt> Masks);

/// Returns the byte shuffle mask packing the per-lane fields of the shifted
/// lanes (BytesPerLane bytes each) into the packed scalar of NumBytes bytes.
SmallVector<int> getBitPackMask(const BitPackInfo &Info, unsigned NumBytes,
                                unsigned NumElts, unsigned BytesPerLane);

/// Builds the bitfield packing of X into \p ResultTy per the layout and the
/// shift width. \p NumInsts returns the number of emitted instructions.
Value *buildBitPack(IRBuilderBase &Builder, Value *X, const BitPackInfo &Info,
                    Type *ResultTy, unsigned ShiftWidth, unsigned &NumInsts);

/// The debug values of the erased \p From are kept on its replacement \p To.
/// A record placed before \p To is cloned right after it, while the original
/// one is killed together with the scalar, so the variable is undefined up to
/// \p To. The clone is skipped if it would pass a record of the same variable,
/// otherwise the variable would show a stale value.
void redirectDbgValues(Instruction &From, Value &To);
/// \returns true if \p IE1 is inserted before \p IE2 in their build-vector
/// chain. Both must have constant insert indices and belong to one chain.
bool isFirstInsertElement(const InsertElementInst *IE1,
                          const InsertElementInst *IE2);

/// \returns the debug location of \p PN, or an unknown location if it has
/// none.
DebugLoc getDebugLocFromPHI(const PHINode &PN);

/// \returns the number of elements of the homogeneous aggregate built by
/// \p InsertInst (insertelement or insertvalue), or std::nullopt if it is not
/// a homogeneous aggregate.
std::optional<unsigned> getAggregateSize(Instruction *InsertInst);

/// \returns the innermost loop starting from \p L for which at least one value
/// in \p VL is not loop-invariant.
const Loop *findInnermostNonInvariantLoop(const Loop *L, ArrayRef<Value *> VL);

/// \returns an estimated trip count for \p L, bounded by the loop-aware budget
/// \p LoopAwareTripCount. Returns 1 when the budget is 0.
unsigned getLoopTripCount(const Loop *L, ScalarEvolution &SE,
                          unsigned LoopAwareTripCount);

/// The regions of a sibling loop (the producer) and of the sibling loops after
/// it without the proven equal trip counts (the consumers), which use the
/// producer values. The trees, which reach the producer through the consumers,
/// gather the producer values.
struct SiblingLoopRegions {
  /// The producer loop and the blocks after it up to the consumer loops, by
  /// the block numbers.
  SmallBitVector Producer;
  /// The consumer loops and the blocks after them, by the block numbers.
  SmallBitVector Consumer;
};

/// \returns the regions of the sibling loops in \p LI, see SiblingLoopRegions.
SmallVector<SiblingLoopRegions> collectSiblingLoopRegions(const LoopInfo &LI,
                                                          ScalarEvolution &SE);

/// Check if two insertelement instructions are from the same buildvector.
bool areTwoInsertFromSameBuildVector(
    InsertElementInst *VU, InsertElementInst *V,
    function_ref<Value *(InsertElementInst *)> GetBaseOperand);

/// Emits a freeze of \p V right after its definition, or at the entry block of
/// \p F for non-instructions, preserving \p Builder's insert point.
Value *createFreezeAfterDef(IRBuilderBase &Builder, Value *V, Function &F,
                            const Twine &Name = "");

} // namespace llvm::slpvectorizer

#endif // LLVM_LIB_TRANSFORMS_VECTORIZE_SLPVECTORIZER_SLPUTILS_H
