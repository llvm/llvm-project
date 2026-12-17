//===- LoadStoreVec.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A pass that vectorizes short store-load chains.
// Unlike generic bundle vectorization, this pass can vectorize instructions
// of different types.
//

#ifndef LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_LOADSTOREVEC_H
#define LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_LOADSTOREVEC_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/SandboxIR/Pass.h"
#include "llvm/Support/InstructionCost.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Legality.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Scheduler.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/VecUtils.h"

#include <optional>

namespace llvm {

class DataLayout;

namespace sandboxir {

class Context;
class Value;
class Instruction;
class Type;
class Constant;

/// Reinterprets the bits of a value as another type of the same size, for
/// example float 1.0 as i32 0x3f800000, a null pointer as i64 0, or <2 x i32>
/// as double. Used by createConstantVector() to pack constants, and by
/// vectorizeLoads() to unpack each load from the vector load.
class SameSizeReinterpret {
  /// A single cast in the chain built by getCastChain().
  using CastStep = std::pair<Instruction::Opcode, Type *>;

  /// \returns an integer type with the same layout as \p Ty: iN for scalars,
  /// <N x iM> for vectors.
  static Type *getIntTypeFor(Type *Ty, const DataLayout &DL);

  /// \returns the casts that reinterpret \p SrcTy as \p DestTy, empty if the
  /// types match. \p SrcTy and \p DestTy must be the same size, and
  /// canReinterpret() must be true.
  static SmallVector<CastStep, 3> getCastChain(Type *SrcTy, Type *DestTy,
                                               const DataLayout &DL);

public:
  /// \returns true if \p SrcTy can be reinterpreted as \p DestTy. False when
  /// either type is a non-integral pointer, which has no stable integer
  /// representation.
  LLVM_ABI static bool canReinterpret(Type *SrcTy, Type *DestTy,
                                      const DataLayout &DL);

  /// Reinterprets \p V as \p DestTy, which must have the same size in \p DL,
  /// inserting casts before \p WhereIt. Casts of constants fold, so nothing is
  /// inserted for those. \returns nullptr if a non-integral pointer is
  /// involved.
  LLVM_ABI static Value *reinterpretValue(Value *V, Type *DestTy,
                                          BasicBlock::iterator WhereIt,
                                          Context &Ctx, const DataLayout &DL);

  /// Reinterprets constant \p C as \p DestTy, e.g., float 1.0 to i32
  /// 0x3f800000, or a null pointer to i64 0. \returns nullptr if a
  /// non-integral pointer is involved.
  LLVM_ABI static Constant *reinterpretConstant(Constant *C, Type *DestTy,
                                                const DataLayout &DL);
};

class LLVM_ABI LoadStoreVec final : public RegionPass {
  const DataLayout *DL = nullptr;
  /// The region saved by saveIR(), used by acceptOrRevert().
  Region *Rgn = nullptr;
  /// The region's cost at the time of saveIR().
  InstructionCost CostBefore = 0;
  const Analyses *A = nullptr;
  Context *Ctx = nullptr;
  LegalityAnalysis *Legality = nullptr;
  InstrMaps *IMaps = nullptr;
  VecUtils::DeadInstructionMorgue DeadInstrMorgue;

  /// Saves the IR along with the current cost of \p Rgn, so that
  /// acceptOrRevert() can tell whether vectorizing was profitable.
  void saveIR(Region &Rgn);

  /// Accepts the transaction saved by saveIR() if vectorizing was profitable,
  /// reverts it otherwise. \returns true if the transaction was accepted.
  bool acceptOrRevert();

  /// Checks legality of vectorization and \returns the vector type on success,
  /// nullopt otherwise.
  std::optional<Type *> canVectorize(BndlRef<Value *> Bndl);

  /// Builds a single vector load out of \p Loads. \returns the new load.
  LoadInst *createVectorLoad(BndlRef<Value *> Loads);

  /// Builds a single vector store out of \p Stores with a vector operand \p
  /// VecOp. \returns the new store.
  StoreInst *createVectorStore(BndlRef<Value *> Stores, Value *VecOp);

  /// \returns true if a vector of type \p FromTy can be unpacked as each
  /// of \p ToTypes.
  template <typename TypeRangeT>
  bool canUnpack(FixedVectorType *FromTy, TypeRangeT ToTypes);

  /// \p VecLoad is the vectorized \p OrigLoads. This function unpacks the
  /// elements of \p VecLoad that have uses, casting them back to the
  /// element's type (as in \p OrigLoads) if needed. Uses by instructions in
  /// \p SkipUsers (e.g., the stores about to be erased) are ignored.
  void unpackIfNeeded(LoadInst *VecLoad, BndlRef<Value *> OrigLoads,
                      BndlRef<Value *> SkipUsers = {});

  /// Packs \p Constants into one constant vector. The element type is chosen
  /// by VecUtils::getCombinedVectorTypeFor().
  ///
  /// \returns the packed constant vector, or nullptr if some constant cannot
  /// be converted, e.g., a vector constant that is not yet flattened, a
  /// non-integral pointer, or a wide constant without a known bit pattern such
  /// as a ConstantExpr or a global's address.
  Constant *createConstantVector(BndlRef<Constant *> Constants);

  /// Vectorizes \p Stores and their operands if constants or consecutive
  /// loads. Loads with uses other than \p Stores are unpacked from the vector
  /// load. \returns true on success.
  bool vectorizeStores(BndlRef<Value *> Stores, Region &Rgn);

  /// Vectorizes \p Loads into a single load and unpacks each original load
  /// from it, casting the lanes back to the load's type if needed.
  /// \return the packed load.
  LoadInst *vectorizeLoads(BndlRef<Value *> Loads, Region &Rgn);

public:
  LoadStoreVec(StringRef AuxArg) : RegionPass("load-store-vec") {
    assert(AuxArg.empty() && "This pass ignores aux arg!");
  }
  bool runOnRegion(Region &Rgn, const Analyses &A) final;
};

} // namespace sandboxir

} // namespace llvm

#endif // LLVM_TRANSFORMS_VECTORIZE_SANDBOXVECTORIZER_PASSES_STRUCTINITVEC_H
