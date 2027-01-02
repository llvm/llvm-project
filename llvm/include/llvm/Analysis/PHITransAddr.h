//===- PHITransAddr.h - PHI Translation for Addresses -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the PHITransAddr class.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_ANALYSIS_PHITRANSADDR_H
#define LLVM_ANALYSIS_PHITRANSADDR_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/Compiler.h"
#include <optional>

namespace llvm {
class AssumptionCache;
class DominatorTree;
class DataLayout;
class TargetLibraryInfo;

/// Storage of either a normal Value address, or a select instruction together
/// with a pair of addresses for the "true" and "false" variant of a
/// select-dependent address.  If the addresses are not present (both null), V
/// is a normal address; otherwise V is a select instruction and the pair holds
/// the "true" and "false" addresses.
class SelectAddr {
public:
  using SelectAddrs = std::pair<Value *, Value *>;

  SelectAddr(Value *Addr) : V(Addr), Addrs(nullptr, nullptr) {}
  SelectAddr(SelectInst *Sel, SelectAddrs Addrs) : V(Sel), Addrs(Addrs) {
    assert(Sel && "Select must be present");
    assert(hasSelectAddrs() && "Addrs must be present");
  }

  bool hasSelectAddrs() const { return Addrs.first && Addrs.second; }

  Value *getAddr() const {
    assert(!hasSelectAddrs() && "this is a select address");
    return V;
  }

  std::pair<SelectInst *, SelectAddrs> getSelectAndAddrs() const {
    assert(hasSelectAddrs() && "this is not a select address");
    return {cast<SelectInst>(V), Addrs};
  }

private:
  Value *V;
  SelectAddrs Addrs;
};

/// PHITransAddr - An address value which tracks and handles phi translation.
/// As we walk "up" the CFG through predecessors, we need to ensure that the
/// address we're tracking is kept up to date.  For example, if we're analyzing
/// an address of "&A[i]" and walk through the definition of 'i' which is a PHI
/// node, we *must* phi translate i to get "&A[j]" or else we will analyze an
/// incorrect pointer in the predecessor block.
///
/// This is designed to be a relatively small object that lives on the stack and
/// is copyable.
///
class PHITransAddr {
  /// Addr - The actual address we're analyzing.
  Value *Addr;

  /// The DataLayout we are playing with.
  const DataLayout &DL;

  /// TLI - The target library info if known, otherwise null.
  const TargetLibraryInfo *TLI = nullptr;

  /// A cache of \@llvm.assume calls used by SimplifyInstruction.
  AssumptionCache *AC;

  /// InstInputs - The inputs for our symbolic address.
  SmallVector<Instruction*, 4> InstInputs;

  /// Inputs known before translating the current expression. Inputs exposed by
  /// incorporating an instruction are added, but translated values are not.
  SmallVector<Instruction *, 4> InstInputSnapshot;

public:
  PHITransAddr(Value *Addr, const DataLayout &DL, AssumptionCache *AC)
      : Addr(Addr), DL(DL), AC(AC) {
    // If the address is an instruction, the whole thing is considered an input.
    addAsInput(Addr);
  }

  Value *getAddr() const { return Addr; }

  /// If the address expression depends on a select instruction (possibly
  /// through casts or GEPs), return that select instruction.  Otherwise return
  /// nullptr.  This is used to drive translation of both sides of a
  /// select-dependent address (see the \p Cond overload of translateValue).
  LLVM_ABI SelectInst *getSelect() const;

  /// needsPHITranslationFromBlock - Return true if moving from the specified
  /// BasicBlock to its predecessors requires PHI translation.
  bool needsPHITranslationFromBlock(BasicBlock *BB) const {
    // We do need translation if one of our input instructions is defined in
    // this block.
    return any_of(InstInputs, [BB](const auto &InstInput) {
      return InstInput->getParent() == BB;
    });
  }

  /// isPotentiallyPHITranslatable - If this needs PHI translation, return true
  /// if we have some hope of doing it.  This should be used as a filter to
  /// avoid calling PHITranslateValue in hopeless situations.
  LLVM_ABI bool isPotentiallyPHITranslatable() const;

  /// translateValue - PHI translate the current address up the CFG from
  /// CurBB to Pred, updating our state to reflect any needed changes.  If
  /// 'MustDominate' is true, the translated value must dominate PredBB.
  LLVM_ABI Value *translateValue(BasicBlock *CurBB, BasicBlock *PredBB,
                                 const DominatorTree *DT, bool MustDominate);

  /// PHI translate the current address from \p CurBB to \p PredBB, and if the
  /// resulting address depends on a select instruction with condition \p Cond,
  /// translate both the "true" and the "false" side. Returns a pair of
  /// addresses (true, false); either may be null on failure.
  LLVM_ABI SelectAddr::SelectAddrs translateValue(BasicBlock *CurBB,
                                                  BasicBlock *PredBB,
                                                  const DominatorTree *DT,
                                                  Value *Cond);

  /// \p Translated is the result of translating this address from \p CurBB
  /// into \p PredBB. If that translation failed because the address depends on
  /// a select, try translating this address for each arm of the select instead.
  /// Returns the select with both arm addresses, if both could be translated.
  LLVM_ABI std::optional<SelectAddr>
  translateSelectArms(const PHITransAddr &Translated, BasicBlock *CurBB,
                      BasicBlock *PredBB, const DominatorTree *DT) const;

  /// translateWithInsertion - PHI translate this value into the specified
  /// predecessor block, inserting a computation of the value if it is
  /// unavailable.
  ///
  /// All newly created instructions are added to the NewInsts list.  This
  /// returns null on failure.
  ///
  LLVM_ABI Value *
  translateWithInsertion(BasicBlock *CurBB, BasicBlock *PredBB,
                         const DominatorTree &DT,
                         SmallVectorImpl<Instruction *> &NewInsts);

  LLVM_ABI void dump() const;

  /// verify - Check internal consistency of this data structure.  If the
  /// structure is valid, it returns true.  If invalid, it prints errors and
  /// returns false.
  LLVM_ABI bool verify() const;

private:
  /// Recover an available address for one select arm by comparing the
  /// translated GEP chain against available ones in decomposed form.
  Value *findAvailableSelectArmAddr(Value *Cond, BasicBlock *CurBB,
                                    BasicBlock *PredBB, const DominatorTree *DT,
                                    bool CondVal) const;

  Value *translateSubExpr(Value *V, BasicBlock *CurBB, BasicBlock *PredBB,
                          const DominatorTree *DT, Value *Cond = nullptr,
                          bool CondVal = false);

  /// insertTranslatedSubExpr - Insert a computation of the PHI translated
  /// version of 'V' for the edge PredBB->CurBB into the end of the PredBB
  /// block.  All newly created instructions are added to the NewInsts list.
  /// This returns null on failure.
  ///
  Value *insertTranslatedSubExpr(Value *InVal, BasicBlock *CurBB,
                                 BasicBlock *PredBB, const DominatorTree &DT,
                                 SmallVectorImpl<Instruction *> &NewInsts);

  /// addAsInput - If the specified value is an instruction, add it as an input.
  Value *addAsInput(Value *V) {
    // If V is an instruction, it is now an input.
    if (Instruction *VI = dyn_cast<Instruction>(V))
      InstInputs.push_back(VI);
    return V;
  }
};

} // end namespace llvm

#endif
