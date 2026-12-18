//===-- Bitcode/Reader/ValueList.h - Number values --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This class gives values and types Unique ID's.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_BITCODE_READER_VALUELIST_H
#define LLVM_LIB_BITCODE_READER_VALUELIST_H

#include "llvm/IR/Constants.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include <cassert>
#include <utility>
#include <vector>

namespace llvm {

class Error;
class Type;
class Value;

class BitcodeReaderValueList {
  /// Stores a Value* with its bitcode TypeID. Immutable context-owned
  /// ConstantData values are stored untracked (avoiding ValueHandleBase
  /// DenseMap registration/removal churn), since BitcodeReader is owned by
  /// Module and always destroyed before LLVMContext.
  struct ValueSlot {
    union {
      WeakTrackingVH Tracked;
      Value *Untracked;
    };
    unsigned TypeID = 0;
    bool IsTracked = false;

    ValueSlot() : Untracked(nullptr) {}
    ValueSlot(Value *V, unsigned TID) : TypeID(TID) {
      if (V && !isa<ConstantData>(V)) {
        new (&Tracked) WeakTrackingVH(V);
        IsTracked = true;
      } else {
        Untracked = V;
        IsTracked = false;
      }
    }
    ValueSlot(const ValueSlot &Other)
        : TypeID(Other.TypeID), IsTracked(Other.IsTracked) {
      if (IsTracked)
        new (&Tracked) WeakTrackingVH(Other.Tracked);
      else
        Untracked = Other.Untracked;
    }
    ValueSlot(ValueSlot &&Other) noexcept
        : TypeID(Other.TypeID), IsTracked(Other.IsTracked) {
      if (IsTracked)
        new (&Tracked) WeakTrackingVH(std::move(Other.Tracked));
      else
        Untracked = Other.Untracked;
    }
    ValueSlot &operator=(const ValueSlot &Other) {
      if (this == &Other)
        return *this;
      if (IsTracked)
        Tracked.~WeakTrackingVH();
      TypeID = Other.TypeID;
      IsTracked = Other.IsTracked;
      if (IsTracked)
        new (&Tracked) WeakTrackingVH(Other.Tracked);
      else
        Untracked = Other.Untracked;
      return *this;
    }
    ValueSlot &operator=(ValueSlot &&Other) noexcept {
      if (this == &Other)
        return *this;
      if (IsTracked)
        Tracked.~WeakTrackingVH();
      TypeID = Other.TypeID;
      IsTracked = Other.IsTracked;
      if (IsTracked)
        new (&Tracked) WeakTrackingVH(std::move(Other.Tracked));
      else
        Untracked = Other.Untracked;
      return *this;
    }
    ~ValueSlot() {
      if (IsTracked)
        Tracked.~WeakTrackingVH();
    }

    void set(Value *V) {
      if (V && !isa<ConstantData>(V)) {
        if (IsTracked)
          Tracked = V;
        else {
          new (&Tracked) WeakTrackingVH(V);
          IsTracked = true;
        }
      } else {
        if (IsTracked) {
          Tracked.~WeakTrackingVH();
          IsTracked = false;
        }
        Untracked = V;
      }
    }

    Value *get() const {
      return IsTracked ? static_cast<Value *>(Tracked) : Untracked;
    }
  };

  /// Maps Value ID to ValueSlot (Value* and Type ID).
  std::vector<ValueSlot> ValuePtrs;

  /// Maximum number of valid references. Forward references exceeding the
  /// maximum must be invalid.
  unsigned RefsUpperBound;

  using MaterializeValueFnTy =
      std::function<Expected<Value *>(unsigned, BasicBlock *)>;
  MaterializeValueFnTy MaterializeValueFn;

public:
  BitcodeReaderValueList(size_t RefsUpperBound,
                         MaterializeValueFnTy MaterializeValueFn)
      : RefsUpperBound(std::min((size_t)std::numeric_limits<unsigned>::max(),
                                RefsUpperBound)),
        MaterializeValueFn(MaterializeValueFn) {}

  // vector compatibility methods
  unsigned size() const { return ValuePtrs.size(); }
  void resize(unsigned N) {
    ValuePtrs.resize(N);
  }
  void push_back(Value *V, unsigned TypeID) {
    ValuePtrs.emplace_back(V, TypeID);
  }

  void clear() {
    ValuePtrs.clear();
  }

  Value *operator[](unsigned i) const {
    assert(i < ValuePtrs.size());
    return ValuePtrs[i].get();
  }

  unsigned getTypeID(unsigned ValNo) const {
    assert(ValNo < ValuePtrs.size());
    return ValuePtrs[ValNo].TypeID;
  }

  Value *back() const { return ValuePtrs.back().get(); }
  void pop_back() {
    ValuePtrs.pop_back();
  }
  bool empty() const { return ValuePtrs.empty(); }

  void shrinkTo(unsigned N) {
    assert(N <= size() && "Invalid shrinkTo request!");
    ValuePtrs.resize(N);
  }

  void replaceValueWithoutRAUW(unsigned ValNo, Value *NewV) {
    assert(ValNo < ValuePtrs.size());
    ValuePtrs[ValNo].set(NewV);
  }

  Value *getValueFwdRef(unsigned Idx, Type *Ty, unsigned TyID,
                        BasicBlock *ConstExprInsertBB);

  Error assignValue(unsigned Idx, Value *V, unsigned TypeID);
};

} // end namespace llvm

#endif // LLVM_LIB_BITCODE_READER_VALUELIST_H
