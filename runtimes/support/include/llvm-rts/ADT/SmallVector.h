//===- llvm-rts/ADT/SmallVector.h - Vector with inline storage -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_RTS_ADT_SMALLVECTOR_H
#define LLVM_RTS_ADT_SMALLVECTOR_H

#include "llvm-rts/ADT/Ops.h"

namespace llvm_rts {
/// Selects the placement new below.
struct PlacementNew {};
} // namespace llvm_rts

/// Placement new that doesn't depend on <new>. Without the attribute, the
/// compiler has to null-check the result because the operator is noexcept.
#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((returns_nonnull))
#endif
inline void *operator new(llvm_rts::size_t, llvm_rts::PlacementNew,
                          void *Ptr) noexcept {
  return Ptr;
}

namespace llvm_rts {

/// A vector that stores up to N elements inline and grows into heap memory
/// beyond that. Elements must be move-constructible. Operations that copy
/// elements additionally require them to be copy-constructible. Element
/// constructors must not throw.
///
/// Ops provides the heap memory, the checks and the memory operations, see
/// llvm-rts/ADT/Ops.h.
template <typename T, size_t N, typename Ops> class SmallVector final {
  static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                "over-aligned elements are not supported");

  struct DefaultEq {
    bool operator()(const T &A, const T &B) const { return A == B; }
  };

  /// A union member is not constructed implicitly, so the elements stay
  /// uninitialized until they are constructed individually.
  union {
    T InlineData[N > 0 ? N : 1];
  };
  T *Data = InlineData;
  size_t Count = 0;
  size_t Capacity = N;

  static constexpr size_t MaxSize = ~size_t(0);

  bool isInline() const { return Data == InlineData; }

  /// Copy Num elements from Src into the uninitialized memory at Dst.
  static void copyElements(T *Dst, const T *Src, size_t Num) {
    if constexpr (__is_trivially_copyable(T)) {
      if (Num)
        Ops::memCpy(Dst, Src, Num * sizeof(T));
    } else {
      for (size_t I = 0; I < Num; ++I)
        ::new (PlacementNew{}, Dst + I) T(Src[I]);
    }
  }

  /// Move Num elements from Src into the uninitialized memory at Dst and
  /// destroy them at Src.
  static void relocateElements(T *Dst, T *Src, size_t Num) {
    if constexpr (__is_trivially_copyable(T)) {
      Ops::memCpy(Dst, Src, Num * sizeof(T));
    } else {
      for (size_t I = 0; I < Num; ++I) {
        ::new (PlacementNew{}, Dst + I) T(static_cast<T &&>(Src[I]));
        Src[I].~T();
      }
    }
  }

  void growTo(size_t NewCapacity) {
    LLVM_RTS_CHECK(Ops, NewCapacity > Capacity, "must grow");
    if constexpr (__is_trivially_copyable(T)) {
      if (!isInline()) {
        Data = static_cast<T *>(
            Ops::reallocate(Data, Capacity, NewCapacity, sizeof(T)));
        Capacity = NewCapacity;
        return;
      }
    }
    T *NewData =
        static_cast<T *>(Ops::reallocate(nullptr, 0, NewCapacity, sizeof(T)));
    relocateElements(NewData, Data, Count);
    if (!isInline())
      Ops::deallocate(Data);
    Data = NewData;
    Capacity = NewCapacity;
  }

  /// Copy the given elements to this vector, which must be empty.
  void init(const T *InitData, size_t NewCount) {
    static_assert(__is_constructible(T, const T &),
                  "copying requires copy-constructible elements");
    LLVM_RTS_CHECK(Ops, empty(), "must be empty before overwriting");
    LLVM_RTS_CHECK(Ops, InitData || !NewCount,
                   "count must be 0 for nullptr data");
    reserve(NewCount);
    copyElements(Data, InitData, NewCount);
    Count = NewCount;
  }

  /// Move the elements of the other vector to this vector, which must be empty
  /// and inline.
  void moveFrom(SmallVector &&Other) {
    LLVM_RTS_CHECK(Ops, empty() && isInline(),
                   "must be reset before overwriting");
    if (Other.isInline()) {
      relocateElements(Data, Other.Data, Other.Count);
    } else {
      Data = Other.Data;
      Capacity = Other.Capacity;
    }
    Count = Other.Count;
    Other.release();
  }

  /// Forget the elements and the heap memory without destroying or freeing
  /// them.
  void release() {
    Data = InlineData;
    Count = 0;
    Capacity = N;
  }

  /// Destroy the elements and free the heap memory.
  void reset() {
    clear();
    if (!isInline())
      Ops::deallocate(Data);
    release();
  }

public:
  ~SmallVector() { reset(); }

  SmallVector() noexcept {}

  explicit SmallVector(size_t InitCapacity) { reserve(InitCapacity); }

  SmallVector(const T *InitData, size_t InitCount) {
    init(InitData, InitCount);
  }

  SmallVector(const SmallVector &Other) { init(Other.Data, Other.Count); }

  SmallVector(SmallVector &&Other) noexcept {
    moveFrom(static_cast<SmallVector &&>(Other));
  }

  SmallVector &operator=(const SmallVector &Other) {
    if (this != &Other) {
      reset();
      init(Other.Data, Other.Count);
    }
    return *this;
  }

  SmallVector &operator=(SmallVector &&Other) noexcept {
    if (this != &Other) {
      reset();
      moveFrom(static_cast<SmallVector &&>(Other));
    }
    return *this;
  }

  /// Remove all elements. Doesn't free the memory.
  void clear() {
    for (size_t I = 0; I < Count; ++I)
      Data[I].~T();
    Count = 0;
  }

  /// Check if the vector contains the given value, using comp to compare
  /// elements.
  template <typename Fn = DefaultEq>
  bool contains(const T &Value, const Fn &Comp = Fn{}) const {
    for (const T &Elem : *this) {
      if (Comp(Elem, Value))
        return true;
    }
    return false;
  }

  bool empty() const { return !Count; }

  /// Check if the two vectors are equal with set semantics (duplicates are
  /// ignored). This is O(n^2).
  template <typename Fn = DefaultEq>
  bool is_set_equal(const SmallVector &Other, const Fn &Comp = Fn{}) const {
    for (const T &Val : *this) {
      if (!Other.contains(Val, Comp))
        return false;
    }
    for (const T &Val : Other) {
      if (!contains(Val, Comp))
        return false;
    }
    return true;
  }

  /// Construct a new element at the end from the given arguments.
  template <typename... Args> void emplace_back(Args &&...A) {
    if (Count == Capacity) {
      // An argument may refer to an element of this vector, which growing
      // invalidates.
      T Value(static_cast<Args &&>(A)...);
      growTo(Capacity > MaxSize / 2 ? MaxSize : Capacity + Capacity / 2 + 1);
      ::new (PlacementNew{}, Data + Count) T(static_cast<T &&>(Value));
    } else {
      ::new (PlacementNew{}, Data + Count) T(static_cast<Args &&>(A)...);
    }
    ++Count;
  }

  void push_back(const T &Value) { emplace_back(Value); }
  void push_back(T &&Value) { emplace_back(static_cast<T &&>(Value)); }

  /// Reserve space for the given number of elements. Never shrinks.
  void reserve(size_t NewCapacity) {
    if (NewCapacity > Capacity)
      growTo(NewCapacity);
  }

  size_t size() const { return Count; }

  T &operator[](size_t Index) {
    LLVM_RTS_CHECK(Ops, Index < Count, "index out of bounds");
    return Data[Index];
  }
  const T &operator[](size_t Index) const {
    LLVM_RTS_CHECK(Ops, Index < Count, "index out of bounds");
    return Data[Index];
  }

  T *begin() { return Data; }
  T *end() { return Data + Count; }
  const T *begin() const { return Data; }
  const T *end() const { return Data + Count; }
};

} // namespace llvm_rts

#endif // LLVM_RTS_ADT_SMALLVECTOR_H
