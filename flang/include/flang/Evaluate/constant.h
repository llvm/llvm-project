//===-- include/flang/Evaluate/constant.h -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_EVALUATE_CONSTANT_H_
#define FORTRAN_EVALUATE_CONSTANT_H_

#include "formatting.h"
#include "type.h"
#include "flang/Common/reference.h"
#include "flang/Support/default-kinds.h"
#include <map>
#include <memory>
#include <vector>

namespace llvm {
class raw_ostream;
}

namespace Fortran::semantics {
class Symbol;
}

namespace Fortran::evaluate {

using semantics::Symbol;
using SymbolRef = common::Reference<const Symbol>;

// Wraps a constant value in a class templated by its resolved type.
// This Constant<> template class should be instantiated only for
// concrete intrinsic types and Type<TypeCategory::Derived>.  There is no
// instance Constant<SomeType> since there is no way to constrain each element
// of its array to hold the same type.  To represent a generic constant, use a
// generic expression like Expr<Type<TypeCategory::Integer>> or Expr<SomeType>)
// to wrap the appropriate instantiation of Constant<>.

template <typename> class Constant;

// When describing shapes of constants or specifying 1-based subscript
// values as indices into constants, use a vector of integers.
using ConstantSubscripts = std::vector<ConstantSubscript>;
inline int GetRank(const ConstantSubscripts &s) {
  return static_cast<int>(s.size());
}

// Returns the number of elements of shape, if no overflow occurs.
std::optional<uint64_t> TotalElementCount(const ConstantSubscripts &shape);

// Validate dimension re-ordering like ORDER in RESHAPE.
// On success, return a vector that can be used as dimOrder in
// ConstantBounds::IncrementSubscripts().
std::optional<std::vector<int>> ValidateDimensionOrder(
    int rank, const std::vector<int> &order);

bool HasNegativeExtent(const ConstantSubscripts &);

class ConstantBounds {
public:
  ConstantBounds() = default;
  explicit ConstantBounds(const ConstantSubscripts &shape);
  explicit ConstantBounds(ConstantSubscripts &&shape);
  ~ConstantBounds();
  const ConstantSubscripts &shape() const { return shape_; }
  int Rank() const { return GetRank(shape_); }
  static constexpr int Corank() { return 0; }
  Constant<SubscriptInteger> SHAPE() const;

  // It is possible in this representation for a constant array to have
  // lower bounds other than 1, which is of course not expressible in
  // Fortran.  This case arises only from definitions of named constant
  // arrays with such bounds, as in:
  //   REAL, PARAMETER :: NAMED(0:1) = [1.,2.]
  // Bundling the lower bounds of the named constant with its
  // constant value allows folding of subscripted array element
  // references, LBOUND, and UBOUND without having to thread the named
  // constant or its bounds throughout folding.
  const ConstantSubscripts &lbounds() const { return lbounds_; }
  ConstantSubscripts ComputeUbounds(std::optional<int> dim) const;
  void set_lbounds(ConstantSubscripts &&);
  void SetLowerBoundsToOne();
  bool HasNonDefaultLowerBound() const;

  // If no optional dimension order argument is passed, increments a vector of
  // subscripts in Fortran array order (first dimension varying most quickly).
  // Otherwise, increments the vector of subscripts according to the given
  // dimension order (dimension dimOrder[0] varying most quickly; dimension
  // indexing is zero based here). Returns false when last element was visited.
  bool IncrementSubscripts(
      ConstantSubscripts &, const std::vector<int> *dimOrder = nullptr) const;

protected:
  ConstantSubscript SubscriptsToOffset(const ConstantSubscripts &) const;

private:
  ConstantSubscripts shape_;
  ConstantSubscripts lbounds_;
};

// Constant<> is specialized for Character kinds and
// Type<TypeCategory::Derived>. The non-Character intrinsic types, and
// Type<TypeCategory::Derived>, share enough common behavior that they use this
// common base class.
template <typename RESULT, typename ELEMENT = Scalar<RESULT>>
class ConstantBase : public ConstantBounds {
  static_assert(RESULT::category != TypeCategory::Character);

public:
  using Result = RESULT;
  using Element = ELEMENT;

  constexpr int kind() const { return kind_; }

  // Constructor for creating ConstantBase from an actual value (i.e.
  // literals, etc.)
  template <typename A>
  ConstantBase(int kind, const A &x, Result res)
      : kind_{kind}, result_{res}, values_{Element{kind, x}} {
    CHECK_KIND(kind, RESULT);
    if constexpr (IsLengthlessIntrinsicType<Result>) {
      CHECK(res.kind() == kind);
    }
  }
  ConstantBase(int kind, ELEMENT &&x)
      : kind_{kind}, result_{Result{kind}}, values_{std::move(x)} {
    CHECK_KIND(kind, RESULT);
    if constexpr (IsLengthlessIntrinsicType<Result>) {
      CHECK(values_.front().kind() == kind);
    }
  }

  template <typename A>
  ConstantBase(int kind, const A &x)
      : kind_{kind}, result_{Result{kind}}, values_{Element{kind, x}} {
    CHECK_KIND(kind, RESULT);
  }
  ConstantBase(int kind, ELEMENT &&x, Result res)
      : kind_{kind}, result_{res}, values_{std::move(x)} {
    CHECK_KIND(kind, RESULT);
    if constexpr (IsLengthlessIntrinsicType<Result>) {
      CHECK(res.kind() == kind);
    }
  }

  ConstantBase(int kind, std::vector<Element> &&x, ConstantSubscripts &&sh)
      : ConstantBase{kind, std::move(x), std::move(sh), Result{kind}} {}
  ConstantBase(
      int kind, std::vector<Element> &&, ConstantSubscripts &&, Result);
  template <typename A, typename B, typename C>
  ConstantBase(int kind, const std::map<A, B, C> &x, Result res)
      : kind_{kind}, result_{res}, values_{x} {
    CHECK_KIND(kind, RESULT);
  }

  DEFAULT_CONSTRUCTORS_AND_ASSIGNMENTS(ConstantBase)
  ~ConstantBase();

  bool operator==(const ConstantBase &) const;
  bool empty() const { return values_.empty(); }
  std::size_t size() const;
  bool IsSplat() const { return values_.size() == 1 && size() > 1; }
  const Element &SplatValue() const {
    CHECK(IsSplat());
    return values_.front();
  }
  const std::vector<Element> &values() const;
  Result &result() { return result_; }
  const Result &result() const { return result_; }

  constexpr DynamicType GetType() const { return result_.GetType(); }
  llvm::raw_ostream &AsFortran(llvm::raw_ostream &) const;
  std::string AsFortran() const;

protected:
  struct SplatTag {};
  ConstantBase(
      SplatTag, int kind, const Element &, ConstantSubscripts &&, Result);

  bool CanReshapeToSplat(const ConstantSubscripts &) const;
  std::vector<Element> Reshape(const ConstantSubscripts &) const;
  // Expands a splat unless every copied value equals it, which invalidates
  // references previously returned by values().
  std::size_t CopyFrom(const ConstantBase &source, std::size_t count,
      ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder);
  const Element &StoredValue(ConstantSubscript offset) const {
    return values_.at(values_.size() == 1 ? 0 : offset);
  }

  int kind_;
  Result result_; // usually empty except for Real & Complex
  // The stored value of the elements; if a splat, exactly one element.
  std::vector<Element> values_;
  // The expanded elements of a splat, built on first call to values().
  mutable std::shared_ptr<const std::vector<Element>> expanded_;
};

template <typename T> class Constant : public ConstantBase<T> {
public:
  using Result = T;
  using Base = ConstantBase<T>;
  using Element = Scalar<T>;

  using Base::Base;
  CLASS_BOILERPLATE(Constant)

  std::optional<Scalar<T>> GetScalarValue() const {
    if (ConstantBounds::Rank() == 0) {
      return Base::values_.at(0);
    } else {
      return std::nullopt;
    }
  }

  // Apply subscripts.  Excess subscripts are ignored, including the
  // case of a scalar.
  Element At(const ConstantSubscripts &) const;

  Constant Reshape(ConstantSubscripts &&) const;
  std::size_t CopyFrom(const Constant &source, std::size_t count,
      ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder);
};

template <>
class Constant<Type<TypeCategory::Character>> : public ConstantBounds {
public:
  using Result = Type<TypeCategory::Character>;
  using Element = Scalar<Result>;

  constexpr int kind() const { return kind_; }

  CLASS_BOILERPLATE(Constant)
  explicit Constant(int kind, const Scalar<Result> &);
  explicit Constant(int kind, Scalar<Result> &&);
  Constant(int kind, ConstantSubscript length, std::vector<Element> &&,
      ConstantSubscripts &&);
  /// Takes the elements already concatenated into one string, so that no
  /// separate string has to be built for each element.  \p values must have
  /// kind \p kind and hold exactly \p length characters for each element of
  /// \p shape.  \p length is passed explicitly because it cannot be recovered
  /// from \p values when \p shape has no elements.
  Constant(int kind, ConstantSubscript length, Scalar<Result> &&values,
      ConstantSubscripts &&shape);
  ~Constant();

  bool operator==(const Constant &that) const;
  bool empty() const;
  std::size_t size() const;
  bool IsSplat() const {
    return length_ > 0 &&
        static_cast<ConstantSubscript>(values_.size()) == length_ && size() > 1;
  }
  const Scalar<Result> &SplatValue() const {
    CHECK(IsSplat());
    return values_;
  }
  const Scalar<Result> &values() const;
  ConstantSubscript LEN() const { return length_; }
  bool wasHollerith() const { return wasHollerith_; }
  void set_wasHollerith(bool yes = true) { wasHollerith_ = yes; }

  std::optional<Scalar<Result>> GetScalarValue() const {
    if (Rank() == 0) {
      return values_;
    } else {
      return std::nullopt;
    }
  }

  // Apply subscripts, if any.
  Scalar<Result> At(const ConstantSubscripts &) const;

  // Extract substring(s); returns nullopt for errors.
  std::optional<Constant> Substring(ConstantSubscript, ConstantSubscript) const;

  Constant Reshape(ConstantSubscripts &&) const;
  llvm::raw_ostream &AsFortran(llvm::raw_ostream &) const;
  std::string AsFortran() const;
  DynamicType GetType() const { return {kind_, length_}; }
  // Expands a splat unless every copied value equals it, which invalidates
  // references previously returned by values().
  std::size_t CopyFrom(const Constant &source, std::size_t count,
      ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder);

private:
  struct SplatTag {};
  Constant(SplatTag, int kind, ConstantSubscript length, Scalar<Result> &&,
      ConstantSubscripts &&);

  bool CanReshapeToSplat(const ConstantSubscripts &) const;
  std::size_t StoredPosition(ConstantSubscript offset) const {
    return static_cast<ConstantSubscript>(values_.size()) == length_
        ? 0
        : static_cast<std::size_t>(offset * length_);
  }

  int kind_;
  // One contiguous string; if a splat, exactly one length_ long element.
  Scalar<Result> values_;
  ConstantSubscript length_;
  bool wasHollerith_{false};
  // The expanded elements of a splat, built on first call to values().
  mutable std::shared_ptr<const Scalar<Result>> expanded_;
};

class StructureConstructor;
struct ComponentCompare {
  bool operator()(SymbolRef x, SymbolRef y) const;
};
using StructureConstructorValues = std::map<SymbolRef,
    common::CopyableIndirection<Expr<SomeType>>, ComponentCompare>;

template <>
class Constant<Type<TypeCategory::Derived>>
    : public ConstantBase<Type<TypeCategory::Derived>,
          StructureConstructorValues> {
public:
  using Result = Type<TypeCategory::Derived>;
  using Element = StructureConstructorValues;
  using Base =
      ConstantBase<Type<TypeCategory::Derived>, StructureConstructorValues>;

  Constant(const StructureConstructor &);
  Constant(StructureConstructor &&);
  Constant(int kind, const StructureConstructor &v) : Constant(v) {
    CHECK(kind == 0);
  }
  Constant(int kind, StructureConstructor &&v) : Constant(std::move(v)) {
    CHECK(kind == 0);
  }
  Constant(const semantics::DerivedTypeSpec &,
      std::vector<StructureConstructorValues> &&, ConstantSubscripts &&);
  Constant(const semantics::DerivedTypeSpec &,
      std::vector<StructureConstructor> &&, ConstantSubscripts &&);
  CLASS_BOILERPLATE(Constant)

  std::optional<StructureConstructor> GetScalarValue() const;
  StructureConstructor At(const ConstantSubscripts &) const;

  bool operator==(const Constant &) const;
  Constant Reshape(ConstantSubscripts &&) const;
  std::size_t CopyFrom(const Constant &source, std::size_t count,
      ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder);

private:
  Constant(SplatTag, const semantics::DerivedTypeSpec &,
      const StructureConstructorValues &, ConstantSubscripts &&);
};

inline Constant<SubscriptInteger> MakeSubscriptIntConstant(int64_t v) {
  return Constant<SubscriptInteger>{
      SubscriptIntegerKind, Scalar<SubscriptInteger>{SubscriptIntegerKind, v}};
}

inline Constant<CInteger> MakeCIntegerConstant(int32_t v) {
  return Constant<CInteger>{CIntegerKind, Scalar<CInteger>{CIntegerKind, v}};
}

inline Constant<LogicalResult> MakeLogicalResultConstant(bool v) {
  return Constant<LogicalResult>{
      LogicalResultKind, Scalar<LogicalResult>{LogicalResultKind, v}};
}

template <typename T, typename CharT,
    typename =
        std::enable_if_t<std::is_same_v<T, Type<TypeCategory::Character>>>>
inline Constant<T> MakeConstant(int kind, const std::basic_string<CharT> &v) {
  return Constant<T>{kind, value::CharacterValue{kind, v}};
}

template <typename T, typename CharT,
    typename =
        std::enable_if_t<std::is_same_v<T, Type<TypeCategory::Character>>>>
inline Constant<T> MakeConstant(int kind, std::basic_string<CharT> &&v) {
  return Constant<T>{kind, value::CharacterValue{kind, std::move(v)}};
}

template <typename T,
    typename = std::enable_if_t<std::is_same_v<T, Type<TypeCategory::Integer>>>>
inline Constant<T> MakeConstant(int kind, int64_t v) {
  return Constant<T>{kind, value::IntegerValue{kind, v}};
}

FOR_EACH_LENGTHLESS_INTRINSIC_KIND(extern template class ConstantBase, )
extern template class ConstantBase<Type<TypeCategory::Derived>,
    StructureConstructorValues>;
FOR_EACH_INTRINSIC_KIND(extern template class Constant, )

#define INSTANTIATE_CONSTANT_TEMPLATES \
  FOR_EACH_LENGTHLESS_INTRINSIC_KIND(template class ConstantBase, ) \
  template class ConstantBase<Type<TypeCategory::Derived>, \
      StructureConstructorValues>; \
  FOR_EACH_INTRINSIC_KIND(template class Constant, )
} // namespace Fortran::evaluate
#endif // FORTRAN_EVALUATE_CONSTANT_H_
