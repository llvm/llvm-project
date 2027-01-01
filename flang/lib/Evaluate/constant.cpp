//===-- lib/Evaluate/constant.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "flang/Evaluate/constant.h"
#include "flang/Evaluate/expression.h"
#include "flang/Evaluate/shape.h"
#include "flang/Evaluate/tools.h"
#include "flang/Evaluate/type.h"
#include "llvm/ADT/STLExtras.h"
#include <limits>
#include <string>

namespace Fortran::evaluate {

ConstantBounds::ConstantBounds(const ConstantSubscripts &shape)
    : shape_(shape), lbounds_(shape_.size(), 1) {}

ConstantBounds::ConstantBounds(ConstantSubscripts &&shape)
    : shape_(std::move(shape)), lbounds_(shape_.size(), 1) {}

ConstantBounds::~ConstantBounds() = default;

void ConstantBounds::set_lbounds(ConstantSubscripts &&lb) {
  CHECK(lb.size() == shape_.size());
  lbounds_ = std::move(lb);
  for (std::size_t j{0}; j < shape_.size(); ++j) {
    if (shape_[j] == 0) {
      lbounds_[j] = 1;
    }
  }
}

ConstantSubscripts ConstantBounds::ComputeUbounds(
    std::optional<int> dim) const {
  if (dim) {
    CHECK(*dim < Rank());
    return {lbounds_[*dim] + (shape_[*dim] - 1)};
  } else {
    ConstantSubscripts ubounds(Rank());
    for (int i{0}; i < Rank(); ++i) {
      ubounds[i] = lbounds_[i] + (shape_[i] - 1);
    }
    return ubounds;
  }
}

void ConstantBounds::SetLowerBoundsToOne() {
  for (auto &n : lbounds_) {
    n = 1;
  }
}

Constant<SubscriptInteger> ConstantBounds::SHAPE() const {
  return AsConstantShape(shape_);
}

bool ConstantBounds::HasNonDefaultLowerBound() const {
  for (auto n : lbounds_) {
    if (n != 1) {
      return true;
    }
  }
  return false;
}

ConstantSubscript ConstantBounds::SubscriptsToOffset(
    const ConstantSubscripts &index) const {
  CHECK(GetRank(index) == GetRank(shape_));
  ConstantSubscript stride{1}, offset{0};
  int dim{0};
  for (auto j : index) {
    auto lb{lbounds_[dim]};
    auto extent{shape_[dim++]};
    CHECK(j >= lb && j - lb < extent);
    offset += stride * (j - lb);
    stride *= extent;
  }
  return offset;
}

std::optional<uint64_t> TotalElementCount(const ConstantSubscripts &shape) {
  for (auto dim : shape) {
    CHECK(dim >= 0);
    if (dim == 0) {
      return 0;
    }
  }
  uint64_t size{1};
  for (auto dim : shape) {
    CHECK(dim >= 0);
    uint64_t osize{size};
    size = osize * dim;
    if (size > common::numeric_limits<decltype(dim)>::max() ||
        (dim != 0 && size / dim != osize)) {
      return std::nullopt;
    }
  }
  return static_cast<uint64_t>(GetSize(shape));
}

bool ConstantBounds::IncrementSubscripts(
    ConstantSubscripts &indices, const std::vector<int> *dimOrder) const {
  int rank{GetRank(shape_)};
  CHECK(GetRank(indices) == rank);
  CHECK(!dimOrder || static_cast<int>(dimOrder->size()) == rank);
  for (int j{0}; j < rank; ++j) {
    ConstantSubscript k{dimOrder ? (*dimOrder)[j] : j};
    auto lb{lbounds_[k]};
    CHECK(indices[k] >= lb);
    if (++indices[k] - lb < shape_[k]) {
      return true;
    } else {
      CHECK(indices[k] - lb == std::max<ConstantSubscript>(shape_[k], 1));
      indices[k] = lb;
    }
  }
  return false; // all done
}

std::optional<std::vector<int>> ValidateDimensionOrder(
    int rank, const std::vector<int> &order) {
  std::vector<int> dimOrder(rank);
  if (static_cast<int>(order.size()) == rank) {
    std::bitset<common::maxRank> seenDimensions;
    for (int j{0}; j < rank; ++j) {
      int dim{order[j]};
      if (dim < 1 || dim > rank || seenDimensions.test(dim - 1)) {
        return std::nullopt;
      }
      dimOrder[j] = dim - 1;
      seenDimensions.set(dim - 1);
    }
    return dimOrder;
  } else {
    return std::nullopt;
  }
}

bool HasNegativeExtent(const ConstantSubscripts &shape) {
  for (ConstantSubscript extent : shape) {
    if (extent < 0) {
      return true;
    }
  }
  return false;
}

template <typename RESULT, typename ELEMENT>
ConstantBase<RESULT, ELEMENT>::ConstantBase(
    int kind, std::vector<Element> &&x, ConstantSubscripts &&sh, Result res)
    : ConstantBounds(std::move(sh)), kind_{kind}, result_{res},
      values_(std::move(x)) {
  CHECK_KIND(kind, RESULT);
  CHECK(TotalElementCount(shape()) &&
      values_.size() == *TotalElementCount(shape()));
  if constexpr (IsLengthlessIntrinsicType<Result>) {
    CHECK(res.kind() == kind);
  }
}

template <typename RESULT, typename ELEMENT>
ConstantBase<RESULT, ELEMENT>::ConstantBase(
    SplatTag, int kind, const Element &x, ConstantSubscripts &&sh, Result res)
    : ConstantBounds(std::move(sh)), kind_{kind}, result_{res}, values_{x} {
  CHECK_KIND(kind, RESULT);
  std::optional<uint64_t> n{TotalElementCount(shape())};
  CHECK(n && *n > 1);
  if constexpr (IsLengthlessIntrinsicType<Result>) {
    CHECK(res.kind() == kind);
  }
}

template <typename RESULT, typename ELEMENT>
ConstantBase<RESULT, ELEMENT>::~ConstantBase() {}

template <typename RESULT, typename ELEMENT>
std::size_t ConstantBase<RESULT, ELEMENT>::size() const {
  if (values_.size() == 1) {
    return *TotalElementCount(shape());
  } else {
    return values_.size();
  }
}

template <typename RESULT, typename ELEMENT>
auto ConstantBase<RESULT, ELEMENT>::values() const
    -> const std::vector<Element> & {
  if (!IsSplat()) {
    return values_;
  }
  if (!expanded_) {
    expanded_ =
        std::make_shared<const std::vector<Element>>(size(), values_.front());
  }
  return *expanded_;
}

template <typename RESULT, typename ELEMENT>
bool ConstantBase<RESULT, ELEMENT>::operator==(const ConstantBase &that) const {
  if (kind() != that.kind() || shape() != that.shape()) {
    return false;
  }
  if (!IsSplat() && !that.IsSplat()) {
    return values_ == that.values_;
  }
  const Element &x{IsSplat() ? values_.front() : that.values_.front()};
  const std::vector<Element> &other{IsSplat() ? that.values_ : values_};
  return llvm::all_of(other, [&](const Element &y) { return y == x; });
}

template <typename RESULT, typename ELEMENT>
bool ConstantBase<RESULT, ELEMENT>::CanReshapeToSplat(
    const ConstantSubscripts &dims) const {
  std::optional<uint64_t> n{TotalElementCount(dims)};
  return values_.size() == 1 && n && *n > 1;
}

template <typename RESULT, typename ELEMENT>
auto ConstantBase<RESULT, ELEMENT>::Reshape(
    const ConstantSubscripts &dims) const -> std::vector<Element> {
  std::optional<uint64_t> optN{TotalElementCount(dims)};
  CHECK_MSG(optN, "Overflow in TotalElementCount");
  uint64_t n{*optN};
  CHECK(!empty() || n == 0);
  std::vector<Element> elements;
  auto iter{values_.cbegin()};
  while (n-- > 0) {
    elements.push_back(*iter);
    if (++iter == values_.cend()) {
      iter = values_.cbegin();
    }
  }
  return elements;
}

template <typename RESULT, typename ELEMENT>
std::size_t ConstantBase<RESULT, ELEMENT>::CopyFrom(
    const ConstantBase<RESULT, ELEMENT> &source, std::size_t count,
    ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder) {
  CHECK(kind() == source.kind());
  auto sameValue{[](const Element &x, const Element &y) {
    if constexpr (Result::category == TypeCategory::Logical) {
      // operator== compares truth values; a copy must keep the bits.
      return x.word() == y.word();
    } else if constexpr (Result::category == TypeCategory::Derived) {
      // Structure values hold component expressions, and comparing those is
      // not bitwise. So always copy.
      return false;
    } else {
      return x == y;
    }
  }};
  if (count == 0) {
    return 0;
  } else if (IsSplat() && source.values_.size() == 1 &&
      sameValue(source.values_.front(), values_.front())) {
    // Every element copied would get the value the splat already has.
    for (std::size_t j{0}; j < count; ++j) {
      IncrementSubscripts(resultSubscripts, dimOrder);
    }
    return count;
  } else if (IsSplat()) {
    Element x{values_.front()};
    values_.assign(size(), x);
    expanded_.reset();
  }
  std::size_t copied{0};
  ConstantSubscripts sourceSubscripts{source.lbounds()};
  while (copied < count) {
    values_.at(SubscriptsToOffset(resultSubscripts)) =
        source.StoredValue(source.SubscriptsToOffset(sourceSubscripts));
    copied++;
    source.IncrementSubscripts(sourceSubscripts);
    IncrementSubscripts(resultSubscripts, dimOrder);
  }
  return copied;
}

template <typename T>
auto Constant<T>::At(const ConstantSubscripts &index) const -> Element {
  return Base::StoredValue(Base::SubscriptsToOffset(index));
}

template <typename T>
auto Constant<T>::Reshape(ConstantSubscripts &&dims) const -> Constant {
  const int kind{Base::kind()};
  if (Base::CanReshapeToSplat(dims)) {
    return {typename Base::SplatTag{}, kind, Base::values_.front(),
        std::move(dims), Result{kind}};
  }
  return {kind, Base::Reshape(dims), std::move(dims)};
}

template <typename T>
std::size_t Constant<T>::CopyFrom(const Constant<T> &source, std::size_t count,
    ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder) {
  return Base::CopyFrom(source, count, resultSubscripts, dimOrder);
}

// Constant<Type<TypeCategory::Character>> specialization
Constant<Type<TypeCategory::Character>>::Constant(
    int kind, const Scalar<Result> &str)
    : kind_{kind}, values_{str},
      length_{static_cast<ConstantSubscript>(values_.size())} {
  CHECK(str.kind() == kind);
}

Constant<Type<TypeCategory::Character>>::Constant(
    int kind, Scalar<Result> &&str)
    : kind_{kind}, values_{std::move(str)},
      length_{static_cast<ConstantSubscript>(values_.size())} {
  CHECK(values_.kind() == kind);
}

Constant<Type<TypeCategory::Character>>::Constant(int kind,
    ConstantSubscript len, std::vector<Scalar<Result>> &&strings,
    ConstantSubscripts &&sh)
    : ConstantBounds(std::move(sh)), kind_{kind}, length_{len} {
  CHECK(TotalElementCount(shape()) &&
      strings.size() == *TotalElementCount(shape()));
  values_.assign(kind, strings.size() * length_, ' ');
  ConstantSubscript at{0};
  for (const auto &str : strings) {
    CHECK(str.kind() == kind);
    auto strLen{static_cast<ConstantSubscript>(str.size())};
    if (strLen > length_) {
      values_.replace(at, length_, str.substr(0, length_));
    } else {
      values_.replace(at, strLen, str);
    }
    at += length_;
  }
  CHECK(at == static_cast<ConstantSubscript>(values_.size()));
}

Constant<Type<TypeCategory::Character>>::Constant(int kind,
    ConstantSubscript length, Scalar<Result> &&values, ConstantSubscripts &&sh)
    : ConstantBounds(std::move(sh)), kind_{kind}, values_{std::move(values)},
      length_{length} {
  std::optional<uint64_t> n{TotalElementCount(shape())};
  CHECK(n && length_ >= 0 && values_.kind() == kind &&
      values_.size() == *n * static_cast<uint64_t>(length_));
}

Constant<Type<TypeCategory::Character>>::Constant(SplatTag, int kind,
    ConstantSubscript len, Scalar<Result> &&str, ConstantSubscripts &&sh)
    : ConstantBounds(std::move(sh)), kind_{kind}, values_{std::move(str)},
      length_{len} {
  CHECK(values_.kind() == kind);
  CHECK(
      length_ > 0 && static_cast<ConstantSubscript>(values_.size()) == length_);
  std::optional<uint64_t> n{TotalElementCount(shape())};
  CHECK(n && *n > 1);
}

Constant<Type<TypeCategory::Character>>::~Constant() {}

bool Constant<Type<TypeCategory::Character>>::operator==(
    const Constant &that) const {
  if (kind() != that.kind() || LEN() != that.LEN() || shape() != that.shape()) {
    return false;
  }
  if (IsSplat() == that.IsSplat()) {
    return values_ == that.values_;
  }
  const Scalar<Result> &x{IsSplat() ? values_ : that.values_};
  const Constant &other{IsSplat() ? that : *this};
  for (std::size_t j{0}, n{other.size()}; j < n; ++j) {
    if (other.values_.substr(j * length_, length_) != x) {
      return false;
    }
  }
  return true;
}

bool Constant<Type<TypeCategory::Character>>::empty() const {
  return size() == 0;
}

std::size_t Constant<Type<TypeCategory::Character>>::size() const {
  if (length_ == 0 ||
      static_cast<ConstantSubscript>(values_.size()) == length_) {
    std::optional<uint64_t> n{TotalElementCount(shape())};
    CHECK(n);
    return *n;
  } else {
    return static_cast<ConstantSubscript>(values_.size()) / length_;
  }
}

static Scalar<Type<TypeCategory::Character>> RepeatString(
    const Scalar<Type<TypeCategory::Character>> &x, int kind, std::size_t n) {
  Scalar<Type<TypeCategory::Character>> result{
      Scalar<Type<TypeCategory::Character>>::Zero(kind)};
  result.reserve(n * x.size());
  for (std::size_t j{0}; j < n; ++j) {
    result += x;
  }
  return result;
}

auto Constant<Type<TypeCategory::Character>>::values() const
    -> const Scalar<Result> & {
  if (!IsSplat()) {
    return values_;
  }
  if (!expanded_) {
    expanded_ = std::make_shared<const Scalar<Result>>(
        RepeatString(values_, kind_, size()));
  }
  return *expanded_;
}

auto Constant<Type<TypeCategory::Character>>::At(
    const ConstantSubscripts &index) const -> Scalar<Result> {
  return values_.substr(StoredPosition(SubscriptsToOffset(index)), length_);
}

auto Constant<Type<TypeCategory::Character>>::Substring(ConstantSubscript lo,
    ConstantSubscript hi) const -> std::optional<Constant> {
  ConstantSubscript n{GetSize(shape())};
  ConstantSubscript newLength{0};
  Scalar<Result> values{Scalar<Result>::Zero(kind())}; // zero-length results
  if (lo <= hi) {
    if (lo < 1 || hi > length_) {
      return std::nullopt;
    }
    newLength = hi - lo + 1;
    if (IsSplat()) {
      return Constant{SplatTag{}, kind(), newLength,
          values_.substr(lo - 1, newLength), ConstantSubscripts{shape()}};
    }
    values.reserve(static_cast<std::size_t>(n * newLength));
    // The elements are stored in array element order in values_.
    for (ConstantSubscript j{0}; j < n; ++j) {
      values += values_.substr(j * length_ + lo - 1, newLength);
    }
  }
  return Constant{
      kind(), newLength, std::move(values), ConstantSubscripts{shape()}};
}

bool Constant<Type<TypeCategory::Character>>::CanReshapeToSplat(
    const ConstantSubscripts &dims) const {
  std::optional<uint64_t> n{TotalElementCount(dims)};
  return length_ > 0 &&
      static_cast<ConstantSubscript>(values_.size()) == length_ && n && *n > 1;
}

auto Constant<Type<TypeCategory::Character>>::Reshape(
    ConstantSubscripts &&dims) const -> Constant<Result> {
  if (CanReshapeToSplat(dims)) {
    return {
        SplatTag{}, kind(), length_, Scalar<Result>{values_}, std::move(dims)};
  }
  std::optional<uint64_t> optN{TotalElementCount(dims)};
  CHECK(optN);
  uint64_t n{*optN};
  CHECK(!empty() || n == 0);
  // Repeat the element values in the contiguous string by doubling it, rather
  // than making a separate string for each element (which costs memory even
  // when LEN() is zero).
  CHECK(length_ == 0 ||
      n <= std::numeric_limits<std::size_t>::max() /
              static_cast<std::uint64_t>(length_));
  std::size_t total{static_cast<std::size_t>(n * length_)};
  Scalar<Result> values{values_.substr(0, std::min(total, values_.size()))};
  values.reserve(total);
  while (values.size() < total) {
    values += values.substr(0, std::min(values.size(), total - values.size()));
  }
  return {kind(), length_, std::move(values), std::move(dims)};
}

std::size_t Constant<Type<TypeCategory::Character>>::CopyFrom(
    const Constant<Type<TypeCategory::Character>> &source, std::size_t count,
    ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder) {
  CHECK(kind() == source.kind());
  CHECK(length_ == source.length_);
  if (length_ == 0) {
    // It's possible that the array of strings consists of all empty strings.
    // If so, constant folding will result in a string that's completely empty
    // and the length_ will be zero, and there's nothing to do.
    return count;
  } else if (count == 0) {
    return 0;
  } else if (IsSplat() &&
      static_cast<ConstantSubscript>(source.values_.size()) == length_ &&
      source.values_ == values_) {
    // Every element copied would get the value the splat already has.
    for (std::size_t j{0}; j < count; ++j) {
      IncrementSubscripts(resultSubscripts, dimOrder);
    }
    return count;
  } else {
    if (IsSplat()) {
      values_ = RepeatString(values_, kind_, size());
      expanded_.reset();
    }
    std::size_t copied{0};
    std::size_t elementBytes{static_cast<std::size_t>(length_) * kind()};
    ConstantSubscripts sourceSubscripts{source.lbounds()};
    while (copied < count) {
      auto *dest{values_.at(SubscriptsToOffset(resultSubscripts) * length_)};
      const auto *src{source.values_.at(
          source.StoredPosition(source.SubscriptsToOffset(sourceSubscripts)))};
      std::memcpy(dest, src, elementBytes);
      copied++;
      source.IncrementSubscripts(sourceSubscripts);
      IncrementSubscripts(resultSubscripts, dimOrder);
    }
    return copied;
  }
}

// Constant<Type<TypeCategory::Derived>> specialization
Constant<Type<TypeCategory::Derived>>::Constant(const StructureConstructor &x)
    : Base{/*kind=*/0, x.values(), Result{x.derivedTypeSpec()}} {}

Constant<Type<TypeCategory::Derived>>::Constant(StructureConstructor &&x)
    : Base{/*kind=*/0, std::move(x.values()), Result{x.derivedTypeSpec()}} {}

Constant<Type<TypeCategory::Derived>>::Constant(
    const semantics::DerivedTypeSpec &spec,
    std::vector<StructureConstructorValues> &&x, ConstantSubscripts &&s)
    : Base{/*kind=*/0, std::move(x), std::move(s), Result{spec}} {}

static std::vector<StructureConstructorValues> AcquireValues(
    std::vector<StructureConstructor> &&x) {
  std::vector<StructureConstructorValues> result;
  for (auto &&structure : std::move(x)) {
    result.emplace_back(std::move(structure.values()));
  }
  return result;
}

Constant<Type<TypeCategory::Derived>>::Constant(
    const semantics::DerivedTypeSpec &spec,
    std::vector<StructureConstructor> &&x, ConstantSubscripts &&shape)
    : Base{/*kind=*/0, AcquireValues(std::move(x)), std::move(shape),
          Result{spec}} {}

Constant<Type<TypeCategory::Derived>>::Constant(SplatTag,
    const semantics::DerivedTypeSpec &spec, const StructureConstructorValues &x,
    ConstantSubscripts &&shape)
    : Base{SplatTag{}, /*kind=*/0, x, std::move(shape), Result{spec}} {}

std::optional<StructureConstructor>
Constant<Type<TypeCategory::Derived>>::GetScalarValue() const {
  if (Rank() == 0) {
    return StructureConstructor{result().derivedTypeSpec(), values_.at(0)};
  } else {
    return std::nullopt;
  }
}

StructureConstructor Constant<Type<TypeCategory::Derived>>::At(
    const ConstantSubscripts &index) const {
  return {result().derivedTypeSpec(), StoredValue(SubscriptsToOffset(index))};
}

bool Constant<Type<TypeCategory::Derived>>::operator==(
    const Constant<Type<TypeCategory::Derived>> &that) const {
  return result().derivedTypeSpec() == that.result().derivedTypeSpec() &&
      Base::operator==(that);
}

auto Constant<Type<TypeCategory::Derived>>::Reshape(
    ConstantSubscripts &&dims) const -> Constant {
  if (CanReshapeToSplat(dims)) {
    return {SplatTag{}, result().derivedTypeSpec(), values_.front(),
        std::move(dims)};
  }
  return {result().derivedTypeSpec(), Base::Reshape(dims), std::move(dims)};
}

std::size_t Constant<Type<TypeCategory::Derived>>::CopyFrom(
    const Constant<Type<TypeCategory::Derived>> &source, std::size_t count,
    ConstantSubscripts &resultSubscripts, const std::vector<int> *dimOrder) {
  return Base::CopyFrom(source, count, resultSubscripts, dimOrder);
}

bool ComponentCompare::operator()(SymbolRef x, SymbolRef y) const {
  if (&x->owner() != &y->owner()) {
    // Not components of the same derived type; put ancestors' components first.
    if (auto xDepth{CountDerivedTypeAncestors(x->owner())}) {
      if (auto yDepth{CountDerivedTypeAncestors(y->owner())}) {
        if (*xDepth != *yDepth) {
          return *xDepth < *yDepth;
        }
      }
    }
  }
  // Same derived type, distinct instantiations, or error recovery.
  return semantics::SymbolSourcePositionCompare{}(x, y);
}

#ifdef _MSC_VER // disable bogus warning about missing definitions
#pragma warning(disable : 4661)
#endif
INSTANTIATE_CONSTANT_TEMPLATES
} // namespace Fortran::evaluate
