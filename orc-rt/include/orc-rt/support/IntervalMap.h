//===---------- IntervalMap.h - A sorted interval map -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements a coalescing interval map.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_SUPPORT_INTERVALMAP_H
#define ORC_RT_SUPPORT_INTERVALMAP_H

#include <cassert>
#include <map>

namespace orc_rt {

enum class IntervalCoalescing { Enabled, Disabled };

/// Maps intervals to keys with optional coalescing.
///
/// NOTE: The interface is kept mostly compatible with LLVM's IntervalMap
///       collection to make it easy to swap over in the future if we choose
///       to.
template <typename KeyT, typename ValT> class IntervalMapBase {
private:
  using KeyPairT = std::pair<KeyT, KeyT>;

  struct Compare {
    using is_transparent = std::true_type;
    bool operator()(const KeyPairT &LHS, const KeyPairT &RHS) const {
      return LHS < RHS;
    }
    bool operator()(const KeyPairT &LHS, const KeyT &RHS) const {
      return LHS.first < RHS;
    }
    bool operator()(const KeyT &LHS, const KeyPairT &RHS) const {
      return LHS < RHS.first;
    }
  };

  using ImplMap = std::map<KeyPairT, ValT, Compare>;

public:
  using iterator = typename ImplMap::iterator;
  using const_iterator = typename ImplMap::const_iterator;
  using size_type = typename ImplMap::size_type;

  bool empty() const { return Impl.empty(); }

  /// Returns the number of ranges in the map. Adjacent ranges that have been
  /// coalesced count as one.
  size_type size() const { return Impl.size(); }

  void clear() { Impl.clear(); }

  iterator begin() { return Impl.begin(); }
  iterator end() { return Impl.end(); }

  const_iterator begin() const { return Impl.begin(); }
  const_iterator end() const { return Impl.end(); }

  iterator find(KeyT K) {
    // Early out if the key is clearly outside the range.
    if (empty() || K < begin()->first.first ||
        K >= std::prev(end())->first.second)
      return end();

    auto I = Impl.upper_bound(K);
    assert(I != begin() && "Should have hit early out above");
    I = std::prev(I);
    if (K < I->first.second)
      return I;
    return end();
  }

  const_iterator find(KeyT K) const {
    return const_cast<IntervalMapBase<KeyT, ValT> *>(this)->find(K);
  }

  /// Returns true if [KS, KE) is wholly contained within a single range in
  /// the map.
  ///
  /// An empty range [K, K) is contained in any range [S, E) where
  /// S <= K <= E. A point shared by two adjacent ranges is contained in both.
  ///
  /// Note that for empty ranges, contains is inclusive of endpoints while
  /// overlaps is exclusive of them: [S, S) and [E, E) are contained in
  /// [S, E), but do not overlap it.
  bool contains(KeyT KS, KeyT KE) const noexcept {
    assert(KS <= KE && "Invalid range");

    // Find the last range starting at or before KS. By construction that
    // range's start is <= KS, so [KS, KE) is contained iff KE <= its end.
    auto I = Impl.upper_bound(KS);
    if (I == Impl.begin())
      return false;
    return KE <= std::prev(I)->first.second;
  }

  /// Returns true if [KS, KE) overlaps any range(s) in the map.
  ///
  /// An empty range [K, K) overlaps a range [S, E) only if S < K < E. Empty
  /// ranges on a range's boundaries (e.g. empty sections placed between
  /// sections) are not treated as overlapping it.
  ///
  /// Note that for empty ranges overlaps is exclusive of endpoints, while
  /// contains is inclusive of them.
  bool overlaps(KeyT KS, KeyT KE) const noexcept {
    assert(KS <= KE && "Invalid range");

    // Use lower_bound so that a range starting at KS counts as the following
    // range.
    auto I = Impl.lower_bound(KS);

    // If there's a following range and the end of [KS, KE) extends past the
    // start of it then we overlap.
    if (I != Impl.end() && KE > I->first.first)
      return true;

    // If there's a previous range and the end of that range extends past the
    // start of [KS, KE) then we overlap.
    if (I != Impl.begin() && std::prev(I)->first.second > KS)
      return true;

    // Otherwise we don't overlap.
    return false;
  }

  ValT lookup(KeyT K, ValT NotFound = ValT()) const {
    auto I = find(K);
    if (I == end())
      return NotFound;
    return I->second;
  }

  // Erase [KS, KE), which must be entirely containing within one existing
  // range in the map. Removal is allowed to split the range. Erasing an empty
  // range is a no-op.
  void erase(KeyT KS, KeyT KE) {
    assert(KS <= KE && "Invalid range");
    if (KS == KE)
      return;

    auto J = Impl.upper_bound(KS);

    // Bail out if there's no previous range (including if the map is empty).
    if (J == Impl.begin())
      return;

    // Check previous range. Bail out if range to remove is entirely after
    // it.
    auto I = std::prev(J);
    if (KS >= I->first.second)
      return;

    // Assert that range is wholly contained.
    assert(KE <= I->first.second);

    auto Tmp = std::move(*I);
    Impl.erase(I);

    // Split-right -- introduce right-split range.
    if (KE < Tmp.first.second) {
      Impl.insert(
          J, std::make_pair(std::make_pair(KE, Tmp.first.second), Tmp.second));
      J = std::prev(J);
    }

    // Split-left -- introduce left-split range.
    if (KS > Tmp.first.first)
      Impl.insert(
          J, std::make_pair(std::make_pair(Tmp.first.first, KS), Tmp.second));
  }

protected:
  ImplMap Impl;
};

template <typename KeyT, typename ValT, IntervalCoalescing Coalescing>
class IntervalMap;

template <typename KeyT, typename ValT>
class IntervalMap<KeyT, ValT, IntervalCoalescing::Enabled>
    : public IntervalMapBase<KeyT, ValT> {
public:
  // Coalescing insert. Requires that ValTs be equality-comparable. Inserting
  // an empty range is a no-op.
  void insert(KeyT KS, KeyT KE, ValT V) {
    assert(KS <= KE && "Invalid range");
    if (KS == KE)
      return;

    auto J = this->Impl.upper_bound(KS);

    // Coalesce-right if possible. Either way, J points at our insertion
    // point.
    if (J != this->end() && KE == J->first.first && J->second == V) {
      KE = J->first.second;
      auto Tmp = J++;
      this->Impl.erase(Tmp);
    }

    // Coalesce-left if possible.
    if (J != this->begin()) {
      auto I = std::prev(J);
      if (I->first.second == KS && I->second == V) {
        KS = I->first.first;
        this->Impl.erase(I);
      }
    }
    this->Impl.insert(J, std::make_pair(std::make_pair(KS, KE), std::move(V)));
  }
};

template <typename KeyT, typename ValT>
class IntervalMap<KeyT, ValT, IntervalCoalescing::Disabled>
    : public IntervalMapBase<KeyT, ValT> {
public:
  // Non-coalescing insert. Does not require ValT to be equality-comparable.
  // Inserting an empty range is a no-op.
  void insert(KeyT KS, KeyT KE, ValT V) {
    assert(KS <= KE && "Invalid range");
    if (KS == KE)
      return;
    this->Impl.insert(std::make_pair(std::make_pair(KS, KE), std::move(V)));
  }
};

} // End namespace orc_rt

#endif // ORC_RT_SUPPORT_INTERVALMAP_H
