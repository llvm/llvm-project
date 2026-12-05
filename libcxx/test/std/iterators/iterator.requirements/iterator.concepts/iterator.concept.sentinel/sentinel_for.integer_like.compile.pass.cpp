//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20

// template<class S, class I>
// concept sentinel_for;

// LWG4510: integer-like types do not model sentinel_for.
// https://cplusplus.github.io/LWG/issue4510
// https://github.com/llvm/llvm-project/issues/175091

#include <cstddef>
#include <iterator>

struct OmniConv {
  OmniConv(const auto&);
  friend bool operator==(OmniConv, OmniConv);
};

// An iterator whose difference type is weakly-equality-comparable with the
// iterator itself, via OmniConv's hidden friend found through ADL.
template <class T>
struct FwdIter {
  using value_type      = T;
  using difference_type = int;

  T& operator*() const;
  FwdIter& operator++();
  FwdIter operator++(int);

  friend bool operator==(const FwdIter&, const FwdIter&) { return true; }
};

static_assert(std::forward_iterator<FwdIter<OmniConv>>);

// Without LWG4510, int would satisfy sentinel_for<FwdIter<OmniConv>>.
static_assert(!std::sentinel_for<int, FwdIter<OmniConv>>);
static_assert(std::sentinel_for<FwdIter<OmniConv>, FwdIter<OmniConv>>);

static_assert(!std::sentinel_for<int, int*>);
static_assert(!std::sentinel_for<long, int*>);
static_assert(!std::sentinel_for<std::ptrdiff_t, int*>);
static_assert(!std::sentinel_for<unsigned, int*>);
static_assert(!std::sentinel_for<bool, int*>);

static_assert(std::sentinel_for<int*, int*>);
static_assert(std::sentinel_for<const int*, int*>);
