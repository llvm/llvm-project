//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <unordered_map>

// ~unordered_map() // implied noexcept; constexpr since C++26

// UNSUPPORTED: c++03

#include <cassert>
#include <unordered_map>
#include <type_traits>

#include "test_macros.h"
#include "MoveOnly.h"
#include "test_allocator.h"

template <class T>
struct some_comp {
  typedef T value_type;
  ~some_comp() noexcept(false);
  bool operator()(const T&, const T&) const { return false; }
};

template <class T>
struct some_hash {
  typedef T value_type;
  some_hash();
  some_hash(const some_hash&);
  ~some_hash() noexcept(false);

  std::size_t operator()(T const&) const;
};

TEST_CONSTEXPR_CXX26 bool test() {
  {
    typedef std::unordered_map<MoveOnly, MoveOnly> C;
    static_assert(std::is_nothrow_destructible<C>::value, "");
  }
  {
    typedef std::unordered_map<MoveOnly,
                               MoveOnly,
                               std::hash<MoveOnly>,
                               std::equal_to<MoveOnly>,
                               test_allocator<std::pair<const MoveOnly, MoveOnly>>>
        C;
    static_assert(std::is_nothrow_destructible<C>::value, "");
  }
  {
    typedef std::unordered_map<MoveOnly,
                               MoveOnly,
                               std::hash<MoveOnly>,
                               std::equal_to<MoveOnly>,
                               other_allocator<std::pair<const MoveOnly, MoveOnly>>>
        C;
    static_assert(std::is_nothrow_destructible<C>::value, "");
  }
#if defined(_LIBCPP_VERSION)
  {
    typedef std::unordered_map<MoveOnly, MoveOnly, some_hash<MoveOnly>> C;
    static_assert(!std::is_nothrow_destructible<C>::value, "");
  }
  {
    typedef std::unordered_map<MoveOnly, MoveOnly, std::hash<MoveOnly>, some_comp<MoveOnly>> C;
    static_assert(!std::is_nothrow_destructible<C>::value, "");
  }
#endif // _LIBCPP_VERSION

  return true;
}
int main(int, char**) {
#if _LIBCPP_STD_VER >= 26
  static_assert(test());
#endif
  test();
  return 0;
}
