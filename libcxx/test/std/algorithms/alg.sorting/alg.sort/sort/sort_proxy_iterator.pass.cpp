//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// <algorithm>

// void sort(RandomAccessIterator first, RandomAccessIterator last, Compare comp);

// The comparator must be applied to the result of dereferencing the iterator,
// not to the result of operator[]: operator[] only has to be convertible to
// reference.  A proxy returned by operator[] must therefore never leak into the
// comparator, otherwise a comparator with a template call operator fails.

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>

#include "test_macros.h"

struct Wrapper {
  int value;
};

// A random access iterator whose operator* returns a reference, but whose
// operator[] returns a proxy that is merely convertible to that reference,
// like boost::iterator_facade does for non-trivial value types.
//
// ProxyIterator from test/support/test_iterators.h cannot be used here: its
// operator* returns a proxy as well, while this test needs an iterator whose
// operator[] is the only operation returning a proxy.
struct ProxyIterator {
  typedef std::random_access_iterator_tag iterator_category;
  typedef Wrapper value_type;
  typedef std::ptrdiff_t difference_type;
  typedef Wrapper& reference;
  typedef Wrapper* pointer;

  struct Proxy {
    Wrapper& ref;

    TEST_CONSTEXPR_CXX20 explicit Proxy(Wrapper& r) : ref(r) {}

    TEST_CONSTEXPR_CXX20 operator reference() const { return ref; }
  };

  Wrapper* ptr_;

  TEST_CONSTEXPR_CXX20 ProxyIterator() : ptr_() {}
  TEST_CONSTEXPR_CXX20 explicit ProxyIterator(Wrapper* p) : ptr_(p) {}

  TEST_CONSTEXPR_CXX20 reference operator*() const { return *ptr_; }
  TEST_CONSTEXPR_CXX20 pointer operator->() const { return ptr_; }
  TEST_CONSTEXPR_CXX20 Proxy operator[](difference_type n) const { return Proxy(ptr_[n]); }

  TEST_CONSTEXPR_CXX20 ProxyIterator& operator++() {
    ++ptr_;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 ProxyIterator operator++(int) {
    ProxyIterator tmp = *this;
    ++*this;
    return tmp;
  }
  TEST_CONSTEXPR_CXX20 ProxyIterator& operator--() {
    --ptr_;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 ProxyIterator operator--(int) {
    ProxyIterator tmp = *this;
    --*this;
    return tmp;
  }
  TEST_CONSTEXPR_CXX20 ProxyIterator& operator+=(difference_type n) {
    ptr_ += n;
    return *this;
  }
  TEST_CONSTEXPR_CXX20 ProxyIterator& operator-=(difference_type n) {
    ptr_ -= n;
    return *this;
  }

  TEST_CONSTEXPR_CXX20 friend ProxyIterator operator+(ProxyIterator it, difference_type n) { return it += n; }
  TEST_CONSTEXPR_CXX20 friend ProxyIterator operator+(difference_type n, ProxyIterator it) { return it += n; }
  TEST_CONSTEXPR_CXX20 friend ProxyIterator operator-(ProxyIterator it, difference_type n) { return it -= n; }
  TEST_CONSTEXPR_CXX20 friend difference_type operator-(ProxyIterator lhs, ProxyIterator rhs) {
    return lhs.ptr_ - rhs.ptr_;
  }

  TEST_CONSTEXPR_CXX20 friend bool operator==(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ == rhs.ptr_; }
  TEST_CONSTEXPR_CXX20 friend bool operator!=(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ != rhs.ptr_; }
  TEST_CONSTEXPR_CXX20 friend bool operator<(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ < rhs.ptr_; }
  TEST_CONSTEXPR_CXX20 friend bool operator>(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ > rhs.ptr_; }
  TEST_CONSTEXPR_CXX20 friend bool operator<=(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ <= rhs.ptr_; }
  TEST_CONSTEXPR_CXX20 friend bool operator>=(ProxyIterator lhs, ProxyIterator rhs) { return lhs.ptr_ >= rhs.ptr_; }
};

struct Compare {
  template <class T, class U>
  TEST_CONSTEXPR_CXX20 bool operator()(const T& lhs, const U& rhs) const {
    return lhs.value < rhs.value;
  }
};

TEST_CONSTEXPR_CXX20 bool test() {
  Wrapper storage[] = {{7}, {1}, {5}, {3}, {2}, {8}, {6}, {4}};
  std::sort(ProxyIterator(storage), ProxyIterator(storage + 8), Compare());

  for (int i = 1; i < 8; ++i)
    assert(storage[i - 1].value <= storage[i].value);

  return true;
}

int main(int, char**) {
  test();
#if TEST_STD_VER >= 20
  static_assert(test());
#endif
  return 0;
}
