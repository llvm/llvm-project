//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++11

// erase(key) does not return the successor. Compare its node-pointer
// dereferences with find(key) followed by erase(iterator).

#include <cassert>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>

static int dereference_count = 0;

template <class T>
struct counting_pointer {
  using difference_type   = std::ptrdiff_t;
  using value_type        = typename std::remove_const<T>::type;
  using reference         = typename std::add_lvalue_reference<T>::type;
  using pointer           = T*;
  using iterator_category = std::random_access_iterator_tag;

  T* ptr_ = nullptr;

  counting_pointer() = default;
  counting_pointer(std::nullptr_t) {}
  explicit counting_pointer(T* p) : ptr_(p) {}

  template <class U, class = typename std::enable_if<std::is_convertible<U*, T*>::value>::type>
  counting_pointer(counting_pointer<U> p) : ptr_(p.ptr_) {}

  template <class U, typename std::enable_if<std::is_void<U>::value && !std::is_void<T>::value, int>::type = 0>
  explicit counting_pointer(counting_pointer<U> p) : ptr_(static_cast<T*>(p.ptr_)) {}

  explicit operator bool() const { return ptr_ != nullptr; }

  template <class U>
  static counting_pointer pointer_to(U& t) {
    return counting_pointer(std::addressof(t));
  }

  reference operator*() const {
    ++dereference_count;
    return *ptr_;
  }
  pointer operator->() const {
    ++dereference_count;
    return ptr_;
  }

  counting_pointer& operator++() {
    ++ptr_;
    return *this;
  }
  counting_pointer operator++(int) {
    counting_pointer tmp(*this);
    ++ptr_;
    return tmp;
  }
  counting_pointer& operator--() {
    --ptr_;
    return *this;
  }
  counting_pointer operator--(int) {
    counting_pointer tmp(*this);
    --ptr_;
    return tmp;
  }
  counting_pointer& operator+=(difference_type n) {
    ptr_ += n;
    return *this;
  }
  counting_pointer& operator-=(difference_type n) {
    ptr_ -= n;
    return *this;
  }
  counting_pointer operator+(difference_type n) const { return counting_pointer(ptr_ + n); }
  friend counting_pointer operator+(difference_type n, counting_pointer x) { return x + n; }
  counting_pointer operator-(difference_type n) const { return counting_pointer(ptr_ - n); }
  friend difference_type operator-(counting_pointer x, counting_pointer y) { return x.ptr_ - y.ptr_; }
  reference operator[](difference_type n) const { return ptr_[n]; }

  friend bool operator<(counting_pointer x, counting_pointer y) { return x.ptr_ < y.ptr_; }
  friend bool operator>(counting_pointer x, counting_pointer y) { return y < x; }
  friend bool operator<=(counting_pointer x, counting_pointer y) { return !(y < x); }
  friend bool operator>=(counting_pointer x, counting_pointer y) { return !(x < y); }
  friend bool operator==(counting_pointer x, counting_pointer y) { return x.ptr_ == y.ptr_; }
  friend bool operator!=(counting_pointer x, counting_pointer y) { return x.ptr_ != y.ptr_; }
};

template <class T>
struct counting_allocator {
  using value_type = T;
  using pointer    = counting_pointer<T>;

  counting_allocator() = default;
  template <class U>
  counting_allocator(counting_allocator<U>) {}

  pointer allocate(std::size_t n) { return pointer(std::allocator<T>().allocate(n)); }
  void deallocate(pointer p, std::size_t n) { std::allocator<T>().deallocate(p.ptr_, n); }

  template <class U>
  bool operator==(counting_allocator<U>) const {
    return true;
  }
  template <class U>
  bool operator!=(counting_allocator<U>) const {
    return false;
  }
};

template <class Container, class MakeValue>
void test_erase_key(MakeValue make_value) {
  const int element_count = 256;
  // Finding the successor of the largest key walks up to end(). A middle
  // key has a successor, and only the smallest key requires updating begin().
  for (int key : {element_count - 1, element_count / 2, 0}) {
    Container by_key, by_iterator;
    for (int i = 0; i != element_count; ++i) {
      by_key.insert(make_value(i));
      by_iterator.insert(make_value(i));
    }

    // Count lookup and erasure, excluding setup and the final comparison.
    dereference_count          = 0;
    auto erased                = by_key.erase(key);
    const int key_dereferences = dereference_count;
    assert(erased == 1);

    dereference_count = 0;
    auto position     = by_iterator.find(key);
    by_iterator.erase(position);
    const int iterator_dereferences = dereference_count;

    // Both paths need the successor when updating begin().
    if (key == 0)
      assert(key_dereferences <= iterator_dereferences);
    else
      assert(key_dereferences < iterator_dereferences);
    assert(by_key == by_iterator);
  }
}

int main(int, char**) {
  using Set = std::set<int, std::less<int>, counting_allocator<int>>;
  using Map = std::map<int, int, std::less<int>, counting_allocator<std::pair<const int, int>>>;
  test_erase_key<Set>([](int i) { return i; });
  test_erase_key<Map>([](int i) { return std::make_pair(i, i); });
  return 0;
}
