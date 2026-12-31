// RUN: %clang_analyze_cc1 -analyzer-checker=cplusplus.InnerPointer \
// RUN:   %s -analyzer-output=text -verify

#include "Inputs/system-header-simulator-cxx.h"

namespace std {
template <> class vector<bool> {
public:
  struct reference {
    operator bool() const;
  };
  reference operator[](size_t n);
  void push_back(bool b);
};

template <class C> auto begin(C &c) -> decltype(c.begin());
template <class C> auto data(C &c) -> decltype(c.data());
} // namespace std

int reserve_reallocates() { // GH254770
  std::vector<int> v;
  v.push_back(17);
  int *p = &v[0]; // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.reserve(v.capacity() + 1); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'reserve'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int push_back_reallocates() {
  std::vector<int> v(1);
  int *p = v.data(); // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.push_back(1); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'push_back'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int back_then_destructor() {
  int *p;
  {
    std::vector<int> v(1);
    p = &v.back(); // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  } // expected-note {{Inner buffer of 'std::vector<int>' deallocated by call to destructor}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int shrink_to_fit_reallocates() {
  std::vector<int> v(1);
  int *p = &v.at(0); // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.shrink_to_fit(); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'shrink_to_fit'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int grow_after_reserve() {
  std::vector<int> v;
  v.reserve(10);
  v.push_back(0);
  int *p = &v.front();
  v.push_back(1);
  v.emplace_back(2);
  return *p; // no-warning: may fit the reserved capacity
}

int grow_other_after_reserve() {
  std::vector<int> v(1), w(1);
  w.reserve(10);
  int *p = &v[0]; // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.push_back(1); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'push_back'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int assignment_reallocates(const std::vector<int> &w) {
  std::vector<int> v(1);
  int *p = &v[0]; // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v = w; // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'operator='}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int shrinking_resize(unsigned n) {
  std::vector<int> v(10);
  int *p = v.data();
  v.resize(n);
  return *p; // no-warning: 'resize' often shrinks
}

int reference_parameter(std::vector<int> &v) {
  int *p = &v[0];
  v.reserve(v.capacity() + 1);
  return *p; // FIXME: Containers in symbolic regions are not tracked.
}

int other_growing_functions(int x) {
  std::vector<int> v(1);
  int *p = &v[0]; // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.insert(v.begin(), x); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'insert'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

int assign_reallocates() {
  std::vector<int> v(1);
  int *p = std::data(v); // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.assign(10, 0); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'assign'}}
  return *p; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

void reference_to_element() {
  std::vector<int> v(1);
  int &r = v[0]; // expected-note {{Pointer to inner buffer of 'std::vector<int>' obtained here}}
  v.emplace_back(1); // expected-note {{Inner buffer of 'std::vector<int>' reallocated by call to 'emplace_back'}}
  r = 0; // expected-warning {{Inner pointer of container used after re/deallocation}}
  // expected-note@-1 {{Inner pointer of container used after re/deallocation}}
}

struct Graph {
  std::vector<int> nodes;
  Graph() { nodes.reserve(100); }
  int add() {
    nodes.push_back(0);
    int *n = &nodes.back();
    nodes.push_back(1);
    return *n; // no-warning: 'Graph()' reserved it, but this path did not see that
  }
};

int moved_from_reserved(std::vector<int> &w) {
  w.reserve(10);
  std::vector<int> v(std::move(w));
  v.push_back(0);
  int *p = &v[0];
  v.push_back(1);
  return *p; // no-warning: the moved capacity may suffice
}

int other_vector_unaffected() {
  std::vector<int> v(1), w(1);
  int *p = &w[0];
  v.push_back(1);
  (void)std::move(v);
  return *p; // no-warning: 'p' points into 'w', and moving does not reallocate 'v'
}

int no_reallocation() {
  std::vector<int> v(2);
  int *p = &v[0];
  v.pop_back();
  v.erase(v.begin());
  v.clear();
  (void)std::begin(v);
  return *p; // no-warning: none of these free the storage
}

bool vector_bool() {
  std::vector<bool> v;
  bool b = v[0];
  v.push_back(true);
  return b; // no-warning: 'b' is a copy, the proxy from 'operator[]' is not tracked
}
