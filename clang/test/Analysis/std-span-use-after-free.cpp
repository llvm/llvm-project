// DEFINE: %{analyze} = %clang_analyze_cc1 -std=c++20 %s \
// DEFINE:   -analyzer-checker=core,cplusplus.NewDelete

// RUN: %{analyze} -verify

// With all container methods inlined, the iterator is inlined too.
// RUN: %{analyze} -verify=expected,inlined \
// RUN:   -analyzer-config c++-container-inlining=true \
// RUN:   -analyzer-config suppress-c++-stdlib=false

// Without inlining the span methods, the bugs stay hidden and the false
// positive from #64584 comes back.
// RUN: %{analyze} -verify=opaque -analyzer-config c++-stdlib-inlining=false

// https://github.com/llvm/llvm-project/issues/256891
// https://github.com/llvm/llvm-project/issues/64584

#include "Inputs/system-header-simulator-cxx-span.h"

// Reports at the same location are deduplicated.
// MallocChecker treats returning a freed pointer as a use, so 'data()' reports
// even if the caller never dereferences the result.
// expected-warning@Inputs/system-header-simulator-cxx-span.h:* 3 {{Use of memory after it is released}}

int subscript() {
  int *p = new int(1);
  std::span<int> s(p, 1);
  delete p;
  return s[0];
}

int fixed_extent_subscript() {
  int *p = new int(2);
  std::span<int, 1> s(p, 1);
  delete p;
  return s[0];
}

int front() {
  int *p = new int(3);
  std::span<int> s(p, 1);
  delete p;
  return s.front();
}

int data() {
  int *p = new int(4);
  std::span<int> s(p, 1);
  delete p;
  return s.data()[0];
}

int begin() {
  int *p = new int(5);
  std::span<int> s(p, 1);
  delete p;
  return *s.begin();
}

// A known trade-off: a dangling span is reported even without a dereference.
bool dangling_data() {
  int *p = new int(6);
  std::span<int> s(p, 1);
  delete p;
  return s.data() != nullptr;
}

int no_use_after_free() {
  int *p = new int(7);
  std::span<int> s(p, 1);
  int v = s[0]; // no-warning
  delete p;
  return v;
}

// FIXME: The iterator is not transparent, so this is missed by default.
// inlined-warning@Inputs/system-header-simulator-cxx-span.h:* {{Use of memory after it is released}}
int iterator_before_free() {
  int *p = new int(8);
  std::span<int> s(p, 1);
  auto it = s.begin();
  delete p;
  return *it;
}

// The false positive goes away only because the opaque iterator constructor
// invalidates 'i'; the write itself is not modeled.
struct Holder {
  explicit Holder(int &i) : s(&i, 1) {}
  void increment() const {
    for (int &e : s)
      ++e;
  }
  std::span<int> s;
};

int write_through_span() {
  int i = -1;
  Holder h(i);
  i = 0;
  h.increment();
  return 1 / i; // opaque-warning {{Division by zero}}
}
