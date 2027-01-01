// C++17 for the aligned allocation functions.
// RUN: %clang_analyze_cc1 -std=c++17 -verify %s \
// RUN:   -analyzer-checker=core,cplusplus.NewDelete,cplusplus.NewDeleteLeaks \
// RUN:   -analyzer-checker=unix.MismatchedDeallocator

#include "Inputs/system-header-simulator-cxx.h"

int use_after_free() {
  int *p = static_cast<int *>(__builtin_operator_new(sizeof(int)));
  *p = 1;
  __builtin_operator_delete(p);
  return *p; // expected-warning{{Use of memory after it is released}}
}

void double_free() {
  void *p = __builtin_operator_new(4);
  __builtin_operator_delete(p);
  __builtin_operator_delete(p); // expected-warning{{Use of memory after it is released}}
}

void leak() {
  void *p = __builtin_operator_new(4);
} // expected-warning{{Potential leak of memory pointed to by 'p'}}

void nothrow_leak() {
  void *p = __builtin_operator_new(4, std::nothrow);
} // expected-warning{{Potential leak of memory pointed to by 'p'}}

void aligned() {
  void *p = __builtin_operator_new(4, std::align_val_t(16));
  __builtin_operator_delete(p, std::align_val_t(16));
  __builtin_operator_delete(p, std::align_val_t(16)); // expected-warning{{Use of memory after it is released}}
}

void sized_delete() {
  void *p = __builtin_operator_new(4);
  __builtin_operator_delete(p, 4); // no-warning
}

void matches_operator_delete() {
  int *p = static_cast<int *>(__builtin_operator_new(sizeof(int)));
  ::operator delete(p); // no-warning
}

void mismatched_free() {
  void *p = __builtin_operator_new(4);
  std::free(p); // expected-warning{{Memory allocated by 'operator new' should be deallocated by 'delete', not 'free()'}}
}

void mismatched_malloc() {
  void *p = std::malloc(4);
  __builtin_operator_delete(p); // expected-warning{{Memory allocated by 'malloc()' should be deallocated by 'free()', not 'operator delete'}}
}

void mismatched_array_new() {
  int *p = new int[4];
  __builtin_operator_delete(p); // expected-warning{{Memory allocated by 'new[]' should be deallocated by 'delete[]', not 'operator delete'}}
}

void matches_new_expression() {
  int *p = new int;
  __builtin_operator_delete(p); // no-warning
}

void matches_operator_new() {
  void *p = ::operator new(4);
  __builtin_operator_delete(p); // no-warning
}

void delete_null() {
  __builtin_operator_delete(nullptr); // no-warning
}

void delete_stack_address() {
  int x;
  __builtin_operator_delete(&x); // expected-warning{{Argument to 'operator delete' is the address of the local variable 'x', which is not memory allocated by 'new'}}
}
