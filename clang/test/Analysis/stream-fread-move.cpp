// RUN: %clang_analyze_cc1 -analyzer-checker=core,unix.Stream,cplusplus.Move \
// RUN:   -analyzer-config cplusplus.Move:WarnOn=All -verify %s

#include "Inputs/system-header-simulator-cxx.h"
#include "Inputs/system-header-simulator.h"

struct A {
  A();
  A(A &&);
  void foo() const;
};

// fread() reads only into the first two elements, so the moved-from state of
// the others must be kept.
void fread_keeps_moved_from_state_of_unread_elements() {
  FILE *F = fopen("file", "r");
  if (!F)
    return;
  A Arr[4];
  A B = std::move(Arr[3]);
  fread(Arr, sizeof(A), 2, F);
  Arr[3].foo(); // expected-warning {{Method called on moved-from object}}
  fclose(F);
}
