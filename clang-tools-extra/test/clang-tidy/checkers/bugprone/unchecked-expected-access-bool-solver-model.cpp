// RUN: %check_clang_tidy -std=c++23-or-later %s bugprone-unchecked-expected-access %t -- -- \
// RUN:   -I %S/Inputs/unchecked-expected-access
// RUN: %check_clang_tidy -std=c++23-or-later -check-suffixes=,SIMPLE %s bugprone-unchecked-expected-access %t -- \
// RUN:   -config="{CheckOptions:  \
// RUN:     {bugprone-unchecked-expected-access.BoolSolverModel: Simple}}" -- \
// RUN:   -I %S/Inputs/unchecked-expected-access

#include "std/types/expected.h"

// Both models handle simple checks.

void unchecked_access(std::expected<int, int> e) {
  *e;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: unchecked access to 'std::expected' value
  e.error();
  // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: unchecked access to 'std::expected' error
}

void checked_access(std::expected<int, int> e) {
  if (e)
    *e;
  else
    e.error();
}

// The `Simple` model has false positives on correlated branches and ORs.

void correlated_branches(std::expected<int, int> e, bool b) {
  if (b && !e)
    return;
  if (b)
    *e;
  // CHECK-MESSAGES-SIMPLE: :[[@LINE-1]]:5: warning: unchecked access to 'std::expected' value
}

void or_condition(std::expected<int, int> e, bool b) {
  if (b || e) {
    if (!b)
      *e;
    // CHECK-MESSAGES-SIMPLE: :[[@LINE-1]]:7: warning: unchecked access to 'std::expected' value
  }
}
