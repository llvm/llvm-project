// DEFINE: %{cir} = %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes %s -o -
// DEFINE: %{verify} = cir-opt -test-cir-use-after-move -verify-diagnostics -o /dev/null
// DEFINE: %{warns} = cir-opt -test-cir-use-after-move -o /dev/null 2>&1 | FileCheck %s
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{warns}
// RUN: %{cir} -fcxx-exceptions -fexceptions -O2 | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions -O2 | %{warns}
// RUN: %{cir} -O2 | %{verify}
// RUN: %{cir} -O2 | %{warns}
//
// CHECK: warning:

// A use is reported if the object is moved-from on every path to it.

#include "Inputs/std-move.h"

void take(Item);
void observe(const Item &);
bool next();

void move_before_branch(bool b) {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  if (b)
    observe(d);
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void moved_on_both_branches(bool b) {
  Item s;
  if (b) {
    Item d(std::move(s)); // expected-note {{moved from here}}
  } else {
    take(std::move(s)); // expected-note {{moved from here}}
  }
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void moved_on_one_branch(bool b) {
  Item s, t;
  if (b) {
    Item d(std::move(s));
  } else {
    Item d(std::move(t));
  }
  Item c(s);
  Item e(t);
}

void moved_different_members(bool b) {
  Packet p;
  if (b) {
    Item d(std::move(p.payload));
  } else {
    Item d(std::move(p.backup));
  }
  Item c(p.payload);
  Item e(p.backup);
}

// The conditional and logical operators branch like an if.
void copy_in_logical_operator(bool b) {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  bool c = b && (Item(s), next());
  // expected-warning@-1 {{copy of a moved-from 's'}}
}

void copy_in_dead_operand() {
  constexpr bool verbose = false;
  Item s;
  Item d(std::move(s));
  (void)(verbose && (Item(s), next()));
  (void)(true || (Item(s), next()));
  (void)(!verbose || (Item(s), next()));
  while (false && (Item(s), next()))
    (void)0;
}

// The path that returns does not reach the copy.
void early_return(bool b) {
  Item s;
  if (b) {
    Item d(s);
    return;
  }
  Item d(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

// The move in one iteration leaves `s` moved-from in the next one.
void copy_in_next_iteration() {
  Item s;
  while (next()) {
    Item c(s); // expected-warning {{copy of a moved-from 's'}}
    Item d(std::move(s)); // expected-note {{moved from here}}
  }
}

void restored_in_each_iteration() {
  Item s;
  while (next()) {
    s = Item();
    Item c(s);
    Item d(std::move(s));
  }
}

// Each iteration has a new `s`.
void declared_in_loop() {
  while (next()) {
    Item s;
    Item c(s);
    Item d(std::move(s));
  }
}

// The continue skips the move.
void continue_before_move() {
  Item s;
  for (int i = 0; i != 10; ++i) {
    Item c(s);
    if (next())
      continue;
    Item d(std::move(s));
  }
}

// The loop can end before its body runs.
void move_in_while_loop() {
  Item s;
  while (next()) {
    Item d(std::move(s)); // expected-warning {{move from a moved-from 's'}}
    // expected-note@-1 {{moved from here}}
  }
  Item c(s);
}

void move_in_do_while_loop() {
  Item s;
  do {
    Item d(std::move(s)); // expected-warning {{move from a moved-from 's'}}
    // expected-note@-1 {{moved from here}}
    // expected-note@-2 {{moved from here}}
  } while (next());
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void move_before_break() {
  Item s;
  while (true) {
    if (next()) {
      Item d(std::move(s)); // expected-note {{moved from here}}
      break;
    }
  }
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

// The body of a `do {} while (0)` runs once.
void do_while_false() {
  Item s;
  do {
    Item c(s);
    Item d(std::move(s));
  } while (0);
}

// FIXME: So does the body of this loop, but the analysis doesn't compute how
// many times a loop runs, so the move reaches a copy in a later iteration.
void one_iteration() {
  Item s;
  for (int i = 0; i < 1; ++i) {
    Item c(s); // expected-warning {{copy of a moved-from 's'}}
    Item d(std::move(s)); // expected-note {{moved from here}}
  }
}

// A switch is not followed: the objects it uses are no longer tracked.
void switch_using_object(int i) {
  Item s;
  Item d(std::move(s));
  switch (i) {
  case 0:
    s = d;
    break;
  }
  Item c(s);
}

void switch_not_using_object(int i) {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  switch (i) {
  case 0:
    next();
    break;
  }
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

// The paths through the skipped switch don't move `s`, so the step of the
// loop doesn't copy a moved-from object.
void step_after_skipped_switch(int i, int n) {
  Item s;
  for (int j = 0; j < n; take(s), ++j) {
    if (next()) {
      Item d(std::move(s));
      continue;
    }
    switch (i) {
    case 0:
      continue;
    }
    s = Item();
  }
}

// A goto can reach a label from anywhere, so the function is not analyzed.
void with_label(bool b) {
  Item s;
  Item d(std::move(s));
  if (b)
    goto end;
  take(s);
end:;
}

void reference_declared_in_range_for(int (&values)[4]) {
  Item s;
  for (int x : values) {
    const Item &r = s;
    bool b = r.value != x;
    (void)b;
  }
  take(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void trap_ends_path(bool b) {
  Item s;
  if (b)
    take(std::move(s)); // expected-note {{moved from here}}
  else
    __builtin_trap();
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void moved_through_reference_before_break(Item x, bool b) {
  for (;;) {
    if (b) {
      Item &r = x;
      Item a(std::move(r)); // expected-note {{moved from here}}
      break;
    }
    Item a(std::move(x)); // expected-note {{moved from here}}
    break;
  }
  Item copy(x); // expected-warning {{copy of a moved-from 'x'}}
}
