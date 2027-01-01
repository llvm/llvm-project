// DEFINE: %{cir} = %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes %s -o -
// DEFINE: %{verify} = cir-opt -test-cir-use-after-move -verify-diagnostics -o /dev/null
// DEFINE: %{warns} = cir-opt -test-cir-use-after-move -o /dev/null 2>&1 | FileCheck %s
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{warns}
// RUN: %{cir} -O2 | %{verify}
// RUN: %{cir} -O2 | %{warns}
//
// CHECK: warning:

// A call that reads a moved-from object uses it. A move assignment, and a
// call that consumes an argument, move from it. The test pass reads the effect
// of a call from the name of the callee.

#include "Inputs/std-move.h"

// Keeps a reference to the item it is constructed from.
struct Holder {
  Holder(Item &);
  ~Holder();
};

struct Consumer {
  Consumer(Item &&);
  ~Consumer();
};

void take(Item);
void observe(const Item &);
void consume(Item &&);
bool next();

void passed_by_reference() {
  Packet p;
  take(std::move(p.payload)); // expected-note {{moved from here}}
  observe(p.backup);
  observe(p.payload); // expected-warning {{use of a moved-from member 0 of 'p'}}
}

void used_twice() {
  Item s;
  take(std::move(s)); // expected-note {{moved from here}}
  s.get(); // expected-warning {{use of a moved-from 's'}}
  s.get();
}

void restored_by_call() {
  Item s;
  take(std::move(s));
  s.modify();
  s.get();
}

void inspected() {
  Item s;
  take(std::move(s)); // expected-note {{moved from here}}
  s.inspect();
  s.get(); // expected-warning {{use of a moved-from 's'}}
}

// A call is assumed not to keep the address of the object.
void modified_before_move() {
  Item s;
  s.modify();
  take(std::move(s)); // expected-note {{moved from here}}
  s.get(); // expected-warning {{use of a moved-from 's'}}
}

// A constructor can keep the address in the object it constructs.
void kept_by_constructor() {
  Item s;
  Holder h(s);
  take(std::move(s));
  s.get();
}

void constructor_argument() {
  Item s;
  take(std::move(s)); // expected-note {{moved from here}}
  Holder h(s); // expected-warning {{use of a moved-from 's'}}
}

void copy_assigned_from_moved_object() {
  Item s, d;
  take(std::move(s)); // expected-note {{moved from here}}
  d = s; // expected-warning {{copy of a moved-from 's'}}
}

void move_assigned_twice() {
  Item s, d, e;
  d = std::move(s); // expected-note {{moved from here}}
  e = std::move(s); // expected-warning {{move from a moved-from 's'}}
}

// The temporary makes CIRGen keep the result of the assignment until the end
// of the full-expression, which still restores `s`.
void restored_by_assignment() {
  Item s;
  take(std::move(s));
  s = Item();
  s.get();
}

void consumed_by_constructor() {
  Item s;
  Consumer c(std::move(s)); // expected-note {{moved from here}}
  Item d(s); // expected-warning {{copy of a moved-from 's'}}
}

// The call can restore `s` through its other argument.
void consume_and_modify(Item &, Item &&);
void consumed_and_modified_by_same_call() {
  Item s;
  consume_and_modify(s, std::move(s));
  s.get();
}

// A move in one iteration leaves `s` moved-from in the next one.
void consumed_in_each_iteration() {
  Item s;
  while (next())
    consume(std::move(s)); // expected-warning {{move from a moved-from 's'}}
  // expected-note@-1 {{moved from here}}
}
