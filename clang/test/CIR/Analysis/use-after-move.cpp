// DEFINE: %{cir} = %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes %s -o -
// DEFINE: %{verify} = cir-opt -test-cir-use-after-move -verify-diagnostics -o /dev/null
// DEFINE: %{warns} = cir-opt -test-cir-use-after-move -o /dev/null 2>&1 | FileCheck %s
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{warns}
//
// When optimizing, CIRGen marks the lifetime of locals, which doesn't change
// the results, with or without exceptions.
// RUN: %{cir} -fcxx-exceptions -fexceptions -O2 | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions -O2 | %{warns}
// RUN: %{cir} -O2 | %{verify}
// RUN: %{cir} -O2 | %{warns}
//
// -verify-diagnostics only reads the expectations in this file once a
// diagnostic points into it, so each configuration also checks that there is
// one.
// CHECK: warning:

// The test pass reports each use of an object that was moved from on every
// path to it as a warning at the use, with a note at the move.

#include "Inputs/std-move.h"

void take_two(Item, Item);
void observe(const Item &);
[[noreturn]] void fail();

// A reference denotes the object it is bound to.
void member_moved_through_reference() {
  Packet p, other;
  Item &ref = p.payload;
  Item saved(std::move(ref)); // expected-note {{moved from here}}
  Item sibling(p.backup);
  Item from_other(other.payload);
  Item from_destination(saved);
  Item suspect(p.payload); // expected-warning {{copy of a moved-from member 0 of 'p'}}
}

void member_copied_through_reference() {
  Packet p;
  Item saved(std::move(p.backup)); // expected-note {{moved from here}}
  const Item &ref = p.backup;
  Item suspect(ref); // expected-warning {{copy of a moved-from member 1 of 'p'}}
}

void reference_in_nested_scope() {
  Packet p;
  {
    Item &ref = p.payload;
    Item saved(std::move(ref)); // expected-note {{moved from here}}
  }
  Item suspect(p.payload); // expected-warning {{copy of a moved-from member 0 of 'p'}}
}

void by_value_parameter(Item s) {
  Item d(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

// With exceptions, CIRGen wraps the body of a noexcept function in a try.
void in_noexcept_function() noexcept {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

// If constructing `backup` throws, `payload` is destroyed, but that cleanup is
// not on the path where it doesn't.
void exception_cleanup() {
  Packet p{Item(), std::move(p.payload)}; // expected-note {{moved from here}}
  Item c(p.payload); // expected-warning {{copy of a moved-from member 0 of 'p'}}
}

// Only the first copy after a move is reported.
void copied_twice() {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
  Item e(s);
}

// Moving a member does not move the enclosing object. Accessing a member
// after moving the whole object uses the moved-from object.
void variable_and_member() {
  struct Record {
    Item payload; // expected-warning {{use of a moved-from 'q'}}
  };
  Record p, q;
  Item d(std::move(p.payload));
  Record c(p);
  Record e(std::move(q)); // expected-note {{moved from here}}
  q.payload.value = 1;
}

void restored_by_assignment() {
  Packet p;
  Item saved(std::move(p.payload));
  p.payload = saved;
  Item c(p.payload);
}

void bound_to_rvalue_reference() {
  Item s;
  Item &&ref = std::move(s);
  Item c(s);
}

// Moving from a const object calls the copy constructor.
void const_source() {
  const Item s;
  Item d(std::move(s));
  Item c(s);
}

// CIRGen emits a trivial copy without a call, which is not matched, even after
// a user-defined move.
struct TrivialCopy {
  int value;
  TrivialCopy() noexcept;
  TrivialCopy(TrivialCopy &&) noexcept;
  TrivialCopy(const TrivialCopy &) = default;
};
void trivial_copy() {
  TrivialCopy t;
  TrivialCopy d(std::move(t));
  TrivialCopy c(t);
}

void passed_to_opaque_call() {
  Item s;
  Item d(std::move(s)); // expected-note {{moved from here}}
  observe(s); // expected-warning {{use of a moved-from 's'}}
  Item c(s);
}

// The order of a call's arguments is unspecified. The analysis only knows
// CIRGen's order, so the client must reject a finding within one call.
void arguments_of_one_call() {
  Packet p;
  take_two(p.payload, std::move(p.payload));
  take_two(std::move(p.backup), p.backup); // expected-warning {{copy of a moved-from member 1 of 'p'}}
  // expected-note@-1 {{moved from here}}
}

// Only the plain `(this, source)` form of a constructor is modeled.
struct WithDefault {
  WithDefault() noexcept;
  WithDefault(const WithDefault &, int = 0);
  WithDefault(WithDefault &&, int = 0) noexcept;
  ~WithDefault();
};
void constructor_with_default_argument() {
  WithDefault s;
  WithDefault d(std::move(s));
  WithDefault c(s);
}

// The members of a union overlap, so they are not tracked.
union Either {
  Item first, second;
  Either();
  ~Either();
};
void union_member() {
  Either e;
  Item d(std::move(e.first));
  Item c(e.first);
}

// A member of size zero can share its address with another member.
struct Empty {
  Empty() noexcept;
  Empty(const Empty &);
  Empty(Empty &&) noexcept;
  ~Empty();
};
struct WithEmpty {
  [[no_unique_address]] Empty empty;
  Item item;
};
void empty_member() {
  WithEmpty w;
  Empty d(std::move(w.empty));
  Empty c(w.empty);
}

// A base class subobject denotes its object.
struct Base {
  Base() noexcept;
  Base(const Base &);
  Base(Base &&) noexcept;
  ~Base();
};
struct Derived : Base {
  Item extra;
};
void base_subobject() {
  Derived d;
  Base b(std::move(d)); // expected-note {{moved from here}}
  int value = d.extra.value;
  Base c(d); // expected-warning {{copy of a moved-from 'd'}}
}

void after_noreturn_call() {
  Item s;
  Item d(std::move(s));
  fail();
  Item c(s);
}
