// DEFINE: %{cir} = %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes %s -o -
// DEFINE: %{verify} = cir-opt -test-cir-use-after-move -verify-diagnostics -o /dev/null
// DEFINE: %{warns} = cir-opt -test-cir-use-after-move -o /dev/null 2>&1 | FileCheck %s
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{verify}
// RUN: %{cir} -fcxx-exceptions -fexceptions | %{warns}
// RUN: %{cir} -O2 | %{verify}
// RUN: %{cir} -O2 | %{warns}
//
// -verify-diagnostics only reads the expectations in this file once a
// diagnostic points into it, so each configuration also checks that there is
// one.
// CHECK: warning:

// The object that a reference refers to is tracked like a local variable, and
// a base class subobject denotes its object.

#include "Inputs/std-move.h"

void take(Item);

void rvalue_reference_parameter(Item &&s) {
  take(std::move(s)); // expected-note {{moved from here}}
  s.get(); // expected-warning {{use of a moved-from 's'}}
}

void lvalue_reference_parameter(Item &s) {
  take(std::move(s)); // expected-note {{moved from here}}
  Item c(s); // expected-warning {{copy of a moved-from 's'}}
}

void member_of_reference_parameter(Packet &p) {
  take(std::move(p.payload)); // expected-note {{moved from here}}
  p.backup.get();
  p.payload.get(); // expected-warning {{use of a moved-from member 0 of 'p'}}
}

// Moving from a const object copies it.
void const_reference_parameter(const Item &s) {
  take(std::move(s));
  s.get();
}

// A pointer parameter can be changed to point elsewhere.
void pointer_parameter(Item *s) {
  take(std::move(*s));
  s->get();
}

// A reference that a call returns can refer to an object that the call
// received, and two references can refer to the same object.
Item &modify_select(Item &);
void modify(Item &);
void aliased_references(Item *p) {
  Item s;
  Item &r = modify_select(s);
  take(std::move(r));
  modify(s);
  r.get();
  Item &a = *p, &b = *p;
  take(std::move(a));
  modify(b);
  a.get();
}

// So can code that the analysis does not follow, like a switch.
void restored_through_alias_in_switch(int i) {
  Item s;
  Item &r = modify_select(s);
  take(std::move(r));
  switch (i) {
  case 0:
    modify(s);
  }
  r.get();
}

void not_restored_in_switch(int i) {
  Item s;
  Item &r = modify_select(s);
  take(std::move(r)); // expected-note {{moved from here}}
  switch (i) {
  case 0:
    take(Item());
  }
  r.get(); // expected-warning {{use of a moved-from 'r'}}
}

// Any call can modify a global variable.
Item globals[2];
void work();
void reference_to_global(int i) {
  Item &r = globals[i];
  take(std::move(r));
  work();
  r.get();
}

struct Sized {
  int count;
  int size() const;
};
struct Vector : Sized {
  Vector() noexcept;
  Vector(Vector &&) noexcept;
  ~Vector();
};
void take_vector(Vector);

// A member function that the class inherits receives the object as its base
// class subobject.
void inherited_member_call() {
  Vector v;
  take_vector(std::move(v)); // expected-note {{moved from here}}
  v.size(); // expected-warning {{use of a moved-from 'v'}}
}

struct Items {
  Item *begin();
  Item *end();
};

// A reference to an element names the element.
void range_for_element(Items &items) {
  for (Item &item : items) {
    take(std::move(item)); // expected-note {{moved from here}}
    item.get(); // expected-warning {{use of a moved-from 'item'}}
  }
}

// Each iteration binds the reference to another element.
void range_for_each_element(Items &items) {
  for (Item &item : items)
    take(std::move(item));
}

struct Left {
  int l;
  Left(Left &&) noexcept;
  ~Left();
  int left() const;
};
struct Right {
  int r;
  Right(Right &&) noexcept;
  ~Right();
  int right() const;
};
struct Both : Left, Right {
  Both(Both &&other) noexcept;
  int whole() const;
};

// The base class subobjects of an object are disjoint.
Both::Both(Both &&other) noexcept
    : Left(std::move(other)), Right(std::move(other)) {}

void same_base_twice(Both &&b) {
  Left l(std::move(b)); // expected-note {{moved from here}}
  Left m(std::move(b)); // expected-warning {{move from a moved-from 'b'}}
}

void base_then_whole(Both &&b) {
  Right r(std::move(b)); // expected-note {{moved from here}}
  b.whole(); // expected-warning {{use of a moved-from 'b'}}
}

void base_then_whole_move(Both &&b) {
  Right r(std::move(b));
  Both m(std::move(b)); // expected-note {{moved from here}}
  b.whole(); // expected-warning {{use of a moved-from 'b'}}
}

void base_then_other_base(Both &&b) {
  Right r(std::move(b));
  b.left();
}

// A reference to a base class subobject does not keep which one it is.
void reference_to_base(Both &&b) {
  Right &r = b;
  Right x(std::move(r));
  b.left();
}

struct Empty {
  Empty(Empty &&) noexcept;
};
struct EmptyAndRight : Empty, Right {};

// An empty base class can be at the offset of another base class.
void empty_base(EmptyAndRight &&b) {
  Empty e(std::move(b));
  b.right();
}

void pointer_variable(Item s) {
  Item *p = &s;
  Item &r = *p;
  take(std::move(r));
  s = Item();
  r.get();
}

void escaped_referent(Item &s) {
  Item &r = modify_select(s);
  auto restore = [&s] { s = Item(); };
  take(std::move(r));
  restore();
  r.get();
}

void consume_and_modify(Item &, Item &&);
void consumed_and_modified_through_alias(Item s) {
  consume_and_modify(modify_select(s), std::move(s));
  s.get();
}

void consumed_alias_and_modified_source(Item s) {
  Item &r = modify_select(s);
  consume_and_modify(s, std::move(r));
  r.get();
}

Item &lookup(const Item &);
void updating_result_does_not_restore_source(Item &s) {
  Item &r = lookup(s);
  take(std::move(s)); // expected-note {{moved from here}}
  r.value = 1;
  s.get(); // expected-warning {{use of a moved-from 's'}}
}

Item &modify_at(Items &, int);
void restored_through_container(Items &items) {
  Item &r = modify_at(items, 0);
  take(std::move(r));
  modify_at(items, 0) = Item();
  r.get();
}

Item &modify_select(Item &, Items &);
extern Items global_items;
void reference_with_global_root(Item &s) {
  Item &r = modify_select(s, global_items);
  take(std::move(r));
  modify_select(s, global_items) = Item();
  r.get();
}

struct VirtualItem {
  int value;
  VirtualItem(VirtualItem &&) noexcept;
  virtual ~VirtualItem();
  virtual int get() const;
};

void take(VirtualItem);
void virtual_read(VirtualItem &s) {
  take(std::move(s)); // expected-note {{moved from here}}
  s.get(); // expected-warning {{use of a moved-from 's'}}
}

struct Padded {
  int value;
  char flag;
  Padded();
  Padded(Padded &&) noexcept;
  Padded &operator=(Padded &&) noexcept;
  ~Padded();
  int get() const;
};

struct Extended : Padded {
  Extended(Extended &&) noexcept;
  char extra;
  Padded &modify_base();
};
void consume(Extended &&);
void kept_base_with_tail_padding(Extended e) {
  Padded *p = &e.modify_base();
  consume(std::move(e));
  *p = Padded();
  e.get();
}
