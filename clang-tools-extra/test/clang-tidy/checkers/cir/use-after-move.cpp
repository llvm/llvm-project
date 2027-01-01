// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++11-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu \
// RUN:   -felide-constructors

#include <utility>

struct Item {
  int value;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  ~Item();
  explicit operator bool() const noexcept;
};

struct Packet {
  Item payload, backup;
};

void take(Item);
void take_two(Item, Item);
Item make_item();

Item return_moved_from_condition() {
  if (Item s = make_item()) {
    take(std::move(s));
    return s;
    // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: move from a moved-from object [cir-use-after-move]
    // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
  }
  return make_item();
}

Item return_unchanged() {
  Item s = make_item();
  return s;
}

void member_through_reference() {
  Packet p;
  Item &ref = p.payload;
  Item saved(std::move(ref));
  Item sibling(p.backup);
  Item suspect(p.payload);
  // CHECK-MESSAGES: :[[@LINE-1]]:18: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:14: note: object moved from here
}

void variable() {
  Item s;
  Item d = std::move(s);
  Item c = s;
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:12: note: object moved from here
}

void call_arguments() {
  Item s;
  take(std::move(s));
  take(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

// Each declarator is initialized by a full-expression of its own.
void declarators() {
  Item s;
  Item d(std::move(s)), c(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:27: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-2]]:10: note: object moved from here
}

struct Widget {
  Item first, second;
  Widget(Item s);
};

Widget::Widget(Item s) : first(std::move(s)), second(s) {}
// CHECK-MESSAGES: :[[@LINE-1]]:54: warning: copy of a moved-from object [cir-use-after-move]
// CHECK-MESSAGES: :[[@LINE-2]]:32: note: object moved from here

template <class T> void in_template() {
  T s;
  T d(std::move(s));
  T c(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:7: note: object moved from here
}
template void in_template<Item>();
template void in_template<Packet>();

void suppressed() {
  Item s;
  Item d(std::move(s));
  Item c(s); // NOLINT(cir-use-after-move)
}

// The order of a call's arguments is unspecified.
void arguments_of_one_call() {
  Packet p;
  take_two(p.payload, std::move(p.payload));
  take_two(std::move(p.backup), p.backup);
  Item c(p.backup);
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:12: note: object moved from here
}

#define MOVE(x) take(std::move(x))
#define COPY(x) take(x)

#define MOVE_AND_COPY(x)                                                       \
  Item moved(std::move(x));                                                    \
  Item copied(x)

void macro_that_moves_and_copies() {
  Item s;
  MOVE_AND_COPY(s);
  Item c(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:3: note: object moved from here
  MOVE(s); COPY(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:17: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-2]]:3: note: object moved from here
}

// The code passed to a macro is code of the caller.
#define SCOPE(...) { __VA_ARGS__ }

void statements_passed_to_macro() {
  Item s;
  SCOPE(Item d(std::move(s)); Item c(s);)
  // CHECK-MESSAGES: :[[@LINE-1]]:38: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-2]]:16: note: object moved from here
}
