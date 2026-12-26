// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++17-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu

#include <utility>

struct Item {
  int value;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  Item &operator=(const Item &);
  ~Item();
};

void take(Item);
bool next();

void moved_on_both_branches(bool b) {
  Item s;
  if (b)
    take(std::move(s));
  else
    Item d(std::move(s));
  take(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-5]]:10: note: object moved from here
  // CHECK-MESSAGES: :[[@LINE-4]]:12: note: object moved from here
}

void moved_in_earlier_iteration() {
  Item s;
  while (next()) {
    take(s);
    // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: copy of a moved-from object [cir-use-after-move]
    // CHECK-MESSAGES: :[[@LINE+1]]:12: note: object moved from here in an earlier iteration of the loop
    Item d(std::move(s));
  }
}

// The increment of a for loop is evaluated after its body.
void moved_in_increment() {
  Item s, d;
  for (int i = 0; i != 10; ++i, d = Item(std::move(s)))
    take(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:42: note: object moved from here in an earlier iteration of the loop
}

void moved_in_do_while_loop() {
  Item s;
  do
    take(std::move(s));
  while (next());
  // CHECK-MESSAGES: :[[@LINE-2]]:10: warning: move from a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here in an earlier iteration of the loop
  take(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-6]]:10: note: object moved from here
}

void moved_in_sibling_branch_of_earlier_iteration() {
  Item s;
  while (next()) {
    if (next()) {
      take(std::move(s));
      // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: move from a moved-from object [cir-use-after-move]
      // CHECK-MESSAGES: :[[@LINE-2]]:12: note: object moved from here in an earlier iteration of the loop
    } else {
      Item c(s);
      // CHECK-MESSAGES: :[[@LINE-1]]:14: warning: copy of a moved-from object [cir-use-after-move]
      // CHECK-MESSAGES: :[[@LINE-6]]:12: note: object moved from here in an earlier iteration of the loop
      return;
    }
  }
}

void use_after_loop(Item s) {
  Item fresh;
  take(std::move(s));
  while (next()) {
    s = fresh;
    take(std::move(s));
  }
  take(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:8: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-7]]:8: note: object moved from here{{$}}
  // CHECK-MESSAGES: :[[@LINE-5]]:10: note: object moved from here{{$}}
}

void copy_after_init_capture(Item s, Item t) {
  auto f = [x = std::move(s)] {};
  Item c(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:17: note: object moved from here
  Item d(std::move(t));
  auto g = [x = t] {};
  // CHECK-MESSAGES: :[[@LINE-1]]:17: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
}

void copy_after_nested_init_list(Item s) {
  struct Outer {
    struct Inner {
      Item item;
      int value;
    } inner;
  };
  Outer o{{std::move(s), 1}};
  Item c(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:12: note: object moved from here
}
