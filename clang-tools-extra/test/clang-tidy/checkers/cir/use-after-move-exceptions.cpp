// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++17-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu \
// RUN:   -fexceptions

#include <utility>

struct Item {
  int value;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  ~Item();
  int size() const;
};

void take(Item);

void use_in_handler() {
  Item s;
  try {
    take(std::move(s));
  } catch (...) {
    int n = s.size();
    // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use of a moved-from object [cir-use-after-move]
    // CHECK-MESSAGES: :[[@LINE-4]]:10: note: object moved from here
  }
}

void catch_by_value() {
  try {
    throw Item();
  } catch (Item e) {
    take(std::move(e));
    e.size();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: use of a moved-from object [cir-use-after-move]
    // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
  }
}
