// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++17-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu

#include <utility>

namespace std {
// libstdc++ declares the members of std::shared_ptr in base classes.
template <class T> class __shared_ptr_access {
public:
  T *operator->() const noexcept;
};
template <class T> class __shared_ptr : public __shared_ptr_access<T> {
public:
  T *get() const noexcept;
  explicit operator bool() const noexcept;
};
template <class T> class shared_ptr : public __shared_ptr<T> {
public:
  shared_ptr() noexcept;
  shared_ptr(shared_ptr &&) noexcept;
  ~shared_ptr();
  void swap(shared_ptr &);
};
} // namespace std

struct Item {
  int value;
  char flag;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  Item &operator=(Item &&) noexcept;
  ~Item();
  int size() const;
  Item &self();
  const char *data();
};

void take(Item);
void consume(Item &&);

// Only the callee knows whether it moves from what `std::forward` passes on.
template <class T> void forward_twice(T &&t) {
  consume(std::forward<T>(t));
  consume(std::forward<T>(t));
}
template void forward_twice<Item>(Item &&);

// A move constructor moves from what `std::forward` passes on as an rvalue.
template <class T> void forward_to_constructor(T &&t) {
  Item i(std::forward<T>(t));
  int n = t.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
}
template void forward_to_constructor<Item>(Item &&);
template void forward_to_constructor<Item &>(Item &);

// So does a move assignment, even if it returns an rvalue reference.
struct Odd {
  Odd();
  Odd(const Odd &);
  Odd &&operator=(Odd &&);
  int size() const;
};
template <class T> void forward_to_assignment(T &&t) {
  Odd d;
  d = std::forward<T>(t);
  int n = t.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:7: note: object moved from here
}
template void forward_to_assignment<Odd>(Odd &&);

// The object of an assignment is its destination, even with a `&&` qualifier.
struct Target {
  Target();
  Target(Target &&);
  Target &&operator=(Target &&) &&;
  int size() const;
};
void assign_to_rvalue() {
  Target d, s;
  (std::move(d) = std::move(s)).size();
  int n = d.size();
  n = s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:19: note: object moved from here
}

// A smart pointer is null after a move, even if its members are inherited.
void take_shared(std::shared_ptr<Item>);
void inherited_smart_pointer_members() {
  std::shared_ptr<Item> p;
  take_shared(std::move(p));
  if (p.get() || p)
    return;
  int n = p->size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-5]]:15: note: object moved from here
}

void refill_smart_pointer(std::shared_ptr<Item> p, std::shared_ptr<Item> q) {
  take_shared(std::move(p));
  p.swap(q);
  p->size();
}

// A member function with a `&&` qualifier moves from its object.
struct Builder {
  Builder() noexcept;
  ~Builder();
  Item build() &&;
  Item takeFirst() &&;
  Item takeSecond() &&;
  Builder &&self() &&;
  int size() const;
};

void use_after_build() {
  Builder b;
  Item i = std::move(b).build();
  int n = b.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:12: note: object moved from here
}

// Such member functions often move only a part of the object, like getters
// that each move a member out of it.
void take_apart() {
  Builder b;
  Item first = std::move(b).takeFirst();
  Item second = std::move(b).takeSecond();
}

// A member function that returns an rvalue reference to its object does not
// move from it.
void use_after_self() {
  Builder b;
  std::move(b).self();
  int n = b.size();
}

void build_twice() {
  Builder b;
  Item first = std::move(b).build();
  Item second = std::move(b).build();
  // CHECK-MESSAGES: :[[@LINE-1]]:17: warning: move from a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:16: note: object moved from here
}

void binding_alias_does_not_write_through_it(Item &s) {
  Item &r = s.self();
  take(std::move(s));
  Item &alias = r;
  s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:8: note: object moved from here
}

void assigning_before_move(Item s) {
  s = Item();
  take(std::move(s));
  s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

void observe(const char *);
void keeping_scalar_address_before_move(Item s) {
  const char *p = s.data();
  observe(p);
  take(std::move(s));
  s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}
