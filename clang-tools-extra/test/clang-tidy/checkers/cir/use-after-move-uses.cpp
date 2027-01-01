// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++17-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu

#include <memory>
#include <utility>

struct Item {
  int value;
  Item() noexcept;
  Item(const Item &);
  Item(Item &&) noexcept;
  Item &operator=(const Item &);
  Item &operator=(Item &&) noexcept;
  ~Item();
  int size() const;
  void clear();
  void touch();
  void swap(Item &);
  [[clang::reinitializes]] void replenish();
  Item &self();
  explicit operator bool() const noexcept;
};

struct Items {
  Items(Items &&);
  ~Items();
  Item *begin();
  Item *end();
  int size() const;
  void push_back(const Item &);
  void push_back(Item &&);
  bool try_emplace(const Item &, Item &&);
  Item &operator[](Item &&);
};

struct Wrapper {
  explicit Wrapper(Item &&);
  explicit Wrapper(Item &);
  ~Wrapper();
  void write();
  Item &member();
  Item item;
};

void take(Item);
void consume(Items &&);
void observe(const Item &);
void fill(Item &);
Item &&pass(Item &&);
bool next();

void member_call() {
  Item s;
  take(std::move(s));
  int n = s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

void non_const_member_call() {
  Item s;
  take(std::move(s));
  s.touch();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here

  take(std::move(s));
  s.replenish();
  s.touch();

  Item other;
  take(std::move(s));
  s.swap(other);
  s.touch();
}

void member_write() {
  Item s;
  take(std::move(s));
  s.value = 1;
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

// The check drops a use in the same full-expression.
// Writing the member still leaves the whole object moved-from.
void member_write_in_same_full_expression() {
  Item s;
  (take(std::move(s)), static_cast<void>(s.value = 1));
  s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:9: note: object moved from here
}

void nested_member_address() {
  Wrapper w{Item()};
  int n = w.item.value;
  take(std::move(w.item));
  observe(w.item);
  // CHECK-MESSAGES: :[[@LINE-1]]:13: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

// A call that can modify a moved-from object can also restore it.
void restored_by_call() {
  Item s, t;
  take(std::move(s));
  s.clear();
  observe(s);
  take(std::move(t));
  fill(t);
  observe(t);
}

void move_assignment() {
  Item s, d;
  d = std::move(s);
  observe(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:7: note: object moved from here
}

void copy_assignment() {
  Item s, d;
  take(std::move(s));
  d = s;
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:8: note: object moved from here
}

void consumed_by_call(Items v) {
  Item s;
  v.push_back(std::move(s));
  observe(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:15: note: object moved from here

  for (Item &item : v)
    observe(item);
  consume(std::move(v));
  v.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:11: note: object moved from here
}

// The call receives all of its arguments before it moves from one of them.
void consume_first(Item &&, const Item &);
void consumed_and_read_by_same_call() {
  Item s;
  consume_first(std::move(s), s);
}

// Each iteration creates a new lambda.
template <class F> void each(F &&f) { f(); }
void temporary_in_each_iteration() {
  Item s;
  while (next())
    each([s] {});
}

// These calls only move from an argument if they insert it, or not at all.
void maybe_consumed(Items &items) {
  Item k, s, t;
  items.try_emplace(k, std::move(s));
  observe(s);
  items[std::move(k)];
  observe(k);
  Item &&r = pass(std::move(t));
  observe(t);
}

// Only member functions with these names are taken to be insertions.
void insert(Item &&);
void consumed_by_function_named_insert() {
  Item s;
  insert(std::move(s));
  observe(s);
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
}

// A smart pointer is null after a move. Only dereferencing it is a use.
void smart_pointer() {
  std::unique_ptr<Item> p;
  std::unique_ptr<Item> *const pointer = &p;
  std::unique_ptr<Item> q(std::move(p));
  if (p.get())
    return;
  if (pointer->get())
    return;
  if (p)
    return;
  int n = p->size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-9]]:27: note: object moved from here
}

// Dereferencing an object reads it, even through a non-const operator.
struct Handle {
  Handle() noexcept;
  Handle(Handle &&) noexcept;
  ~Handle();
  Item *operator->();
};
void take_handle(Handle);

void non_const_dereference() {
  Handle h;
  take_handle(std::move(h));
  int n = h->size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:15: note: object moved from here
}

void observe_two(const Item &, const Item &);

void two_moved_arguments() {
  Item s, t;
  take(std::move(s));
  take(std::move(t));
  observe_two(s, t);
  // CHECK-MESSAGES: :[[@LINE-1]]:15: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:8: note: object moved from here
  // CHECK-MESSAGES: :[[@LINE-3]]:18: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-5]]:8: note: object moved from here
}

int shared_pointer_copy_then_dereference() {
  std::shared_ptr<Item> p;
  auto a = std::move(p);
  auto b = p;
  return p->size();
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:12: note: object moved from here
}

struct Buf {
  int n;
  Buf() = default;
  Buf(const Buf &);
  Buf(Buf &&) noexcept;
};

void take_buf(Buf);
void trivial_default_constructor(int (&values)[4]) {
  for (int value : values) {
    Buf fresh;
    take_buf(std::move(fresh));
  }
  Buf b;
  take_buf(std::move(b));
  take_buf(b);
  // CHECK-MESSAGES: :[[@LINE-1]]:12: warning: copy of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:12: note: object moved from here
}

void kept_reference_result(Wrapper h, Item s, Item t) {
  Item &r = h.member();
  take(std::move(h.item));
  r = Item();
  h.item.size();

  Item &self = t.self();
  take(std::move(t));
  self.clear();
  t.size();

  Wrapper w(s.self());
  take(std::move(s));
  w.write();
  s.size();
}

Item next_item();
// Destroying the condition variable each iteration still permits tracking it.
void condition_variable() {
  while (Item c = next_item()) {
    take(std::move(c));
    c.size();
    // CHECK-MESSAGES: :[[@LINE-1]]:5: warning: use of a moved-from object [cir-use-after-move]
    // CHECK-MESSAGES: :[[@LINE-3]]:10: note: object moved from here
  }
}

template <int Depth> struct Tree { Tree<Depth - 1> left, right; };
template <> struct Tree<0> { int value; };
struct Unrelated { double value; };
Unrelated &lookup(Tree<32> &);

void repeated_record_layout() {
  Tree<32> tree;
  Unrelated &r = lookup(tree);
  r.value = 1;
}

struct View { const char *p; int size() const; };
void keep(View &&);
void trivially_copyable() {
  View v{};
  keep(std::move(v));
  v.size();
}

// The two hidden declarators of a structured binding have no DeclStmt.
struct TupleLike { Item value; };
template <unsigned I> Item get(TupleLike &&);
namespace std {
template <class T> struct tuple_size;
template <> struct tuple_size<TupleLike> { static constexpr unsigned value = 2; };
template <decltype(sizeof(0)) I, class T> struct tuple_element;
template <decltype(sizeof(0)) I> struct tuple_element<I, TupleLike> {
  using type = Item;
};
} // namespace std

void structured_binding(TupleLike t) {
  auto [a, b] = static_cast<TupleLike &&>(t);
}
