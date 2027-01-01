// REQUIRES: clang-tidy-cir
// RUN: %check_clang_tidy -std=c++17-or-later %s cir-use-after-move %t -- \
// RUN:   --experimental-cir-checks -- --target=x86_64-unknown-linux-gnu

#include <utility>

namespace std {
template <class T> class optional {
public:
  using value_type = T;
  optional() noexcept;
  optional(optional &&) noexcept;
  ~optional();
  bool has_value() const noexcept;
  explicit operator bool() const noexcept;
  T &operator*() &;
  const T &operator*() const &;
  template <class... A> T &emplace(A &&...);
};
struct nullopt_t {
  explicit constexpr nullopt_t(int) {}
};
inline constexpr nullopt_t nullopt{0};
template <class T> bool operator==(const optional<T> &, nullopt_t) noexcept;
template <class T> bool operator!=(nullopt_t, const optional<T> &) noexcept;

template <class T> class vector {
public:
  using value_type = T;
  T *end();
  T *insert(const T *, T &&);
  template <class... A> T &emplace_back(A &&...);
};
template <class T> class set {
public:
  using value_type = T;
  std::pair<const T *, bool> insert(T &&);
};
template <class T> class deque {
public:
  using value_type = T;
  template <class... A> void emplace_front(A &&...);
};
template <class... T> class variant {
public:
  variant() noexcept;
  variant(variant &&) noexcept;
  ~variant();
  unsigned index() const noexcept;
  bool valueless_by_exception() const noexcept;
};
template <class K, class V> class map {
public:
  using mapped_type = V;
  template <class M> bool emplace(const K &, M &&);
  template <class... A> bool try_emplace(const K &, A &&...);
  template <class M> bool insert_or_assign(const K &, M &&);
};
template <class K, class V> class multimap {
public:
  using value_type = pair<const K, V>;
  void emplace(K &&, V);
};

class string_view {
public:
  string_view() noexcept;
};
class string {
public:
  string() noexcept;
  string(string &&) noexcept;
  ~string();
  operator string_view() const noexcept;
  string &append(const char *);
  int size() const;
};

class mutex;
template <class M> class unique_lock {
public:
  unique_lock() noexcept;
  unique_lock(unique_lock &&) noexcept;
  ~unique_lock();
  bool owns_lock() const noexcept;
  M *mutex() const noexcept;
};

class thread {
public:
  thread() noexcept;
  thread(thread &&) noexcept;
  ~thread();
  bool joinable() const noexcept;
};

// libstdc++ declares the members of std::future in a base class.
template <class T> class __basic_future {
public:
  bool valid() const noexcept;
};
template <class T> class future : public __basic_future<T> {
public:
  future() noexcept;
  future(future &&) noexcept;
  ~future();
};
} // namespace std

struct Item {
  Item() noexcept;
  Item(Item &&) noexcept;
  ~Item();
  int size() const;
};

void take_optional(std::optional<Item>);
void take_lock(std::unique_lock<std::mutex>);
void take_thread(std::thread);
void take_future(std::future<int>);

// A moved-from std::optional holds a value if it held one before the move, but
// that value is moved-from.
int optional_value() {
  std::optional<Item> o;
  take_optional(std::move(o));
  if (o.has_value())
    return 0;
  if (o)
    return (*o).size();
  // CHECK-MESSAGES: :[[@LINE-1]]:14: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-6]]:17: note: object moved from here
  return 0;
}

void restore_optional() {
  std::optional<Item> o;
  take_optional(std::move(o));
  o.emplace();
  (*o).size();
}

// So does comparing it with std::nullopt. C++20 rewrites `std::nullopt == o`
// as a call of the operator for `o == std::nullopt`.
void optional_compared_with_nullopt() {
  std::optional<Item> o;
  take_optional(std::move(o));
  if (o == std::nullopt || std::nullopt != o)
    return;
#if __cplusplus >= 202002L
  if (std::nullopt == o)
    return;
#endif
}

// The standard containers other than the maps and sets with unique keys always
// insert. insert_or_assign assigns the mapped value if it does not insert it.
void standard_containers(std::vector<Item> &v, std::map<int, Item> &m) {
  Item a, b, c;
  v.insert(v.end(), std::move(a));
  int n = a.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:21: note: object moved from here
  m.try_emplace(0, std::move(b));
  n = b.size();
  m.insert_or_assign(0, std::move(c));
  n = c.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:25: note: object moved from here
}

void direct_move_into_map_or_set(std::map<int, Item> &m, std::set<Item> &s,
                                 std::multimap<Item, int> &multi) {
  Item a, b, c, d;
  m.emplace(0, std::move(a));
  a.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:16: note: object moved from here

  if (!s.insert(std::move(b)).second)
    b.size();

  m.emplace(0, static_cast<Item &&>(c));
  c.size();

  multi.emplace(std::move(d), 1);
  d.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:17: note: object moved from here
}

// Only an element of the type of the argument moves from it. A view only
// borrows the string that it is constructed from.
void emplace_view_or_string() {
  std::string s, t;
  std::optional<std::string_view> view;
  view.emplace(std::move(s));
  int n = s.size();
  std::optional<std::string> copy;
  copy.emplace(std::move(t));
  n = t.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:7: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:16: note: object moved from here
}

void lock_and_thread() {
  std::unique_lock<std::mutex> l;
  take_lock(std::move(l));
  if (l.owns_lock())
    return;
  if (l.mutex())
    return;
  std::thread t;
  take_thread(std::move(t));
  if (t.joinable())
    return;
  std::future<int> f;
  take_future(std::move(f));
  if (f.valid())
    return;
}

// Only the standard specifies the state of its types after a move.
namespace other {
template <class T> class optional {
public:
  optional() noexcept;
  optional(optional &&) noexcept;
  ~optional();
  bool has_value() const noexcept;
};
} // namespace other
void take_other_optional(other::optional<Item>);

void other_optional() {
  other::optional<Item> o;
  take_other_optional(std::move(o));
  if (o.has_value())
    return;
  // CHECK-MESSAGES: :[[@LINE-2]]:7: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:23: note: object moved from here
}

void emplace_at_ends(std::vector<std::string_view> &views,
                     std::deque<std::string> &strings) {
  std::string s, t;
  views.emplace_back(std::move(s));
  s.size();
  strings.emplace_front(std::move(t));
  t.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:25: note: object moved from here
}

struct Rec {
  Rec(std::string s, int n);
  std::string s;
  int n;
};

int emplace_result_cannot_restore_argument(std::vector<Rec> &v,
                                          std::string &name) {
  Rec &r = v.emplace_back(std::move(name), 1);
  r.n = 2;
  return name.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:10: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-4]]:27: note: object moved from here
}

struct NoValueType {
  void emplace_back(Item &&);
};

void emplace_without_value_type(NoValueType &v) {
  Item s;
  v.emplace_back(std::move(s));
  s.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:18: note: object moved from here
}

void observe(const std::variant<int, std::string> &);
void inspect_variant_state() {
  std::variant<int, std::string> v;
  auto w = std::move(v);
  v.index();
  v.valueless_by_exception();
  observe(v);
  // CHECK-MESSAGES: :[[@LINE-1]]:11: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-5]]:12: note: object moved from here
}

struct MyCache {
  using mapped_type = Item;
  bool insert_or_assign(int, Item &&);
};

void insert_into_custom_container(MyCache &c) {
  Item s;
  c.insert_or_assign(0, std::move(s));
  s.size();
}

void consume(std::string &&);
void append_reference_does_not_restore() {
  std::string a;
  std::string &r = a.append("x");
  consume(std::move(a));
  a.size();
  // CHECK-MESSAGES: :[[@LINE-1]]:3: warning: use of a moved-from object [cir-use-after-move]
  // CHECK-MESSAGES: :[[@LINE-3]]:11: note: object moved from here
}
