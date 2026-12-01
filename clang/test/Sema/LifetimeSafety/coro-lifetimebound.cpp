// RUN: %clang_cc1 -std=c++23 -fsyntax-only -Wno-dangling -Wlifetime-safety -Wlifetime-safety-lifetimebound-violation -Wlifetime-safety-suggestions -verify=expected,suggest %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -Wno-dangling -Wlifetime-safety-permissive -verify=expected %s

#include "Inputs/lifetime-analysis.h"

namespace std {
template <class Ret, typename... T>
struct coroutine_traits {
  using promise_type = typename Ret::promise_type;
};

template <class Promise = void>
struct coroutine_handle {
  static coroutine_handle from_address(void *) noexcept;
  static coroutine_handle from_promise(Promise &promise);
  constexpr void *address() const noexcept;
};

template <>
struct coroutine_handle<void> {
  template <class PromiseType>
  coroutine_handle(coroutine_handle<PromiseType>) noexcept;
  static coroutine_handle from_address(void *);
  constexpr void *address() const noexcept;
};

struct suspend_always {
  bool await_ready() noexcept { return false; }
  void await_suspend(coroutine_handle<>) noexcept {}
  void await_resume() noexcept {}
};
} // namespace std

// Coroutine return type without [[gsl::Pointer]], with user-defined move
// constructor and move assignment (matching real coroutine handle types).
template <typename T>
struct [[clang::coro_return_type, clang::coro_lifetimebound]] Co {
  struct promise_type {
    Co<T> get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    void return_value(const T &t);

    template <typename U>
    auto await_transform(const Co<U> &) {
      struct awaitable {
        bool await_ready() noexcept { return false; }
        void await_suspend(std::coroutine_handle<>) noexcept {}
        U await_resume() noexcept { return {}; }
      };
      return awaitable{};
    }
  };

  Co() = default;
  Co(const Co &other) {}
  Co(Co &&other) noexcept {}
  Co &operator=(const Co &other) { return *this; }
  Co &operator=(Co &&other) noexcept { return *this; }
  ~Co() {}
};

// Coroutine return type also marked [[gsl::Pointer]] for STL container
// capture-by inference (e.g. std::vector::push_back).
template <typename T>
struct [[clang::coro_return_type, clang::coro_lifetimebound, gsl::Pointer]]
Step {
  struct promise_type {
    Step<T> get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    void return_value(const T &t);
  };
  Step() = default;
  Step(Step &&other) noexcept {}
  Step &operator=(Step &&other) noexcept { return *this; }
};

Co<int> ref_coro(const int &b) { co_return b; }
Co<int> ptr_coro(const int *p) { co_return *p; }
Co<int> rref_coro(int &&r) { co_return r; }
Co<int> view_coro(std::string_view sv) { co_return sv.size(); }
Co<int> val_int_coro(int v) { co_return v; }
Co<int> val_str_coro(std::string s) { co_return 0; }
Step<int> step_ref_coro(const int &b) { co_return b; }
Step<int> step_val_coro(std::string s) { co_return 0; }

void consume(Co<int> &);
void consume(std::vector<Step<int>> &);

// =============================================================================
// 1. Reference, pointer, rvalue-ref, and view parameters across scopes
// =============================================================================
void inner_scope_ref_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                             // expected-note {{result of call to 'ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}}
  }                          // expected-note {{destroyed here}}
  consume(saved);            // expected-note {{later used here}}
}

void inner_scope_ptr_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = ptr_coro(&local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{result of call to 'ptr_coro' aliases the storage of local variable 'local' because parameter 'p' is inferred as lifetimebound}}
  }                           // expected-note {{destroyed here}}
  consume(saved);             // expected-note {{later used here}}
}

void inner_scope_rref_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = rref_coro(std::move(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                         // expected-note {{result of call to 'move<int &>' aliases the storage of local variable 'local' because parameter 't' is inferred as lifetimebound}} \
                                         // expected-note {{result of call to 'rref_coro' aliases the storage of local variable 'local' because parameter 'r' is inferred as lifetimebound}}
  }                                      // expected-note {{destroyed here}}
  consume(saved);                        // expected-note {{later used here}}
}

void inner_scope_view_escapes() {
  Co<int> saved;
  {
    std::string local;
    saved = view_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{result of call to 'view_coro' aliases the storage of local variable 'local' because parameter 'sv' is inferred as lifetimebound}}
  }                           // expected-note {{destroyed here}}
  consume(saved);             // expected-note {{later used here}}
}

void temporary_arg_used_later() {
  auto c = ref_coro(1); // expected-warning {{temporary object does not live long enough}} \
                        // expected-note {{destroyed here}} \
                        // expected-note {{result of call to 'ref_coro' aliases the storage of temporary object because parameter 'b' is inferred as lifetimebound}}
  consume(c);           // expected-note {{later used here}}
}

void move_propagates_loan() {
  Co<int> outer;
  {
    int local = 1;
    Co<int> inner = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                     // expected-note {{result of call to 'ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}}
    outer = std::move(inner);        // expected-note {{result of call to 'move<Co<int> &>' aliases the storage of local variable 'local'}}
  }                                  // expected-note {{destroyed here}}
  consume(outer);                    // expected-note {{later used here}}
}

// =============================================================================
// 2. Safe by-value owning parameters and same-statement co_await
// =============================================================================
void by_value_params_safe() {
  Co<int> saved1, saved2;
  {
    int local_i = 1;
    std::string local_s;
    saved1 = val_int_coro(local_i);
    saved2 = val_str_coro(local_s);
  }
  consume(saved1);
  consume(saved2);
}

Co<int> same_statement_co_await_safe(const int &param) {
  int a = 1;
  int r1 = co_await ref_coro(1);
  int r2 = co_await ref_coro(a);
  int r3 = co_await [a](const int &y) -> Co<int> { co_return a + y; }(1);
  co_return r1 + r2 + r3 + param;
}

Co<int> stored_temporary_awaited_later() {
  auto c = ref_coro(1); // expected-warning {{temporary object does not live long enough}} \
                        // expected-note {{destroyed here}} \
                        // expected-note {{result of call to 'ref_coro' aliases the storage of temporary object because parameter 'b' is inferred as lifetimebound}}
  co_return co_await c; // expected-note {{later used here}}
}

// =============================================================================
// 3. Return stack address through wrapper functions
// =============================================================================
[[clang::coro_wrapper]] Co<int> return_param_ref(int b) {
  return ref_coro(b); // expected-warning {{stack memory associated with parameter 'b' is returned}} \
                      // expected-note {{result of call to 'ref_coro' aliases the storage of parameter 'b' because parameter 'b' is inferred as lifetimebound}} \
                      // expected-note {{returned here}}
}

[[clang::coro_wrapper]] Co<int> safe_forwarding(const int &b) {
  return ref_coro(b);
}

[[clang::coro_wrapper]] Co<int> return_via_wrapper(int b) {
  return safe_forwarding(b); // expected-warning {{stack memory associated with parameter 'b' is returned}} \
                             // expected-note {{result of call to 'safe_forwarding' aliases the storage of parameter 'b' because parameter 'b' is inferred as lifetimebound}} \
                             // expected-note {{returned here}}
}

[[clang::coro_wrapper]] Co<int> return_by_value_safe(int b) {
  return val_int_coro(b);
}

// =============================================================================
// 4. Member coroutines (implicit and explicit 'this') and lambdas
// =============================================================================
struct Owner {
  int x = 0;
  Co<int> member(const int &a) { co_return x + a; }
  Co<int> explicit_this(this Owner &self, const int &a) {
    co_return self.x + a;
  }
};

void member_receiver_escapes(const int &a) {
  Co<int> saved;
  {
    Owner o;
    saved = o.member(a); // expected-warning {{local variable 'o' does not live long enough}} \
                         // expected-note {{result of call to 'member' aliases the storage of local variable 'o' because the implicit object parameter is inferred as lifetimebound}}
  }                      // expected-note {{destroyed here}}
  consume(saved);        // expected-note {{later used here}}
}

void member_temp_receiver(const int &a) {
  auto c = Owner{}.member(a); // expected-warning {{temporary object does not live long enough}} \
                              // expected-note {{destroyed here}} \
                              // expected-note {{result of call to 'member' aliases the storage of temporary object because the implicit object parameter is inferred as lifetimebound}}
  consume(c);                 // expected-note {{later used here}}
}

void explicit_this_receiver_escapes(const int &a) {
  Co<int> saved;
  {
    Owner o;
    saved = o.explicit_this(a); // expected-warning {{local variable 'o' does not live long enough}} \
                                // expected-note {{result of call to 'explicit_this' aliases the storage of local variable 'o' because parameter 'self' is inferred as lifetimebound}}
  }                             // expected-note {{destroyed here}}
  consume(saved);               // expected-note {{later used here}}
}

void lambda_captures() {
  int a = 1;
  // Capturing temporary lambda dies at semicolon.
  auto bad_lam = [a]() -> Co<int> { co_return a; }(); // expected-warning {{temporary object does not live long enough}} \
                                                      // expected-note {{destroyed here}} \
                                                      // expected-note {{result of call to 'operator()' aliases the storage of temporary object because the implicit object parameter is inferred as lifetimebound}}
  consume(bad_lam);                                   // expected-note {{later used here}}

  // Captureless temporary lambda does not bind 'this'.
  auto ok_lam = []() -> Co<int> { co_return 1; }();
  consume(ok_lam);

  // Named captureless lambda does not bind 'this' even when it goes out of
  // scope before the returned coroutine handle is consumed.
  Co<int> from_named_captureless;
  {
    auto named_ok = []() -> Co<int> { co_return 1; };
    from_named_captureless = named_ok();
  }
  consume(from_named_captureless);

  // Named capturing lambda escaping its scope warns.
  Co<int> from_named_capturing;
  {
    auto named_bad = [a]() -> Co<int> { co_return a; };
    from_named_capturing = named_bad(); // expected-warning {{local variable 'named_bad' does not live long enough}} \
                                        // expected-note {{result of call to 'operator()' aliases the storage of local variable 'named_bad' because the implicit object parameter is inferred as lifetimebound}}
  }                                     // expected-note {{destroyed here}}
  consume(from_named_capturing);        // expected-note {{later used here}}

  // Captureless lambda with a dangling reference parameter still warns.
  auto bad_param = [](const int &y) -> Co<int> { co_return y; }(1); // expected-warning {{temporary object does not live long enough}} \
                                                                    // expected-note {{destroyed here}} \
                                                                    // expected-note {{result of call to 'operator()' aliases the storage of temporary object because parameter 'y' is inferred as lifetimebound}}
  consume(bad_param);                                               // expected-note {{later used here}}
}

// =============================================================================
// 4b. Default arguments, handle copy assignment, chaining by value, templates
// =============================================================================
Co<int> default_arg_coro(const int &x = 1) { co_return x; }

void default_arg_temp() {
  auto c = default_arg_coro(); // expected-warning {{temporary object does not live long enough}} \
                               // expected-note {{destroyed here}} \
                               // expected-note {{result of call to 'default_arg_coro' aliases the storage of temporary object because parameter 'x' is inferred as lifetimebound}}
  consume(c);                  // expected-note {{later used here}}
}

void copy_assign_handle() {
  Co<int> saved;
  {
    int local = 1;
    auto c = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{result of call to 'ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}}
    saved = c;                // expected-note {{local variable 'c' aliases the storage of local variable 'local'}}
  }                           // expected-note {{destroyed here}}
  consume(saved);             // expected-note {{later used here}}
}

Co<int> chain_by_value(Co<int> inner) { co_return co_await inner; }

void chain_by_value_escapes() {
  Co<int> outer;
  {
    int local = 1;
    outer = chain_by_value(ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                             // expected-note {{result of call to 'ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}} \
                                             // expected-note {{result of call to 'chain_by_value' aliases the storage of local variable 'local' because parameter 'inner' is inferred as lifetimebound}}
  }                                          // expected-note {{destroyed here}}
  consume(outer);                            // expected-note {{later used here}}
}

template <typename T>
Co<int> template_coro(const T &x) {
  co_return 0;
}

void template_coro_escapes() {
  Co<int> saved;
  {
    std::string local;
    saved = template_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                  // expected-note {{result of call to 'template_coro<std::basic_string<char>>' aliases the storage of local variable 'local' because parameter 'x' is inferred as lifetimebound}}
  }                               // expected-note {{destroyed here}}
  consume(saved);                 // expected-note {{later used here}}
}

// =============================================================================
// 5. Containers (STL vector + custom lifetime_capture_by_this)
// =============================================================================
void loop_local_into_vector() {
  std::vector<Step<int>> steps;
  for (int i = 0; i < 3; ++i) {
    int local = i;
    steps.push_back(step_ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                           // expected-note {{result of call to 'step_ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}} \
                                           // expected-note {{later used here}}
  }                                        // expected-note {{destroyed here}}
  consume(steps);
}

void loop_by_value_into_vector_safe() {
  std::vector<Step<int>> steps;
  for (int i = 0; i < 3; ++i) {
    std::string local;
    steps.push_back(step_val_coro(local));
  }
  consume(steps);
}

struct CoGroup {
  void Add(Co<int> &&c [[clang::lifetime_capture_by_this]]);
};
void consume(CoGroup &);

void custom_container_capture(const int &outer) {
  CoGroup g_safe;
  g_safe.Add(ref_coro(outer));
  consume(g_safe);

  CoGroup g_bad;
  {
    int local = 1;
    g_bad.Add(ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                // expected-note {{result of call to 'ref_coro' aliases the storage of local variable 'local' because parameter 'b' is inferred as lifetimebound}}
  }                             // expected-note {{destroyed here}}
  consume(g_bad);               // expected-note {{later used here}}
}

// =============================================================================
// 6. Opt-out [[clang::coro_disable_lifetimebound]] and missing coro_return_type
// =============================================================================
[[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
Co<int> disabled_wrapper(const int &x) {
  return val_int_coro(x);
}

// A coro_disable_lifetimebound wrapper that actually returns a reference-bound
// coroutine still receives a [[clang::lifetimebound]] suggestion.
[[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
Co<int> disabled_forwarding_wrapper(const int &x) { // suggest-warning {{parameter in intra-TU function should be marked [[clang::lifetimebound]]}}
  return ref_coro(x);                               // suggest-note {{param returned here}}
}

struct DisabledOwner {
  [[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
  Co<int> member(const int &x) {
    return val_int_coro(x);
  }
};

void disable_lifetimebound_safe() {
  Co<int> saved1, saved2;
  {
    int local = 1;
    DisabledOwner o;
    saved1 = disabled_wrapper(local);
    saved2 = o.member(local);
  }
  consume(saved1);
  consume(saved2);
}

template <typename T>
struct [[clang::coro_lifetimebound]] CoNoCRT {
  struct promise_type {
    CoNoCRT<T> get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    void return_value(const T &t);
  };
};

CoNoCRT<int> no_crt_coro(const int &x) { co_return x; }
void consume(CoNoCRT<int> &);

void no_coro_return_type_no_warning() {
  CoNoCRT<int> saved;
  {
    int local = 1;
    saved = no_crt_coro(local);
  }
  consume(saved);
}
