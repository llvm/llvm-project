// RUN: %clang_cc1 -std=c++23 -fsyntax-only -Wno-dangling -Wlifetime-safety -Wlifetime-safety-lifetimebound-violation -Wlifetime-safety-suggestions -verify=expected,suggest %s
// RUN: %clang_cc1 -std=c++23 -fsyntax-only -Wno-dangling -Wlifetime-safety-permissive -verify=expected %s

#include "Inputs/lifetime-analysis.h"

namespace std {
template <class Ret, class... Args> struct coroutine_traits {
  using promise_type = typename Ret::promise_type;
};
template <class Promise = void> struct coroutine_handle {
  static coroutine_handle from_address(void *) noexcept;
};
template <> struct coroutine_handle<void> {
  template <class P> coroutine_handle(coroutine_handle<P>) noexcept;
  static coroutine_handle from_address(void *);
};
struct suspend_always {
  bool await_ready() noexcept;
  void await_suspend(coroutine_handle<>) noexcept;
  void await_resume() noexcept;
};
} // namespace std

template <class R> struct Promise {
  R get_return_object();
  std::suspend_always initial_suspend() noexcept;
  std::suspend_always final_suspend() noexcept;
  void unhandled_exception();
  void return_value(int);
};

// Not a [[gsl::Pointer]]. User-provided copy/move members and destructor, like
// real coroutine handle types, so origins must be propagated through them
// explicitly.
template <typename T>
struct [[clang::coro_return_type, clang::coro_lifetimebound]] Co {
  using promise_type = Promise<Co>;
  Co() = default;
  Co(const Co &) {}
  Co(Co &&) noexcept {}
  Co &operator=(const Co &) { return *this; }
  Co &operator=(Co &&) noexcept { return *this; }
  ~Co() {}
  bool await_ready() noexcept;
  void await_suspend(std::coroutine_handle<>) noexcept;
  T await_resume() noexcept;
};

// Also a [[gsl::Pointer]], so std::vector<Step>::push_back infers
// [[clang::lifetime_capture_by(this)]].
struct [[clang::coro_return_type, clang::coro_lifetimebound, gsl::Pointer]] Step {
  using promise_type = Promise<Step>;
};

// coro_lifetimebound without coro_return_type has no effect.
struct [[clang::coro_lifetimebound]] CoNoCRT {
  using promise_type = Promise<CoNoCRT>;
};

Co<int> ref_coro(const int &b) { co_return b; }
Co<int> ptr_coro(const int *p) { co_return *p; }
Co<int> rref_coro(int &&r) { co_return r; }
Co<int> view_coro(std::string_view sv) { co_return 0; }
Co<int> val_coro(int i, std::string s) { co_return i; }
Step step_ref_coro(const int &b) { co_return b; }
Step step_val_coro(std::string s) { co_return 0; }
CoNoCRT no_crt_coro(const int &x) { co_return x; }

// =============================================================================
// Reference, pointer, rvalue-ref and view parameters escaping their scope
// =============================================================================
void ref_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                             // expected-note {{parameter 'b' is inferred as lifetimebound}}
  }                          // expected-note {{destroyed here}}
  use(saved);                // expected-note {{later used here}}
}

void ptr_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = ptr_coro(&local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{parameter 'p' is inferred as lifetimebound}}
  }                           // expected-note {{destroyed here}}
  use(saved);                 // expected-note {{later used here}}
}

void rref_escapes() {
  Co<int> saved;
  {
    int local = 1;
    saved = rref_coro(std::move(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                         // expected-note {{parameter 't' is inferred as lifetimebound}} \
                                         // expected-note {{parameter 'r' is inferred as lifetimebound}}
  }                                      // expected-note {{destroyed here}}
  use(saved);                            // expected-note {{later used here}}
}

void view_escapes() {
  Co<int> saved;
  {
    std::string local;
    saved = view_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{parameter 'sv' is inferred as lifetimebound}}
  }                           // expected-note {{destroyed here}}
  use(saved);                 // expected-note {{later used here}}
}

void temporary_arg() {
  auto c = ref_coro(1); // expected-warning {{temporary object does not live long enough}} \
                        // expected-note {{destroyed here}} \
                        // expected-note {{parameter 'b' is inferred as lifetimebound}}
  use(c);               // expected-note {{later used here}}
}

Co<int> default_arg_coro(const int &x = 1) { co_return x; }
void default_arg_temporary() {
  auto c = default_arg_coro(); // expected-warning {{temporary object does not live long enough}} \
                               // expected-note {{destroyed here}} \
                               // expected-note {{parameter 'x' is inferred as lifetimebound}}
  use(c);                      // expected-note {{later used here}}
}

template <typename T> Co<int> template_coro(const T &x) { co_return 0; }
void template_escapes() {
  Co<int> saved;
  {
    std::string local;
    saved = template_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                  // expected-note {{parameter 'x' is inferred as lifetimebound}}
  }                               // expected-note {{destroyed here}}
  use(saved);                     // expected-note {{later used here}}
}

// =============================================================================
// Loans propagate through copies, moves and by-value handle parameters
// =============================================================================
void move_propagates() {
  Co<int> outer;
  {
    int local = 1;
    Co<int> inner = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                                     // expected-note {{parameter 'b' is inferred as lifetimebound}}
    outer = std::move(inner);        // expected-note {{result of call to 'move<Co<int> &>' aliases the storage of local variable 'local'}}
  }                                  // expected-note {{destroyed here}}
  use(outer);                        // expected-note {{later used here}}
}

void copy_propagates() {
  Co<int> saved;
  {
    int local = 1;
    auto c = ref_coro(local); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{parameter 'b' is inferred as lifetimebound}}
    saved = c;                // expected-note {{local variable 'c' aliases the storage of local variable 'local'}}
  }                           // expected-note {{destroyed here}}
  use(saved);                 // expected-note {{later used here}}
}

Co<int> chain(Co<int> inner) { co_return co_await inner; }
void chain_by_value_propagates() {
  Co<int> outer;
  {
    int local = 1;
    outer = chain(ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                    // expected-note {{parameter 'b' is inferred as lifetimebound}} \
                                    // expected-note {{parameter 'inner' is inferred as lifetimebound}}
  }                                 // expected-note {{destroyed here}}
  use(outer);                       // expected-note {{later used here}}
}

// =============================================================================
// No warning: by-value parameters and same-statement co_await
// =============================================================================
void by_value_params_safe() {
  Co<int> saved;
  {
    int i = 1;
    std::string s;
    saved = val_coro(i, s);
  }
  use(saved);
}

Co<int> same_statement_co_await_safe() {
  int a = 1;
  int r1 = co_await ref_coro(1);
  int r2 = co_await ref_coro(a);
  int r3 = co_await [a](const int &y) -> Co<int> { co_return a + y; }(1);
  co_return r1 + r2 + r3;
}

Co<int> temporary_awaited_later() {
  auto c = ref_coro(1); // expected-warning {{temporary object does not live long enough}} \
                        // expected-note {{destroyed here}} \
                        // expected-note {{parameter 'b' is inferred as lifetimebound}}
  co_return co_await c; // expected-note {{later used here}}
}

// =============================================================================
// coro_wrapper functions returning a handle to their own stack
// =============================================================================
[[clang::coro_wrapper]] Co<int> return_param_ref(int b) {
  return ref_coro(b); // expected-warning {{stack memory associated with parameter 'b' is returned}} \
                      // expected-note {{parameter 'b' is inferred as lifetimebound}} \
                      // expected-note {{returned here}}
}

// No [[clang::lifetimebound]] suggestion: coro_lifetimebound already covers 'b'.
[[clang::coro_wrapper]] Co<int> forwarding(const int &b) { return ref_coro(b); }

[[clang::coro_wrapper]] Co<int> return_via_wrapper(int b) {
  return forwarding(b); // expected-warning {{stack memory associated with parameter 'b' is returned}} \
                        // expected-note {{result of call to 'forwarding' aliases the storage of parameter 'b'}} \
                        // expected-note {{returned here}}
}

[[clang::coro_wrapper]] Co<int> return_by_value_safe(int b) {
  return val_coro(b, "");
}

// =============================================================================
// Object arguments: implicit and explicit 'this', lambdas
// =============================================================================
struct Owner {
  int x = 0;
  Co<int> member(const int &a) { co_return x + a; }
  Co<int> explicit_this(this Owner &self, const int &a) { co_return self.x + a; }
  [[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
  Co<int> disabled_member(const int &a) { return val_coro(a, ""); }
};

void member_escapes(const int &a) {
  Co<int> saved;
  {
    Owner o;
    saved = o.member(a); // expected-warning {{local variable 'o' does not live long enough}} \
                         // expected-note {{the implicit object parameter is inferred as lifetimebound}}
  }                      // expected-note {{destroyed here}}
  use(saved);            // expected-note {{later used here}}
}

void member_temporary_receiver(const int &a) {
  auto c = Owner{}.member(a); // expected-warning {{temporary object does not live long enough}} \
                              // expected-note {{destroyed here}} \
                              // expected-note {{the implicit object parameter is inferred as lifetimebound}}
  use(c);                     // expected-note {{later used here}}
}

void explicit_this_escapes(const int &a) {
  Co<int> saved;
  {
    Owner o;
    saved = o.explicit_this(a); // expected-warning {{local variable 'o' does not live long enough}} \
                                // expected-note {{parameter 'self' is inferred as lifetimebound}}
  }                             // expected-note {{destroyed here}}
  use(saved);                   // expected-note {{later used here}}
}

void lambdas() {
  int a = 1;
  // A capturing temporary lambda dies at the end of the full-expression.
  auto c1 = [a]() -> Co<int> { co_return a; }(); // expected-warning {{temporary object does not live long enough}} \
                                                 // expected-note {{destroyed here}} \
                                                 // expected-note {{the implicit object parameter is inferred as lifetimebound}}
  use(c1);                                       // expected-note {{later used here}}

  // A captureless lambda never binds 'this', temporary or named.
  auto c2 = []() -> Co<int> { co_return 1; }();
  Co<int> c3;
  {
    auto named = []() -> Co<int> { co_return 1; };
    c3 = named();
  }
  use(c2, c3);

  // A named capturing lambda escaping its scope warns.
  Co<int> c4;
  {
    auto named = [a]() -> Co<int> { co_return a; };
    c4 = named(); // expected-warning {{local variable 'named' does not live long enough}} \
                  // expected-note {{the implicit object parameter is inferred as lifetimebound}}
  }               // expected-note {{destroyed here}}
  use(c4);        // expected-note {{later used here}}

  // Captureless lambdas still track their reference parameters.
  auto c5 = [](const int &y) -> Co<int> { co_return y; }(1); // expected-warning {{temporary object does not live long enough}} \
                                                             // expected-note {{destroyed here}} \
                                                             // expected-note {{parameter 'y' is inferred as lifetimebound}}
  use(c5);                                                   // expected-note {{later used here}}
}

// =============================================================================
// Containers: std::vector (inferred capture_by) and explicit capture_by(this)
// =============================================================================
void loop_into_vector() {
  std::vector<Step> steps;
  for (int i = 0; i < 3; ++i) {
    int local = i;
    std::string by_value;
    steps.push_back(step_ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                                           // expected-note {{parameter 'b' is inferred as lifetimebound}} \
                                           // expected-note {{later used here}}
    steps.push_back(step_val_coro(by_value));
  }                                        // expected-note {{destroyed here}}
  use(steps);
}

struct CoGroup {
  void Add(Co<int> &&c [[clang::lifetime_capture_by_this]]);
};

void custom_container(const int &outer) {
  CoGroup ok;
  ok.Add(ref_coro(outer));
  use(ok);

  CoGroup bad;
  {
    int local = 1;
    bad.Add(ref_coro(local)); // expected-warning {{local variable 'local' does not live long enough}} \
                              // expected-note {{parameter 'b' is inferred as lifetimebound}}
  }                           // expected-note {{destroyed here}}
  use(bad);                   // expected-note {{later used here}}
}

// =============================================================================
// Opt-outs: coro_disable_lifetimebound and missing coro_return_type
// =============================================================================
[[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
Co<int> disabled(const int &x) { return val_coro(x, ""); }

// Opting out also re-enables the [[clang::lifetimebound]] suggestion.
[[clang::coro_wrapper, clang::coro_disable_lifetimebound]]
Co<int> disabled_forwarding(const int &x) { // suggest-warning {{parameter in intra-TU function should be marked [[clang::lifetimebound]]}}
  return ref_coro(x);                       // suggest-note {{param returned here}}
}

void opt_outs_safe() {
  Co<int> c1, c2;
  CoNoCRT c3;
  {
    int local = 1;
    Owner o;
    c1 = disabled(local);
    c2 = o.disabled_member(local);
    c3 = no_crt_coro(local);
  }
  use(c1, c2, c3);
}
