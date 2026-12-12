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

// =============================================================================
// Coroutine Task<T> whose promise captures returned views/pointers
// =============================================================================
template <typename T> struct Task {
  struct promise_type {
    Task get_return_object();
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    void return_value(T v [[clang::lifetime_capture_by_this]]);
  };
  bool await_ready() noexcept;
  void await_suspend(std::coroutine_handle<>) noexcept;
  T await_resume() noexcept;
};

struct [[gsl::Pointer]] NonTrivialView {
  NonTrivialView() = default;
  NonTrivialView(const std::string &s [[clang::lifetimebound]]);
  NonTrivialView(NonTrivialView &&) noexcept;
  NonTrivialView &operator=(NonTrivialView &&) noexcept;
  ~NonTrivialView();
};

Task<int> consume_view(std::string_view sv) { co_return 0; }

// Returning views/pointers to locals, by-value parameters, or temporaries.
Task<std::string_view> return_local_str() {
  std::string local;
  co_return local; // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                   // expected-note {{returned here}}
}

Task<std::string_view> return_local_view_alias() {
  std::string local;
  std::string_view sv = local; // expected-warning {{stack memory associated with local variable 'local' is returned}}
  co_return sv;                // expected-note {{local variable 'sv' aliases the storage of local variable 'local'}} \
                               // expected-note {{returned here}}
}

Task<std::string_view> return_byval_str(std::string param) {
  co_return param; // expected-warning {{stack memory associated with parameter 'param' is returned}} \
                   // expected-note {{returned here}}
}

Task<const int *> return_local_int_ptr() {
  int local = 1;
  co_return &local; // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                    // expected-note {{returned here}}
}

Task<const int *> return_byval_int_ptr(int param) {
  co_return &param; // expected-warning {{stack memory associated with parameter 'param' is returned}} \
                    // expected-note {{returned here}}
}

Task<std::string_view> return_temp_str() {
  co_return std::string(); // expected-warning {{stack memory associated with temporary object is returned}} \
                           // expected-note {{returned here}}
}

// Non-trivial returned view wraps the promise call in ExprWithCleanups.
Task<NonTrivialView> return_nontrivial_local() {
  std::string local;
  co_return NonTrivialView(local); // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                                   // expected-note {{returned here}}
}

Task<NonTrivialView> return_nontrivial_byval(std::string param) {
  co_return NonTrivialView(param); // expected-warning {{stack memory associated with parameter 'param' is returned}} \
                                   // expected-note {{returned here}}
}

Task<std::string_view> return_inner_scope_view() {
  std::string_view sv;
  {
    std::string local;
    sv = local; // expected-warning {{local variable 'local' does not live long enough}}
  }             // expected-note {{destroyed here}}
  co_return sv; // expected-note {{later used here}}
}

Task<std::string_view>
return_branch(bool cond, const std::string &caller_ref [[clang::lifetimebound]]) {
  if (cond)
    co_return caller_ref;
  std::string local;
  co_return local; // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                   // expected-note {{returned here}}
}

void return_from_lambda() {
  auto bad = []() -> Task<std::string_view> {
    std::string local;
    co_return local; // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                     // expected-note {{returned here}}
  };
  use(bad());
}

// =============================================================================
// Safe returns and lifetimebound annotation suggestions
// =============================================================================
Task<std::string_view> return_literal_ok() { co_return "literal"; }

Task<std::string_view> return_global_ok() {
  static std::string g;
  co_return g;
}

Task<std::string_view>
return_ref_param_ok(const std::string &s [[clang::lifetimebound]]) {
  co_return s;
}

Task<const int *>
return_ptr_param_ok(const int *p [[clang::lifetimebound]]) {
  co_return p;
}

Task<std::string_view>
return_view_param_ok(std::string_view sv [[clang::lifetimebound]]) {
  co_return sv;
}

Task<std::string_view>
return_ref_param_suggest(const std::string &s) { // suggest-warning {{parameter in intra-TU function should be marked [[clang::lifetimebound]]}}
  co_return s;                                   // suggest-note {{param returned here}}
}

Task<int> co_await_local_ok(std::string param) {
  std::string local;
  int a = co_await consume_view(local);
  int b = co_await consume_view(param);
  co_return a + b;
}

struct Widget {
  std::string member;
  Task<std::string_view> return_member_ok() [[clang::lifetimebound]] {
    co_return member;
  }
  Task<std::string_view> return_member_suggest() { // suggest-warning {{implicit this in intra-TU function should be marked [[clang::lifetimebound]]}}
    co_return member;                              // suggest-note {{param returned here}}
  }
};

// =============================================================================
// Copying / unannotated / static / explicit-object promise return_value
// =============================================================================
struct CopyingTask {
  struct promise_type {
    CopyingTask get_return_object();
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    template <typename U> void return_value(U &&u);
  };
};

CopyingTask copying_local_view_ok() {
  std::string local;
  std::string_view sv = local;
  co_return sv;
}

struct StaticRetTask {
  struct promise_type {
    StaticRetTask get_return_object();
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    static void return_value(int);
  };
};

StaticRetTask static_ret_ok() { co_return 1; }

struct ExplicitThisTask {
  struct promise_type {
    ExplicitThisTask get_return_object();
    std::suspend_always initial_suspend() noexcept;
    std::suspend_always final_suspend() noexcept;
    void unhandled_exception();
    void return_value(this promise_type &self,
                      std::string_view sv [[clang::lifetime_capture_by(self)]]);
  };
};

ExplicitThisTask explicit_this_local() {
  std::string local;
  co_return local; // expected-warning {{stack memory associated with local variable 'local' is returned}} \
                   // expected-note {{returned here}}
}
