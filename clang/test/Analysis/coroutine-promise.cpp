// RUN: %clang_analyze_cc1 -std=c++20 -analyzer-checker=core,debug.ExprInspection \
// RUN:   -verify %s

// The analyzer does not model the construction of a coroutine's promise
// object: only the user-written body of the coroutine is in the CFG. The
// promise must not be treated as an uninitialized local, otherwise every read
// of a promise member (e.g. in return_value() at co_return) is reported as
// garbage.

template <typename T> void clang_analyzer_dump(T);

namespace std {
template <typename Ret, typename... Args> struct coroutine_traits {
  using promise_type = typename Ret::promise_type;
};

template <typename Promise> struct coroutine_handle {
  static coroutine_handle from_address(void *) noexcept;
};

struct suspend_never {
  bool await_ready() noexcept { return true; }
  template <typename P> void await_suspend(coroutine_handle<P>) noexcept {}
  void await_resume() noexcept {}
};
} // namespace std

struct Task {
  struct promise_type {
    int *slot = nullptr;

    Task get_return_object() { return {}; }
    std::suspend_never initial_suspend() { return {}; }
    std::suspend_never final_suspend() noexcept { return {}; }
    void unhandled_exception() {}

    void return_value(int v) {
      if (slot == nullptr) // no-warning
        return;
      *slot = v;
    }

    std::suspend_never await_transform(int v) {
      if (slot != nullptr) // no-warning
        *slot = v;
      return {};
    }
  };
};

// Analyzed as a top-level function.
Task coreturn(int v) { co_return v; }

Task coawait(int v) {
  co_await v;
  co_return v;
}

// Analyzed after being inlined into its caller.
Task inlined(int v) { co_return v; }
void callInlined() { inlined(1); }

// The promise contents are unknown when the body begins, so they are
// symbolic rather than garbage.
struct Probe {
  struct promise_type {
    int value = 0;

    Probe get_return_object() { return {}; }
    std::suspend_never initial_suspend() { return {}; }
    std::suspend_never final_suspend() noexcept { return {}; }
    void unhandled_exception() {}

    void return_void() {
      clang_analyzer_dump(value); // expected-warning-re{{reg_${{[0-9]+}}<int __promise.value>}}
    }
  };
};

Probe probe() { co_return; }
