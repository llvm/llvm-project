// RUN: %check_clang_tidy -std=c++20-or-later %s performance-unnecessary-const-ref-param %t -- \
// RUN:   -config="{CheckOptions: {performance-unnecessary-const-ref-param.ValueTypes: '^::View$;Id$'}}"

namespace std {
template <typename Ret, typename... Args> struct coroutine_traits {
  using promise_type = typename Ret::promise_type;
};
template <typename Promise = void> struct coroutine_handle {
  static coroutine_handle from_address(void *) noexcept;
  static coroutine_handle from_promise(Promise &);
  void *address() const noexcept;
};
template <> struct coroutine_handle<void> {
  template <typename Promise>
  coroutine_handle(coroutine_handle<Promise>) noexcept;
  static coroutine_handle from_address(void *) noexcept;
  void *address() const noexcept;
};
struct suspend_always {
  bool await_ready() const noexcept { return false; }
  void await_suspend(coroutine_handle<>) const noexcept {}
  void await_resume() const noexcept {}
};
} // namespace std

struct Task {
  struct promise_type {
    Task get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    void return_void() {}
    void unhandled_exception() {}
  };
};

struct View {
  const char *Data;
  unsigned long Size;
};

// A coroutine copies a value parameter into its frame, where a reference
// parameter could dangle.
Task positiveCoroutine(const View &V) { co_return; }
// CHECK-MESSAGES: :[[@LINE-1]]:36: warning: the parameter 'V' of type 'View' is cheap to copy; consider passing it by value instead of by const reference [performance-unnecessary-const-ref-param]
// CHECK-FIXES: Task positiveCoroutine(View V) { co_return; }

void positiveAbbreviated(const View &V, const auto &Value) {}
// CHECK-MESSAGES: :[[@LINE-1]]:38: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveAbbreviated(View V, const auto &Value) {}

auto positiveDeducedReturn(const View &V) { return V.Size; }
// CHECK-MESSAGES: :[[@LINE-1]]:40: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: auto positiveDeducedReturn(View V) { return V.Size; }

void positiveGenericLambda() {
  auto L = [](const View &V, auto Value) {};
  // CHECK-MESSAGES: :[[@LINE-1]]:27: warning: the parameter 'V' of type 'View'
  // CHECK-FIXES: auto L = [](View V, auto Value) {};
  L(View(), 1);
}

// A defaulted comparison has to take a const reference or a value; it is left
// alone, like the other defaulted functions.
struct CopyableId {
  bool operator==(const CopyableId &Other) const = default;
  int Value;
};

template <typename T>
concept HasSize = requires(const T &Value) { Value.Size; };
template <typename T>
void positiveConstrained(const View &V, T Value) requires HasSize<T> {}
// CHECK-MESSAGES: :[[@LINE-1]]:38: warning: the parameter 'V' of type 'View'
// CHECK-FIXES: void positiveConstrained(View V, T Value) requires HasSize<T> {}
