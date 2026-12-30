// RUN: %clang_analyze_cc1 -std=c++17 -verify %s \
// RUN:   -analyzer-checker=core,alpha.core.StackAddressAsyncEscape

namespace std {
enum class launch { async = 1, deferred = 2 };

template <class R> class future {
public:
  future() noexcept;
  future(future &&) noexcept;
  future(const future &) = delete;
  future &operator=(future &&) noexcept;
  ~future();
  R get();
  void wait() const;
};

template <class F, class... Args>
auto async(F &&f, Args &&...args) -> future<decltype(f(args...))> {
  return {};
}
template <class F, class... Args>
auto async(launch, F &&f, Args &&...args) -> future<decltype(f(args...))> {
  return {};
}

template <class T> T &&move(T &t) noexcept { return static_cast<T &&>(t); }
} // namespace std

void use(int);

std::future<void> returnNamedFuture() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); }); // expected-note{{Asynchronously-executed task is started here}}
  return t; // expected-warning{{Address of stack memory associated with local variable 'n' is captured by an asynchronously-executed task that may still be running after returning to the caller}}
}

std::future<void> returnTemporaryFuture() {
  int n = 10;
  return std::async([&n] { use(n); }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> returnDeferred() {
  int n = 10;
  return std::async(std::launch::deferred, [&] { use(n); }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> returnPointerCapture() {
  int n = 10;
  int *p = &n;
  return std::async([p] { use(*p); }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> returnPointerArgument() {
  int n = 10;
  return std::async([](int *p) { use(*p); }, &n); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<int> returnParameterCapture(int n) {
  return std::async([&n] { return n; }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

void assignToOutParam(std::future<void> &out) {
  int n = 10;
  out = std::async([&n] { use(n); }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> GlobalFuture;
void assignToGlobal() {
  int n = 10;
  GlobalFuture = std::async([&n] { use(n); }); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> returnMovedFuture() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); }); // expected-note{{task is started here}}
  std::future<void> u = std::move(t);
  return u; // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}}
}

std::future<void> makeTask(int &n) { return std::async([&n] { use(n); }); } // expected-note{{task is started here}}
std::future<void> callerOwnsCapture() {
  int n = 10;
  return makeTask(n); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}}
}

std::future<void> twoCaptures() {
  int a = 1, b = 2;
  return std::async([&] { use(a + b); }); // expected-warning{{local variable 'a' is captured by an asynchronously-executed task}} expected-note 2 {{task is started here}}
                                          // expected-warning@-1{{local variable 'b' is captured by an asynchronously-executed task}}
}

std::future<void> noteOnlyOnEscapingTask() {
  int n = 10;
  std::future<void> a = std::async([&n] { use(n); });
  a.wait();
  std::future<void> b = std::async([&n] { use(n); }); // expected-note{{task is started here}}
  return b; // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}}
}

std::future<void> returnConditional(bool b) {
  int n = 10;
  return b ? std::async([&n] { use(n); }) : std::future<void>(); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> returnConditionalVariable(bool b) {
  int n = 10;
  std::future<void> f = b ? std::async([&n] { use(n); }) : std::future<void>(); // expected-note{{task is started here}}
  return f; // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}}
}

void assignConditionalToOutParam(bool b, std::future<void> &out) {
  int n = 10;
  out = b ? std::async([&n] { use(n); }) : std::future<void>(); // expected-warning{{local variable 'n' is captured by an asynchronously-executed task}} expected-note{{task is started here}}
}

std::future<void> makeConditionalTask(bool b, int &n) {
  return b ? std::async([&n] { use(n); }) : std::future<void>();
}
std::future<void> callerOwnsConditionalCapture() {
  int n = 10;
  // FIXME: The value of the inlined call is Unknown here, so the future is lost.
  return makeConditionalTask(true, n); // no-warning
}

void getBeforeReturn() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); });
  t.get();
} // no-warning

std::future<void> waitBeforeReturn() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); });
  t.wait();
  return t;
} // no-warning

std::future<void> getThenReturn() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); });
  t.get();
  return t;
} // no-warning

void localFuture() {
  int n = 10;
  std::future<void> t = std::async([&n] { use(n); });
} // no-warning

void discardedFuture() {
  int n = 10;
  std::async([&n] { use(n); });
} // no-warning

void outParamWaited(std::future<void> &out) {
  int n = 10;
  out = std::async([&n] { use(n); });
  out.wait();
} // no-warning

void outParamReassigned(std::future<void> &out) {
  int n = 10;
  out = std::async([&n] { use(n); });
  out = std::future<void>();
} // no-warning

std::future<void> conditionalWaited(bool b) {
  int n = 10;
  std::future<void> f = b ? std::async([&n] { use(n); }) : std::future<void>();
  f.wait();
  return f;
} // no-warning

void conditionalLocal(bool b) {
  int n = 10;
  std::future<void> f = b ? std::async([&n] { use(n); }) : std::future<void>();
} // no-warning

std::future<void> captureByValue() {
  int n = 10;
  return std::async([n] { use(n); });
} // no-warning

int GlobalInt;
std::future<void> captureGlobal() {
  static int s = 0;
  return std::async([&] { use(GlobalInt + s); });
} // no-warning

std::future<void> captureCallerVariable(int &n) {
  return std::async([&n] { use(n); });
} // no-warning
