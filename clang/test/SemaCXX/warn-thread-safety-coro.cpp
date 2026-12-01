// RUN: %clang_cc1 -fsyntax-only -std=c++20 -Wno-c++23-lambda-attributes -Wthread-safety -Wthread-safety-pointer -verify %s
// RUN: %clang_cc1 -fsyntax-only -std=c++20 -Wno-c++23-lambda-attributes -Wthread-safety -Wthread-safety-pointer -Wthread-safety-beta -verify %s
// RUN: %clang_cc1 -fsyntax-only -std=c++23 -Wthread-safety -Wthread-safety-pointer -verify %s

#include "Inputs/std-coroutine.h"

#define CAPABILITY(x) __attribute__((capability(x)))
#define SCOPED_CAPABILITY __attribute__((scoped_lockable))
#define GUARDED_BY(x) __attribute__((guarded_by(x)))
#define PT_GUARDED_BY(x) __attribute__((pt_guarded_by(x)))
#define REQUIRES(...) __attribute__((requires_capability(__VA_ARGS__)))
#define REQUIRES_SHARED(...) \
  __attribute__((requires_shared_capability(__VA_ARGS__)))
#define ACQUIRE(...) __attribute__((acquire_capability(__VA_ARGS__)))
#define RELEASE(...) __attribute__((release_capability(__VA_ARGS__)))
#define EXCLUDES(...) __attribute__((locks_excluded(__VA_ARGS__)))
#define CORO_PRESERVE_CAPABILITIES [[clang::coro_preserve_capabilities]]
#define CORO_WRAPPER [[clang::coro_wrapper]]

class CAPABILITY("mutex") Mutex {
 public:
  void Lock() ACQUIRE() {}
  void Unlock() RELEASE() {}
};

class CAPABILITY("context") ExecutionContext {};

class SCOPED_CAPABILITY ScopedContextGuard {
 public:
  explicit ScopedContextGuard(const ExecutionContext& c) ACQUIRE(c) {}
  ~ScopedContextGuard() RELEASE() {}
};

struct Data {};

template <typename T>
struct Awaitable {
  bool await_ready() const noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) const noexcept {}
  T await_resume() const noexcept { return {}; }
};

template <typename T>
struct [[clang::coro_return_type, clang::coro_deferred_capabilities]] Task {
  struct promise_type {
    Task get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    void return_value(T) {}
    void unhandled_exception() {}
    // Verify await_transform preserves direct-await recognition.
    template <typename A>
    A&& await_transform(A&& a) noexcept {
      return static_cast<A&&>(a);
    }
  };
  Task() = default;
  Task(Task&&) = default;
  Task& operator=(Task&&) = default;
  Task(const Task&) = delete;
  Awaitable<T> operator co_await() && noexcept { return {}; }
#if __cplusplus >= 202302L
  template <typename Self>
  Awaitable<T> FluentWrap(CORO_PRESERVE_CAPABILITIES this Self&&) noexcept {
    return {};
  }
#endif
};

// [[clang::coro_return_type]] without [[clang::coro_deferred_capabilities]]:
// left untouched by the direct-await rule for backward compatibility.
template <typename T>
struct [[clang::coro_return_type]] PlainTask : Awaitable<T> {
  struct promise_type {
    PlainTask get_return_object() { return {}; }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    void return_value(T) {}
    void unhandled_exception() {}
  };
};

struct Executor {};

// Cross-executor dispatch: NO annotation needed; caller capabilities are
// stripped automatically because the Task is not directly awaited.
template <typename T>
Awaitable<T> ScheduleOn(Executor* exec, Task<T> task);

// Same-context combinators opt in with [[clang::coro_preserve_capabilities]].
template <typename A>
Awaitable<int> Wrap(CORO_PRESERVE_CAPABILITIES A&& task);

template <typename T>
Task<T> WrapTask(CORO_PRESERVE_CAPABILITIES Task<T> task);

template <typename... Ts>
Awaitable<int> WhenAll(CORO_PRESERVE_CAPABILITIES Ts&&... tasks);

// Selective annotation: only parameter 0 preserves caller capabilities.
Awaitable<int> Mixed(CORO_PRESERVE_CAPABILITIES Task<int> preserved,
                     Task<int> unannotated);

// Redeclaration inheritance (InheritableParamAttr).
Awaitable<int> WrapRedecl(CORO_PRESERVE_CAPABILITIES Task<int> task);
Awaitable<int> WrapRedecl(Task<int> task);

// GNU spelling.
Awaitable<int> WrapGnu(
    __attribute__((coro_preserve_capabilities)) Task<int> task);

// Combinator class constructor + member + operator + non-member operator.
struct WrapCtor : Awaitable<int> {
  explicit WrapCtor(CORO_PRESERVE_CAPABILITIES Task<int> task);
};

struct UnannotatedCtor : Awaitable<int> {
  explicit UnannotatedCtor(Task<int> task);
};

struct CombinatorObj {
  Awaitable<int> Run(CORO_PRESERVE_CAPABILITIES Task<int> task);
  Awaitable<int> operator()(CORO_PRESERVE_CAPABILITIES Task<int> task);
};

Awaitable<int> operator|(CombinatorObj&,
                         CORO_PRESERVE_CAPABILITIES Task<int> task);

#if __cplusplus >= 202302L
struct DeducingThisCombinator {
  template <typename Self>
  Awaitable<int> Run(this Self&&, CORO_PRESERVE_CAPABILITIES Task<int> task);
  template <typename Self>
  Awaitable<int> operator()(this Self&&,
                            CORO_PRESERVE_CAPABILITIES Task<int> task);
};

struct StaticOpCombinator {
  static Awaitable<int> operator()(CORO_PRESERVE_CAPABILITIES Task<int> task);
};
#endif

// Invalid attribute targets.
[[clang::coro_deferred_capabilities]] void BadDeferredFunc();  // expected-warning {{'clang::coro_deferred_capabilities' attribute only applies to classes}}
[[clang::coro_preserve_capabilities]] void BadFunc();  // expected-warning {{'clang::coro_preserve_capabilities' attribute only applies to parameters}}
struct BadStruct {
  [[clang::coro_preserve_capabilities]] int field;  // expected-warning {{'clang::coro_preserve_capabilities' attribute only applies to parameters}}
};

struct TaskVec {
  void push_back(Task<int>);
};

void UnannotatedHelper(Task<int>);

// Free helpers.
template <typename T>
Task<int> ByVal(T);
template <typename T>
Task<int> ByRef(const T&);
template <typename T>
Task<int> ByMutRef(T&);
template <typename T>
Task<int> ByPtr(const T*);
Task<int> NoArgs();

int global_guarded __attribute__((guarded_var)) = 0;

struct Helper {
  Task<int> Coro();
};

struct Functor {
  Mutex* mu;
  Task<int> operator()() REQUIRES(mu);
};

struct PlainFunctor {
  Task<int> operator()();
};

class Worker {
  Mutex mu_;
  ExecutionContext ctx_;
  Data data_ GUARDED_BY(mu_);
  Data ctx_data_ GUARDED_BY(ctx_);
  int count_ GUARDED_BY(mu_) = 0;
  int* guarded_ptr_ GUARDED_BY(mu_) = nullptr;
  int* pt_guarded_ptr_ PT_GUARDED_BY(mu_) = nullptr;
  Helper helper_ GUARDED_BY(mu_);
  Helper* helper_ptr_ GUARDED_BY(mu_) = nullptr;
  Helper* pt_helper_ptr_ PT_GUARDED_BY(mu_) = nullptr;
  PlainFunctor guarded_functor_ GUARDED_BY(mu_);

  Task<int> GuardedCoro() REQUIRES(mu_);
  Task<int> SharedCoro() REQUIRES_SHARED(mu_);
  Task<int> AcquireCoro() ACQUIRE(mu_);
  Task<int> ReleaseCoro() RELEASE(mu_);
  Task<int> ExcludesCoro() EXCLUDES(mu_);
  Task<int> ContextCoro() REQUIRES(ctx_);
  PlainTask<int> PlainCoro() REQUIRES(mu_);
  Data GetData() REQUIRES(mu_);

  // [[clang::coro_wrapper]] direct return inherits the wrapper's capabilities.
  CORO_WRAPPER Task<int> ValidWrapper() REQUIRES(mu_) {
    return GuardedCoro();
  }
  CORO_WRAPPER Task<int> ValidWrapperCond(bool c) REQUIRES(mu_) {
    return c ? GuardedCoro() : ByRef(data_);
  }
  CORO_WRAPPER Task<int> BadWrapperMissingRequires() {
    return GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
  }
  CORO_WRAPPER Task<int> BadWrapperStoredLocal() REQUIRES(mu_) {
    auto t = GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    return t;
  }
  CORO_WRAPPER Awaitable<int> BadWrapperNonCoroReturn() REQUIRES(mu_) {
    return Wrap(GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
  }
  CORO_WRAPPER Task<int> RefWrapper(const Data& d) {
    return ByRef(d);
  }
  CORO_WRAPPER Task<int> NestedLambdaInsideWrapper() REQUIRES(mu_) {
    auto lam = [this] CORO_WRAPPER () -> Task<int> {
      return GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    };
    (void)lam;
    return GuardedCoro();
  }

  Task<int> TestValid(Executor* bg, bool cond) REQUIRES(mu_) {
    // Direct co_await (including await_transform, operator co_await, and ?:).
    co_await GuardedCoro();
    co_await SharedCoro();
    co_await ValidWrapper();
    co_await RefWrapper(data_);
    co_await ByRef(data_);
    co_await (cond ? GuardedCoro() : SharedCoro());
    co_await ByVal(co_await GuardedCoro());

    // Capture initializer inside a lambda is evaluated in this coroutine.
    auto lam = [x = co_await GuardedCoro()] { return x; };
    (void)lam;

    // Directly awaited same-context combinators preserve caller capabilities.
    co_await Wrap(GuardedCoro());
    co_await WrapRedecl(GuardedCoro());
    co_await WrapGnu(GuardedCoro());
    co_await Mixed(GuardedCoro(), NoArgs());
    co_await WhenAll(GuardedCoro(), SharedCoro(), ByRef(data_));
    co_await Wrap(WhenAll(GuardedCoro(), SharedCoro()));
    co_await WrapCtor(GuardedCoro());
    CombinatorObj comb;
    co_await comb.Run(GuardedCoro());
    co_await comb(GuardedCoro());
    co_await (comb | GuardedCoro());
#if __cplusplus >= 202302L
    DeducingThisCombinator dc;
    co_await dc.Run(GuardedCoro());
    co_await dc(GuardedCoro());
    StaticOpCombinator sc;
    co_await sc(GuardedCoro());
    co_await GuardedCoro().FluentWrap();
#endif

    // By-value copies of guarded members execute eagerly under caller's mu_.
    co_await ScheduleOn(bg, ByVal(data_));
    co_await ScheduleOn(bg, ByVal(count_));
    co_await ScheduleOn(bg, ByVal(global_guarded));
    co_await ScheduleOn(bg, ByVal(GetData()));

    // Dynamic vector fan-out of free by-value helpers works cleanly.
    TaskVec vec;
    vec.push_back(ByVal(data_));

    // Plain unguarded local passed by reference/pointer is OK.
    Data local;
    co_await ScheduleOn(bg, ByRef(local));
    co_await ScheduleOn(bg, ByPtr(&local));

    // Pointer itself is GUARDED_BY(mu_) (copied eagerly), pointee unguarded.
    co_await ScheduleOn(bg, ByPtr(guarded_ptr_));
    co_await ScheduleOn(bg, helper_ptr_->Coro());

    // EXCLUDES(mu_) succeeds under empty capability set.
    co_await ScheduleOn(bg, ExcludesCoro());

    // [[clang::coro_return_type]] without [[clang::coro_deferred_capabilities]]
    // is unaffected.
    auto plain = PlainCoro();
    co_await std::move(plain);

    // Caller's mu_ remains held after ScheduleOn.
    co_return count_;
  }

  Task<int> TestInvalidWithoutLock(Executor* bg) {
    // Eager copy of guarded member still requires caller to hold mu_.
    co_await ScheduleOn(bg, ByVal(data_));   // expected-warning {{reading variable 'data_' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByVal(count_));  // expected-warning {{reading variable 'count_' requires holding mutex 'mu_'}}
    co_await GuardedCoro();                  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_return 0;
  }

  Task<int> TestCrossExecutorAndEscapes(Executor* bg, bool cond) REQUIRES(mu_) {
    // Cross-executor dispatch (no attribute required on ScheduleOn).
    co_await ScheduleOn(bg, GuardedCoro());     // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, SharedCoro());      // expected-warning {{calling function 'SharedCoro' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ValidWrapper());    // expected-warning {{calling function 'ValidWrapper' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, RefWrapper(data_)); // expected-warning {{passing variable 'data_' by reference requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, cond ? GuardedCoro() : NoArgs()); // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}

    // Nested same-context combinator inside ScheduleOn is NOT directly awaited.
    co_await ScheduleOn(bg, WrapTask(GuardedCoro())); // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await WhenAll(GuardedCoro(),
                     ScheduleOn(bg, GuardedCoro())); // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await Mixed(GuardedCoro(), GuardedCoro());    // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await UnannotatedCtor(GuardedCoro());         // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}

    // Stored local (init, reassignment, stored combinator, vector, helper).
    auto t1 = GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await std::move(t1);

    Task<int> t2;
    t2 = GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, std::move(t2));

    auto w = Wrap(GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await std::move(w);

    auto wc = WrapCtor(GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await std::move(wc);
#if __cplusplus >= 202302L
    auto fw = GuardedCoro().FluentWrap();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_await std::move(fw);
#endif

    TaskVec vec;
    vec.push_back(GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    vec.push_back(ByRef(data_));   // expected-warning {{passing variable 'data_' by reference requires holding mutex 'mu_'}}

    UnannotatedHelper(GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    co_return count_;
  }

  Task<int> TestUnlockBeforeAwait() {
    mu_.Lock();
    auto t = GuardedCoro();  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    mu_.Unlock();
    co_return co_await std::move(t);
  }

  void TestNonCoroutineCaller(Executor* bg) REQUIRES(mu_) {
    (void)ScheduleOn(bg, GuardedCoro());  // expected-warning {{calling function 'GuardedCoro' requires holding mutex 'mu_'}}
    (void)ScheduleOn(bg, ByVal(data_));
  }

  Task<int> TestReferenceAndPointerArgs(Executor* bg) REQUIRES(mu_) {
    co_await ScheduleOn(bg, ByRef(data_));           // expected-warning {{passing variable 'data_' by reference requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByMutRef(data_));        // expected-warning {{passing variable 'data_' by reference requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByRef(count_));          // expected-warning {{passing variable 'count_' by reference requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByRef(global_guarded));  // expected-warning {{reading variable 'global_guarded' requires holding any mutex}}
    co_await ScheduleOn(bg, ByPtr(&data_));          // expected-warning {{passing pointer to variable 'data_' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByPtr(pt_guarded_ptr_)); // expected-warning {{passing pointer 'pt_guarded_ptr_' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, ByRef(*pt_guarded_ptr_)); // expected-warning {{passing the value that 'pt_guarded_ptr_' points to by reference requires holding mutex 'mu_'}}

    const Data& alias = data_;
    co_await ScheduleOn(bg, ByRef(alias));  // expected-warning {{passing variable 'data_' by reference requires holding mutex 'mu_'}}
    co_return count_;
  }

  Task<int> TestGuardedObjectAndFunctor(Executor* bg,
                                        Task<int> (*fp)() REQUIRES(mu_))
      REQUIRES(mu_) {
    co_await ScheduleOn(bg, helper_.Coro());         // expected-warning {{reading variable 'helper_' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, pt_helper_ptr_->Coro()); // expected-warning {{reading the value pointed to by 'pt_helper_ptr_' requires holding mutex 'mu_'}}
    co_await ScheduleOn(bg, guarded_functor_());     // expected-warning {{reading variable 'guarded_functor_' requires holding mutex 'mu_'}}
    Functor f{&mu_};
    co_await ScheduleOn(bg, f());                    // expected-warning {{calling function 'operator()' requires holding mutex 'f.mu'}}
    co_await ScheduleOn(bg, fp());                   // expected-warning {{calling function 'fp' requires holding mutex 'mu_'}}
    co_return count_;
  }

  Task<int> TestAcquireReleaseDoesNotMutateCaller(Executor* bg) {
    co_await ScheduleOn(bg, AcquireCoro());
    co_return count_;  // expected-warning {{reading variable 'count_' requires holding mutex 'mu_'}}
  }

  Task<int> TestReleaseCheckedAgainstEmpty(Executor* bg) REQUIRES(mu_) {
    co_await ScheduleOn(bg, ReleaseCoro());  // expected-warning {{releasing mutex 'mu_' that was not held}}
    co_return count_;
  }

  Task<int> TestScopedCustomCapability(Executor* bg) {
    ScopedContextGuard guard(ctx_);
    co_await ContextCoro();
    co_await Wrap(ContextCoro());
    co_await ScheduleOn(bg, ByVal(ctx_data_));
    co_await ScheduleOn(bg, ContextCoro());     // expected-warning {{calling function 'ContextCoro' requires holding context 'ctx_'}}
    co_await ScheduleOn(bg, ByRef(ctx_data_));  // expected-warning {{passing variable 'ctx_data_' by reference requires holding context 'ctx_'}}
    co_return 0;
  }
};
