// RUN: %clang_cc1 -std=c++20 -triple=i686-pc-windows-msvc -emit-llvm -o - %s -disable-llvm-passes | FileCheck %s --check-prefix=CHECK-UNOPT
// RUN: %clang_cc1 -std=c++20 -triple=i686-pc-windows-msvc -emit-llvm -O2 -o - %s | FileCheck %s --check-prefix=CHECK-OPT
// RUN: %clang_cc1 -std=c++20 -triple=i686-pc-windows-msvc -fcxx-exceptions -fexceptions -emit-llvm -o - %s -disable-llvm-passes | FileCheck %s --check-prefix=CHECK-EH

namespace std {
template <typename R, typename... Args>
struct coroutine_traits {
  using promise_type = typename R::promise_type;
};

template <class Promise = void> struct coroutine_handle {
  coroutine_handle() = default;
  static coroutine_handle from_address(void *) noexcept;
};
template <> struct coroutine_handle<void> {
  static coroutine_handle from_address(void *) noexcept;
  coroutine_handle() = default;
  template <class PromiseType>
  coroutine_handle(coroutine_handle<PromiseType>) noexcept;
};
} // namespace std

struct suspend_never {
  bool await_ready() noexcept { return true; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  void await_resume() noexcept {}
};

struct task {
  struct promise_type {
    task get_return_object() { return {}; }
    suspend_never initial_suspend() { return {}; }
    suspend_never final_suspend() noexcept { return {}; }
    void return_void() {}
    void unhandled_exception() {}
  };
};

struct Noisy {
  int val;
  Noisy(int v);
  Noisy(const Noisy &);
  Noisy(Noisy &&o) noexcept;
  ~Noisy();
};

struct MoveDefaultArg {
  int val;
  MoveDefaultArg(int v);
  MoveDefaultArg(const MoveDefaultArg &) = delete;
  MoveDefaultArg(MoveDefaultArg &&o, int extra = 7) noexcept;
  ~MoveDefaultArg();
};

struct MayThrow {
  int val;
  MayThrow(int v);
  MayThrow(const MayThrow &) = delete;
  MayThrow(MayThrow &&o);
  ~MayThrow();
};

struct Pod {
  int a;
  int b;
};

struct alignas(16) Overaligned {
  int val;
  Overaligned(int v);
  Overaligned(const Overaligned &) = delete;
  Overaligned(Overaligned &&) noexcept;
  ~Overaligned();
};

struct Awaiter {
  bool await_ready() noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  Noisy await_resume() noexcept;
};

struct IntAwaiter {
  bool await_ready() noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  int await_resume() noexcept;
};

struct MayThrowAwaiter {
  bool await_ready() noexcept { return false; }
  void await_suspend(std::coroutine_handle<>) noexcept {}
  MayThrow await_resume() noexcept;
};

void consume_two(Noisy x, Noisy y);
void consume_three(Noisy x, Noisy y, int z);
void consume_with_ref(Noisy x, int &r);
void consume_with_cref(Noisy x, const Noisy &r);
void consume_with_pod(Noisy x, Pod p);
void consume_with_overaligned(Noisy x, Overaligned o);
void consume_default(Noisy x, Noisy y = Noisy(99));
void consume_move_default_arg(MoveDefaultArg x, Noisy y);
void consume_may_throw(MayThrow x, MayThrow y);
void consume_const(const Noisy x, Noisy y);
Noisy make_from(Noisy x, Noisy y);
int &get_ref(int v);

// CHECK-UNOPT-LABEL: define dso_local void @"?test_two@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %[[Y_TMP:[^,]+]], i32 noundef 42)
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call x86_thiscallcc void @"?await_resume@Awaiter@@QAE?AUNoisy@@XZ"(ptr {{[^,]*}} %{{.*}}, ptr dead_on_unwind writable sret(%struct.Noisy) align 4 %[[X_TMP:[^)]+]])
// CHECK-UNOPT: %[[SAVE:.+]] = call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: %[[ARGMEM:.+]] = alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4, !coro.outside.frame ![[MD:[0-9]+]]
// CHECK-UNOPT: call void @llvm.lifetime.start.p0(ptr %[[ARGMEM]])
// Right-to-left move construction (y then x):
// CHECK-UNOPT: %[[GEP_Y:.+]] = getelementptr inbounds nuw <{ %struct.Noisy, %struct.Noisy }>, ptr %[[ARGMEM]], i32 0, i32 1
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@$$QAU0@@Z"(ptr {{[^,]*}} %[[GEP_Y]], ptr noundef nonnull align 4 dereferenceable(4) %[[Y_TMP]])
// CHECK-UNOPT: %[[GEP_X:.+]] = getelementptr inbounds nuw <{ %struct.Noisy, %struct.Noisy }>, ptr %[[ARGMEM]], i32 0, i32 0
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@$$QAU0@@Z"(ptr {{[^,]*}} %[[GEP_X]], ptr noundef nonnull align 4 dereferenceable(4) %[[X_TMP]])
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(ptr inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %[[ARGMEM]])
// CHECK-UNOPT: call void @llvm.stackrestore.p0(ptr %[[SAVE]])
// CHECK-UNOPT: call void @llvm.lifetime.end.p0(ptr %[[ARGMEM]])
//
// CHECK-OPT-LABEL: define internal void @"?test_two@@YA?AUtask@@XZ.resume"(
// CHECK-OPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4
// CHECK-OPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(ptr nonnull inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %
task test_two() {
  consume_two(co_await Awaiter{}, Noisy(42));
}

// Mixed record + scalar argument (regression test for crash on int arg).
// CHECK-UNOPT-LABEL: define dso_local void @"?test_three_scalar@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %{{.*}}, i32 noundef 42)
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: %[[ARGMEM3:.+]] = alloca inalloca <{ %struct.Noisy, %struct.Noisy, i32 }>, align 4, !coro.outside.frame
// CHECK-UNOPT: store i32 42, ptr %
// CHECK-UNOPT: call void @"?consume_three@@YAXUNoisy@@0H@Z"(ptr inalloca(<{ %struct.Noisy, %struct.Noisy, i32 }>) align 4 %[[ARGMEM3]])
//
// CHECK-OPT-LABEL: define internal void @"?test_three_scalar@@YA?AUtask@@XZ.resume"(
// CHECK-OPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy, i32 }>, align 4
// CHECK-OPT: call void @"?consume_three@@YAXUNoisy@@0H@Z"(ptr nonnull inalloca(<{ %struct.Noisy, %struct.Noisy, i32 }>) align 4 %
task test_three_scalar() {
  consume_three(co_await Awaiter{}, Noisy(42), 42);
}

// Lvalue argument must invoke copy ctor into frame temp before suspend, then
// move ctor into inalloca slot after resume.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_lvalue@@YA?AUtask@@AAUNoisy@@@Z"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@ABU0@@Z"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@$$QAU0@@Z"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@$$QAU0@@Z"(
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(
task test_lvalue(Noisy &n) {
  consume_two(co_await Awaiter{}, n);
}

// Suspend point inside a non-bypassed reference argument must still defer
// stacksave + inalloca until after resume, preserving evaluation order.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_suspend_in_ref@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call noundef nonnull align 4 dereferenceable(4) ptr @"?get_ref@@YAAAHH@Z"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, ptr }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_with_ref@@YAXUNoisy@@AAH@Z"(
//
// CHECK-OPT-LABEL: define internal void @"?test_suspend_in_ref@@YA?AUtask@@XZ.resume"(
// CHECK-OPT: alloca inalloca <{ %struct.Noisy, ptr }>, align 4
// CHECK-OPT: call void @"?consume_with_ref@@YAXUNoisy@@AAH@Z"(
task test_suspend_in_ref() {
  consume_with_ref(Noisy(1), get_ref(co_await IntAwaiter{}));
}

// Const reference bound to prvalue (must not double-evaluate Noisy(42)).
// CHECK-UNOPT-LABEL: define dso_local void @"?test_cref_prvalue@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %{{.*}}, i32 noundef 42)
// CHECK-UNOPT-NOT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, ptr }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_with_cref@@YAXUNoisy@@ABU1@@Z"(
task test_cref_prvalue() {
  consume_with_cref(co_await Awaiter{}, Noisy(42));
}

// Trivial struct mixed with inalloca record.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_pod@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, %struct.Pod }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_with_pod@@YAXUNoisy@@UPod@@@Z"(
task test_pod() {
  consume_with_pod(co_await Awaiter{}, Pod{1, 2});
}

// Overaligned non-trivial struct passed indirectly inside inalloca struct.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_overaligned@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Overaligned@@QAE@H@Z"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, ptr }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_with_overaligned@@YAXUNoisy@@UOveraligned@@@Z"(
task test_overaligned() {
  consume_with_overaligned(co_await Awaiter{}, Overaligned(7));
}

// Converting constructor and braced-init-list: conversion runs before suspend.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_converting_and_brace@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %{{.*}}, i32 noundef 42)
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %{{.*}}, i32 noundef 43)
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(
task test_converting_and_brace() {
  consume_two(co_await Awaiter{}, 42);
  consume_two(co_await Awaiter{}, {43});
}

// Default argument of inalloca record type.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_default_arg@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0Noisy@@QAE@H@Z"(ptr {{[^,]*}} %{{.*}}, i32 noundef 99)
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_default@@YAXUNoisy@@0@Z"(
task test_default_arg() {
  consume_default(co_await Awaiter{});
}

// Move constructor with default argument.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_move_default_arg@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.MoveDefaultArg, %struct.Noisy }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call x86_thiscallcc noundef ptr @"??0MoveDefaultArg@@QAE@$$QAU0@H@Z"(ptr {{[^,]*}}, ptr {{[^,]*}}, i32 noundef 7)
// CHECK-UNOPT: call void @"?consume_move_default_arg@@YAXUMoveDefaultArg@@UNoisy@@@Z"(
task test_move_default_arg() {
  consume_move_default_arg(MoveDefaultArg(1), co_await Awaiter{});
}

// Throwing move constructor: verify EH cleanup destroys already-moved y slot
// if x's move constructor throws.
// CHECK-EH-LABEL: define dso_local void @"?test_eh_move@@YA?AUtask@@XZ"(
// CHECK-EH: invoke x86_thiscallcc noundef ptr @"??0MayThrow@@QAE@$$QAU0@@Z"(ptr {{[^,]*}} %[[EH_Y:[^,]+]],
// CHECK-EH: invoke x86_thiscallcc noundef ptr @"??0MayThrow@@QAE@$$QAU0@@Z"(ptr {{[^,]*}} %[[EH_X:[^,]+]],
// CHECK-EH: invoke void @"?consume_may_throw@@YAXUMayThrow@@0@Z"(
// CHECK-EH: cleanuppad within none []
// CHECK-EH: call x86_thiscallcc void @"??1MayThrow@@QAE@XZ"(ptr {{[^,]*}} %[[EH_Y]])
task test_eh_move() {
  consume_may_throw(co_await MayThrowAwaiter{}, MayThrow(42));
}

// sret + inalloca, const by-value param, nested inalloca.
// CHECK-UNOPT-LABEL: define dso_local void @"?test_misc_calls@@YA?AUtask@@XZ"(
// CHECK-UNOPT: call ptr @"?make_from@@YA?AUNoisy@@U1@0@Z"(ptr inalloca(<{ ptr, %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-UNOPT: call void @"?consume_const@@YAXUNoisy@@U1@@Z"(ptr inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-UNOPT: call ptr @"?make_from@@YA?AUNoisy@@U1@0@Z"(ptr inalloca(<{ ptr, %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(ptr inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %
//
// CHECK-OPT-LABEL: define internal void @"?test_misc_calls@@YA?AUtask@@XZ.resume"(
// CHECK-OPT: alloca inalloca <{ ptr, %struct.Noisy, %struct.Noisy }>, align 4
// CHECK-OPT: call ptr @"?make_from@@YA?AUNoisy@@U1@0@Z"(ptr nonnull inalloca(<{ ptr, %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-OPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4
// CHECK-OPT: call void @"?consume_const@@YAXUNoisy@@U1@@Z"(ptr nonnull inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-OPT: alloca inalloca <{ ptr, %struct.Noisy, %struct.Noisy }>, align 4
// CHECK-OPT: call ptr @"?make_from@@YA?AUNoisy@@U1@0@Z"(ptr nonnull inalloca(<{ ptr, %struct.Noisy, %struct.Noisy }>) align 4 %
// CHECK-OPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4
// CHECK-OPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(ptr nonnull inalloca(<{ %struct.Noisy, %struct.Noisy }>) align 4 %
task test_misc_calls() {
  Noisy r = make_from(co_await Awaiter{}, Noisy(1));
  consume_const(Noisy(2), co_await Awaiter{});
  consume_two(make_from(co_await Awaiter{}, Noisy(4)), Noisy(5));
}

// Template coroutine instantiation (including default argument).
template <typename T>
task test_template(T v) {
  consume_two(co_await Awaiter{}, Noisy(v));
  consume_default(co_await Awaiter{});
}

void instantiate_template() {
  test_template(10);
}
// CHECK-UNOPT-LABEL: define linkonce_odr dso_local void @"??$test_template@H@@YA?AUtask@@H@Z"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_two@@YAXUNoisy@@0@Z"(
// CHECK-UNOPT: call i8 @llvm.coro.suspend(
// CHECK-UNOPT: call ptr @llvm.stacksave.p0()
// CHECK-UNOPT: alloca inalloca <{ %struct.Noisy, %struct.Noisy }>, align 4, !coro.outside.frame
// CHECK-UNOPT: call void @"?consume_default@@YAXUNoisy@@0@Z"(
