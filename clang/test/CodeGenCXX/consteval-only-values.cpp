// RUN: %clang_cc1 -std=c++23 -triple x86_64-linux-gnu -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -std=c++23 -triple x86_64-linux-gnu -emit-llvm -debug-info-kind=limited -o - %s | FileCheck %s
// RUN: %clang_cc1 -std=c++26 -freflection -DREFLECTION -triple x86_64-linux-gnu -emit-llvm -debug-info-kind=limited -o - %s | FileCheck %s

consteval int plus1(int x) { return x + 1; }

// Variables that declare or refer to an immediate object are not emitted.

// CHECK-NOT: @ep
extern constexpr auto ep = plus1;
#ifdef REFLECTION
// CHECK-NOT: @er
extern constexpr auto er = ^^int;
#endif

// CHECK-NOT: @_ZZ1fvE2sp
// CHECK-LABEL: define {{.*}} @_Z1fv()
// CHECK-NEXT: entry:
// CHECK-NEXT: ret void
void f() {
  constexpr auto lp = plus1;
  static constexpr auto sp = plus1;
#ifdef REFLECTION
  constexpr auto refl = ^^int;
#endif
}

// Calls through constants are immediate invocations.
constexpr auto fp = plus1;
template <auto F> int call() { return F(1) + fp(2); }
// CHECK-LABEL: define {{.*}} @_Z4callITnDaXadL_Z5plus1iEEEiv()
// CHECK-NEXT: entry:
// CHECK-NEXT: ret i32 5
int (*pc)() = &call<plus1>;
