// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -target-feature +avx512f -target-feature +avx512vl \
// RUN:            -mprefer-vector-width=128 -fcxx-exceptions -fexceptions -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O3 -target-feature +avx512f -target-feature +avx512vl \
// RUN:            -mprefer-vector-width=128 -fcxx-exceptions -fexceptions -emit-llvm %s -o - \
// RUN:   | FileCheck --check-prefix=OPT %s

// Verify that compiler-synthesized X86 function definitions (such as C++
// thread_local wrappers and __clang_call_terminate) receive the
// "min-legal-vector-width" attribute, and that inlining them does not strip
// "min-legal-vector-width" from the caller.

class Example {
public:
  Example();
  int fn();
};

thread_local Example var1;
extern thread_local Example var2;
thread_local int var_pod;
extern void fn();

int testfn() noexcept {
  fn();
  return var1.fn() + var2.fn() + var_pod;
}

// CHECK: define {{.*}} @__cxx_global_var_init() [[ATTR_SYNTH:#[0-9]+]]
// CHECK: define {{.*}} @_Z6testfnv() [[ATTR_TESTFN:#[0-9]+]]
// CHECK: declare void @_Z2fnv() [[ATTR_DECL:#[0-9]+]]
// CHECK: define linkonce_odr hidden void @__clang_call_terminate(ptr {{.*}}) [[ATTR_TERM:#[0-9]+]]
// CHECK: define weak_odr hidden noundef ptr @_ZTW4var1() [[ATTR_SYNTH]]
// CHECK: define linkonce_odr hidden noundef ptr @_ZTW4var2() [[ATTR_SYNTH]]
// CHECK: define internal void @__tls_init() [[ATTR_SYNTH]]
// CHECK: define weak_odr hidden noundef ptr @_ZTW7var_pod() [[ATTR_SYNTH]]
// CHECK: declare extern_weak void @_ZTH4var2() [[ATTR_DECL]]

// CHECK: attributes [[ATTR_SYNTH]] = { {{.*}}"min-legal-vector-width"="0"{{.*}}"prefer-vector-width"="128"{{.*}} }
// CHECK: attributes [[ATTR_DECL]] = {
// CHECK-NOT: "min-legal-vector-width"
// CHECK-SAME: }
// CHECK: attributes [[ATTR_TESTFN]] = { {{.*}}"min-legal-vector-width"="0"{{.*}}"prefer-vector-width"="128"{{.*}} }
// CHECK: attributes [[ATTR_TERM]] = { {{.*}}"min-legal-vector-width"="0"{{.*}}"prefer-vector-width"="128"{{.*}} }

// OPT-LABEL: define dso_local noundef i32 @_Z6testfnv()
// OPT-SAME: [[OPT_ATTR:#[0-9]+]]
// OPT-NOT: call {{.*}}@_ZTW
// OPT: ret i32
// OPT: attributes [[OPT_ATTR]] = { {{.*}}"min-legal-vector-width"="0"{{.*}}"prefer-vector-width"="128"{{.*}} }
