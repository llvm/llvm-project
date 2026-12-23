// Test use-sample-profile attribute is present only when SampleFDO
// is enabled.
//
// RUN: %clang_cc1 -O2 \
// RUN:     -fprofile-sample-use=%S/Inputs/pgo-sample.prof %s -emit-llvm -o - \
// RUN:     2>&1 | FileCheck %s
// RUN: %clang_cc1 -O2 %s -emit-llvm -o - \
// RUN:     2>&1 | FileCheck %s --check-prefix=NOATTR

// Compiler-generated helper functions must also carry the attribute so that
// they are inline-compatible with the functions that call them.
//
// RUN: %clang_cc1 -x c++ -triple x86_64-linux-gnu -std=c++14 -O2 \
// RUN:     -disable-llvm-passes -fprofile-sample-use=%S/Inputs/pgo-sample.prof \
// RUN:     -DTLS_WRAPPER %s -emit-llvm -o - | FileCheck %s --check-prefix=TLS
// RUN: %clang_cc1 -x c++ -triple i686-pc-windows-msvc -std=c++14 -O2 \
// RUN:     -disable-llvm-passes -fcxx-exceptions -fms-extensions \
// RUN:     -fprofile-sample-use=%S/Inputs/pgo-sample.prof -DMSVC_CLOSURE %s \
// RUN:     -emit-llvm -o - | FileCheck %s --check-prefix=MSVC
// RUN: %clang_cc1 -x c++ -triple x86_64-linux-gnu -std=c++20 \
// RUN:     -fincremental-extensions -O2 -disable-llvm-passes \
// RUN:     -fprofile-sample-use=%S/Inputs/pgo-sample.prof -DTOP_LEVEL %s \
// RUN:     -emit-llvm -o - | FileCheck %s --check-prefix=STMT

// CHECK: define{{.*}} @func{{.*}} #[[ATTRID:[0-9]+]]
// CHECK: attributes #[[ATTRID]] = {{.*}} "use-sample-profile"
// NOATTR: define{{.*}} @func{{.*}} #[[ATTRID:[0-9]+]]
// NOATTR-NOT: attributes #[[ATTRID]] = {{.*}} "use-sample-profile"

// TLS: define{{.*}} @ReadNode{{.*}} #[[READNODE_ATTR:[0-9]+]]
// TLS: define{{.*}} @_ZTW3tls{{.*}} #[[WRAPPER_ATTR:[0-9]+]]
// TLS: attributes #[[READNODE_ATTR]] = {{.*}} "use-sample-profile"
// TLS: attributes #[[WRAPPER_ATTR]] = {{.*}} "use-sample-profile"

// MSVC: define{{.*}}@"??_FDefaultClosure@@QAEXXZ"{{.*}} #[[MSVC_ATTR:[0-9]+]]
// MSVC: define{{.*}}@"??_OCopyClosure@@QAEXABU0@@Z"{{.*}} #[[MSVC_ATTR]]
// MSVC: attributes #[[MSVC_ATTR]] = {{.*}} "use-sample-profile"

// STMT: define internal void @__stmts__0{{.*}} #[[STMT_ATTR:[0-9]+]]
// STMT: attributes #[[STMT_ATTR]] = {{.*}} "use-sample-profile"

int func(int a) { return a; }

#ifdef TLS_WRAPPER
extern thread_local int tls;
extern "C" int ReadNode() { return tls; }
#endif

#ifdef MSVC_CLOSURE
struct DefaultClosure {
  __declspec(dllexport) DefaultClosure(int n = 42) {}
};
struct CopyClosure {
  CopyClosure(const CopyClosure &, int n = 42);
};
void trigger(CopyClosure &c) { throw c; }
#endif

#ifdef TOP_LEVEL
static int helper() { return 42; }
int n;
n = helper();
#endif
