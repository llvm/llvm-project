// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-AUTO-IMPORT,CIR-MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir -fno-auto-import %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-NO-AUTO-IMPORT,CIR-MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir -femulated-tls %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-AUTO-IMPORT,CIR-MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-cir %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-AUTO-IMPORT,CIR-MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-cir -fno-auto-import %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-NO-AUTO-IMPORT,CIR-MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-cir -femulated-tls %s -o - | FileCheck --check-prefixes=CIR-MINGW,CIR-MINGW-AUTO-IMPORT,CIR-MINGW-EMUTLS %s
// CIR-MINGW-DAG: cir.global external dso_local @baz = #cir.int<42> : !s32i
// CIR-MINGW-DAG: cir.global "private" internal dso_local @static_var = #cir.int<7> : !s32i
// CIR-MINGW-AUTO-IMPORT-DAG: cir.global "private" external @bar : !s32i
// CIR-MINGW-NO-AUTO-IMPORT-DAG: cir.global "private" external dso_local @bar : !s32i
// CIR-MINGW-DAG: cir.global "private" external @import_var : !s32i
// CIR-MINGW-DAG: cir.global "private" extern_weak @weak_bar : !s32i
// CIR-MINGW-DAG: cir.global "private" extern_weak @weakref_var_target : !s32i
// CIR-MINGW-DAG: cir.global external dso_local @alias_var alias(@baz) : !s32i
// CIR-MINGW-DAG: cir.global external tls_model = tls_dyn dso_local @local_thread_var = #cir.int<42> : !s32i
// CIR-MINGW-NATIVE-TLS-DAG: cir.global "private" external tls_model = tls_dyn dso_local @thread_var : !s32i
// CIR-MINGW-EMUTLS-DAG: cir.global "private" external tls_model = tls_dyn @thread_var : !s32i
// CIR-MINGW-DAG: cir.func private dso_local @foo()
// CIR-MINGW-DAG: cir.func private @import_func()
// CIR-MINGW-DAG: cir.func extern_weak private @weak_fn()
// CIR-MINGW-DAG: cir.func extern_weak private @weakref_fn_target()
// CIR-MINGW-DAG: cir.func{{.*}} internal private dso_local @static_fn()
// CIR-MINGW-DAG: cir.func{{.*}} dso_local @zed()

// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm -femulated-tls -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm -femulated-tls -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s

// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm -femulated-tls -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm -femulated-tls -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s

// RUN: %clang_cc1 -triple x86_64-pc-cygwin -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-pc-cygwin -emit-llvm %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-pc-cygwin -fclangir -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-pc-cygwin -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-NO-AUTO-IMPORT,MINGW-NATIVE-TLS %s
// RUN: %clang_cc1 -triple x86_64-pc-cygwin -fclangir -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-CIR,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// RUN: %clang_cc1 -triple x86_64-pc-cygwin -emit-llvm -femulated-tls %s -o - | FileCheck --check-prefixes=MINGW,MINGW-OGCG,MINGW-AUTO-IMPORT,MINGW-EMUTLS %s
// MINGW-DAG: @baz = dso_local global i32 42
// MINGW-DAG: @static_var = internal global i32 7
// MINGW-AUTO-IMPORT-DAG: @bar = external global i32
// MINGW-NO-AUTO-IMPORT-DAG: @bar = external dso_local global i32
// MINGW-CIR-DAG: @import_var = external global i32
// MINGW-OGCG-DAG: @import_var = external dllimport global i32
// MINGW-DAG: @weak_bar = extern_weak global i32
// MINGW-DAG: @weakref_var_target = extern_weak global i32
// MINGW-DAG: @alias_var = dso_local alias i32, ptr @baz
// MINGW-DAG: @local_thread_var = dso_local thread_local global i32 42
// MINGW-NATIVE-TLS-DAG: @thread_var = external dso_local thread_local global i32
// MINGW-EMUTLS-DAG: @thread_var = external thread_local global i32
// MINGW-DAG: declare dso_local void @foo()
// MINGW-CIR-DAG: declare void @import_func()
// MINGW-OGCG-DAG: declare dllimport void @import_func()
// MINGW-DAG: declare extern_weak void @weak_fn()
// MINGW-CIR-DAG: declare extern_weak void @weakref_fn_target()
// MINGW-DAG: define internal void @static_fn()
// MINGW-DAG: define dso_local ptr @zed()

/// Static relocation model defaults to -fdirect-access-external-data and sets
/// dso_local on most global objects.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -mrelocation-model static %s -o - | FileCheck --check-prefix=STATIC %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -mrelocation-model static -fdirect-access-external-data %s -o - | FileCheck --check-prefix=STATIC %s
// STATIC:      @baz = dso_local global i32 42
// STATIC-NEXT: @import_var = external dso_local global i32
// STATIC-NEXT: @weak_bar = extern_weak dso_local global i32
// STATIC-NEXT: @bar = external dso_local global i32
// STATIC-NEXT: @local_thread_var = dso_local thread_local global i32 42
// STATIC-NEXT: @thread_var = external thread_local global i32
// STATIC-DAG: declare dso_local void @foo()
// STATIC-DAG: define dso_local ptr @zed()
// STATIC-DAG: declare dso_local void @import_func()

/// If -fno-direct-access-external-data is set, drop dso_local from global variable
/// declarations.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -mrelocation-model static -fno-direct-access-external-data  %s -o - | FileCheck --check-prefix=STATIC-INDIRECT %s
// STATIC-INDIRECT:      @baz = dso_local global i32 42
// STATIC-INDIRECT-NEXT: @import_var = external global i32
// STATIC-INDIRECT-NEXT: @weak_bar = extern_weak global i32
// STATIC-INDIRECT-NEXT: @bar = external global i32
// STATIC-INDIRECT-NEXT: @local_thread_var = dso_local thread_local global i32 42
// STATIC-INDIRECT-NEXT: @thread_var = external thread_local global i32
// STATIC-INDIRECT-DAG:  declare void @import_func()
// STATIC-INDIRECT-DAG:  define dso_local ptr @zed()
// STATIC-INDIRECT-DAG:  declare void @foo()

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -pic-level 1 -pic-is-pie %s -o - | FileCheck --check-prefix=PIE %s
// PIE:      @baz = dso_local global i32 42
// PIE-NEXT: @import_var = external global i32
// PIE-NEXT: @weak_bar = extern_weak global i32
// PIE-NEXT: @bar = external global i32
// PIE-NEXT: @local_thread_var = dso_local thread_local global i32 42
// PIE-NEXT: @thread_var = external thread_local global i32
// PIE-DAG: declare void @foo()
// PIE-DAG: define dso_local ptr @zed()
// PIE-DAG: declare void @import_func()

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -pic-level 1 -pic-is-pie -fdirect-access-external-data %s -o - | FileCheck --check-prefix=PIE-DIRECT %s
// PIE-DIRECT:      @baz = dso_local global i32 42
// PIE-DIRECT-NEXT: @import_var = external dso_local global i32
// PIE-DIRECT-NEXT: @weak_bar = extern_weak global i32
// PIE-DIRECT-NEXT: @bar = external dso_local global i32
// PIE-DIRECT-NEXT: @local_thread_var = dso_local thread_local global i32 42
// PIE-DIRECT-NEXT: @thread_var = external thread_local global i32
// PIE-DIRECT-DAG: declare void @foo()
// PIE-DIRECT-DAG: define dso_local ptr @zed()
// PIE-DIRECT-DAG: declare void @import_func()

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -mrelocation-model static -fno-plt %s -o - | FileCheck --check-prefix=NOPLT %s
// NOPLT:      @baz = dso_local global i32 42
// NOPLT-NEXT: @import_var = external dso_local global i32
// NOPLT-NEXT: @weak_bar = extern_weak dso_local global i32
// NOPLT-NEXT: @bar = external dso_local global i32
// NOPLT-NEXT: @local_thread_var = dso_local thread_local global i32 42
// NOPLT-NEXT: @thread_var = external thread_local global i32
// NOPLT-DAG: declare void @foo()
// NOPLT-DAG: define dso_local ptr @zed()
// NOPLT-DAG: declare void @import_func()

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -fno-plt -pic-level 1 -pic-is-pie -fdirect-access-external-data %s -o - | FileCheck --check-prefix=PIE-DIRECT-NOPLT %s
// PIE-DIRECT-NOPLT:      @baz = dso_local global i32 42
// PIE-DIRECT-NOPLT-NEXT: @import_var = external dso_local global i32
// PIE-DIRECT-NOPLT-NEXT: @weak_bar = extern_weak global i32
// PIE-DIRECT-NOPLT-NEXT: @bar = external dso_local global i32
// PIE-DIRECT-NOPLT-NEXT: @local_thread_var = dso_local thread_local global i32 42
// PIE-DIRECT-NOPLT-NEXT: @thread_var = external thread_local global i32
// PIE-DIRECT-NOPLT-DAG: declare void @foo()
// PIE-DIRECT-NOPLT-DAG: define dso_local ptr @zed()
// PIE-DIRECT-NOPLT-DAG: declare void @import_func()

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -pic-level 1 -pic-is-pie -fno-plt %s -o - | FileCheck --check-prefix=PIE-NO-PLT %s
// RUN: %clang_cc1 -triple powerpc64le -fclangir -emit-llvm -mrelocation-model static %s -o - | FileCheck --check-prefix=PIE-NO-PLT %s
// PIE-NO-PLT:      @baz = dso_local global i32 42
// PIE-NO-PLT-NEXT: @import_var = external global i32
// PIE-NO-PLT-NEXT: @weak_bar = extern_weak global i32
// PIE-NO-PLT-NEXT: @bar = external global i32
// PIE-NO-PLT-NEXT: @local_thread_var = dso_local thread_local global i32 42
// PIE-NO-PLT-NEXT: @thread_var = external thread_local global i32
// PIE-NO-PLT-DAG:  declare void @import_func()
// PIE-NO-PLT-DAG:  define dso_local ptr @zed()
// PIE-NO-PLT-DAG:  declare void @foo()

/// -fdirect-access-external-data is currently ignored for -fPIC.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -pic-level 2 %s -o - | FileCheck --check-prefix=SHARED %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -pic-level 2 -fdirect-access-external-data %s -o - | FileCheck --check-prefix=SHARED %s
// SHARED-DAG: @bar = external global i32
// SHARED-DAG: @weak_bar = extern_weak global i32
// SHARED-DAG: declare void @foo()
// SHARED-DAG: @baz ={{.*}} global i32 42
// SHARED-DAG: define{{.*}} ptr @zed()
// SHARED-DAG: @thread_var = external thread_local global i32
// SHARED-DAG: @local_thread_var ={{.*}} thread_local global i32 42

int baz = 42;
__attribute__((dllimport)) extern int import_var;
__attribute__((weak)) extern int weak_bar;
extern int bar;
__attribute__((dllimport)) void import_func(void);

int *use_import(void) {
  import_func();
  return &import_var;
}

void foo(void);

int *zed(void) {
  foo();
  if (baz)
    return &weak_bar;
  return &bar;
}

__thread int local_thread_var = 42;
extern __thread int thread_var;
int *get_thread_var(int a) {
  return a ? &thread_var : &local_thread_var;
}

static int static_var = 7;
static int weakref_var __attribute__((weakref("weakref_var_target")));
extern int alias_var __attribute__((alias("baz")));
__attribute__((weak)) extern void weak_fn(void);
static void weakref_fn(void) __attribute__((weakref("weakref_fn_target")));
static void static_fn(void) {}

int *use_extra(void) {
  weak_fn();
  if (weakref_fn)
    weakref_fn();
  static_fn();
  if (static_var + alias_var)
    return &weakref_var;
  return &static_var;
}
