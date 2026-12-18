// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -fclangir -emit-cir %s -o %t.c.cir
// RUN: FileCheck --input-file=%t.c.cir %s --check-prefix=CIR \
// RUN:   --implicit-check-not=cir.try_call
// RUN: %clang_cc1 -x c++ -triple x86_64-pc-windows-msvc -fms-extensions -fclangir -emit-cir %s -o %t.cxx.cir
// RUN: FileCheck --input-file=%t.cxx.cir %s --check-prefix=CIR-CXX \
// RUN:   --implicit-check-not=cir.try_call
// RUN: %clang_cc1 -x c++ -triple x86_64-pc-windows-msvc -fms-extensions -fexceptions -fignore-exceptions -fclangir -emit-cir %s -o %t.ignore.cir
// RUN: FileCheck --input-file=%t.ignore.cir %s --check-prefix=CIR-CXX \
// RUN:   --implicit-check-not=cir.try_call
// RUN: not %clang_cc1 -triple x86_64-pc-windows-msvc -fms-extensions -fclangir -emit-cir -DTEST_SEH %s -o - 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SEH-NYI
// RUN: not %clang_cc1 -x c++ -triple x86_64-pc-windows-msvc -fms-extensions -fexceptions -fignore-exceptions -fclangir -emit-cir -DTEST_SEH %s -o - 2>&1 \
// RUN:   | FileCheck %s --check-prefix=SEH-NYI

int callee(int x);

int call_direct(int x) {
  return callee(x);
}

int call_indirect(int (*fn)(int), int x) {
  return fn(x);
}

// CIR-LABEL: cir.func {{.*}}@call_direct(
// CIR:         cir.call @callee(%{{.*}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:         cir.return %{{.*}} : !s32i

// CIR-LABEL: cir.func {{.*}}@call_indirect(
// CIR:         cir.call %{{.*}}(%{{.*}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:         cir.return %{{.*}} : !s32i

// CIR-CXX-LABEL: cir.func {{.*}}@"?call_direct@@YAHH@Z"(
// CIR-CXX:         cir.call @"?callee@@YAHH@Z"(%{{.*}}) : (!s32i {llvm.noundef}) -> (!s32i {llvm.noundef})
// CIR-CXX:         cir.return %{{.*}} : !s32i

// CIR-CXX-LABEL: cir.func {{.*}}@"?call_indirect@@YAHP6AHH@ZH@Z"(
// CIR-CXX:         cir.call %{{.*}}(%{{.*}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> (!s32i {llvm.noundef})
// CIR-CXX:         cir.return %{{.*}} : !s32i

#ifdef TEST_SEH
int call_with_seh(int x) {
  int r = callee(x);
  __try {
    r += callee(r);
  } __except (1) {
    r = 0;
  }
  return r;
}

// SEH-NYI: error: ClangIR code gen Not Yet Implemented: isInvokeDest: no exceptions or ignore exception
// SEH-NYI: error: ClangIR code gen Not Yet Implemented: emitStmt: SEHTryStmt
#endif
