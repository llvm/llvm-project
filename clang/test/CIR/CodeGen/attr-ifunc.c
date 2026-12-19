// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-ogcg.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-ogcg.ll %s

typedef int (*FunctionPointer)(void);

// Indirect function emitted before its resolver.
int forward(void) __attribute__((ifunc("resolver")));

// Two indirect functions sharing the same resolver.
int shared(void) __attribute__((ifunc("resolver")));

static int implementation(void) {
  return 42;
}

static FunctionPointer resolver(void) {
  return implementation;
}

// Indirect function emitted after its resolver.
static FunctionPointer backward_resolver(void) {
  return implementation;
}

int backward(void) __attribute__((ifunc("backward_resolver")));

// Replace an existing function declaration with an indirect function.
int previous(void);

int call_previous(void) {
  return previous();
}

int previous(void) __attribute__((ifunc("resolver")));

int call_previous_after(void) {
  return previous();
}

int hidden(void)
    __attribute__((ifunc("resolver"), visibility("hidden")));

int protected(void)
    __attribute__((ifunc("resolver"), visibility("protected")));

int call_forward(void) {
  return forward();
}

int call_indirect(void) {
  FunctionPointer fp = &forward;
  return fp();
}

// CIR-DAG: cir.func{{.*}} @forward() -> !s32i ifunc(@resolver)
// CIR-DAG: cir.func{{.*}} @shared() -> !s32i ifunc(@resolver)
// CIR-DAG: cir.func{{.*}} @backward() -> !s32i ifunc(@backward_resolver)
// CIR-DAG: cir.func{{.*}} @previous() -> !s32i ifunc(@resolver)
// CIR-DAG: cir.func{{.*}} @hidden() -> !s32i ifunc(@resolver)
// CIR-DAG: cir.func{{.*}} @protected() -> !s32i ifunc(@resolver)
// CIR-DAG: cir.func{{.*}} @resolver()
// CIR-DAG: cir.func{{.*}} @backward_resolver()
// CIR-DAG: cir.func{{.*}} @implementation()
// CIR-DAG: cir.call @previous()
// CIR-DAG: cir.call @forward()
// CIR-DAG: cir.get_global @forward

// LLVM-DAG: @forward = ifunc i32 (), ptr @resolver
// LLVM-DAG: @shared = ifunc i32 (), ptr @resolver
// LLVM-DAG: @backward = ifunc i32 (), ptr @backward_resolver
// LLVM-DAG: @previous = ifunc i32 (), ptr @resolver
// LLVM-DAG: @hidden = hidden ifunc i32 (), ptr @resolver
// LLVM-DAG: @protected = protected ifunc i32 (), ptr @resolver

// LLVM-DAG: define internal ptr @resolver()
// LLVM-DAG: define internal ptr @backward_resolver()
// LLVM-DAG: define internal i32 @implementation()
// LLVM-DAG: call i32 @previous()
// LLVM-DAG: call i32 @forward()
// LLVM-DAG: store ptr @forward, ptr
// LLVM-DAG: call i32 %{{.*}}()
