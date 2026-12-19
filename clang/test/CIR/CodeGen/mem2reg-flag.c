// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 \
// RUN:   -disable-llvm-passes -emit-llvm %s -o - -fclangir-mem2reg \
// RUN:   | FileCheck %s --check-prefix=ON
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 \
// RUN:   -disable-llvm-passes -emit-llvm %s -o - -fno-clangir-mem2reg \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 \
// RUN:   -disable-llvm-passes -emit-llvm %s -o - -fno-clangir-mem2reg \
// RUN:   -fclangir-mem2reg | FileCheck %s --check-prefix=ON
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 \
// RUN:   -disable-llvm-passes -emit-llvm %s -o - -fclangir-mem2reg \
// RUN:   -fno-clangir-mem2reg | FileCheck %s --check-prefix=OFF
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O0 \
// RUN:   -disable-O0-optnone -disable-llvm-passes -emit-llvm %s -o - \
// RUN:   -fclangir-mem2reg | FileCheck %s --check-prefix=O0

// Without a flag, the default applies.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 \
// RUN:   -disable-llvm-passes -emit-llvm %s -o - | FileCheck %s --check-prefix=OFF

int add(int a, int b) {
  int c = a + b;
  return c;
}

void use(int *);
int escapes(void) {
  int x = 1;
  use(&x);
  return x;
}

__attribute__((optnone, noinline)) int keep(int a) {
  int t = a * 2;
  return t;
}

// ON-LABEL: define {{.*}} @add(
// ON-NOT: alloca
// ON: ret i32

// An escaping local stays in memory with its lifetime markers.
// ON-LABEL: define {{.*}} @escapes(
// ON: %[[X:.*]] = alloca i32
// ON: call void @llvm.lifetime.start.p0(ptr %[[X]])
// ON: call void @use(ptr {{.*}}%[[X]])
// ON: call void @llvm.lifetime.end.p0(ptr %[[X]])

// ON-LABEL: define {{.*}} @keep(
// ON-NEXT: alloca i32

// OFF-LABEL: define {{.*}} @add(
// OFF: alloca
// OFF: call void @llvm.lifetime.start.p0(

// O0-LABEL: define {{.*}} @add(
// O0: alloca
