// RUN: %clang_cc1 -emit-llvm -o - -O2 -disable-llvm-passes %s      | FileCheck %s --implicit-check-not="call void @llvm.lifetime" --check-prefixes=CHECK,O2
// RUN: %clang_cc1 -emit-llvm -o - -O2 -disable-lifetime-markers %s | FileCheck %s --implicit-check-not="call void @llvm.lifetime" --check-prefixes=CHECK
// RUN: %clang_cc1 -emit-llvm -o - -O0 %s                           | FileCheck %s --implicit-check-not="call void @llvm.lifetime" --check-prefixes=CHECK 

extern int bar(char *A, int n);

// CHECK-LABEL: @foo
int foo (int n) {
  if (n) {
// O2: call void @llvm.lifetime.start.p0(
    char A[100];
    return bar(A, 1);
// O2: call void @llvm.lifetime.end.p0(
  } else {
// O2: call void @llvm.lifetime.start.p0(
    char A[100];
    return bar(A, 2);
// O2: call void @llvm.lifetime.end.p0(
  }
}

// CHECK-LABEL: @no_goto_bypass
void no_goto_bypass(void) {
  // O2: call void @llvm.lifetime.start.p0(
  char x;
l1:
  bar(&x, 1);
  char y[5];
  bar(y, 5);
  goto l1;
  // Infinite loop
}

// CHECK-LABEL: @goto_bypass
void goto_bypass(void) {
  {
    char x;
  l1:
    bar(&x, 1);
  }
  goto l1;
}

// CHECK-LABEL: @no_switch_bypass
void no_switch_bypass(int n) {
  switch (n) {
  case 1: {
    // O2: call void @llvm.lifetime.start.p0(
    // O2: call void @llvm.lifetime.end.p0(
    char x;
    bar(&x, 1);
    break;
  }
  case 2:
    n = n;
    // O2: call void @llvm.lifetime.start.p0(
    // O2: call void @llvm.lifetime.end.p0(
    char y[5];
    bar(y, 5);
    break;
  }
}

// CHECK-LABEL: @switch_bypass
void switch_bypass(int n) {
  switch (n) {
  case 1:
    n = n;
    char x;
    bar(&x, 1);
    break;
  case 2:
    bar(&x, 1);
    break;
  }
}

// CHECK-LABEL: @indirect_jump
void indirect_jump(int n) {
  char x;
  void *T[] = {&&L};
  goto *T[n];
L:
  bar(&x, 1);
}

// CHECK-LABEL: @asm_goto_bypass
void asm_goto_bypass(void) {
  __asm__ goto("" : : : : l1);
  char x;
l1:
  bar(&x, 1);
}

// CHECK-LABEL: @asm_goto_multi_label_bypass
void asm_goto_multi_label_bypass(void) {
  __asm__ goto("" : : : : l1, l2);
l1:
  return;
  {
    char x;
  l2:
    bar(&x, 1);
  }
}

// CHECK-LABEL: @asm_goto_backward_bypass
void asm_goto_backward_bypass(void) {
  {
    char x;
  l1:
    bar(&x, 1);
  }
  __asm__ goto("" : : : : l1);
}

// CHECK-LABEL: @no_asm_goto_bypass
void no_asm_goto_bypass(void) {
  __asm__("");
  // O2: call void @llvm.lifetime.start.p0(
  char x;
  bar(&x, 1);
  __asm__ goto("" : : : : l1);
l1:
  // O2: call void @llvm.lifetime.end.p0(
  return;
}

// Jumping out of the block via the asm goto indirect edge splits the edge and
// branches through the cleanup block so @llvm.lifetime.end.p0 runs before
// reaching %l1.
// CHECK-LABEL: @asm_goto_exits_scope
// O2-NEXT: entry:
// O2-NEXT:   %x = alloca i8, align 1
// O2-NEXT:   %cleanup.dest.slot = alloca i32, align 4
// O2-NEXT:   call void @llvm.lifetime.start.p0(ptr %x)
// O2-NEXT:   %call = call {{.*}}i32 @bar(ptr {{.*}}%x, i32 {{.*}}1)
// O2-NEXT:   callbr void asm sideeffect "", "!i{{.*}}"() #{{[0-9]+}}
// O2-NEXT:           to label %asm.fallthrough [label %l1.split], !srcloc !{{[0-9]+}}
// O2:      asm.fallthrough:
// O2-NEXT:   store i32 0, ptr %cleanup.dest.slot, align 4
// O2-NEXT:   br label %cleanup
// O2:      cleanup:
// O2-NEXT:   call void @llvm.lifetime.end.p0(ptr %x)
// O2-NEXT:   %cleanup.dest = load i32, ptr %cleanup.dest.slot, align 4
// O2-NEXT:   switch i32 %cleanup.dest, label %unreachable [
// O2-NEXT:     i32 0, label %cleanup.cont
// O2-NEXT:     i32 2, label %l1
// O2-NEXT:   ]
// O2:      cleanup.cont:
// O2-NEXT:   br label %l1
// O2:      l1:
// O2-NEXT:   ret void
// O2:      l1.split:
// O2-NEXT:   store i32 2, ptr %cleanup.dest.slot, align 4
// O2-NEXT:   br label %cleanup
// O2:      unreachable:
// O2-NEXT:   unreachable
void asm_goto_exits_scope(void) {
  {
    char x;
    bar(&x, 1);
    __asm__ goto("" : : : : l1);
  }
l1:
  return;
}

extern void foo2(int p);

// O2-LABEL: @jump_backward_over_declaration(
int jump_backward_over_declaration(int a) {
  int *p = 0;
// O2: call void @llvm.lifetime.start.p0(
label1:
  if (p) {
    foo2(*p);
    return 0;
  }

  int i = 999;
  if (a != 2) {
    p = &i;
    goto label1;
  }
  return -1;
// O2: call void @llvm.lifetime.end.p0(
}
