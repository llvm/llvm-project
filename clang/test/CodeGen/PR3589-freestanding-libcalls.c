// RUN: %clang_cc1 -triple i386-unknown-unknown -emit-llvm %s -o - | FileCheck --check-prefix=O0 %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -O2 -emit-llvm %s -o - | FileCheck --check-prefix=HOSTED %s
// RUN: %clang_cc1 -triple i386-unknown-unknown -ffreestanding -O2 -emit-llvm %s -o - | FileCheck --check-prefix=FREESTANDING %s

// O0-LABEL: @f0(
// O0-NEXT: entry:
// O0-NEXT: call i32 (ptr, ...) @printf(ptr noundef @.str)
// O0-NEXT: ret void
// O0: declare i32 @printf(ptr noundef, ...)
// O0-NOT: declare

// HOSTED-LABEL: @f0(
// HOSTED-NEXT: entry:
// HOSTED-NEXT: call i32 @puts(ptr {{.*}}@str)
// HOSTED-NEXT: ret void
// HOSTED: declare noundef i32 @puts(ptr
// HOSTED-NOT: declare

// FREESTANDING-LABEL: @f0(
// FREESTANDING-NEXT: entry:
// FREESTANDING-NEXT: call i32 (ptr, ...) @printf(ptr {{.*}}@.str)
// FREESTANDING-NEXT: ret void
// FREESTANDING: declare i32 @printf(ptr noundef, ...)
// FREESTANDING-NOT: declare

int printf(const char *, ...);

void f0(void) {
  printf("hello\n");
}
