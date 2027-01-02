// REQUIRES: riscv-registered-target, lld

// RUN: %clang --target=riscv32-unknown-none-elf \
// RUN:   -I %S/Inputs/lto-module-asm-include -flto -fuse-ld=lld -nostdlib \
// RUN:   -Wl,-e,_start %s -o %t.elf
// RUN: %clang --target=riscv32-unknown-none-elf \
// RUN:   -I %S/Inputs/lto-module-asm-include -flto=thin -fuse-ld=lld -nostdlib \
// RUN:   -Wl,-e,_start %s -o %t-thin.elf
// RUN: %clang --target=riscv32-unknown-none-elf \
// RUN:   -I %S/Inputs/lto-module-asm-include -flto -c %s -o %t.o
// RUN: llvm-dis %t.o -o - | FileCheck %s --check-prefix=IR

// IR: include_path: "{{.*}}/Inputs/lto-module-asm-include"

__asm__(".include \"macro.s\"");

void my_function_1(void) {
  __asm__ volatile("foo 3");
}

void my_function_2(void) {
  __asm__ volatile("foo 4");
}

__attribute__((used)) void validate(void) {}

void _start(void) {
  my_function_1();
  my_function_2();
}
