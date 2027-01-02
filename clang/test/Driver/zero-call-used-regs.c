// RUN: %clang --target=armv7-unknown-linux-gnueabihf -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: %clang --target=armv7-unknown-linux-gnueabihf -mthumb -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: %clang --target=thumbv6m-none-eabi -fzero-call-used-regs=used-gpr -### %s 2>&1 | FileCheck %s --check-prefix=USED-GPR
// RUN: %clang --target=aarch64-unknown-linux-gnu -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: %clang --target=riscv64-unknown-linux-gnu -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: %clang --target=x86_64-unknown-linux-gnu -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ALL
// RUN: not %clang --target=mips64-unknown-linux-gnu -fzero-call-used-regs=all -### %s 2>&1 | FileCheck %s --check-prefix=ERR

// ALL: "-fzero-call-used-regs=all"
// USED-GPR: "-fzero-call-used-regs=used-gpr"
// ERR: error: unsupported option '-fzero-call-used-regs=all' for target 'mips64-unknown-linux-gnu'
