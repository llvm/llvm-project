// Jobs re-run the llvm driver binary, so the tool name is prepended only when
// that binary wouldn't dispatch to clang on its own: not for a copy or a hard
// link named clang, but still for `llvm clang`.

// Copying clang to a new location and running it will not work unless it is
// statically linked.
// REQUIRES: llvm-driver, static-libs

// RUN: rm -rf %t && mkdir %t
// RUN: cp %clang %t/clang.exe
// RUN: cp %clang %t/llvm.exe
// RUN: %t/clang.exe -### -c --target=x86_64-unknown-linux-gnu %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=COPY
// RUN: %t/clang.exe -### -c --target=x86_64-unknown-linux-gnu \
// RUN:   -no-canonical-prefixes %s 2>&1 | FileCheck %s --check-prefix=COPY
// RUN: %t/llvm.exe 'clang' -### -c --target=x86_64-unknown-linux-gnu %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=MULTICALL
// RUN: %t/llvm.exe 'clang' -### -c --target=x86_64-unknown-linux-gnu \
// RUN:   -no-canonical-prefixes %s 2>&1 | FileCheck %s --check-prefix=MULTICALL
// RUN: rm -rf %t

// COPY: "{{[^"]*}}clang.exe" "-cc1"
// MULTICALL: "{{[^"]*}}llvm.exe" "clang" "-cc1"
