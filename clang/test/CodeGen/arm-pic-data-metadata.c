// RUN: %clang -target armv7-unknown-none-eabi -fpic -mno-pic-data-is-text-relative -S -emit-llvm -o - %s | FileCheck %s --check-prefix=STATIC
// RUN: %clang -target armv7-unknown-none-eabi -fpic -mpic-data-is-text-relative -S -emit-llvm -o - %s | FileCheck %s --check-prefix=TEXT

int x;

// STATIC: !{i32 1, !"pic-data-is-text-relative", i32 0}
// TEXT: !{i32 1, !"pic-data-is-text-relative", i32 1}
