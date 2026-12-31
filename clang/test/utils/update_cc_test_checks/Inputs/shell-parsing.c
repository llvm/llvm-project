// RUN: mkdir -p %t.dir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s 2> %t.dir/err | cat > %t.dir/out.ll
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s 2> %t.dir/err | FileCheck %s --check-prefix="CHECK-QUOTED"
// RUN: rm -rf %t.dir

int foo(int x) {
  return x + 1;
}
