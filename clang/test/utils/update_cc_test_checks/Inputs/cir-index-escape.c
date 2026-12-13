// RUN: %clang_cc1 -fclangir -emit-cir -o - %s | FileCheck %s --check-prefix=CIR

int element(int i) {
  int a[4] = {1, 2, 3, 4};
  return a[i];
}
