// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s

struct Bar {
 float f1;
 float f2;
 unsigned u;
};

struct Bar foo(__builtin_va_list ap) {
  return __builtin_va_arg(ap, struct Bar);
// CHECK: [[FPOP:%.*]] = getelementptr inbounds nuw i8, ptr {{.*}}, i64 4
// CHECK: [[FPO:%.*]] = load i32, ptr [[FPOP]]
// CHECK: [[FPVEC:%.*]] = getelementptr i8, ptr {{.*}}, i64 %{{[0-9]+}}
}
