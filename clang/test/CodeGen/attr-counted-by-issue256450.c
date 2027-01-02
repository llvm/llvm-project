// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O2 -emit-llvm -o - %s | FileCheck %s

// If the index is past an unsigned count, the size is negative and has to
// become 0. Make sure the optimizer keeps the check on the size, and not only
// the one on the index.
// See https://github.com/llvm/llvm-project/issues/256450.

typedef __SIZE_TYPE__ size_t;

struct flex {
  unsigned count;
  int array[] __attribute__((counted_by(count)));
};

struct ptr {
  unsigned count;
  int *array __attribute__((counted_by(count)));
};

// CHECK-LABEL: @flex_index(
// CHECK: [[COUNT:%.*]] = zext i32 {{.*}} to i64
// CHECK-NEXT: [[LEFT:%.*]] = sub i64 [[COUNT]], [[INDEX:%.*]]
// CHECK-NEXT: [[SIZE:%.*]] = shl i64 [[LEFT]], 2
// CHECK-NEXT: [[SIGN:%.*]] = or i64 [[SIZE]], [[INDEX]]
// CHECK-NEXT: [[NEGATIVE:%.*]] = icmp slt i64 [[SIGN]], 0
// CHECK-NEXT: [[RET:%.*]] = select i1 [[NEGATIVE]], i64 0, i64 [[SIZE]]
// CHECK-NEXT: ret i64 [[RET]]
size_t flex_index(struct flex *p, unsigned long index) {
  return __builtin_dynamic_object_size(&p->array[index], 1);
}

// CHECK-LABEL: @ptr_index(
// CHECK: [[COUNT:%.*]] = zext i32 {{.*}} to i64
// CHECK-NEXT: [[LEFT:%.*]] = sub i64 [[COUNT]], [[INDEX:%.*]]
// CHECK-NEXT: [[SIZE:%.*]] = shl i64 [[LEFT]], 2
// CHECK-NEXT: [[SIGN:%.*]] = or i64 [[SIZE]], [[INDEX]]
// CHECK-NEXT: [[NEGATIVE:%.*]] = icmp slt i64 [[SIGN]], 0
// CHECK-NEXT: [[RET:%.*]] = select i1 [[NEGATIVE]], i64 0, i64 [[SIZE]]
// CHECK-NEXT: ret i64 [[RET]]
size_t ptr_index(struct ptr *p, unsigned long index) {
  return __builtin_dynamic_object_size(&p->array[index], 1);
}
