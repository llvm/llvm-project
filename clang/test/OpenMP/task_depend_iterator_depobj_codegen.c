// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 \
// RUN:   -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s

// expected-no-diagnostics

// With an iterator over depobj objects, the dependence array holds the
// entries of every object the iterator selects. Each depobj list item has a
// count that is set to zero before the iterator loops, never in their bodies,
// and summed in the innermost body. So the array is not sized for the last
// object only, and with an empty range the count is zero.

typedef void *omp_depend_t;
void consume(int *);

// CHECK-LABEL: define {{.*}}void @two_objects(
// CHECK:         store i64 0, ptr [[SIZE:%depobj.size.addr]], align 8
// CHECK-NEXT:    store i32 0, ptr %counter.addr, align 4
// CHECK-NEXT:    br label %iter.cont
// CHECK:       iter.body:
// CHECK-NOT:     store i64 0, ptr [[SIZE]]
// CHECK:         [[OLD:%.+]] = load i64, ptr [[SIZE]], align 8
// CHECK-NEXT:    [[NEW:%.+]] = add nuw i64 [[OLD]], {{%.+}}
// CHECK-NEXT:    store i64 [[NEW]], ptr [[SIZE]], align 8
// CHECK:       iter.exit:
// CHECK-NEXT:    [[SUM:%.+]] = load i64, ptr [[SIZE]], align 8
// CHECK-NEXT:    [[ADD:%.+]] = add nuw i64 0, [[SUM]]
// CHECK-NEXT:    [[TOTAL:%.+]] = add nuw i64 [[ADD]], 0
// CHECK:         %vla = alloca %struct.kmp_depend_info, i64 [[TOTAL]], align 16
void two_objects(int *a, omp_depend_t *objects) {
#pragma omp task depend(iterator(i = 0:2), depobj : objects[i])
  consume(a);
}

// CHECK-LABEL: define {{.*}}void @empty_range(
// CHECK:         store i64 0, ptr [[SIZE:%depobj.size.addr]], align 8
// CHECK-NEXT:    store i32 0, ptr %counter.addr, align 4
// CHECK-NEXT:    br label %iter.cont
// CHECK:         icmp slt i32 {{%.+}}, 0
// CHECK:       iter.body:
// CHECK-NOT:     store i64 0, ptr [[SIZE]]
// CHECK:       iter.exit:
// CHECK-NEXT:    load i64, ptr [[SIZE]], align 8
void empty_range(int *a, omp_depend_t *objects) {
#pragma omp task depend(iterator(i = 0:0), depobj : objects[i])
  consume(a);
}

// Two depobj list items: each has its own count, and both are summed.
// CHECK-LABEL: define {{.*}}void @two_items(
// CHECK:         store i64 0, ptr [[SIZEX:%depobj.size.addr]], align 8
// CHECK-NEXT:    store i64 0, ptr [[SIZEY:%depobj.size.addr1]], align 8
// CHECK-NEXT:    store i32 0, ptr %counter.addr, align 4
// CHECK-NEXT:    br label %iter.cont
// CHECK:       iter.body:
// CHECK-NOT:     store i64 0, ptr
// CHECK:         [[OLDX:%.+]] = load i64, ptr [[SIZEX]], align 8
// CHECK-NEXT:    [[NEWX:%.+]] = add nuw i64 [[OLDX]], {{%.+}}
// CHECK-NEXT:    store i64 [[NEWX]], ptr [[SIZEX]], align 8
// CHECK-NOT:     store i64 0, ptr
// CHECK:         [[OLDY:%.+]] = load i64, ptr [[SIZEY]], align 8
// CHECK-NEXT:    [[NEWY:%.+]] = add nuw i64 [[OLDY]], {{%.+}}
// CHECK-NEXT:    store i64 [[NEWY]], ptr [[SIZEY]], align 8
// CHECK:       iter.exit:
// CHECK-NEXT:    [[SUMX:%.+]] = load i64, ptr [[SIZEX]], align 8
// CHECK-NEXT:    [[SUMY:%.+]] = load i64, ptr [[SIZEY]], align 8
// CHECK-NEXT:    [[ADDX:%.+]] = add nuw i64 0, [[SUMX]]
// CHECK-NEXT:    [[ADDY:%.+]] = add nuw i64 [[ADDX]], [[SUMY]]
// CHECK-NEXT:    [[TOTAL:%.+]] = add nuw i64 [[ADDY]], 0
// CHECK:         %vla = alloca %struct.kmp_depend_info, i64 [[TOTAL]], align 16
void two_items(int *a, omp_depend_t *x, omp_depend_t *y) {
#pragma omp task depend(iterator(i = 0:2), depobj : x[i], y[i])
  consume(a);
}

// Nested iterators: the count is set to zero before the outer loop and
// summed in the inner body.
// CHECK-LABEL: define {{.*}}void @nested(
// CHECK:         store i64 0, ptr [[SIZE:%depobj.size.addr]], align 8
// CHECK-NEXT:    store i32 0, ptr %counter.addr, align 4
// CHECK-NEXT:    br label %iter.cont
// CHECK:       iter.body:
// CHECK-NOT:     store i64 0, ptr [[SIZE]]
// CHECK:       iter.body3:
// CHECK-NOT:     store i64 0, ptr [[SIZE]]
// CHECK:         [[OLD:%.+]] = load i64, ptr [[SIZE]], align 8
// CHECK-NEXT:    [[NEW:%.+]] = add nuw i64 [[OLD]], {{%.+}}
// CHECK-NEXT:    store i64 [[NEW]], ptr [[SIZE]], align 8
// CHECK:       iter.exit8:
// CHECK-NEXT:    [[SUM:%.+]] = load i64, ptr [[SIZE]], align 8
// CHECK-NEXT:    [[ADD:%.+]] = add nuw i64 0, [[SUM]]
// CHECK-NEXT:    [[TOTAL:%.+]] = add nuw i64 [[ADD]], 0
// CHECK:         %vla = alloca %struct.kmp_depend_info, i64 [[TOTAL]], align 16
void nested(int *a, omp_depend_t (*objects)[3]) {
#pragma omp task depend(iterator(i = 0:2, j = 0:3), depobj : objects[i][j])
  consume(a);
}
