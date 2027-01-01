/* RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu %s -emit-llvm -o - | FileCheck %s
 */

// CHECK-LABEL: @test(
// CHECK-NOT: bitcast
// CHECK: [[IDX0:%.*]] = getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %{{.*}}
// CHECK-NEXT: store i32 33, ptr [[IDX0]]
// CHECK-NOT: bitcast
// CHECK: [[IDX1:%.*]] = getelementptr inbounds [4 x i8], ptr %{{.*}}, i64 %{{.*}}
// CHECK-NEXT: store i32 33, ptr [[IDX1]]
// CHECK-NEXT: ret void

void test(int* array, long long N) {
    array[N] = N[array] = 33;
}

