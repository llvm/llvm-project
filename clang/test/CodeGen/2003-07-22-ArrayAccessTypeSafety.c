/* RUN: %clang_cc1  %s -emit-llvm -o - | FileCheck %s
 */

// CHECK-LABEL: @test(
// CHECK-NOT: bitcast
// CHECK: [[IDX0:%.*]] = getelementptr inbounds [4 x i8], ptr %{{.*}}, i{{32|64}} %{{.*}}
// CHECK-NEXT: store i32 33, ptr [[IDX0]]
// CHECK-NOT: bitcast
// CHECK: [[IDX1:%.*]] = getelementptr inbounds [4 x i8], ptr %{{.*}}, i{{32|64}} %{{.*}}
// CHECK-NEXT: store i32 33, ptr [[IDX1]]
// CHECK-NEXT: ret void

void test(int* array, long long N) {
    array[N] = N[array] = 33;
}

