// RUN: %clang_cc1 -triple riscv32 -target-feature +d -target-feature +f -target-abi ilp32d \
// RUN:     -Wno-missing-declarations -emit-llvm %s -o - | FileCheck %s

// The empty struct occupies the first bytes of each struct, so the two FP
// arguments must be stored after its padding (at offset 4 or 8).

struct empty_float2 { struct {}; float f; float g; };

// CHECK: define{{.*}} float @_Z14f_empty_float212empty_float2(float %0, float %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_float2,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 4
// CHECK-NEXT: store float %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store float %1, ptr [[F1]],
float f_empty_float2(empty_float2 a) {
    return a.g;
}

struct empty_double2 { struct {}; double f; double g; };

// CHECK: define{{.*}} double @_Z15f_empty_double213empty_double2(double %0, double %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_double2,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store double %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 16
// CHECK-NEXT: store double %1, ptr [[F1]],
double f_empty_double2(empty_double2 a) {
    return a.g;
}

struct empty_float_double { struct {}; float f; double g; };

// CHECK: define{{.*}} double @_Z20f_empty_float_double18empty_float_double(float %0, double %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_float_double,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 4
// CHECK-NEXT: store float %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store double %1, ptr [[F1]],
double f_empty_float_double(empty_float_double a) {
    return a.g;
}

struct empty_double_float { struct {}; double f; float g; };

// CHECK: define{{.*}} double @_Z20f_empty_double_float18empty_double_float(double %0, float %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_double_float,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store double %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 16
// CHECK-NEXT: store float %1, ptr [[F1]],
double f_empty_double_float(empty_double_float a) {
    return a.g;
}

struct empty_complex_f { struct {}; float _Complex fc; };

// CHECK: define{{.*}} float @_Z17f_empty_complex_f15empty_complex_f(float %0, float %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_complex_f,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 4
// CHECK-NEXT: store float %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store float %1, ptr [[F1]],
float f_empty_complex_f(empty_complex_f a) {
    return __imag__ a.fc;
}

struct empty_complex_d { struct {}; double _Complex fc; };

// CHECK: define{{.*}} double @_Z17f_empty_complex_d15empty_complex_d(double %0, double %1)
// CHECK:      [[A:%.*]] = alloca %struct.empty_complex_d,
// CHECK-NEXT: [[F0:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 8
// CHECK-NEXT: store double %0, ptr [[F0]],
// CHECK-NEXT: [[F1:%.*]] = getelementptr inbounds nuw i8, ptr [[A]], i32 16
// CHECK-NEXT: store double %1, ptr [[F1]],
double f_empty_complex_d(empty_complex_d a) {
    return __imag__ a.fc;
}
