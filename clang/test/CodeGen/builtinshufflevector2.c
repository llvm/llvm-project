// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s

typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));

// CHECK-LABEL: define {{.*}}void @clang_shufflevector_v_v(
void clang_shufflevector_v_v( float4* A, float4 x, uint4 mask ) {
// CHECK: [[X:%.*]] = load <4 x float>, ptr {{%.*}}
// CHECK: [[RAW_MASK:%.*]] = load <4 x i32>, ptr {{%.*}}
// CHECK: [[MASK:%.*]] = and <4 x i32> [[RAW_MASK]], splat (i32 3)
// CHECK: [[V:%.*]] = call <4 x float> @llvm.vector.shuffle.v4f32.v4i32(<4 x float> [[X]], <4 x i32> [[MASK]])
// CHECK: store <4 x float> [[V]], ptr {{%.*}},
  *A = __builtin_shufflevector( x, mask );
}

// CHECK-LABEL: define {{.*}}void @clang_shufflevector_v_v_c(
void clang_shufflevector_v_v_c( float4* A, float4 x, float4 y) {
// CHECK: [[V:%.*]] = shufflevector <4 x float> {{%.*}}, <4 x float> {{%.*}}, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
// CHECK: store <4 x float> [[V]], ptr {{%.*}}
  *A = __builtin_shufflevector( x, y, 0, 4, 1, 5 );
}

// CHECK-LABEL: define {{.*}}void @clang_shufflevector_v_v_poison(
void clang_shufflevector_v_v_poison( float4* A, float4 x, float4 y) {
// CHECK: [[V:%.*]] = shufflevector <4 x float> {{%.*}}, <4 x float> {{%.*}}, <4 x i32> <i32 0, i32 4, i32 poison, i32 5>
// CHECK: store <4 x float> [[V]], ptr {{%.*}}
  *A = __builtin_shufflevector( x, y, 0, 4, -1, 5 );
}
