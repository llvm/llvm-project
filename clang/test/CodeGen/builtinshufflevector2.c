// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s

typedef float float4 __attribute__((ext_vector_type(4)));
typedef unsigned int uint4 __attribute__((ext_vector_type(4)));

// CHECK-LABEL: define {{.*}}void @clang_shufflevector_v_v(
void clang_shufflevector_v_v( float4* A, float4 x, uint4 mask ) {
// CHECK: [[MASK:%.*]] = and <4 x i32> {{%.*}}, splat (i32 3)
// CHECK: [[V:%.*]] = call <4 x float> @llvm.vector.shuffle.v4f32.v4i32(<4 x float> {{%.*}}, <4 x i32> [[MASK]])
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

typedef unsigned char uchar512 __attribute__((vector_size(512)));
typedef unsigned short ushort512 __attribute__((vector_size(1024)));

// The mask element type (i8) is too narrow to hold the 9-bit mask 511, so
// every mask value is already in range and no masking is needed.
// CHECK-LABEL: define {{.*}}void @clang_shufflevector_narrow_mask(
void clang_shufflevector_narrow_mask( uchar512* A, uchar512 x ) {
// CHECK-NOT: and <512 x i8>
// CHECK: [[V:%.*]] = call <512 x i8> @llvm.vector.shuffle.v512i8.v512i8(<512 x i8> {{%.*}}, <512 x i8> {{%.*}})
// CHECK: store <512 x i8> [[V]], ptr {{%.*}}
  *A = __builtin_shufflevector( x, x );
}

// A 16-bit mask can hold 511, so the index mask is still applied.
// CHECK-LABEL: define {{.*}}void @clang_shufflevector_wide_mask(
void clang_shufflevector_wide_mask( uchar512* A, uchar512 x, ushort512 mask ) {
// CHECK: [[MASK:%.*]] = and <512 x i16> {{%.*}}, splat (i16 511)
// CHECK: [[V:%.*]] = call <512 x i8> @llvm.vector.shuffle.v512i8.v512i16(<512 x i8> {{%.*}}, <512 x i16> [[MASK]])
// CHECK: store <512 x i8> [[V]], ptr {{%.*}}
  *A = __builtin_shufflevector( x, mask );
}
