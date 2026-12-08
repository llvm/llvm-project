// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -finclude-default-header -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -finclude-default-header -fclangir -emit-llvm %s -o %t.cir.ll
// RUN: FileCheck --check-prefixes=LLVM --input-file=%t.cir.ll %s
// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -finclude-default-header -emit-llvm -disable-llvm-passes %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -x hlsl -triple dxil-pc-shadermodel6.3-library -finclude-default-header -fclangir -emit-llvm %s -o %t.cir.ll
// RUN: FileCheck --check-prefixes=LLVM --input-file=%t.cir.ll %s
// RUN: %clang_cc1 -x hlsl -triple dxil-pc-shadermodel6.3-library -finclude-default-header -emit-llvm -disable-llvm-passes %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM --input-file=%t.ll %s

typedef float matrix3x3 __attribute__((matrix_type(3, 3)));
typedef float vector3 __attribute__((ext_vector_type(3)));

void matrix_single_subscript() {
  matrix3x3 matrix;
  vector3 vec = matrix[1];
}

// CIR: %[[MATRIX_ADDR:.*]] = cir.alloca "matrix" {{.*}} : !cir.ptr<!cir.matrix<3 x 3 x !cir.float>>
// CIR: %[[VEC_ADDR:.*]] = cir.alloca "vec" {{.*}} init : !cir.ptr<!cir.vector<3 x !cir.float>>
// CIR: %[[CONST_1:.*]] = cir.const #cir.int<1> : !u32i
// CIR: %[[TMP_MATRIX:.*]] = cir.load {{.*}} %[[MATRIX_ADDR]] : !cir.ptr<!cir.matrix<3 x 3 x !cir.float>>, !cir.matrix<3 x 3 x !cir.float>
// CIR: %[[VEC:.*]] = cir.matrix.extract_row %[[TMP_MATRIX]][%[[CONST_1]] : !u32i] : !cir.matrix<3 x 3 x !cir.float>
// CIR: cir.store {{.*}} %[[VEC]], %[[VEC_ADDR]] : !cir.vector<3 x !cir.float>, !cir.ptr<!cir.vector<3 x !cir.float>>

// LLVM: %[[MATRIX_ADDR:.*]] = alloca [3 x <3 x float>], align 4
// LLVM: %[[VEC_ADDR:.*]] = alloca <3 x float>, align 4
// LLVM: %[[TMP_MATRIX:.*]] = load <9 x float>, ptr %[[MATRIX_ADDR]], align 4
// LLVM: %[[EXTRACT_1:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 1
// LLVM: %[[INSERT_ROW_0:.*]] = insertelement <3 x float> {{.*}}, float %[[EXTRACT_1]], i32 0
// LLVM: %[[EXTRACT_4:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 4
// LLVM: %[[INSERT_ROW_1:.*]] = insertelement <3 x float> %[[INSERT_ROW_0]], float %[[EXTRACT_4]], i32 1
// LLVM: %[[EXTRACT_7:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 7
// LLVM: %[[INSERT_ROW_2:.*]] = insertelement <3 x float> %[[INSERT_ROW_1]], float %[[EXTRACT_7]], i32 2
// LLVM: store <3 x float> %[[INSERT_ROW_2]], ptr %[[VEC_ADDR]], align 4

void matrix_single_subscript_with_u64_index() {
  matrix3x3 matrix;
  uint64_t idx = 1;
  vector3 vec = matrix[idx];
}

// CIR: %[[MATRIX_ADDR:.*]] = cir.alloca "matrix" {{.*}} : !cir.ptr<!cir.matrix<3 x 3 x !cir.float>>
// CIR: %[[IDX_ADDR:.*]] = cir.alloca "idx" {{.*}} init : !cir.ptr<!u64i>
// CIR: %[[VEC_ADDR:.*]] = cir.alloca "vec" {{.*}} init : !cir.ptr<!cir.vector<3 x !cir.float>>
// CIR: %[[ROW_IDX:.*]] = cir.const #cir.int<1> : !u64i
// CIR: cir.store {{.*}} %[[ROW_IDX]], %[[IDX_ADDR]] : !u64i, !cir.ptr<!u64i>
// CIR: %[[TMP_IDX:.*]] = cir.load {{.*}} %[[IDX_ADDR]] : !cir.ptr<!u64i>, !u64i
// CIR: %[[IDX_I32:.*]] = cir.cast integral %[[TMP_IDX]] : !u64i -> !u32i
// CIR: %[[TMP_MATRIX:.*]] = cir.load {{.*}} %[[MATRIX_ADDR]] : !cir.ptr<!cir.matrix<3 x 3 x !cir.float>>, !cir.matrix<3 x 3 x !cir.float>
// CIR: %[[ELEMENT:.*]] = cir.matrix.extract_row %[[TMP_MATRIX]][%[[IDX_I32]] : !u32i] : !cir.matrix<3 x 3 x !cir.float>
// CIR: cir.store {{.*}} %[[ELEMENT]], %[[VEC_ADDR]] : !cir.vector<3 x !cir.float>, !cir.ptr<!cir.vector<3 x !cir.float>>

// LLVM: %[[MATRIX_ADDR:.*]] = alloca [3 x <3 x float>], align 4
// LLVM: %[[IDX_ADDR:.*]] = alloca i64, align 8
// LLVM: %[[VEC_ADDR:.*]] = alloca <3 x float>, align 4
// LLVM: store i64 1, ptr %[[IDX_ADDR]], align 8
// LLVM: %[[TMP_IDX:.*]] = load i64, ptr %[[IDX_ADDR]], align 8
// LLVM: %[[IDX_I32:.*]] = trunc i64 %[[TMP_IDX]] to i32
// LLVM: %[[TMP_MATRIX:.*]] = load <9 x float>, ptr %[[MATRIX_ADDR]], align 4
// LLVM: %[[FLAT_IDX:.*]] = add i32 0, %[[IDX_I32]]
// LLVM: %[[EXTRACT_1:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 %[[FLAT_IDX]]
// LLVM: %[[INSERT_1:.*]] = insertelement <3 x float> poison, float %[[EXTRACT_1]], i32 0
// LLVM: %[[FLAT_IDX:.*]] = add i32 3, %[[IDX_I32]]
// LLVM: %[[EXTRACT_2:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 %[[FLAT_IDX]]
// LLVM: %[[INSERT_2:.*]] = insertelement <3 x float> %[[INSERT_1]], float %[[EXTRACT_2]], i32 1
// LLVM: %[[FLAT_IDX:.*]] = add i32 6, %[[IDX_I32]]
// LLVM: %[[EXTRACT_3:.*]] = extractelement <9 x float> %[[TMP_MATRIX]], i32 %[[FLAT_IDX]]
// LLVM: %[[INSERT_3:.*]] = insertelement <3 x float> %[[INSERT_2]], float %[[EXTRACT_3]], i32 2
// LLVM: store <3 x float> %[[INSERT_3]], ptr %[[VEC_ADDR]], align 4
