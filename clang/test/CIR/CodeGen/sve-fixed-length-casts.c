// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -fclangir -emit-cir -o %t.cir %s
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -fclangir -emit-llvm -o %t-cir.ll %s
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -emit-llvm -o %t.ll %s
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// REQUIRES: aarch64-registered-target

// Conversions between fixed-length vectors and sizeless SVE types are
// cir.cast bitcast operations, lowered to llvm.vector.insert and
// llvm.vector.extract.

typedef __SVInt32_t svint32_t;
typedef __SVFloat64_t svfloat64_t;
typedef __SVBool_t svbool_t;

typedef svint32_t fixed_int32_t __attribute__((arm_sve_vector_bits(512)));
typedef svfloat64_t fixed_float64_t __attribute__((arm_sve_vector_bits(512)));
typedef svbool_t fixed_bool_t __attribute__((arm_sve_vector_bits(512)));
typedef int gnu_int32_t __attribute__((vector_size(64)));
typedef signed char gnu_int8_t __attribute__((vector_size(8)));

void fixed_to_sizeless_int32(void) {
  fixed_int32_t in;
  svint32_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @fixed_to_sizeless_int32()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<16 x !s32i, sve_data>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<[4] x !s32i, sve_data>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @fixed_to_sizeless_int32()
// LLVM:   %[[VAL:.*]] = load <16 x i32>, ptr
// LLVM:   %[[CAST:.*]] = call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %[[VAL]], i64 0)
// LLVM:   store <vscale x 4 x i32> %[[CAST]], ptr

void sizeless_to_fixed_int32(void) {
  svint32_t in;
  fixed_int32_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @sizeless_to_fixed_int32()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<[4] x !s32i, sve_data>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<16 x !s32i, sve_data>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @sizeless_to_fixed_int32()
// LLVM:   %[[VAL:.*]] = load <vscale x 4 x i32>, ptr
// LLVM:   %[[CAST:.*]] = call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32(<vscale x 4 x i32> %[[VAL]], i64 0)
// LLVM:   store <16 x i32> %[[CAST]], ptr

void fixed_to_sizeless_float64(void) {
  fixed_float64_t in;
  svfloat64_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @fixed_to_sizeless_float64()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<8 x !cir.double, sve_data>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<[2] x !cir.double, sve_data>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<8 x !cir.double, sve_data> -> !cir.vector<[2] x !cir.double, sve_data>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @fixed_to_sizeless_float64()
// LLVM:   %[[VAL:.*]] = load <8 x double>, ptr
// LLVM:   %[[CAST:.*]] = call <vscale x 2 x double> @llvm.vector.insert.nxv2f64.v8f64(<vscale x 2 x double> poison, <8 x double> %[[VAL]], i64 0)
// LLVM:   store <vscale x 2 x double> %[[CAST]], ptr

void sizeless_to_fixed_float64(void) {
  svfloat64_t in;
  fixed_float64_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @sizeless_to_fixed_float64()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<[2] x !cir.double, sve_data>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<8 x !cir.double, sve_data>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<[2] x !cir.double, sve_data> -> !cir.vector<8 x !cir.double, sve_data>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @sizeless_to_fixed_float64()
// LLVM:   %[[VAL:.*]] = load <vscale x 2 x double>, ptr
// LLVM:   %[[CAST:.*]] = call <8 x double> @llvm.vector.extract.v8f64.nxv2f64(<vscale x 2 x double> %[[VAL]], i64 0)
// LLVM:   store <8 x double> %[[CAST]], ptr

void fixed_to_sizeless_bool(void) {
  fixed_bool_t in;
  svbool_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @fixed_to_sizeless_bool()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<8 x !u8i, sve_predicate>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @fixed_to_sizeless_bool()
// LLVM:   %[[VAL:.*]] = load <8 x i8>, ptr
// LLVM:   %[[INS:.*]] = call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8(<vscale x 2 x i8> poison, <8 x i8> %[[VAL]], i64 0)
// LLVM:   %[[CAST:.*]] = bitcast <vscale x 2 x i8> %[[INS]] to <vscale x 16 x i1>
// LLVM:   store <vscale x 16 x i1> %[[CAST]], ptr

void sizeless_to_fixed_bool(void) {
  svbool_t in;
  fixed_bool_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @sizeless_to_fixed_bool()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<8 x !u8i, sve_predicate>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @sizeless_to_fixed_bool()
// LLVM:   %[[VAL:.*]] = load <vscale x 16 x i1>, ptr
// LLVM:   %[[BYTES:.*]] = bitcast <vscale x 16 x i1> %[[VAL]] to <vscale x 2 x i8>
// LLVM:   %[[CAST:.*]] = call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8(<vscale x 2 x i8> %[[BYTES]], i64 0)
// LLVM:   store <8 x i8> %[[CAST]], ptr

void gnu_to_sizeless_int32(void) {
  gnu_int32_t in;
  svint32_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @gnu_to_sizeless_int32()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<16 x !s32i>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<[4] x !s32i, sve_data>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<16 x !s32i> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @gnu_to_sizeless_int32()
// LLVM:   %[[VAL:.*]] = load <16 x i32>, ptr
// LLVM:   %[[CAST:.*]] = call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %[[VAL]], i64 0)
// LLVM:   store <vscale x 4 x i32> %[[CAST]], ptr

void sizeless_to_gnu_int32(void) {
  svint32_t in;
  gnu_int32_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @sizeless_to_gnu_int32()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<[4] x !s32i, sve_data>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<16 x !s32i>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @sizeless_to_gnu_int32()
// LLVM:   %[[VAL:.*]] = load <vscale x 4 x i32>, ptr
// LLVM:   %[[CAST:.*]] = call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32(<vscale x 4 x i32> %[[VAL]], i64 0)
// LLVM:   store <16 x i32> %[[CAST]], ptr

void gnu_to_sizeless_bool(void) {
  gnu_int8_t in;
  svbool_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @gnu_to_sizeless_bool()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<8 x !s8i>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<8 x !s8i> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @gnu_to_sizeless_bool()
// LLVM:   %[[VAL:.*]] = load <8 x i8>, ptr
// LLVM:   %[[INS:.*]] = call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8(<vscale x 2 x i8> poison, <8 x i8> %[[VAL]], i64 0)
// LLVM:   %[[CAST:.*]] = bitcast <vscale x 2 x i8> %[[INS]] to <vscale x 16 x i1>
// LLVM:   store <vscale x 16 x i1> %[[CAST]], ptr

void sizeless_to_gnu_bool(void) {
  svbool_t in;
  gnu_int8_t out = in;
}
// CIR-LABEL: cir.func{{.*}} @sizeless_to_gnu_bool()
// CIR:   %[[IN:.*]] = cir.alloca "in" {{.*}} : !cir.ptr<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate>>
// CIR:   %[[OUT:.*]] = cir.alloca "out" {{.*}} : !cir.ptr<!cir.vector<8 x !s8i>>
// CIR:   %[[VAL:.*]] = cir.load {{.*}} %[[IN]]
// CIR:   %[[CAST:.*]] = cir.cast bitcast %[[VAL]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !s8i>
// CIR:   cir.store {{.*}} %[[CAST]], %[[OUT]]

// LLVM-LABEL: define{{.*}} void @sizeless_to_gnu_bool()
// LLVM:   %[[VAL:.*]] = load <vscale x 16 x i1>, ptr
// LLVM:   %[[BYTES:.*]] = bitcast <vscale x 16 x i1> %[[VAL]] to <vscale x 2 x i8>
// LLVM:   %[[CAST:.*]] = call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8(<vscale x 2 x i8> %[[BYTES]], i64 0)
// LLVM:   store <8 x i8> %[[CAST]], ptr
