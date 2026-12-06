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

// Fixed-length SVE types carry the SVE vector kind of their sizeless
// counterpart. GNU vectors of the same shape are generic.

typedef __SVInt32_t fixed_int32_t __attribute__((arm_sve_vector_bits(512)));
typedef __SVFloat64_t fixed_float64_t
    __attribute__((arm_sve_vector_bits(512)));
typedef __SVBool_t fixed_bool_t __attribute__((arm_sve_vector_bits(512)));
typedef int gnu_int32_t __attribute__((vector_size(64)));

// CIR-DAG: !rec_with_pred = !cir.struct<"with_pred" packed {data !s8i, pad !u8i, data !cir.vector<8 x !u8i, sve_predicate>}>
// LLVM-DAG: %struct.with_pred = type <{ i8, i8, <8 x i8> }>

fixed_int32_t global_int32;
// CIR-DAG: cir.global external @global_int32 = #cir.zero : !cir.vector<16 x !s32i, sve_data> align(16)
// LLVM-DAG: @global_int32 = global <16 x i32> zeroinitializer, align 16

fixed_float64_t global_float64;
// CIR-DAG: cir.global external @global_float64 = #cir.zero : !cir.vector<8 x !cir.double, sve_data> align(16)
// LLVM-DAG: @global_float64 = global <8 x double> zeroinitializer, align 16

fixed_bool_t global_bool;
// CIR-DAG: cir.global external @global_bool = #cir.zero : !cir.vector<8 x !u8i, sve_predicate> align(2)
// LLVM-DAG: @global_bool = global <8 x i8> zeroinitializer, align 2

gnu_int32_t global_gnu;
// CIR-DAG: cir.global external @global_gnu = #cir.zero : !cir.vector<16 x !s32i> align(16)
// LLVM-DAG: @global_gnu = global <16 x i32> zeroinitializer, align 16

typedef struct {
  char c;
  fixed_bool_t p;
} with_pred;

with_pred global_with_pred;
// CIR-DAG: cir.global external @global_with_pred = #cir.zero : !rec_with_pred align(2)
// LLVM-DAG: @global_with_pred = global %struct.with_pred zeroinitializer, align 2

fixed_int32_t id_fixed_int32(fixed_int32_t v) { return v; }
// LLVM-LABEL: define{{.*}} <vscale x 4 x i32> @id_fixed_int32(
// LLVM-SAME:  <vscale x 4 x i32> noundef %{{[^)]+}})
// LLVM: call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32
// LLVM: call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32

fixed_float64_t id_fixed_float64(fixed_float64_t v) { return v; }
// LLVM-LABEL: define{{.*}} <vscale x 2 x double> @id_fixed_float64(
// LLVM-SAME:  <vscale x 2 x double> noundef %{{[^)]+}})
// LLVM: call <8 x double> @llvm.vector.extract.v8f64.nxv2f64
// LLVM: call <vscale x 2 x double> @llvm.vector.insert.nxv2f64.v8f64

fixed_bool_t id_fixed_bool(fixed_bool_t p) { return p; }
// LLVM-LABEL: define{{.*}} <vscale x 16 x i1> @id_fixed_bool(
// LLVM-SAME:  <vscale x 16 x i1> noundef %{{[^)]+}})
// LLVM: bitcast <vscale x 16 x i1> %{{.*}} to <vscale x 2 x i8>
// LLVM: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8
// LLVM: call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8
// LLVM: bitcast <vscale x 2 x i8> %{{.*}} to <vscale x 16 x i1>

