// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -fclangir -emit-cir -o %t.cir %s
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -fclangir -emit-llvm -o %t-cir.ll %s
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -mvscale-min=4 -mvscale-max=4 -emit-llvm -o %t.ll %s
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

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
// CIR-LABEL: cir.func{{.*}} @id_fixed_int32(
// CIR-SAME:  %[[ARG:.*]]: !cir.vector<[4] x !s32i, sve_data> {llvm.noundef}{{.*}}) -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   %[[V:.*]] = cir.cast bitcast %[[ARG]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>
// CIR:   %[[V_ADDR:.*]] = cir.alloca "v" {{.*}} : !cir.ptr<!cir.vector<16 x !s32i, sve_data>>
// CIR:   cir.store %[[V]], %[[V_ADDR]]
// CIR:   %[[RET:.*]] = cir.load %{{.*}} : !cir.ptr<!cir.vector<16 x !s32i, sve_data>>, !cir.vector<16 x !s32i, sve_data>
// CIR:   %[[RET_CAST:.*]] = cir.cast bitcast %[[RET]] : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   cir.return %[[RET_CAST]] : !cir.vector<[4] x !s32i, sve_data>

// LLVM-LABEL: define{{.*}} <vscale x 4 x i32> @id_fixed_int32(
// LLVM-SAME:  <vscale x 4 x i32> noundef %{{[^)]+}})
// LLVM: call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32
// LLVM: call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32

fixed_float64_t id_fixed_float64(fixed_float64_t v) { return v; }
// CIR-LABEL: cir.func{{.*}} @id_fixed_float64(
// CIR-SAME:  %[[ARG:.*]]: !cir.vector<[2] x !cir.double, sve_data> {llvm.noundef}{{.*}}) -> !cir.vector<[2] x !cir.double, sve_data>
// CIR:   %[[V:.*]] = cir.cast bitcast %[[ARG]] : !cir.vector<[2] x !cir.double, sve_data> -> !cir.vector<8 x !cir.double, sve_data>
// CIR:   %[[V_ADDR:.*]] = cir.alloca "v" {{.*}} : !cir.ptr<!cir.vector<8 x !cir.double, sve_data>>
// CIR:   cir.store %[[V]], %[[V_ADDR]]
// CIR:   %[[RET:.*]] = cir.load %{{.*}} : !cir.ptr<!cir.vector<8 x !cir.double, sve_data>>, !cir.vector<8 x !cir.double, sve_data>
// CIR:   %[[RET_CAST:.*]] = cir.cast bitcast %[[RET]] : !cir.vector<8 x !cir.double, sve_data> -> !cir.vector<[2] x !cir.double, sve_data>
// CIR:   cir.return %[[RET_CAST]] : !cir.vector<[2] x !cir.double, sve_data>

// LLVM-LABEL: define{{.*}} <vscale x 2 x double> @id_fixed_float64(
// LLVM-SAME:  <vscale x 2 x double> noundef %{{[^)]+}})
// LLVM: call <8 x double> @llvm.vector.extract.v8f64.nxv2f64
// LLVM: call <vscale x 2 x double> @llvm.vector.insert.nxv2f64.v8f64

fixed_bool_t id_fixed_bool(fixed_bool_t p) { return p; }
// CIR-LABEL: cir.func{{.*}} @id_fixed_bool(
// CIR-SAME:  %[[ARG:.*]]: !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> {llvm.noundef}{{.*}}) -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   %[[P:.*]] = cir.cast bitcast %[[ARG]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>
// CIR:   %[[P_ADDR:.*]] = cir.alloca "p" {{.*}} : !cir.ptr<!cir.vector<8 x !u8i, sve_predicate>>
// CIR:   cir.store %[[P]], %[[P_ADDR]]
// CIR:   %[[RET:.*]] = cir.load %{{.*}} : !cir.ptr<!cir.vector<8 x !u8i, sve_predicate>>, !cir.vector<8 x !u8i, sve_predicate>
// CIR:   %[[RET_CAST:.*]] = cir.cast bitcast %[[RET]] : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   cir.return %[[RET_CAST]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>

// LLVM-LABEL: define{{.*}} <vscale x 16 x i1> @id_fixed_bool(
// LLVM-SAME:  <vscale x 16 x i1> noundef %{{[^)]+}})
// LLVM: bitcast <vscale x 16 x i1> %{{.*}} to <vscale x 2 x i8>
// LLVM: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8
// LLVM: call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8
// LLVM: bitcast <vscale x 2 x i8> %{{.*}} to <vscale x 16 x i1>

__SVInt32_t sizeless_callee_int32(__SVInt32_t x) { return x; }
__SVBool_t sizeless_callee_bool(__SVBool_t x) { return x; }

// A caller passes a fixed-length argument as its scalable counterpart and
// converts a fixed-length result back from the scalable return value.

fixed_int32_t fixed_caller_int32(fixed_int32_t x) {
  return id_fixed_int32(x);
}
// CIR-LABEL: cir.func{{.*}} @fixed_caller_int32(
// CIR:   %[[ARG:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   %[[CALL:.*]] = cir.call @id_fixed_int32(%[[ARG]]) : (!cir.vector<[4] x !s32i, sve_data> {llvm.noundef}) -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   cir.cast bitcast %[[CALL]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>

// LLVM-LABEL: define{{.*}} <vscale x 4 x i32> @fixed_caller_int32(
// LLVM-SAME:  <vscale x 4 x i32> noundef %{{[^)]+}})
// LLVM: %[[ARG:.*]] = call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %{{.*}}, i64 0)
// LLVM: %[[CALL:.*]] = call <vscale x 4 x i32> @id_fixed_int32(<vscale x 4 x i32> noundef %[[ARG]])
// LLVM: call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32(<vscale x 4 x i32> %[[CALL]], i64 0)

fixed_int32_t fixed_caller_sizeless_int32(fixed_int32_t x) {
  return sizeless_callee_int32(x);
}
// CIR-LABEL: cir.func{{.*}} @fixed_caller_sizeless_int32(
// CIR:   %[[ARG:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   %[[CALL:.*]] = cir.call @sizeless_callee_int32(%[[ARG]]) : (!cir.vector<[4] x !s32i, sve_data>) -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   cir.cast bitcast %[[CALL]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>

// LLVM-LABEL: define{{.*}} <vscale x 4 x i32> @fixed_caller_sizeless_int32(
// LLVM: %[[ARG:.*]] = call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %{{.*}}, i64 0)
// LLVM: %[[CALL:.*]] = call <vscale x 4 x i32> @sizeless_callee_int32(<vscale x 4 x i32> %[[ARG]])
// LLVM: call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32(<vscale x 4 x i32> %[[CALL]], i64 0)

__SVInt32_t sizeless_caller_int32(__SVInt32_t x) {
  return id_fixed_int32(x);
}
// CIR-LABEL: cir.func{{.*}} @sizeless_caller_int32(
// CIR:   %[[FIXED:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>
// CIR:   %[[ARG:.*]] = cir.cast bitcast %[[FIXED]] : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
// CIR:   %[[CALL:.*]] = cir.call @id_fixed_int32(%[[ARG]])
// CIR:   %[[RET:.*]] = cir.cast bitcast %[[CALL]] : !cir.vector<[4] x !s32i, sve_data> -> !cir.vector<16 x !s32i, sve_data>
// CIR:   cir.cast bitcast %[[RET]] : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>

// LLVM-LABEL: define{{.*}} <vscale x 4 x i32> @sizeless_caller_int32(
// LLVM: call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32
// LLVM: %[[ARG:.*]] = call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %{{.*}}, i64 0)
// LLVM: %[[CALL:.*]] = call <vscale x 4 x i32> @id_fixed_int32(<vscale x 4 x i32> noundef %[[ARG]])
// LLVM: %[[RET:.*]] = call <16 x i32> @llvm.vector.extract.v16i32.nxv4i32(<vscale x 4 x i32> %[[CALL]], i64 0)
// LLVM: call <vscale x 4 x i32> @llvm.vector.insert.nxv4i32.v16i32(<vscale x 4 x i32> poison, <16 x i32> %[[RET]], i64 0)

// A fixed_bool_t result is converted from svbool_t with a bitcast and
// llvm.vector.extract in the CIR pipeline. OGCG stores the svbool_t result to
// memory and loads it as <8 x i8>.

fixed_bool_t fixed_caller_bool(fixed_bool_t p) {
  return id_fixed_bool(p);
}
// CIR-LABEL: cir.func{{.*}} @fixed_caller_bool(
// CIR:   %[[ARG:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   %[[CALL:.*]] = cir.call @id_fixed_bool(%[[ARG]]) : (!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> {llvm.noundef}) -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   cir.cast bitcast %[[CALL]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>

// LLVM-LABEL: define{{.*}} <vscale x 16 x i1> @fixed_caller_bool(
// LLVM-SAME:  <vscale x 16 x i1> noundef %{{[^)]+}})
// LLVM: %[[INS:.*]] = call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8(<vscale x 2 x i8> poison, <8 x i8> %{{.*}}, i64 0)
// LLVM: %[[ARG:.*]] = bitcast <vscale x 2 x i8> %[[INS]] to <vscale x 16 x i1>
// LLVM: %[[CALL:.*]] = call <vscale x 16 x i1> @id_fixed_bool(<vscale x 16 x i1> noundef %[[ARG]])
// LLVMCIR: %[[BYTES:.*]] = bitcast <vscale x 16 x i1> %[[CALL]] to <vscale x 2 x i8>
// LLVMCIR: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8(<vscale x 2 x i8> %[[BYTES]], i64 0)
// OGCG:    store <vscale x 16 x i1> %[[CALL]], ptr %[[TMP:.*]], align 2
// OGCG:    load <8 x i8>, ptr %[[TMP]], align 2

fixed_bool_t fixed_caller_sizeless_bool(fixed_bool_t p) {
  return sizeless_callee_bool(p);
}
// CIR-LABEL: cir.func{{.*}} @fixed_caller_sizeless_bool(
// CIR:   %[[ARG:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   %[[CALL:.*]] = cir.call @sizeless_callee_bool(%[[ARG]]) : (!cir.vector<[16] x !cir.int<u, 1>, sve_predicate>) -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   cir.cast bitcast %[[CALL]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>

// LLVM-LABEL: define{{.*}} <vscale x 16 x i1> @fixed_caller_sizeless_bool(
// LLVM: %[[INS:.*]] = call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8(<vscale x 2 x i8> poison, <8 x i8> %{{.*}}, i64 0)
// LLVM: %[[ARG:.*]] = bitcast <vscale x 2 x i8> %[[INS]] to <vscale x 16 x i1>
// LLVM: %[[CALL:.*]] = call <vscale x 16 x i1> @sizeless_callee_bool(<vscale x 16 x i1> %[[ARG]])
// LLVM: %[[BYTES:.*]] = bitcast <vscale x 16 x i1> %[[CALL]] to <vscale x 2 x i8>
// LLVM: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8(<vscale x 2 x i8> %[[BYTES]], i64 0)

__SVBool_t sizeless_caller_bool(__SVBool_t p) {
  return id_fixed_bool(p);
}
// CIR-LABEL: cir.func{{.*}} @sizeless_caller_bool(
// CIR:   %[[FIXED:.*]] = cir.cast bitcast %{{.*}} : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>
// CIR:   %[[ARG:.*]] = cir.cast bitcast %[[FIXED]] : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
// CIR:   %[[CALL:.*]] = cir.call @id_fixed_bool(%[[ARG]])
// CIR:   %[[RET:.*]] = cir.cast bitcast %[[CALL]] : !cir.vector<[16] x !cir.int<u, 1>, sve_predicate> -> !cir.vector<8 x !u8i, sve_predicate>
// CIR:   cir.cast bitcast %[[RET]] : !cir.vector<8 x !u8i, sve_predicate> -> !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>

// LLVM-LABEL: define{{.*}} <vscale x 16 x i1> @sizeless_caller_bool(
// LLVM: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8
// LLVM: %[[INS:.*]] = call <vscale x 2 x i8> @llvm.vector.insert.nxv2i8.v8i8(<vscale x 2 x i8> poison, <8 x i8> %{{.*}}, i64 0)
// LLVM: %[[ARG:.*]] = bitcast <vscale x 2 x i8> %[[INS]] to <vscale x 16 x i1>
// LLVM: %[[CALL:.*]] = call <vscale x 16 x i1> @id_fixed_bool(<vscale x 16 x i1> noundef %[[ARG]])
// LLVMCIR: %[[BYTES:.*]] = bitcast <vscale x 16 x i1> %[[CALL]] to <vscale x 2 x i8>
// LLVMCIR: call <8 x i8> @llvm.vector.extract.v8i8.nxv2i8(<vscale x 2 x i8> %[[BYTES]], i64 0)
// OGCG:    store <vscale x 16 x i1> %[[CALL]], ptr %[[TMP:.*]], align 2
// OGCG:    load <8 x i8>, ptr %[[TMP]], align 2
// LLVM: bitcast <vscale x 2 x i8> %{{.*}} to <vscale x 16 x i1>

