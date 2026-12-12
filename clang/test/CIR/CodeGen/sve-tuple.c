// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme2 -fclangir -emit-cir -o %t.cir %s
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme2 -fclangir -emit-llvm -o %t-cir.ll %s
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -target-feature +sve \
// RUN:   -target-feature +sme2 -emit-llvm -o %t.ll %s
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// REQUIRES: aarch64-registered-target

void tuple_types(void) {
  __clang_svint8x2_t i8x2;
  __clang_svuint16x3_t u16x3;
  __clang_svfloat64x4_t f64x4;
  __clang_svbfloat16x2_t bf16x2;
  __clang_svmfloat8x3_t mf8x3;
  __clang_svboolx2_t bx2;
  __clang_svboolx4_t bx4;
}

// CIR-LABEL: cir.func {{.*}} @tuple_types()
// CIR:         cir.alloca "i8x2" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[16] x !s8i, sve_data> x 2>>
// CIR:         cir.alloca "u16x3" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[8] x !u16i, sve_data> x 3>>
// CIR:         cir.alloca "f64x4" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[2] x !cir.double, sve_data> x 4>>
// CIR:         cir.alloca "bf16x2" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[8] x !cir.bf16, sve_data> x 2>>
// CIR:         cir.alloca "mf8x3" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[16] x !cir.mfp8, sve_data> x 3>>
// CIR:         cir.alloca "bx2" align(2) : !cir.ptr<!cir.sve_tuple<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> x 2>>
// CIR:         cir.alloca "bx4" align(2) : !cir.ptr<!cir.sve_tuple<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> x 4>>

// LLVM-LABEL: define dso_local void @tuple_types()
// LLVM:         alloca { <vscale x 16 x i8>, <vscale x 16 x i8> }, align 16
// LLVM:         alloca { <vscale x 8 x i16>, <vscale x 8 x i16>, <vscale x 8 x i16> }, align 16
// LLVM:         alloca { <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double>, <vscale x 2 x double> }, align 16
// LLVM:         alloca { <vscale x 8 x bfloat>, <vscale x 8 x bfloat> }, align 16
// LLVM:         alloca { <vscale x 16 x i8>, <vscale x 16 x i8>, <vscale x 16 x i8> }, align 16
// LLVM:         alloca { <vscale x 16 x i1>, <vscale x 16 x i1> }, align 2
// LLVM:         alloca { <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i1> }, align 2

void copy_tuple(void) {
  __clang_svint32x2_t a;
  __clang_svint32x2_t b = a;
}

// CIR-LABEL: cir.func {{.*}} @copy_tuple()
// CIR:         %[[A:.*]] = cir.alloca "a" align(16) : !cir.ptr<!cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>>
// CIR:         %[[B:.*]] = cir.alloca "b" align(16) init : !cir.ptr<!cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>>
// CIR:         %[[VAL:.*]] = cir.load align(16) %[[A]] : !cir.ptr<!cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>>, !cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>
// CIR:         cir.store align(16) %[[VAL]], %[[B]] : !cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>, !cir.ptr<!cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>>

// LLVM-LABEL: define dso_local void @copy_tuple()
// LLVM:         %[[A:.*]] = alloca { <vscale x 4 x i32>, <vscale x 4 x i32> }, align 16
// LLVM:         %[[B:.*]] = alloca { <vscale x 4 x i32>, <vscale x 4 x i32> }, align 16
// LLVM:         %[[VAL:.*]] = load { <vscale x 4 x i32>, <vscale x 4 x i32> }, ptr %[[A]], align 16
// LLVM:         store { <vscale x 4 x i32>, <vscale x 4 x i32> } %[[VAL]], ptr %[[B]], align 16

void zero_tuple(void) {
  __clang_svfloat32x3_t f = {};
  __clang_svboolx2_t p = {};
}

// CIR-LABEL: cir.func {{.*}} @zero_tuple()
// CIR:         %[[F:.*]] = cir.alloca "f" align(16) init : !cir.ptr<!cir.sve_tuple<!cir.vector<[4] x !cir.float, sve_data> x 3>>
// CIR:         %[[P:.*]] = cir.alloca "p" align(2) init : !cir.ptr<!cir.sve_tuple<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> x 2>>
// CIR:         %[[FZERO:.*]] = cir.const #cir.zero : !cir.sve_tuple<!cir.vector<[4] x !cir.float, sve_data> x 3>
// CIR:         cir.store align(16) %[[FZERO]], %[[F]]
// CIR:         %[[PZERO:.*]] = cir.const #cir.zero : !cir.sve_tuple<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> x 2>
// CIR:         cir.store align(2) %[[PZERO]], %[[P]]

// LLVM-LABEL: define dso_local void @zero_tuple()
// LLVM:         %[[F:.*]] = alloca { <vscale x 4 x float>, <vscale x 4 x float>, <vscale x 4 x float> }, align 16
// LLVM:         %[[P:.*]] = alloca { <vscale x 16 x i1>, <vscale x 16 x i1> }, align 2
// LLVM:         store { <vscale x 4 x float>, <vscale x 4 x float>, <vscale x 4 x float> } zeroinitializer, ptr %[[F]], align 16
// LLVM:         store { <vscale x 16 x i1>, <vscale x 16 x i1> } zeroinitializer, ptr %[[P]], align 2
