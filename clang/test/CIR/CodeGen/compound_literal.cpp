// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -Wno-unused-value -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

int foo() {
  int e = (int){1};
  return e;
}

// CIR-DAG: cir.global "private" constant cir_private unnamed_addr @[[FOO4_P:.*]] = #cir.const_record<{#cir.int<5> : !s32i, #cir.int<10> : !s32i}> : !rec_Point
// LLVM-DAG: @[[FOO4_P:.*]] = private unnamed_addr constant %struct.Point { i32 5, i32 10 }

// CIR-LABEL: cir.func internal private @__cxx_global_var_init()
// CIR:   %[[Y:.*]] = cir.get_global @y : !cir.ptr<!s32i>
// CIR:   %[[CL:.*]] = cir.get_global @".compoundliteral" : !cir.ptr<!cir.array<!s32i x 3>>
// CIR:   %[[G:.*]] = cir.get_global @g : !cir.ptr<!s32i>
// CIR:   %[[IDX:.*]] = cir.load align(4) %[[G]] : !cir.ptr<!s32i>, !s32i
// CIR:   %[[IDX64:.*]] = cir.cast integral %[[IDX]] : !s32i -> !s64i
// CIR:   %[[ELEM:.*]] = cir.get_element inbounds %[[CL]][%[[IDX64]] : !s64i] : !cir.ptr<!cir.array<!s32i x 3>> -> !cir.ptr<!s32i>
// CIR:   %[[VAL:.*]] = cir.load align(4) %[[ELEM]] : !cir.ptr<!s32i>, !s32i
// CIR:   cir.store align(4) %[[VAL]], %[[Y]] : !s32i, !cir.ptr<!s32i>
// CIR-DAG: cir.global "private" internal @".compoundliteral" = #cir.const_array<[#cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i]> : !cir.array<!s32i x 3> align(4)
// CIR-DAG: cir.global "private" internal @".compoundliteral.1" = #cir.const_array<[#cir.int<9> : !s32i, #cir.int<10> : !s32i]> : !cir.array<!s32i x 2> align(4)

// LLVM-DAG: @.compoundliteral = internal global [3 x i32] [i32 1, i32 2, i32 3], align 4
// LLVM-DAG: @.compoundliteral.1 = internal global [2 x i32] [i32 9, i32 10], align 4
// OGCG-DAG: @.compoundliteral = internal global [3 x i32] [i32 1, i32 2, i32 3], align 4
// OGCG-DAG: @.compoundliteral.1 = internal global [2 x i32] [i32 9, i32 10], align 4
// LLVM-LABEL: define internal void @__cxx_global_var_init()
// LLVM:   %[[IDX:.*]] = load i32, ptr @g, align 4
// LLVM:   %[[IDX64:.*]] = sext i32 %[[IDX]] to i64
// LLVM:   %[[ELEM:.*]] = getelementptr inbounds [3 x i32], ptr @.compoundliteral, i64 0, i64 %[[IDX64]]
// LLVM:   %[[VAL:.*]] = load i32, ptr %[[ELEM]], align 4
// LLVM:   store i32 %[[VAL]], ptr @y, align 4

// CIR: %[[RET:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<!s32i>
// CIR: %[[INIT:.*]] = cir.alloca "e" {{.*}} init : !cir.ptr<!s32i>
// CIR: %[[COMPOUND:.*]] = cir.alloca ".compoundliteral" {{.*}} init : !cir.ptr<!s32i>
// CIR: %[[VALUE:.*]] = cir.const #cir.int<1> : !s32i
// CIR: cir.store{{.*}} %[[VALUE]], %[[COMPOUND]] : !s32i, !cir.ptr<!s32i>
// CIR: %[[TMP:.*]] = cir.load{{.*}} %[[COMPOUND]] : !cir.ptr<!s32i>, !s32i
// CIR: cir.store{{.*}}  %[[TMP]], %[[INIT]] : !s32i, !cir.ptr<!s32i>
// CIR: %[[TMP_2:.*]] = cir.load{{.*}} %[[INIT]] : !cir.ptr<!s32i>, !s32i
// CIR: cir.store %[[TMP_2]], %[[RET]] : !s32i, !cir.ptr<!s32i>
// CIR: %[[TMP_3:.*]] = cir.load %[[RET]] : !cir.ptr<!s32i>, !s32i
// CIR: cir.return %[[TMP_3]] : !s32i

// LLVM: %[[INIT:.*]] = alloca i32, align 4
// LLVM: %[[COMPOUND:.*]] = alloca i32, align 4
// LLVM: store i32 1, ptr %[[COMPOUND]], align 4
// LLVM: %[[TMP:.*]] = load i32, ptr %[[COMPOUND]], align 4
// LLVM: store i32 %[[TMP]], ptr %[[INIT]], align 4
// LLVM: %[[TMP_2:.*]] = load i32, ptr %[[INIT]], align 4
// LLVM: ret i32 %[[TMP_2]]

// OGCG: %[[INIT:.*]] = alloca i32, align 4
// OGCG: %[[COMPOUND:.*]] = alloca i32, align 4
// OGCG: store i32 1, ptr %[[COMPOUND]], align 4
// OGCG: %[[TMP:.*]] = load i32, ptr %[[COMPOUND]], align 4
// OGCG: store i32 %[[TMP]], ptr %[[INIT]], align 4
// OGCG: %[[TMP_2:.*]] = load i32, ptr %[[INIT]], align 4
// OGCG: ret i32 %[[TMP_2]]

void foo2() {
  int _Complex a = (int _Complex) { 1, 2};
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} init : !cir.ptr<!cir.complex<!s32i>>
// CIR: %[[CL_ADDR:.*]] = cir.alloca ".compoundliteral" {{.*}} : !cir.ptr<!cir.complex<!s32i>>
// CIR: %[[COMPLEX:.*]] = cir.const #cir.const_complex<#cir.int<1> : !s32i, #cir.int<2> : !s32i> : !cir.complex<!s32i>
// CIR: cir.store{{.*}} %[[COMPLEX]], %[[CL_ADDR]] : !cir.complex<!s32i>, !cir.ptr<!cir.complex<!s32i>>
// CIR: %[[TMP:.*]] = cir.load{{.*}} %[[CL_ADDR]] : !cir.ptr<!cir.complex<!s32i>>, !cir.complex<!s32i>
// CIR: cir.store{{.*}} %[[TMP]], %[[A_ADDR]] : !cir.complex<!s32i>, !cir.ptr<!cir.complex<!s32i>>

// LLVM:  %[[A_ADDR:.*]] = alloca { i32, i32 }, align 4
// LLVM: %[[CL_ADDR:.*]] = alloca { i32, i32 }, align 4
// LLVM: store { i32, i32 } { i32 1, i32 2 }, ptr %[[CL_ADDR]], align 4
// LLVM: %[[TMP:.*]] = load { i32, i32 }, ptr %[[CL_ADDR]], align 4
// LLVM: store { i32, i32 } %[[TMP]], ptr %[[A_ADDR]], align 4

// OGCG: %[[A_ADDR:.*]] = alloca { i32, i32 }, align 4
// OGCG: %[[CL_ADDR:.*]] = alloca { i32, i32 }, align 4
// OGCG: %[[CL_REAL_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[CL_ADDR]], i32 0, i32 0
// OGCG: %[[CL_IMAG_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[CL_ADDR]], i32 0, i32 1
// OGCG: store i32 1, ptr %[[CL_REAL_PTR]], align 4
// OGCG: store i32 2, ptr %[[CL_IMAG_PTR]], align 4
// OGCG: %[[CL_REAL_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[CL_ADDR]], i32 0, i32 0
// OGCG: %[[CL_REAL:.*]] = load i32, ptr %[[CL_REAL_PTR]], align 4
// OGCG: %[[CL_IMAG_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[CL_ADDR]], i32 0, i32 1
// OGCG: %[[CL_IMAG:.*]] = load i32, ptr %[[CL_IMAG_PTR]], align 4
// OGCG: %[[A_REAL_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[A_ADDR]], i32 0, i32 0
// OGCG: %[[A_IMAG_PTR:.*]] = getelementptr inbounds nuw { i32, i32 }, ptr %[[A_ADDR]], i32 0, i32 1
// OGCG: store i32 %[[CL_REAL]], ptr %[[A_REAL_PTR]], align 4
// OGCG: store i32 %[[CL_IMAG]], ptr %[[A_IMAG_PTR]], align 4

void foo3() {
  typedef int vi4 __attribute__((vector_size(16)));
  auto a = (vi4){10, 20, 30, 40};
}

// CIR: %[[A_ADDR:.*]] = cir.alloca "a" {{.*}} init : !cir.ptr<!cir.vector<4 x !s32i>>
// CIR: %[[VEC:.*]] = cir.const #cir.const_vector<[#cir.int<10> : !s32i, #cir.int<20> : !s32i, #cir.int<30> : !s32i, #cir.int<40> : !s32i]> : !cir.vector<4 x !s32i>
// CIR: cir.store{{.*}} %[[VEC]], %[[A_ADDR]] : !cir.vector<4 x !s32i>, !cir.ptr<!cir.vector<4 x !s32i>>

// LLVM: %[[A_ADDR:.*]] = alloca <4 x i32>, align 16
// LLVM: store <4 x i32> <i32 10, i32 20, i32 30, i32 40>, ptr %[[A_ADDR]], align 16

// FIXME: OGCG emits a temporary compound literal in this case because it omits
//        vector types from the check for aggregate constants in
//        EmitAutoVarAlloca. This looks like an oversight in OGCG because the
//        code to emit a constant in EmitStoresForConstant specifically looks
//        for vector types in OGCG.

// OGCG:  %[[A_ADDR:.*]] = alloca <4 x i32>, align 16
// OGCG: %[[CL_ADDR:.*]] = alloca <4 x i32>, align 16
// OGCG: store <4 x i32> <i32 10, i32 20, i32 30, i32 40>, ptr %[[CL_ADDR]], align 16
// OGCG: %[[TMP:.*]] = load <4 x i32>, ptr %[[CL_ADDR]], align 16
// OGCG: store <4 x i32> %[[TMP]], ptr %[[A_ADDR]], align 16

struct Point {
  int x, y;
};

void foo4() {
  Point p = (Point){5, 10};
}

// CIR-LABEL: @_Z4foo4v
// CIR:   %[[P:.*]] = cir.alloca "p" {{.*}} init : !cir.ptr<!rec_Point>
// CIR:   %[[CONST:.*]] = cir.get_global @[[FOO4_P]] : !cir.ptr<!rec_Point>
// CIR:   cir.copy %[[CONST]] to %[[P]] : !cir.ptr<!rec_Point>

// LLVM-LABEL: @_Z4foo4v
// LLVM:   %[[P:.*]] = alloca %struct.Point
// LLVM:   call void @llvm.memcpy{{.*}}(ptr align 4 %[[P]], ptr align 4 @[[FOO4_P]]

// OGCG-LABEL: @_Z4foo4v
// OGCG:   %[[P:.*]] = alloca %struct.Point
// OGCG:   call void @llvm.memcpy{{.*}}(ptr{{.*}} %[[P]], ptr{{.*}} @__const._Z4foo4v.p

int g = 0;
int y = ((int[]){1, 2, 3})[g];

// OGCG-LABEL: define internal void @__cxx_global_var_init()
// OGCG:   %[[IDX:.*]] = load i32, ptr @g, align 4
// OGCG:   %[[IDX64:.*]] = sext i32 %[[IDX]] to i64
// OGCG:   %[[ELEM:.*]] = getelementptr inbounds [3 x i32], ptr @.compoundliteral, i64 0, i64 %[[IDX64]]
// OGCG:   %[[VAL:.*]] = load i32, ptr %[[ELEM]], align 4
// OGCG:   store i32 %[[VAL]], ptr @y, align 4

struct A {
  int x = ((int[]){9, 10})[g];
  A();
  A(int);
};
A::A() {}
A::A(int) {}

// CIR-LABEL: cir.func {{.*}} @_ZN1AC2Ev
// CIR:   %{{.*}} = cir.get_global @".compoundliteral.1" : !cir.ptr<!cir.array<!s32i x 2>>
// CIR-LABEL: cir.func {{.*}} @_ZN1AC2Ei
// CIR:   %{{.*}} = cir.get_global @".compoundliteral.1" : !cir.ptr<!cir.array<!s32i x 2>>

// LLVM-LABEL: define {{.*}} @_ZN1AC2Ev
// LLVM:   %{{.*}} = getelementptr inbounds [2 x i32], ptr @.compoundliteral.1, i64 0, i64 %{{.*}}
// LLVM-LABEL: define {{.*}} @_ZN1AC2Ei
// LLVM:   %{{.*}} = getelementptr inbounds [2 x i32], ptr @.compoundliteral.1, i64 0, i64 %{{.*}}

// OGCG-LABEL: define {{.*}} @_ZN1AC2Ev
// OGCG:   %{{.*}} = getelementptr inbounds [2 x i32], ptr @.compoundliteral.1, i64 0, i64 %{{.*}}
// OGCG-LABEL: define {{.*}} @_ZN1AC2Ei
// OGCG:   %{{.*}} = getelementptr inbounds [2 x i32], ptr @.compoundliteral.1, i64 0, i64 %{{.*}}
