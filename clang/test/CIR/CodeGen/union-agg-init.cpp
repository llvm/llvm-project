// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM,LLVMCIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM,OGCG --input-file=%t.ll %s

union PtrToIntUnion { int id; char *str; };
struct Base { int b; };
struct Derived : Base { union PtrToIntUnion u; };
struct DerivedFromDerived : Derived { int i; };
Derived derived = { { 1 }, { 2 } };
// CIR: cir.global external @derived = #cir.const_record<{#cir.const_record<{#cir.int<1> : !s32i}> : !rec_Base, #cir.const_record<{#cir.int<2> : !s32i}> : !rec_PtrToIntUnion}> : !rec_Derived
// LLVMCIR: @derived = global { %struct.Base, [4 x i8], { i32, [4 x i8] } } { %struct.Base { i32 1 }, [4 x i8] zeroinitializer, { i32, [4 x i8] } { i32 2, [4 x i8] zeroinitializer } }
// OGCG: @derived = global { i32, [4 x i8], { i32, [4 x i8] } } { i32 1, [4 x i8] undef, { i32, [4 x i8] } { i32 2, [4 x i8] undef } }, align 8
DerivedFromDerived derivedFromDerived = { { { 1 }, { 2 } }, 3};
// CIR: cir.global external @derivedFromDerived = #cir.const_record<{#cir.const_record<{#cir.const_record<{#cir.int<1> : !s32i}> : !rec_Base, #cir.const_record<{#cir.int<2> : !s32i}> : !rec_PtrToIntUnion}> : !rec_Derived, #cir.int<3> : !s32i, #cir.zero : !cir.array<!u8i x 4>}> : !rec_DerivedFromDerived
// LLVMCIR: @derivedFromDerived = global <{ { %struct.Base, [4 x i8], { i32, [4 x i8] } }, i32, [4 x i8] }> <{ { %struct.Base, [4 x i8], { i32, [4 x i8] } } { %struct.Base { i32 1 }, [4 x i8] zeroinitializer, { i32, [4 x i8] } { i32 2, [4 x i8] zeroinitializer } }, i32 3, [4 x i8] zeroinitializer }>
// OGCG: @derivedFromDerived = global { i32, [4 x i8], { i32, [4 x i8] }, i32, [4 x i8] } { i32 1, [4 x i8] undef, { i32, [4 x i8] } { i32 2, [4 x i8] undef }, i32 3, [4 x i8] undef }, align 8

typedef union vec3 {
  struct { double x, y, z; };
  double component[3];
} vec3;

// In C++ mode, this doesn't do zero padding.
extern "C" vec3 ret_vec3() {
  // CIR-LABEL: cir.func {{.*}} @ret_vec3
  // CIR-SAME: (%[[RET_ALLOCA:.*]]: !cir.ptr<!rec_vec3> {{.*}}llvm.sret = !rec_vec3{{.*}})
  // CIR: %[[GET_ANON:.*]] = cir.get_member %[[RET_ALLOCA]][0] {name = ""}
  // CIR: %[[GET_X:.*]] = cir.get_member %[[GET_ANON]][0] {name = "x"}
  // CIR: %[[FIVE:.*]] = cir.const #cir.fp<5.{{.*}}> : !cir.double
  // CIR: cir.store{{.*}} %[[FIVE]], %[[GET_X]]
  // CIR: %[[GET_Y:.*]] = cir.get_member %[[GET_ANON]][1] {name = "y"}
  // CIR: %[[ZERO:.*]] = cir.const #cir.fp<0.{{.*}}> : !cir.double
  // CIR: cir.store{{.*}} %[[ZERO]], %[[GET_Y]]
  // CIR: %[[GET_Z:.*]] = cir.get_member %[[GET_ANON]][2] {name = "z"}
  // CIR: %[[ZERO:.*]] = cir.const #cir.fp<0.{{.*}}> : !cir.double
  // CIR: cir.store{{.*}} %[[ZERO]], %[[GET_Z]]

  // LLVM-LABEL: define dso_local void @ret_vec3
  // LLVM-SAME: (ptr dead_on_unwind noalias writable sret(%union.vec3) align 8 %[[RET_ALLOCA:.*]])
  // LLVMCIR: %[[GET_X:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i32 0, i32 0
  // OGCG:    %[[GET_X:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i64 0
  // LLVM: store double 5{{.*}}, ptr %[[GET_X]]
  // LLVMCIR: %[[GET_Y:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i32 0, i32 1
  // OGCG:    %[[GET_Y:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i64 8
  // LLVM: store double 0{{.*}}, ptr %[[GET_Y]]
  // LLVMCIR: %[[GET_Z:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i32 0, i32 2
  // OGCG:    %[[GET_Z:.*]] = getelementptr {{.*}}, ptr %[[RET_ALLOCA]], i64 16
  // LLVM: store double 0{{.*}}, ptr %[[GET_Z]]
  return (vec3) {{ .x = 5.0 }};
}

typedef union Trivial {
  int a;
} Trivial;

extern "C" Trivial ret_trivial() { return {}; }
  // CIR-LABEL: cir.func {{.*}} @ret_trivial() -> !s32i
  // CIR: %[[RET_ALLOCA:.*]] = cir.alloca "" {{.*}} return_slot : !cir.ptr<!rec_Trivial>
  // CIR: %[[GET_A:.*]] = cir.get_member %[[RET_ALLOCA]][0] {name = "a"}
  // CIR: %[[ZERO:.*]] = cir.const #cir.int<0>
  // CIR: cir.store{{.*}} %[[ZERO]], %[[GET_A]]
  // CIR: %[[RET_I32:.*]] = cir.cast bitcast %[[RET_ALLOCA]] : !cir.ptr<!rec_Trivial> -> !cir.ptr<!s32i>
  // CIR-NEXT: %[[RET:.*]] = cir.load align(4) %[[RET_I32]] : !cir.ptr<!s32i>, !s32i
  // CIR-NEXT: cir.return %[[RET]] : !s32i

  // LLVM-LABEL: define dso_local i32 @ret_trivial()
  // LLVM: %[[RET_ALLOCA:.*]] = alloca %union.Trivial
  // LLVM: store i32 0, ptr %[[RET_ALLOCA]]
  // LLVMCIR: %[[RET:.*]] = load i32, ptr %[[RET_ALLOCA]], align 4
  // OGCG: %[[COERCE_DIVE:.*]] = getelementptr inbounds nuw i8, ptr %[[RET_ALLOCA]], i64 0
  // OGCG: %[[RET:.*]] = load i32, ptr %[[COERCE_DIVE]]
  // LLVM: ret i32 %[[RET]]
