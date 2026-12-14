// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=OGCG --input-file=%t.ll %s

struct S { int a; };
struct Z { int a; int b; };

// Global constants for the OGCG version.
// OGCG: @[[B1_BASE:.*]] = private constant %struct.B1.base <{ i64 -1, i32 0 }>, align 8
// OGCG: @[[B2:.*]] = private constant %struct.B2 { [3 x i64] [i64 -1, i64 -1, i64 -1] }, align 8
// OGCG: @[[VB:.*]] = private constant %struct.VB { i64 -1 }, align 8

// A base with a data member pointer. B1 is not POD, so its tail padding is
// reusable: it has size 16 but non-virtual size 12, and D1::c lives at offset
// 12. The store is of the base-subobject type, so it doesn't overwrite D1::c.
struct B1 {
  int S::*p;
private:
  int x;
};
struct D1 : B1 {
  D1();
  char c;
};
D1::D1() : B1() {}

// CIR-LABEL: cir.func {{.*}}@_ZN2D1C2Ev(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [0] : !cir.ptr<!rec_D1> -> !cir.ptr<!rec_B1>
// CIR:         %[[DST:.*]] = cir.cast bitcast %[[BASE]] : !cir.ptr<!rec_B1> -> !cir.ptr<!rec_B12Ebase>
// CIR:         %[[NULL:.*]] = cir.const #cir.const_record<{#cir.int<-1> : !s64i, #cir.int<0> : !s32i}> : !rec_B12Ebase
// CIR:         cir.store align(8) %[[NULL]], %[[DST]] : !rec_B12Ebase, !cir.ptr<!rec_B12Ebase>
// LLVM-LABEL: define {{.*}}void @_ZN2D1C2Ev(
// LLVM:         store %struct.B1.base <{ i64 -1, i32 0 }>, ptr %{{.*}}, align 8
// OGCG-LABEL: define {{.*}}void @_ZN2D1C2Ev(
// OGCG:         call void @llvm.memcpy.p0.p0.i64(ptr align 8 %{{.*}}, ptr align 8 @[[B1_BASE]], i64 12, i1 false)

// A base with an array of data member pointers.
struct B2 {
  int S::*arr[3];
};
struct D2 : B2 {
  D2();
  int y;
};
D2::D2() : B2() {}

// CIR-LABEL: cir.func {{.*}}@_ZN2D2C2Ev(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [0] : !cir.ptr<!rec_D2> -> !cir.ptr<!rec_B2>
// CIR:         %[[NULL:.*]] = cir.const #cir.const_record<{#cir.const_array<[#cir.int<-1> : !s64i, #cir.int<-1> : !s64i, #cir.int<-1> : !s64i]> : !cir.array<!s64i x 3>}> : !rec_B2
// CIR:         cir.store align(8) %[[NULL]], %[[BASE]] : !rec_B2, !cir.ptr<!rec_B2>
// LLVM-LABEL: define {{.*}}void @_ZN2D2C2Ev(
// LLVM:         store %struct.B2 { [3 x i64] [i64 -1, i64 -1, i64 -1] }, ptr %{{.*}}, align 8
// OGCG-LABEL: define {{.*}}void @_ZN2D2C2Ev(
// OGCG:         call void @llvm.memcpy.p0.p0.i64(ptr align 8 %{{.*}}, ptr align 8 @[[B2]], i64 24, i1 false)

// An all-zero base is stored the same way.
struct B3 {
  int x;
  int y;
};
struct D3 : B3 {
  D3();
  int z;
};
D3::D3() : B3() {}

// CIR-LABEL: cir.func {{.*}}@_ZN2D3C2Ev(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [0] : !cir.ptr<!rec_D3> -> !cir.ptr<!rec_B3>
// CIR:         %[[NULL:.*]] = cir.const #cir.const_record<{#cir.int<0> : !s32i, #cir.int<0> : !s32i}> : !rec_B3
// CIR:         cir.store align(4) %[[NULL]], %[[BASE]] : !rec_B3, !cir.ptr<!rec_B3>
// LLVM-LABEL: define {{.*}}void @_ZN2D3C2Ev(
// LLVM:         store %struct.B3 zeroinitializer, ptr %{{.*}}, align 4
// OGCG-LABEL: define {{.*}}void @_ZN2D3C2Ev(
// OGCG:         call void @llvm.memset.p0.i64(ptr align 4 %{{.*}}, i8 0, i64 8, i1 false)

// A non-virtual base with a data member pointer in a class with a virtual base.
struct VB {
  int S::*p;
};
struct D4 : virtual Z, VB {
  D4();
};
D4::D4() : VB() {}

// CIR-LABEL: cir.func {{.*}}@_ZN2D4C2Ev(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [8] : !cir.ptr<!rec_D4> -> !cir.ptr<!rec_VB>
// CIR:         %[[NULL:.*]] = cir.const #cir.const_record<{#cir.int<-1> : !s64i}> : !rec_VB
// CIR:         cir.store align(8) %[[NULL]], %[[BASE]] : !rec_VB, !cir.ptr<!rec_VB>
// LLVM-LABEL: define {{.*}}void @_ZN2D4C2Ev(
// LLVM:         store %struct.VB { i64 -1 }, ptr %{{.*}}, align 8
// OGCG-LABEL: define {{.*}}void @_ZN2D4C2Ev(
// OGCG:         call void @llvm.memcpy.p0.p0.i64(ptr align 8 %{{.*}}, ptr align 8 @[[VB]], i64 8, i1 false)

// A zero-initializable base with a virtual base: only the non-virtual size
// (12, not the complete size) is stored, as the virtual base A5 is initialized
// first by the most derived class.
struct A5 { int a; A5(); A5(int); };
struct B5 : virtual A5 { int b; };
struct C5 : B5 { C5(); };
C5::C5() : A5(3), B5() {}

// CIR-LABEL: cir.func {{.*}}@_ZN2C5C2Ev(
// CIR:         %[[BASE:.*]] = cir.base_class_addr nonnull %{{.*}} [0] : !cir.ptr<!rec_C5> -> !cir.ptr<!rec_B5>
// CIR:         %[[DST:.*]] = cir.cast bitcast %[[BASE]] : !cir.ptr<!rec_B5> -> !cir.ptr<!rec_B52Ebase>
// CIR:         %[[NULL:.*]] = cir.const #cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i}> : !rec_B52Ebase
// CIR:         cir.store align(8) %[[NULL]], %[[DST]] : !rec_B52Ebase, !cir.ptr<!rec_B52Ebase>
// LLVM-LABEL: define {{.*}}void @_ZN2C5C2Ev(
// LLVM:         store %struct.B5.base zeroinitializer, ptr %{{.*}}, align 8
// OGCG-LABEL: define {{.*}}void @_ZN2C5C2Ev(
// OGCG:         call void @llvm.memset.p0.i64(ptr align 8 %{{.*}}, i8 0, i64 12, i1 false)
