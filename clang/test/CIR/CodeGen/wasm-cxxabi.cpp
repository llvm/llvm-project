// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,CIR32
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,CIR-LLVM -DW=i32 -DOFFSET=4
// RUN: %clang_cc1 -triple wasm32-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,OGCG -DW=i32 -DOFFSET=4
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -fclangir -emit-cir %s -o - | FileCheck %s --check-prefixes=CIR,CIR64
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,CIR-LLVM -DW=i64 -DOFFSET=8
// RUN: %clang_cc1 -triple wasm64-unknown-unknown -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,OGCG -DW=i64 -DOFFSET=8
// RUN: not %clang_cc1 -triple wasm32-unknown-unknown -fclangir -emit-cir -fexceptions -fcxx-exceptions \
// RUN:   -exception-model=wasm -target-feature +exception-handling %s -o - 2>&1 | FileCheck %s --check-prefix=EH

// EH: error: {{.*}}WebAssembly exception handling

struct A {
  A();
  ~A();
  virtual void first();
  virtual void f();
};

A::A() {}
A::~A() {}

void (A::*member)() = &A::f;

// CIR32-DAG: cir.global {{.*}}@member = #cir.const_record<{#cir.int<4> : !s32i, #cir.int<1> : !s32i}>
// CIR64-DAG: cir.global {{.*}}@member = #cir.const_record<{#cir.int<8> : !s64i, #cir.int<1> : !s64i}>
// CIR-DAG: cir.func {{.*}}@_ZN1AC2Ev(%{{.*}}: !cir.ptr<!rec_A> {{{.*}}llvm.returned}{{.*}} -> (!cir.ptr<!rec_A>
// CIR-DAG: cir.func {{.*}}@_ZN1AD2Ev(%{{.*}}: !cir.ptr<!rec_A> {{{.*}}llvm.returned}{{.*}} -> (!cir.ptr<!rec_A>

// WebAssembly stores the virtual bit in the adjustment field.
// LLVM: @member = global { [[W]], [[W]] } { [[W]] [[OFFSET]], [[W]] 1 }

void call(A *a) { (a->*member)(); }

// CIR-LABEL: cir.func {{.*}}@_Z4callP1A(
// CIR: [[ONE:%.*]] = cir.const #cir.int<1>
// CIR: [[ADJ:%.*]] = cir.extract_member [[MEMBER:%.*]][1]
// CIR: [[DELTA:%.*]] = cir.shift(right, [[ADJ]] : {{.*}}, [[ONE]] :
// CIR: [[THIS:%.*]] = cir.ptr_stride inbounds {{%.*}}, [[DELTA]] :
// CIR: [[OFFSET_VALUE:%.*]] = cir.extract_member [[MEMBER]][0]
// CIR: [[BIT:%.*]] = cir.and [[ADJ]], [[ONE]] :
// CIR: [[IS_VIRTUAL:%.*]] = cir.cmp eq [[BIT]], [[ONE]] :
// CIR: [[CALLEE:%.*]] = cir.ternary([[IS_VIRTUAL]], true {
// CIR: cir.vtable.get_vptr [[THIS]] :
// CIR: [[FN:%.*]] = cir.vtable.get_virtual_fn_by_offset {{.*}}{{\[}}[[OFFSET_VALUE]] :
// CIR: cir.yield [[FN]] :
// CIR: }, false {
// CIR: [[DIRECT_FN:%.*]] = cir.cast int_to_ptr [[OFFSET_VALUE]] :
// CIR: cir.yield [[DIRECT_FN]] :
// CIR: cir.call [[CALLEE]]([[THIS]])

// LLVM-LABEL: define {{.*}}@_Z4callP1A(
// LLVM: [[MEMBER:%.*]] = load { [[W]], [[W]] }, ptr @member
// LLVM: [[ADJ:%.*]] = extractvalue { [[W]], [[W]] } [[MEMBER]], 1
// LLVM: [[DELTA:%.*]] = ashr [[W]] [[ADJ]], 1
// LLVM: [[THIS:%.*]] = getelementptr inbounds i8, ptr {{%.*}}, [[W]] [[DELTA]]
// LLVM: [[OFFSET_VALUE:%.*]] = extractvalue { [[W]], [[W]] } [[MEMBER]], 0
// LLVM: [[BIT:%.*]] = and [[W]] [[ADJ]], 1
// OGCG: [[IS_VIRTUAL:%.*]] = icmp ne [[W]] [[BIT]], 0
// CIR-LLVM: [[IS_VIRTUAL:%.*]] = icmp eq [[W]] [[BIT]], 1
// LLVM: br i1 [[IS_VIRTUAL]], label %[[VIRTUAL:[^,]+]], label %[[DIRECT:[^, ]+]]
// LLVM: [[VIRTUAL]]:
// LLVM: [[VT:%.*]] = load ptr, ptr [[THIS]]
// LLVM: [[SLOT:%.*]] = getelementptr i8, ptr [[VT]], [[W]] [[OFFSET_VALUE]]
// LLVM: [[FN:%.*]] = load ptr, ptr [[SLOT]]
// LLVM: [[DIRECT]]:
// LLVM: [[DIRECT_FN:%.*]] = inttoptr [[W]] [[OFFSET_VALUE]] to ptr
// LLVM: [[CALLEE:%.*]] = phi ptr
// LLVM-DAG: [ [[FN]], %[[VIRTUAL]] ]
// LLVM-DAG: [ [[DIRECT_FN]], %[[DIRECT]] ]
// LLVM: call void [[CALLEE]](ptr {{[^,]*}}[[THIS]])
