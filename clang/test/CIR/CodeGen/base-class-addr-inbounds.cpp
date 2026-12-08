// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR -DBASE_IDX=i64 --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG -DBASE_IDX=i64 --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -fclangir -emit-llvm %s -o %t-wrapv-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR -DBASE_IDX=i64 --input-file=%t-wrapv-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fwrapv-pointer -emit-llvm %s -o %t-wrapv.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG -DBASE_IDX=i64 --input-file=%t-wrapv.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-rel-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVMCIR -DBASE_IDX=i32 --input-file=%t-rel-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t-rel.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG -DBASE_IDX=i32 --input-file=%t-rel.ll %s

// Non-virtual base and derived class adjustments are inbounds byte GEPs, also
// under -fwrapv-pointer. With relative vtables the base offset is i32.

struct A { int a; };
struct B { int b; };
struct C : A, B { int c; };

B &toBaseRef(C &c) { return c; }

// CIR-LABEL: cir.func {{.*}} @_Z9toBaseRefR1C(
// CIR:         cir.base_class_addr nonnull %{{.*}} [4] : !cir.ptr<!rec_C> -> !cir.ptr<!rec_B>

// LLVM-LABEL: define {{.*}} ptr @_Z9toBaseRefR1C(
// LLVM:         getelementptr inbounds i8, ptr %{{.*}}, [[BASE_IDX]] 4

B *toBasePtr(C *c) { return c; }

// CIR-LABEL: cir.func {{.*}} @_Z9toBasePtrP1C(
// CIR:         cir.base_class_addr %{{.*}} [4] : !cir.ptr<!rec_C> -> !cir.ptr<!rec_B>

// CIR computes the GEP unconditionally and selects the source pointer when it
// is null, so the poisoned GEP result is never used.
// LLVM-LABEL: define {{.*}} ptr @_Z9toBasePtrP1C(
// LLVMCIR:      %[[SRC:.*]] = load ptr, ptr %{{.*}}
// LLVMCIR:      %[[ISNULL:.*]] = icmp eq ptr %[[SRC]], null
// LLVMCIR:      %[[ADJ:.*]] = getelementptr inbounds i8, ptr %[[SRC]], [[BASE_IDX]] 4
// LLVMCIR:      %[[RES:.*]] = select i1 %[[ISNULL]], ptr %[[SRC]], ptr %[[ADJ]]
// LLVMCIR:      ret ptr %[[RES]]
// OGCG:         %[[SRC:.*]] = load ptr, ptr %{{.*}}
// OGCG:         %[[ISNULL:.*]] = icmp eq ptr %[[SRC]], null
// OGCG:         br i1 %[[ISNULL]], label %cast.end, label %cast.notnull
// OGCG:       cast.notnull:
// OGCG:         %[[ADJ:.*]] = getelementptr inbounds i8, ptr %[[SRC]], [[BASE_IDX]] 4
// OGCG:       cast.end:
// OGCG:         phi ptr [ %[[ADJ]], %cast.notnull ], [ null, %entry ]

C &toDerivedRef(B &b) { return static_cast<C &>(b); }

// CIR-LABEL: cir.func {{.*}} @_Z12toDerivedRefR1B(
// CIR:         cir.derived_class_addr nonnull %{{.*}} [4] : !cir.ptr<!rec_B> -> !cir.ptr<!rec_C>

// LLVM-LABEL: define {{.*}} ptr @_Z12toDerivedRefR1B(
// LLVM:         getelementptr inbounds i8, ptr %{{.*}}, i64 -4

C *toDerivedPtr(B *b) { return static_cast<C *>(b); }

// CIR-LABEL: cir.func {{.*}} @_Z12toDerivedPtrP1B(
// CIR:         cir.derived_class_addr %{{.*}} [4] : !cir.ptr<!rec_B> -> !cir.ptr<!rec_C>

// LLVM-LABEL: define {{.*}} ptr @_Z12toDerivedPtrP1B(
// LLVMCIR:      %[[SRC:.*]] = load ptr, ptr %{{.*}}
// LLVMCIR:      %[[ISNULL:.*]] = icmp eq ptr %[[SRC]], null
// LLVMCIR:      %[[ADJ:.*]] = getelementptr inbounds i8, ptr %[[SRC]], i64 -4
// LLVMCIR:      %[[RES:.*]] = select i1 %[[ISNULL]], ptr %[[SRC]], ptr %[[ADJ]]
// LLVMCIR:      ret ptr %[[RES]]
// OGCG:         %[[SRC:.*]] = load ptr, ptr %{{.*}}
// OGCG:         %[[ISNULL:.*]] = icmp eq ptr %[[SRC]], null
// OGCG:         br i1 %[[ISNULL]], label %cast.null, label %cast.notnull
// OGCG:       cast.notnull:
// OGCG:         %[[ADJ:.*]] = getelementptr inbounds i8, ptr %[[SRC]], i64 -4
// OGCG:       cast.null:
// OGCG:       cast.end:
// OGCG:         phi ptr [ %[[ADJ]], %cast.notnull ], [ null, %cast.null ]
