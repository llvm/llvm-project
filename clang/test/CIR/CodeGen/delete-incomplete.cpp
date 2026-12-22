// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -Wno-delete-incomplete -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --input-file=%t-before.cir --check-prefix=CIR-BEFORE %s
// RUN: FileCheck --input-file=%t.cir --check-prefix=CIR %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -Wno-delete-incomplete %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -Wno-delete-incomplete %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM %s

struct Incomplete;

void delete_incomplete(Incomplete *p) { delete p; }

// CIR-BEFORE: cir.func {{.*}} @_Z17delete_incompleteP10Incomplete
// CIR-BEFORE:   cir.if
// CIR-BEFORE:     cir.cleanup.scope {
// CIR-BEFORE:       cir.yield
// CIR-BEFORE:     } cleanup normal {
// CIR-BEFORE:       %[[VP:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!rec_Incomplete> -> !cir.ptr<!void>
// CIR-BEFORE:       cir.call @_ZdlPv(%[[VP]]) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}) -> ()

// CIR: cir.func {{.*}} @_Z17delete_incompleteP10Incomplete
// CIR:   cir.call @_ZdlPv(%{{.*}}) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}) -> ()

// LLVM: define dso_local void @_Z17delete_incompleteP10Incomplete(ptr noundef %{{.*}})
// LLVM:   call void @_ZdlPv(ptr allocptr noundef %{{.*}})

void delete_array_incomplete(Incomplete *p) { delete[] p; }

// CIR-BEFORE: cir.func {{.*}} @_Z23delete_array_incompleteP10Incomplete
// CIR-BEFORE:   cir.if
// CIR-BEFORE:     cir.delete_array %{{.*}} : !cir.ptr<!rec_Incomplete> delete_fn(@_ZdaPv){{$}}

// CIR: cir.func {{.*}} @_Z23delete_array_incompleteP10Incomplete
// CIR:   %[[VP:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!rec_Incomplete> -> !cir.ptr<!void>
// CIR:   cir.cleanup.scope {
// CIR:     cir.yield
// CIR:   } cleanup normal {
// CIR:     cir.call @_ZdaPv(%[[VP]]) nothrow : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}) -> ()

// LLVM: define dso_local void @_Z23delete_array_incompleteP10Incomplete(ptr noundef %{{.*}})
// LLVM:   call void @_ZdaPv(ptr allocptr noundef %{{.*}})

// Pointer to array of incomplete elements: base element type is incomplete.
void delete_array_array_incomplete(Incomplete (*p)[]) { delete[] p; }

// LLVM: define dso_local void @_Z29delete_array_array_incompletePA_10Incomplete(ptr noundef %{{.*}})
// LLVM:   call void @_ZdaPv(ptr allocptr noundef %{{.*}})
