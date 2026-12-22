// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --check-prefix=CIR-BEFORE --input-file=%t-before.cir %s
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct alignas(32) Big {
  char data[80];
};

void f() {
  Big *p = new Big;
  delete p;
}

// A non-array allocation is a call to the allocation function.
// CIR-BEFORE-LABEL: cir.func{{.*}}@_Z1fv
// CIR-BEFORE-NOT:     cir.new_array
// CIR-BEFORE:         cir.call @_ZnwmSt11align_val_t(

// CIR-LABEL: cir.func{{.*}}@_Z1fv
// CIR:         %[[SIZE_NEW:[0-9]+]] = cir.const #cir.int<96> : !u64i
// CIR:         %[[ALIGN_NEW:[0-9]+]] = cir.const #cir.int<32> : !u64i
// CIR:         cir.call @_ZnwmSt11align_val_t(%[[SIZE_NEW]], %[[ALIGN_NEW]]){{.*}}: (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.align = 32 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})
// CIR:         %[[SIZE_DEL:[0-9]+]] = cir.const #cir.int<96> : !u64i
// CIR:         %[[ALIGN_DEL:[0-9]+]] = cir.const #cir.int<32> : !u64i
// CIR:         cir.call @_ZdlPvmSt11align_val_t(%{{.+}}, %[[SIZE_DEL]], %[[ALIGN_DEL]]) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}, !u64i {llvm.noundef}) -> ()

// LLVM-LABEL: define{{.*}}void @_Z1fv
// LLVM:         call noalias noundef nonnull align 32 ptr @_ZnwmSt11align_val_t(i64 noundef 96, i64 allocalign noundef 32)
// LLVM:         call void @_ZdlPvmSt11align_val_t(ptr allocptr noundef %{{[0-9]+}}, i64 noundef 96, i64 noundef 32)
// LLVM:         declare noundef nonnull ptr @_ZnwmSt11align_val_t(i64 noundef, i64 noundef)
// LLVM:         declare void @_ZdlPvmSt11align_val_t(ptr allocptr noundef, i64 noundef, i64 noundef)

void g() {
  Big *p = new Big[3];
  delete[] p;
}

// The allocation of an array is cir.new_array, which has the callee, the
// operands, and the attributes that the call to the allocation function has.
// CIR-BEFORE-LABEL: cir.func{{.*}}@_Z1gv
// CIR-BEFORE:         %[[SIZE:.*]] = cir.const #cir.int<288> : !u64i
// CIR-BEFORE:         %[[ALIGN:.*]] = cir.const #cir.int<32> : !u64i
// CIR-BEFORE:         cir.new_array @_ZnamSt11align_val_t(%[[SIZE]], %[[ALIGN]]) : (!u64i, !u64i) -> !cir.ptr<!void> <memory_effects = {{.*}}, arg_attrs = [{llvm.noundef}, {llvm.allocalign, llvm.noundef}], res_attrs = [{llvm.align = 32 : i64, llvm.noalias, llvm.nonnull, llvm.noundef}]> {allocsize = array<i32: 0>, builtin}

// CIR-LABEL: cir.func{{.*}}@_Z1gv
// CIR:         cir.call @_ZnamSt11align_val_t({{.*}}){{.*}}: (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.align = 32 : i64, llvm.noalias, llvm.nonnull, llvm.noundef})

// LLVM-LABEL: define{{.*}}void @_Z1gv
// LLVM:         call noalias noundef nonnull align 32 ptr @_ZnamSt11align_val_t(i64 noundef 288, i64 allocalign noundef 32)
// LLVM:         declare noundef nonnull ptr @_ZnamSt11align_val_t(i64 noundef, i64 noundef)

void *my_alloc(unsigned long, unsigned long a) __attribute__((alloc_align(2)));

void h(unsigned long a) {
  my_alloc(8, 64);
  my_alloc(8, a);
  my_alloc(8, 1);
  // Classic sees the argument after IRBuilder folding, so a constant expression
  // is the constant 64 there. CIRGen emits the `mul`, and folds it on demand.
  my_alloc(8, 32 * 2);
}

// CIR-LABEL: cir.func{{.*}}@_Z1hm
// CIR:         cir.call @_Z8my_allocmm({{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.align = 64 : i64, llvm.noundef})
// CIR:         cir.call @_Z8my_allocmm({{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.noundef})
// CIR:         cir.call @_Z8my_allocmm({{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.noundef})
// CIR:         cir.call @_Z8my_allocmm({{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.align = 64 : i64, llvm.noundef})

// LLVM-LABEL: define{{.*}}void @_Z1hm
// LLVM:         call noundef align 64 ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef 64)
// LLVM:         call noundef ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef %{{.*}})
// LLVM:         call noundef ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef 1)
// LLVM:         call noundef align 64 ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef 64)
// LLVM:         declare noundef ptr @_Z8my_allocmm(i64 noundef, i64 noundef)
