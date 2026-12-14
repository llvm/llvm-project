// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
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

// CIR-LABEL: cir.func{{.*}}@_Z1fv
// CIR:         %[[SIZE_NEW:[0-9]+]] = cir.const #cir.int<96> : !u64i
// CIR:         %[[ALIGN_NEW:[0-9]+]] = cir.const #cir.int<32> : !u64i
// CIR:         cir.call @_ZnwmSt11align_val_t(%[[SIZE_NEW]], %[[ALIGN_NEW]])
// CIR:         %[[SIZE_DEL:[0-9]+]] = cir.const #cir.int<96> : !u64i
// CIR:         %[[ALIGN_DEL:[0-9]+]] = cir.const #cir.int<32> : !u64i
// CIR:         cir.call @_ZdlPvmSt11align_val_t(%{{.+}}, %[[SIZE_DEL]], %[[ALIGN_DEL]]) nothrow {builtin} : (!cir.ptr<!void> {llvm.allocptr, llvm.noundef}, !u64i {llvm.noundef}, !u64i {llvm.noundef}) -> ()

// LLVM-LABEL: define{{.*}}void @_Z1fv
// TODO: CIR does not yet emit `align` on the return value or `allocalign` on the
// alignment argument of the aligned operator new.
// LLVM:         call noalias noundef nonnull {{(align 32 )?}}ptr @_ZnwmSt11align_val_t(i64 noundef 96, i64 {{(allocalign )?}}noundef 32)
// LLVM:         call void @_ZdlPvmSt11align_val_t(ptr allocptr noundef %{{[0-9]+}}, i64 noundef 96, i64 noundef 32)
// LLVM:         declare noundef nonnull ptr @_ZnwmSt11align_val_t(i64 noundef, i64 noundef)
// LLVM:         declare void @_ZdlPvmSt11align_val_t(ptr allocptr noundef, i64 noundef, i64 noundef)
