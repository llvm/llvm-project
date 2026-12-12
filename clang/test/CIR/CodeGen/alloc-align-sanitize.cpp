// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir --check-prefix=CIR-SAN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM-SAN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=alignment -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM-SAN %s

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir --check-prefix=CIR %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM %s

void *my_alloc(unsigned long, unsigned long a) __attribute__((alloc_align(2)));

void f() { my_alloc(8, 64); }

// CIR-SAN-LABEL: cir.func{{.*}}@_Z1fv
// CIR-SAN:         cir.call @_Z8my_allocmm(%{{.*}}, %{{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.noundef})

// CIR-LABEL: cir.func{{.*}}@_Z1fv
// CIR:         cir.call @_Z8my_allocmm(%{{.*}}, %{{.*}}) : (!u64i {llvm.noundef}, !u64i {llvm.allocalign, llvm.noundef}) -> (!cir.ptr<!void> {llvm.align = 64 : i64, llvm.noundef})

// LLVM-SAN-LABEL: define{{.*}}void @_Z1fv
// LLVM-SAN:         call noundef ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef 64)

// LLVM-LABEL: define{{.*}}void @_Z1fv
// LLVM:         call noundef align 64 ptr @_Z8my_allocmm(i64 noundef 8, i64 allocalign noundef 64)
