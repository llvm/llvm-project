// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir \
// RUN:   -mmlir -mlir-print-ir-before=cir-cxxabi-lowering \
// RUN:   -std=c++14 -fcxx-exceptions -fexceptions %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --check-prefix=CIR-BEFORE --input-file=%t-before.cir %s
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm \
// RUN:   -std=c++14 -fcxx-exceptions -fexceptions %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -std=c++14 -fcxx-exceptions -fexceptions %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

struct S {
  ~S();
  int x;
};

// Array new with a non-trivial destructor requires a cookie to store
// the element count.  The cookie is 8 bytes (sizeof(size_t)) and the
// data pointer must be advanced by 8 bytes past the allocation, not
// by 8 * sizeof(ptr).

S *allocArray(int n) {
  return new S[n];
}

// The layout of the cookie is only known when the C++ ABI is lowered: until
// then, its initialization is a single operation.
// CIR-BEFORE-LABEL: @_Z10allocArrayi
// CIR-BEFORE:   %[[ALLOC:.*]] = cir.call @_Znam
// CIR-BEFORE:   cir.array_cookie.init %[[ALLOC]], %{{.*}} alignment(8) element_align(4) : !cir.ptr<!void>, !u64i -> !cir.ptr<!rec_S>

// CIR-LABEL: @_Z10allocArrayi
// CIR:   %[[ALLOC:.*]] = cir.call @_Znam
// CIR:   %[[BYTE_PTR:.*]] = cir.cast bitcast %[[ALLOC]] : !cir.ptr<!void> -> !cir.ptr<!u8i>
// CIR:   %[[COOKIE_CAST:.*]] = cir.cast bitcast %[[BYTE_PTR]] : !cir.ptr<!u8i> -> !cir.ptr<!u64i>
// CIR:   cir.store {{.*}} %[[COOKIE_CAST]] : !u64i, !cir.ptr<!u64i>
// CIR:   %[[EIGHT:.*]] = cir.const #cir.int<8> : !s64i
// CIR:   %[[DATA_PTR:.*]] = cir.ptr_stride inbounds %[[BYTE_PTR]], %[[EIGHT]] : (!cir.ptr<!u8i>, !s64i) -> !cir.ptr<!u8i>

// LLVM-LABEL: @_Z10allocArrayi
// LLVM:   %[[ALLOC:.*]] = call {{.*}} ptr @_Znam
// LLVM:   store i64 %{{.*}}, ptr %[[ALLOC]], align 8
// LLVM:   %[[DATA:.*]] = getelementptr inbounds i8, ptr %[[ALLOC]], i64 8
