// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=address %s | FileCheck %s --check-prefix=ASAN
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=kernel-address %s | FileCheck %s --check-prefix=ASAN
// ASAN: #define __SANITIZE_ADDRESS__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=hwaddress %s | FileCheck %s --check-prefix=HWASAN
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=kernel-hwaddress %s | FileCheck %s --check-prefix=HWASAN
// HWASAN: #define __SANITIZE_HWADDRESS__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=thread %s | FileCheck %s --check-prefix=TSAN
// TSAN: #define __SANITIZE_THREAD__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=concurrency %s | FileCheck %s --check-prefix=CSAN
// CSAN: #define __SANITIZE_CONCURRENCY__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=kcfi %s | FileCheck %s --check-prefix=KCFI
// KCFI: #define __SANITIZE_KCFI__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux %s | FileCheck %s --check-prefix=NONE
// NONE-NOT: __SANITIZE_

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=leak %s | FileCheck %s --check-prefix=LSAN
// LSAN: #define __SANITIZE_LEAK__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=memory %s | FileCheck %s --check-prefix=MSAN
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=kernel-memory %s | FileCheck %s --check-prefix=MSAN
// MSAN: #define __SANITIZE_MEMORY__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=dataflow %s | FileCheck %s --check-prefix=DFSAN
// DFSAN: #define __SANITIZE_DATAFLOW__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=type %s | FileCheck %s --check-prefix=TYSAN
// TYSAN: #define __SANITIZE_TYPE__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=realtime %s | FileCheck %s --check-prefix=RTSAN
// RTSAN: #define __SANITIZE_REALTIME__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=numerical %s | FileCheck %s --check-prefix=NSAN
// NSAN: #define __SANITIZE_NUMERICAL__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=alloc-token %s | FileCheck %s --check-prefix=ALLOC-TOKEN
// ALLOC-TOKEN: #define __SANITIZE_ALLOC_TOKEN__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=scudo %s | FileCheck %s --check-prefix=SCUDO
// SCUDO: #define __SANITIZE_SCUDO__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=safe-stack %s | FileCheck %s --check-prefix=SAFESTACK
// SAFESTACK: #define __SANITIZE_SAFE_STACK__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=shadow-call-stack %s | FileCheck %s --check-prefix=SCS
// SCS: #define __SANITIZE_SHADOW_CALL_STACK__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize-coverage-type=1 %s | FileCheck %s --check-prefix=COVERAGE
// COVERAGE: #define __SANITIZE_COVERAGE__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=memtag-stack %s | FileCheck %s --check-prefixes=MEMTAG,MEMTAG-STACK
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=memtag-heap %s | FileCheck %s --check-prefixes=MEMTAG,MEMTAG-HEAP
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=memtag-globals %s | FileCheck %s --check-prefixes=MEMTAG,MEMTAG-GLOBALS
// MEMTAG-DAG: #define __SANITIZE_MEMTAG__ 1
// MEMTAG-STACK-DAG: #define __SANITIZE_MEMTAG_STACK__ 1
// MEMTAG-HEAP-DAG: #define __SANITIZE_MEMTAG_HEAP__ 1
// MEMTAG-GLOBALS-DAG: #define __SANITIZE_MEMTAG_GLOBALS__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-cast-strict %s | FileCheck %s --check-prefix=CFI-CAST-STRICT
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-derived-cast %s | FileCheck %s --check-prefixes=CFI,CFI-DERIVED-CAST
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-icall %s | FileCheck %s --check-prefixes=CFI,CFI-ICALL
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-mfcall %s | FileCheck %s --check-prefixes=CFI,CFI-MFCALL
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-unrelated-cast %s | FileCheck %s --check-prefixes=CFI,CFI-UNRELATED-CAST
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-nvcall %s | FileCheck %s --check-prefixes=CFI,CFI-NVCALL
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=cfi-vcall %s | FileCheck %s --check-prefixes=CFI,CFI-VCALL
// CFI-DAG: #define __SANITIZE_CFI__ 1
// CFI-CAST-STRICT-DAG: #define __SANITIZE_CFI_CAST_STRICT__ 1
// CFI-DERIVED-CAST-DAG: #define __SANITIZE_CFI_DERIVED_CAST__ 1
// CFI-ICALL-DAG: #define __SANITIZE_CFI_ICALL__ 1
// CFI-MFCALL-DAG: #define __SANITIZE_CFI_MFCALL__ 1
// CFI-UNRELATED-CAST-DAG: #define __SANITIZE_CFI_UNRELATED_CAST__ 1
// CFI-NVCALL-DAG: #define __SANITIZE_CFI_NVCALL__ 1
// CFI-VCALL-DAG: #define __SANITIZE_CFI_VCALL__ 1

// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=alignment %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-ALIGNMENT
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=bool %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-BOOL
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=builtin %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-BUILTIN
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=array-bounds %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-ARRAY-BOUNDS
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=enum %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-ENUM
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=float-cast-overflow %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-FLOAT-CAST-OVERFLOW
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=integer-divide-by-zero %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-INTEGER-DIVIDE-BY-ZERO
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=nonnull-attribute %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-NONNULL-ATTRIBUTE
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=null %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-NULL
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=object-size %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-OBJECT-SIZE
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=pointer-overflow %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-POINTER-OVERFLOW
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=return %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-RETURN
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=returns-nonnull-attribute %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-RETURNS-NONNULL-ATTRIBUTE
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=shift-base %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-SHIFT,UBSAN-SHIFT-BASE
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=shift-exponent %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-SHIFT,UBSAN-SHIFT-EXPONENT
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=signed-integer-overflow %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-SIGNED-INTEGER-OVERFLOW
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=unreachable %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-UNREACHABLE
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=vla-bound %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-VLA-BOUND
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=function %s | FileCheck %s --check-prefixes=UBSAN,UBSAN-FUNCTION
// RUN: %clang_cc1 -E -dM -triple aarch64-unknown-linux -fsanitize=alignment -fsanitize-ignore-for-ubsan-feature=alignment %s | FileCheck %s --check-prefix=UBSAN-ALIGNMENT --implicit-check-not=__SANITIZE_UNDEFINED__
// UBSAN-DAG: #define __SANITIZE_UNDEFINED__ 1
// UBSAN-ALIGNMENT-DAG: #define __SANITIZE_ALIGNMENT__ 1
// UBSAN-BOOL-DAG: #define __SANITIZE_BOOL__ 1
// UBSAN-BUILTIN-DAG: #define __SANITIZE_BUILTIN__ 1
// UBSAN-ARRAY-BOUNDS-DAG: #define __SANITIZE_ARRAY_BOUNDS__ 1
// UBSAN-ENUM-DAG: #define __SANITIZE_ENUM__ 1
// UBSAN-FLOAT-CAST-OVERFLOW-DAG: #define __SANITIZE_FLOAT_CAST_OVERFLOW__ 1
// UBSAN-INTEGER-DIVIDE-BY-ZERO-DAG: #define __SANITIZE_INTEGER_DIVIDE_BY_ZERO__ 1
// UBSAN-NONNULL-ATTRIBUTE-DAG: #define __SANITIZE_NONNULL_ATTRIBUTE__ 1
// UBSAN-NULL-DAG: #define __SANITIZE_NULL__ 1
// UBSAN-OBJECT-SIZE-DAG: #define __SANITIZE_OBJECT_SIZE__ 1
// UBSAN-POINTER-OVERFLOW-DAG: #define __SANITIZE_POINTER_OVERFLOW__ 1
// UBSAN-RETURN-DAG: #define __SANITIZE_RETURN__ 1
// UBSAN-RETURNS-NONNULL-ATTRIBUTE-DAG: #define __SANITIZE_RETURNS_NONNULL_ATTRIBUTE__ 1
// UBSAN-SHIFT-DAG: #define __SANITIZE_SHIFT__ 1
// UBSAN-SHIFT-BASE-DAG: #define __SANITIZE_SHIFT_BASE__ 1
// UBSAN-SHIFT-EXPONENT-DAG: #define __SANITIZE_SHIFT_EXPONENT__ 1
// UBSAN-SIGNED-INTEGER-OVERFLOW-DAG: #define __SANITIZE_SIGNED_INTEGER_OVERFLOW__ 1
// UBSAN-UNREACHABLE-DAG: #define __SANITIZE_UNREACHABLE__ 1
// UBSAN-VLA-BOUND-DAG: #define __SANITIZE_VLA_BOUND__ 1
// UBSAN-FUNCTION-DAG: #define __SANITIZE_FUNCTION__ 1
