// RUN: %clang_cc1 -E -ftrigraphs %s | FileCheck %s
// RUN: %clang_cc1 -E -ftrigraphs %s 2>&1 | FileCheck --check-prefix=WARN %s
// RUN: %clang_cc1 -E -CC -ftrigraphs %s

// CHECK: {{ }}->

// WARN: trigraph converted
// WARN: backslash and newline separated by space

// This is an ugly way to spell a -> token.
 -??/      
>

// \

