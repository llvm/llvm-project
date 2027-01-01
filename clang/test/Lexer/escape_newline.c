// RUN: %clang_cc1 -E -ftrigraphs -verify %s | FileCheck %s
// RUN: %clang_cc1 -E -CC -ftrigraphs %s

// CHECK: {{ }}->

// This is an ugly way to spell a -> token.
// expected-warning@+2 {{trigraph converted to '\' character}}
// expected-warning@+1 {{backslash and newline separated by space}}
 -??/      
>

// \

