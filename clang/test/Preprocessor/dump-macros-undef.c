// RUN: %clang_cc1 -E -dD %s | FileCheck %s
// RUN: %clang_cc1 -E -CC -dD %s | FileCheck --check-prefix=CHECK-CC %s
// PR7818

// CHECK: # 1 "{{.+}}.c"
#define X 3
// CHECK: #define X 3
#undef X
// CHECK: #undef X

// GH31978: #undef must start on its own line when a multiline block comment
// advances the current line number to match the #undef line.
#define FOO /*a
b
c*/

FOO

#undef FOO

// CHECK-CC: {{^}}#define FOO /*a{{$}}
// CHECK-CC-NEXT: {{^}}b{{$}}
// CHECK-CC-NEXT: {{^}}c*/{{$}}
// CHECK-CC: {{^}}/*a{{$}}
// CHECK-CC-NEXT: {{^}}b{{$}}
// CHECK-CC-NEXT: {{^}}c*/{{$}}
// CHECK-CC: {{^}}#undef FOO{{$}}
