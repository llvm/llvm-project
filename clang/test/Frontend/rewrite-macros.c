// RUN: %clang_cc1 %s -verify -rewrite-macros -o %t
// RUN: FileCheck %s < %t

// Any CHECK line comments are included in the output, so we use some extra
// regex brackets to make sure we don't match the CHECK lines themselves.

#define A(a,b) a ## b

// CHECK: {{^}} 12 /*A*/ /*(1,2)*/{{$}}
A(1,2)

// CHECK: {{^}} /*_Pragma("mark")*/{{$}}
_Pragma("mark")

// CHECK: /*#warning eek*/{{$}}
/* expected-warning {{eek}} */ #warning eek

// CHECK: {{^}}//#pragma mark mark{{$}}
#pragma mark mark

// CHECK: {{^}}/* Comment {{1}} */{{$}}
// CHECK-NEXT: {{^}}/* Comment {{2}} */{{$}}
// CHECK-NEXT: {{^}}// Comment {{3}}{{$}}
// CHECK-NEXT: {{^}}/* Comment {{4}} */{{$}}
// CHECK-NEXT: {{^}}// Comment {{5}}{{$}}
// CHECK-NEXT: {{^}}// Comment {{6}}{{$}}
// CHECK-NEXT: {{^}}// Comment {{7}}{{$}}
/* Comment 1 */
/* Comment 2 */
// Comment 3
/* Comment 4 */
// Comment 5
// Comment 6
// Comment 7

#define EMPTY
// CHECK: {{^}} /*EMPTY*/ /* c1 */ /* c2 */ /* c3 */{{$}}
EMPTY /* c1 */ /* c2 */ /* c3 */

// CHECK: {{^}}#define X {{1}}{{$}}
// CHECK-NEXT: {{^}}// a{{$}}
// CHECK-NEXT: {{^}}/* b */ int x;{{$}}
#define X 1
// a
/* b */ int x;
