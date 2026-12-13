#ifdef TEST1
// RUN: %clang_cc1 -E %s -DTEST1 | FileCheck -strict-whitespace %s

#define M(x, y) #x #y

M( f(1, 2), g((x=y++, y))) 
// CHECK: "f(1, 2)" "g((x=y++, y))"

M( {a=1 , b=2;} ) /* A semicolon is not a comma */ 
// CHECK: "{a=1" "b=2;}"

M( <, [ ) /* Passes the arguments < and [ */ 
// CHECK: "<" "["

M( (,), (...) ) /* Passes the arguments (,) and (...) */ 
// CHECK: "(,)" "(...)"

#define START_END(start, end) start c=3; end 

START_END( {a=1 , b=2;} ) /* braces are not parentheses */ 
// CHECK: {a=1 c=3; b=2;}

/* 
 * To pass a comma token as an argument it is 
 * necessary to write: 
 */ 
#define COMMA , 
 
M(a COMMA b, (a, b)) 
// CHECK: "a COMMA b" "(a, b)"

#endif

#ifdef TEST2
// RUN: %clang_cc1 -fsyntax-only -verify %s -DTEST2
// RUN: not %clang_cc1 -fsyntax-only %s -DTEST2 2>&1 | FileCheck %s --check-prefix=LOC

#define HASH #
#define INVALID() #
// expected-error@-1{{'#' is not followed by a macro parameter}}

// LOC: :[[@LINE+2]]:21: note: macro definition continues here
// expected-note@+1 {{macro definition continues here}}
#define X()         \
#include <stdio.h> // expected-error {{'#' is not followed by a macro parameter}}

// expected-note@+1 {{macro definition continues here}}
#define Y() \
  #define Z 0 // expected-error {{'#' is not followed by a macro parameter}}

#define SAME_LINE() #include // expected-error {{'#' is not followed by a macro parameter}}
#define TYPO(x) \
  #y // expected-error {{'#' is not followed by a macro parameter}}

// A preprocessor keyword need not name a directive introduced by '#'.
#define MODULE(mod) \
  #module // expected-error {{'#' is not followed by a macro parameter}}
#define ASSERT(expr) \
  #assert // expected-error {{'#' is not followed by a macro parameter}}

#endif
