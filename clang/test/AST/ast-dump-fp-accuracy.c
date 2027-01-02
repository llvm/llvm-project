// RUN: %clang_cc1 -triple x86_64 -verify -ast-dump %s \
// RUN: | FileCheck --strict-whitespace --check-prefixes=CHECK,INVALID %s

// Test without serialization:
// RUN: %clang_cc1 -triple x86_64 -DNO_ERRORS -ast-dump %s \
// RUN: | FileCheck --strict-whitespace %s

// Test with serialization:
// RUN: %clang_cc1 -triple x86_64 -DNO_ERRORS -emit-pch -o %t %s
// RUN: %clang_cc1 -x c -triple x86_64 -include-pch %t -ast-dump-all /dev/null \
// RUN: | sed -e "s/ <undeserialized declarations>//" -e "s/ imported//" \
// RUN: | FileCheck --strict-whitespace %s

// CHECK-LABEL: FunctionDecl {{.*}} valid 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} FPAccuracy=2.5
// CHECK:           BinaryOperator {{.*}} 'float' '/' FPAccuracy=2.5
float valid(float x, float y) {
#pragma clang fp accuracy(2.5)
  return x / y;
}

// CHECK-LABEL: FunctionDecl {{.*}} nested 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} FPAccuracy=2.5
// CHECK:           CompoundStmt {{.*}} FPAccuracy=default
// CHECK:             BinaryOperator {{.*}} 'float' '/'{{$}}
// CHECK:           CompoundStmt {{.*}} FPAccuracy=0
// CHECK:             BinaryOperator {{.*}} 'float' '/' FPAccuracy=0
float nested(float x, float y) {
#pragma clang fp accuracy(2.5)
  {
#pragma clang fp accuracy(default)
    x = x / y;
  }
  {
#pragma clang fp accuracy(0)
    x = x / y;
  }
  return x;
}

// The largest values use every bit of the field. Larger values are clamped,
// including literals too large for their type.

// CHECK-LABEL: FunctionDecl {{.*}} max_value 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} FPAccuracy=16384{{$}}
// CHECK:           CompoundStmt {{.*}} FPAccuracy=20480{{$}}
// CHECK:             BinaryOperator {{.*}} 'float' '/' FPAccuracy=20480{{$}}
// CHECK:           CompoundStmt {{.*}} FPAccuracy=20480{{$}}
// CHECK:             BinaryOperator {{.*}} 'float' '/' FPAccuracy=20480{{$}}
// CHECK:           CompoundStmt {{.*}} FPAccuracy=20480{{$}}
// CHECK:             BinaryOperator {{.*}} 'float' '/' FPAccuracy=20480{{$}}
// CHECK:           CompoundStmt {{.*}} FPAccuracy=20480{{$}}
// CHECK:             BinaryOperator {{.*}} 'float' '/' FPAccuracy=20480{{$}}
// CHECK:           BinaryOperator {{.*}} 'float' '/' FPAccuracy=16384{{$}}
float max_value(float x, float y) {
#pragma clang fp accuracy(16384)
  {
#pragma clang fp accuracy(20480)
    x = x / y;
  }
  {
#pragma clang fp accuracy(1e30)
    x = x / y;
  }
  {
#pragma clang fp accuracy(1e999)
    x = x / y;
  }
  {
#pragma clang fp accuracy(1000000000000000000000)
    x = x / y;
  }
  return x / y;
}

// 'default' at file scope removes the override.

#pragma clang fp accuracy(2.5)
#pragma clang fp accuracy(default)

// CHECK-LABEL: FunctionDecl {{.*}} file_scope_default 'float (float, float)'
// CHECK:         CompoundStmt {{.*}}>{{$}}
// CHECK:           BinaryOperator {{.*}} 'float' '/'{{$}}
float file_scope_default(float x, float y) {
  return x / y;
}

#ifndef NO_ERRORS
// An invalid pragma is ignored, including its valid options.

// INVALID-LABEL: FunctionDecl {{.*}} invalid_argument 'float (float, float)'
// INVALID:         CompoundStmt {{.*}}>{{$}}
// INVALID:           BinaryOperator {{.*}} 'float' '/'{{$}}
float invalid_argument(float x, float y) {
// expected-error@+1 {{unexpected argument '-' to '#pragma clang fp accuracy'}}
#pragma clang fp accuracy(-1)
  return x / y;
}

// INVALID-LABEL: FunctionDecl {{.*}} invalid_other_option 'float (float, float)'
// INVALID:         CompoundStmt {{.*}}>{{$}}
// INVALID:           BinaryOperator {{.*}} 'float' '/'{{$}}
float invalid_other_option(float x, float y) {
// expected-error@+1 {{unexpected argument 'bogus' to '#pragma clang fp contract'}}
#pragma clang fp accuracy(2.5) contract(bogus)
  return x / y;
}

#define BAD_ACCURACY (2.5)
// INVALID-LABEL: FunctionDecl {{.*}} invalid_macro 'float (float, float)'
// INVALID:         CompoundStmt {{.*}}>{{$}}
// INVALID:           BinaryOperator {{.*}} 'float' '/'{{$}}
float invalid_macro(float x, float y) {
// expected-error@+1 {{unexpected argument '(' to '#pragma clang fp accuracy'}}
#pragma clang fp accuracy(BAD_ACCURACY)
  return x / y;
}
#endif
