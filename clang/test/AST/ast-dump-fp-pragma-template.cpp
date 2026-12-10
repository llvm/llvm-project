// RUN: %clang_cc1 -triple x86_64-pc-linux -std=c++17 -ast-dump %s | FileCheck %s

template <typename... Ts>
float nested(Ts... xs) {
#pragma clang fp reassociate(on)
  {
#pragma clang fp reciprocal(on)
    return (xs / ...);
  }
}

// CHECK-LABEL: FunctionDecl {{.*}} used nested 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} AllowFPReassociate=1
// CHECK-NEXT:      CompoundStmt {{.*}} AllowReciprocal=1
// CHECK-NEXT:        ReturnStmt
// CHECK-NEXT:          BinaryOperator {{.*}} 'float' '/' AllowFPReassociate=1 AllowReciprocal=1

template <typename... Ts>
float nested_off(Ts... xs) {
#pragma clang fp reassociate(on)
  {
#pragma clang fp reassociate(off)
    return (xs / ...);
  }
}

// CHECK-LABEL: FunctionDecl {{.*}} used nested_off 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} AllowFPReassociate=1
// CHECK-NEXT:      CompoundStmt {{.*}} AllowFPReassociate=0
// CHECK-NEXT:        ReturnStmt
// CHECK-NEXT:          BinaryOperator {{.*}} 'float' '/'{{$}}

template <typename... Ts>
float lambda_off(Ts... xs) {
#pragma clang fp reassociate(on)
  return [&] {
#pragma clang fp reassociate(off) reciprocal(on)
    return (xs / ...);
  }();
}

// CHECK-LABEL: FunctionDecl {{.*}} used lambda_off 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} AllowFPReassociate=1
// CHECK:           CXXMethodDecl {{.*}} operator() 'auto () const -> float'
// CHECK-NEXT:        CompoundStmt {{.*}} AllowReciprocal=1
// CHECK-NEXT:          ReturnStmt
// CHECK-NEXT:            BinaryOperator {{.*}} 'float' '/' AllowReciprocal=1

template <typename... Ts>
float captured_off(Ts... xs) {
#pragma clang fp reassociate(on)
  float r;
#pragma clang __debug captured
  {
#pragma clang fp reassociate(off) reciprocal(on)
    r = (xs / ...);
  }
  return r;
}

// CHECK-LABEL: FunctionDecl {{.*}} used captured_off 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} AllowFPReassociate=1
// CHECK:           CapturedDecl
// CHECK-NEXT:        CompoundStmt {{.*}} AllowReciprocal=1
// CHECK-NEXT:          BinaryOperator {{.*}} 'float' lvalue '=' AllowFPReassociate=0 AllowReciprocal=1
// CHECK:                 BinaryOperator {{.*}} 'float' '/' AllowReciprocal=1

template <typename... Ts>
float local_default_arg_off(Ts... xs) {
#pragma clang fp reassociate(on)
  struct Local {
    static float get(float x = ({
#pragma clang fp reassociate(off) reciprocal(on)
      (Ts(3) / ...);
    })) { return x; }
  };
  return Local::get();
}

// CHECK-LABEL: FunctionDecl {{.*}} used local_default_arg_off 'float (float, float)'
// CHECK:         CompoundStmt {{.*}} AllowFPReassociate=1
// CHECK:           StmtExpr {{.*}} 'float'
// CHECK-NEXT:        CompoundStmt {{.*}} AllowFPReassociate=0 AllowReciprocal=1
// CHECK-NEXT:          BinaryOperator {{.*}} 'float' '/' AllowReciprocal=1

float use(float x, float y) {
  return nested(x, y) + nested_off(x, y) + lambda_off(x, y) +
         captured_off(x, y) + local_default_arg_off(x, y);
}
