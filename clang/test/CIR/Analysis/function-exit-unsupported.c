// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes -Wno-return-type %s -o %t.cir
// RUN: cir-opt %t.cir -test-cir-function-exit-analysis --remarks-filter=function-exit -o /dev/null 2>&1 | FileCheck %s
// RUN: %clang_cc1 -x c++ -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -clangir-disable-passes -Wno-return-type %s -o %t-cpp.cir
// RUN: cir-opt %t-cpp.cir -test-cir-function-exit-analysis --remarks-filter=function-exit -o /dev/null 2>&1 | FileCheck %s

// Constructs the analysis does not classify like Sema's CFG-based check yet
// make the function Unknown, with a missed remark saying why. Supporting one
// breaks its checks here.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsyntax-only -Wreturn-type -verify %s
// RUN: %clang_cc1 -x c++ -triple x86_64-unknown-linux-gnu -fsyntax-only -Wreturn-type -verify %s

// TODO(cir): Unknown functions get no -Wreturn-type from ClangIR yet.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -fclangir-analysis-warnings=return-type -Wreturn-type -verify=cir %s -o /dev/null
// RUN: %clang_cc1 -x c++ -triple x86_64-unknown-linux-gnu -fclangir -emit-cir -fclangir-analysis-warnings=return-type -Wreturn-type -verify=cir %s -o /dev/null
// cir-no-diagnostics

__attribute__((noreturn)) void die(void);

// The CFG dispatches only to the matching case.
// FIXME: Kind=return_only, like Sema.
// CHECK: function-exit-unsupported.c:[[@LINE+3]]:1: remark: {{.*}}Kind=unknown
// CHECK: function-exit-unsupported.c:[[@LINE+3]]:3: remark: [Missed]
// CHECK-SAME: Reason="switch on a constant condition"
int switch_constant_condition(void) {
  switch (1) {
  case 1:
    return 0;
  }
}

// The CFG treats a call through a variable whose values are all noreturn
// functions as noreturn, if it is right before the end.
// FIXME: Kind=return_only, like Sema.
// CHECK: function-exit-unsupported.c:[[@LINE+3]]:1: remark: {{.*}}Kind=unknown
// CHECK: function-exit-unsupported.c:[[@LINE+6]]:3: remark: [Missed]
// CHECK-SAME: Reason="call through a pointer to a noreturn function"
int call_through_noreturn_function_pointer(int x) {
  void (*p)(void) = die;
  if (x)
    return 1;
  p();
}

// Every unsupported operation is reported.
// FIXME: Kind=may_reach_end, like Sema.
// CHECK: function-exit-unsupported.c:[[@LINE+3]]:1: remark: {{.*}}Kind=unknown
// CHECK-DAG: function-exit-unsupported.c:[[@LINE+4]]:3: remark: [Missed] {{.*}}Reason="switch on a constant condition"
// CHECK-DAG: function-exit-unsupported.c:[[@LINE+8]]:3: remark: [Missed] {{.*}}Reason="call through a pointer to a noreturn function"
int two_unsupported(int x) {
  void (*p)(void) = die;
  switch (1) {
  case 1:
    if (x)
      return 0;
  }
  p();
} // expected-warning {{non-void function does not return a value in all control paths}}
