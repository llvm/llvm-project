// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fclangir -emit-cir -clangir-disable-passes -Wno-return-type %s -o %t.cir
// RUN: cir-opt %t.cir -test-cir-function-exit-analysis --remarks-filter=function-exit -o /dev/null 2>&1 | FileCheck %s

// At -O1 the implicit terminator is cir.unreachable rather than cir.trap.
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -O1 -fclangir -emit-cir -clangir-disable-passes -Wno-return-type %s -o %t-O1.cir
// RUN: cir-opt %t-O1.cir -test-cir-function-exit-analysis --remarks-filter=function-exit -o /dev/null 2>&1 | FileCheck %s

// The warning annotations are what Sema's CFG-based check reports
// for the same code, so both classifications are pinned to each other.
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fcxx-exceptions -fexceptions -fsyntax-only -Wreturn-type -verify %s

[[noreturn]] void die();
int g();

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=must_reach_end
int must_reach_end(int x) {
  x++;
} // expected-warning {{non-void function does not return a value}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int may_reach_end(int x) {
  if (x)
    return 1;
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int return_only(int x) {
  if (x)
    return 1;
  return 0;
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int noreturn_call(int x) {
  if (x)
    return 1;
  die();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=no_return
int only_noreturn_call() {
  die();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int user_unreachable(int x) {
  if (x)
    return 1;
  __builtin_unreachable();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int user_trap(int x) {
  if (x)
    return 1;
  __builtin_trap();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int noreturn_on_some_path(int x) {
  if (x)
    die();
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int constant_condition() {
  if (true)
    return 1;
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=no_return
int infinite_loop() {
  while (true) {
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=must_reach_end
int infinite_loop_with_break(int x) {
  while (true) {
    if (x)
      break;
  }
} // expected-warning {{non-void function does not return a value}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int for_ever(int x) {
  for (;;) {
    if (x)
      return 1;
  }
}

// Constant comparisons in loop conditions fold.

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int while_const_cmp(int x) {
  while (1 == 1) {
    if (x)
      return 1;
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int for_sizeof_cmp(int x) {
  for (; sizeof(int) == 4;) {
    if (x)
      return 1;
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int do_while_const_cmp(int x) {
  do {
    if (x)
      return 1;
  } while (2 > 1);
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int while_may_not_run(int x) {
  while (x)
    return 1;
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int do_while_runs_once(int x) {
  do {
    return 1;
  } while (x);
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int continue_reaches_exit(int x) {
  for (int i = 0; i < x; ++i) {
    if (i == 3)
      continue;
    return i;
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int switch_with_default(int x) {
  switch (x) {
  case 0:
    return 0;
  default:
    return 1;
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int switch_without_default(int x) {
  switch (x) {
  case 0:
    return 0;
  case 1:
    return 1;
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

enum E { A, B };

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int switch_covers_enum(E e) {
  switch (e) {
  case A:
    return 0;
  case B:
    return 1;
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int switch_break(int x) {
  switch (x) {
  case 0:
    break;
  default:
    return 1;
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// A switch dispatches to cases nested anywhere in its body, even after dead
// code.
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int switch_nested_case_after_dead_code(int x) {
  switch (x) {
    return 0;
    {
    case 1:
      return 1;
    }
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int switch_nested_default_after_dead_code(int x) {
  switch (x) {
    return 5;
    {
    default:
      return 1;
    }
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int switch_case_in_loop(int x, int n) {
  switch (x) {
  case 0:
    do {
      n--;
    case 1:
      n--;
    } while (n > 0);
    return n;
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int switch_fallthrough(int x) {
  switch (x) {
  case 0:
    x++;
    [[fallthrough]];
  default:
    return x;
  }
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int throw_on_some_path(int x) {
  if (x)
    return 1;
  throw 0;
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=no_return
int only_throw() {
  throw 1;
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int catch_falls_off() {
  try {
    return g();
  } catch (...) {
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// Entering the try enters its handlers, even when the body cannot finish.
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int try_body_noreturn() {
  try {
    die();
  } catch (...) {
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=must_reach_end
int throw_caught_by_catch_all() {
  try {
    throw 1;
  } catch (...) {
  }
} // expected-warning {{non-void function does not return a value}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int throw_may_not_be_caught() {
  try {
    throw 1;
  } catch (int) {
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

// A try without a catch-all handler passes the exception on to the enclosing
// try.
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=must_reach_end
int throw_caught_by_outer_catch_all() {
  try {
    try {
      throw 1;
    } catch (int) {
    }
  } catch (...) {
  }
} // expected-warning {{non-void function does not return a value}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int rethrow_in_handler() {
  try {
    g();
  } catch (...) {
    throw;
  }
} // expected-warning {{non-void function does not return a value in all control paths}}

struct NoReturnDtor {
  [[noreturn]] ~NoReturnDtor();
};

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=no_return
int noreturn_destructor() {
  NoReturnDtor d;
}

// Either arm makes a temporary with a noreturn destructor.
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=no_return
int noreturn_temporary_in_both_arms(bool b) {
  (void)(b ? (NoReturnDtor(), 0) : (NoReturnDtor(), 1));
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int noreturn_temporary_in_one_arm(bool b) {
  (void)(b ? (NoReturnDtor(), 0) : 1);
} // expected-warning {{non-void function does not return a value in all control paths}}

struct Dtor {
  ~Dtor();
};

// The body of a function with a destructor to run is a cleanup scope.
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int cleanup_scope_falls_off(int x) {
  Dtor d;
  if (x)
    return 1;
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int cleanup_scope_returns() {
  Dtor d;
  return 1;
  g();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int goto_to_return(int x) {
  if (x)
    goto out;
  return 0;
out:
  return 1;
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=may_reach_end
int goto_to_end(int x) {
  if (x)
    goto out;
  return 0;
out:;
} // expected-warning {{non-void function does not return a value in all control paths}}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=must_reach_end
void void_function() {}

// Not supported yet: the CFG dispatches only to the matching case.
// CHECK-DAG: function-exit.cpp:[[@LINE+2]]:1: remark: {{.*}}Kind=unknown
// CHECK-DAG: function-exit.cpp:[[@LINE+2]]:3: remark: [Missed] {{.*}}Reason="switch on a constant condition"
int switch_constant_condition() {
  switch (1) {
  case 1:
    return 0;
  }
}

// Not supported yet: the CFG treats a call through a variable whose values are
// all noreturn functions as noreturn, if it is right before the end.
// CHECK-DAG: function-exit.cpp:[[@LINE+6]]:3: remark: [Missed] {{.*}}Reason="call through a pointer to a noreturn function"
// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=unknown
int call_through_noreturn_function_pointer(int x) {
  void (*p)() = die;
  if (x)
    return 1;
  p();
}

// CHECK-DAG: function-exit.cpp:[[@LINE+1]]:1: remark: {{.*}}Kind=return_only
int use_lambda(int x) {
  // CHECK-DAG: function-exit.cpp:[[@LINE+1]]:{{[0-9]+}}: remark: {{.*}}Kind=may_reach_end
  auto l = [](int y) -> int {
    if (y)
      return 1;
  }; // expected-warning {{non-void lambda does not return a value in all control paths}}
  return l(x);
}
