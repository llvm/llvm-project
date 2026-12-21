// RUN: %clang_cc1 %s

#pragma weak foo
static void foo();
extern "C" {
  void foo() {
  };
}

extern "C" int Test;
#pragma weak test = Test

// Applying the pragma checks for C language linkage before the type is
// deduced.
#pragma weak lambda
auto lambda = [] {};
