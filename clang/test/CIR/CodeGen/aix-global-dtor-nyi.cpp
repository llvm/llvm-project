// The XL C++ ABI registers global destructors with sterm finalizers instead of
// atexit. CIR doesn't do that yet, so it must not silently emit the Itanium
// atexit-based registration.

// RUN: %clang_cc1 -triple powerpc64-ibm-aix -fclangir -emit-cir -verify %s -o -
// RUN: %clang_cc1 -triple powerpc-ibm-aix -fclangir -emit-cir -verify %s -o -

struct S {
  ~S();
};

// expected-error@+1 {{ClangIR code gen Not Yet Implemented: global destructor: sterm}}
S g;
