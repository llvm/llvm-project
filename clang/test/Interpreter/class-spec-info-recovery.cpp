// REQUIRES: host-supports-jit
// RUN: cat %s | clang-repl -Xcc -Xclang -Xcc -verify | FileCheck %s
//
// Test recovery of template specialization information after a failed PTU.
// The explicit instantiation changes the specialization kind and DeclContext
// of the template specialization. If the PTU fails, these changes should be
// restored so that a subsequent explicit instantiation succeeds.

extern "C" int printf(const char *, ...);

// 1. Verify that specialization information (TemplateSpecializationKind,
// DeclContext, etc.) is restored after an error in the PTU.
template <class T> struct S2 { template <typename U> struct Bar { U k; T v;}; };
S2<int> f;
// The explicit instantiation changes the specialization kind from implicit
// to explicit and updates the DeclContext to the current TU's DeclContext.
// These changes should be restored when the PTU fails.
int i = 0; template struct S2<int>; struct Foo {}; err;
// expected-error@input_line_18:1 {{use of undeclared identifier 'err'}}

template struct S2<int>; struct Foo { int x; }; (void)printf("Okay!\n");
// expected-no-error
// CHECK: Okay!

// 2. Function
template<typename T> T fsTriple(T x) { return x + x + x; }
fsTriple<int>(3);
template int fsTriple<int>(int); err;
// expected-error@input_line_28:1 {{use of undeclared identifier 'err'}}

template int fsTriple<int>(int); (void)printf("Okay\n");
// CHECK: Okay

// 3. Var
template<typename T> T veLimit = T(10);
veLimit<int>;
template int veLimit<int>; err;
// expected-error@input_line_37:1 {{use of undeclared identifier 'err'}}

template int veLimit<int>; (void)printf("Okay!!\n");
// CHECK: Okay!!

%quit
