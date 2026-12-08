// Atomic decrement of a bool-like value is not lowered yet: it must report an
// NYI diagnostic instead of building an atomic operation whose operand
// constraint excludes !cir.bool. The proper lowering is tracked in
// https://github.com/llvm/llvm-project/issues/247673.

enum E : bool { Zero, One };

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -fclangir -emit-cir -DPRE %s -verify -o /dev/null
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -fclangir -emit-cir -DPOST %s -verify -o /dev/null
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -fclangir -emit-cir -DASSIGN %s -verify -o /dev/null

#ifdef PRE
void pre(_Atomic(enum E) *p) { --*p; } // expected-error {{atomic decrement of a bool-like value}}
#endif

#ifdef POST
void post(_Atomic(_Bool) *p) { (*p)--; } // expected-error {{atomic decrement of a bool-like value}}
#endif

#ifdef ASSIGN
// The rejected decrement's result still flows into a store; codegen must not
// crash (dereference a null mlir::Value) after the diagnostic.
void assign(_Atomic(enum E) *p) { enum E x; x = (*p)--; } // expected-error {{atomic decrement of a bool-like value}}
#endif
