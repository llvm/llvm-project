// RUN: %clang_analyze_cc1 -fcxx-exceptions -fexceptions -analyzer-checker=debug.DumpCFG -analyzer-config cfg-lifetime=true,cfg-scopes=true %s > %t 2>&1
// RUN: FileCheck --input-file=%t %s

// Check the correct order of the CFG elements when AddLifetime is enabled.
// The CFG elements in a basic block should appear in reverse order of
// declaration. This test file also enables cfg-scopes to ensure that
// none of the elements appear as a duplicate in the given basic block.

struct NonTrivial {
  ~NonTrivial();
};

struct Trivial {
  int x;
};

// CHECK-LABEL: void test_trivial_and_nontrivial_order()
// CHECK-NEXT:  [B2 (ENTRY)]
// CHECK-NEXT:    Succs (1): B1
// CHECK-EMPTY:
// CHECK-NEXT:  [B1]
// CHECK-NEXT:    1: CFGScopeBegin(a)
// CHECK-NEXT:    2:  (CXXConstructExpr, [B1.3], NonTrivial)
// CHECK-NEXT:    3: NonTrivial a;
// CHECK-NEXT:    4: 0
// CHECK-NEXT:    5: int i = 0;
// CHECK-NEXT:    6:  (CXXConstructExpr, [B1.7], NonTrivial)
// CHECK-NEXT:    7: NonTrivial b;
// CHECK-NEXT:    8:  (CXXConstructExpr, [B1.9], Trivial)
// CHECK-NEXT:    9: Trivial u;
// CHECK-NEXT:   10: [B1.9] (Lifetime ends)
// CHECK-NEXT:   11: [B1.7].~NonTrivial() (Implicit destructor)
// CHECK-NEXT:   12: [B1.7] (Lifetime ends)
// CHECK-NEXT:   13: [B1.5] (Lifetime ends)
// CHECK-NEXT:   14: [B1.3].~NonTrivial() (Implicit destructor)
// CHECK-NEXT:   15: [B1.3] (Lifetime ends)
// CHECK-NEXT:   16: CFGScopeEnd(a)
// CHECK-NEXT:    Preds (1): B2
// CHECK-NEXT:    Succs (1): B0
// CHECK-EMPTY:
// CHECK-NEXT:  [B0 (EXIT)]
// CHECK-NEXT:    Preds (1): B1
void test_trivial_and_nontrivial_order() {
  NonTrivial a;
  int i = 0;
  NonTrivial b;
  Trivial u;
}

// CHECK-LABEL: void test_nested_scope()
// CHECK-NEXT:  [B2 (ENTRY)]
// CHECK-NEXT:    Succs (1): B1
// CHECK-EMPTY:
// CHECK-NEXT:  [B1]
// CHECK-NEXT:    1: CFGScopeBegin(a)
// CHECK-NEXT:    2:  (CXXConstructExpr, [B1.3], A)
// CHECK-NEXT:    3: A a;
// CHECK-NEXT:    4: CFGScopeBegin(c)
// CHECK-NEXT:    5:  (CXXConstructExpr, [B1.6], A)
// CHECK-NEXT:    6: A c;
// CHECK-NEXT:    7:  (CXXConstructExpr, [B1.8], A)
// CHECK-NEXT:    8: A d;
// CHECK-NEXT:    9: [B1.8] (Lifetime ends)
// CHECK-NEXT:   10: [B1.6] (Lifetime ends)
// CHECK-NEXT:   11: CFGScopeEnd(c)
// CHECK-NEXT:   12:  (CXXConstructExpr, [B1.13], A)
// CHECK-NEXT:   13: A b;
// CHECK-NEXT:   14: [B1.13] (Lifetime ends)
// CHECK-NEXT:   15: [B1.3] (Lifetime ends)
// CHECK-NEXT:   16: CFGScopeEnd(a)
// CHECK-NEXT:    Preds (1): B2
// CHECK-NEXT:    Succs (1): B0
// CHECK-EMPTY:
// CHECK-NEXT:  [B0 (EXIT)]
// CHECK-NEXT:    Preds (1): B1
struct A {};
void test_nested_scope() {
  A a;
  {
    A c;
    A d;
  }
  A b;
}

void cleanup_c(int *);
void cleanup_d(int *);

// CHECK-LABEL: void test_cleanup_order()
// CHECK-NEXT:  [B2 (ENTRY)]
// CHECK-NEXT:    Succs (1): B1
// CHECK-EMPTY:
// CHECK-NEXT:  [B1]
// CHECK-NEXT:    1: CFGScopeBegin(nt)
// CHECK-NEXT:    2:  (CXXConstructExpr, [B1.3], NonTrivial)
// CHECK-NEXT:    3: NonTrivial nt;
// CHECK-NEXT:    4: 0
// CHECK-NEXT:    5: int i = 0;
// CHECK-NEXT:    6: int c __attribute__((cleanup(cleanup_c)));
// CHECK-NEXT:    7:  (CXXConstructExpr, [B1.8], Trivial)
// CHECK-NEXT:    8: Trivial u;
// CHECK-NEXT:    9: int d __attribute__((cleanup(cleanup_d)));
// CHECK-NEXT:   10: CleanupFunction (cleanup_d)
// CHECK-NEXT:   11: [B1.9] (Lifetime ends)
// CHECK-NEXT:   12: [B1.8] (Lifetime ends)
// CHECK-NEXT:   13: CleanupFunction (cleanup_c)
// CHECK-NEXT:   14: [B1.6] (Lifetime ends)
// CHECK-NEXT:   15: [B1.5] (Lifetime ends)
// CHECK-NEXT:   16: [B1.3].~NonTrivial() (Implicit destructor)
// CHECK-NEXT:   17: [B1.3] (Lifetime ends)
// CHECK-NEXT:   18: CFGScopeEnd(nt)
// CHECK-NEXT:    Preds (1): B2
// CHECK-NEXT:    Succs (1): B0
// CHECK-EMPTY:
// CHECK-NEXT:  [B0 (EXIT)]
// CHECK-NEXT:    Preds (1): B1
// Cleanup calls are interleaved with destructors and lifetime ends in
// reverse order of declaration.
void test_cleanup_order() {
  NonTrivial nt;
  int i = 0;
  int c __attribute__((cleanup(cleanup_c)));
  Trivial u;
  int d __attribute__((cleanup(cleanup_d)));
}

struct WithDtor {
  ~WithDtor();
};
void cleanup_with_dtor(WithDtor *);

// CHECK-LABEL: void test_cleanup_before_dtor()
// CHECK-NEXT:  [B2 (ENTRY)]
// CHECK-NEXT:    Succs (1): B1
// CHECK-EMPTY:
// CHECK-NEXT:  [B1]
// CHECK-NEXT:    1: CFGScopeBegin(w)
// CHECK-NEXT:    2:  (CXXConstructExpr, [B1.3], WithDtor)
// CHECK-NEXT:    3: WithDtor w __attribute__((cleanup(cleanup_with_dtor)));
// CHECK-NEXT:    4: CleanupFunction (cleanup_with_dtor)
// CHECK-NEXT:    5: [B1.3].~WithDtor() (Implicit destructor)
// CHECK-NEXT:    6: [B1.3] (Lifetime ends)
// CHECK-NEXT:    7: CFGScopeEnd(w)
// CHECK-NEXT:    Preds (1): B2
// CHECK-NEXT:    Succs (1): B0
// CHECK-EMPTY:
// CHECK-NEXT:  [B0 (EXIT)]
// CHECK-NEXT:    Preds (1): B1
// The cleanup call runs before the destructor of the same variable.
void test_cleanup_before_dtor() {
  WithDtor w __attribute__((cleanup(cleanup_with_dtor)));
}

void cleanup_a(int *);
void cleanup_b(int *);

// CHECK-LABEL: void test_cleanup_in_nested_scope()
// CHECK-NEXT:  [B2 (ENTRY)]
// CHECK-NEXT:    Succs (1): B1
// CHECK-EMPTY:
// CHECK-NEXT:  [B1]
// CHECK-NEXT:    1: CFGScopeBegin(a)
// CHECK-NEXT:    2: int a __attribute__((cleanup(cleanup_a)));
// CHECK-NEXT:    3: CFGScopeBegin(b)
// CHECK-NEXT:    4: int b __attribute__((cleanup(cleanup_b)));
// CHECK-NEXT:    5: int c;
// CHECK-NEXT:    6: [B1.5] (Lifetime ends)
// CHECK-NEXT:    7: CleanupFunction (cleanup_b)
// CHECK-NEXT:    8: [B1.4] (Lifetime ends)
// CHECK-NEXT:    9: CFGScopeEnd(b)
// CHECK-NEXT:   10: int d __attribute__((cleanup(cleanup_d)));
// CHECK-NEXT:   11: CleanupFunction (cleanup_d)
// CHECK-NEXT:   12: [B1.10] (Lifetime ends)
// CHECK-NEXT:   13: CleanupFunction (cleanup_a)
// CHECK-NEXT:   14: [B1.2] (Lifetime ends)
// CHECK-NEXT:   15: CFGScopeEnd(a)
// CHECK-NEXT:    Preds (1): B2
// CHECK-NEXT:    Succs (1): B0
// CHECK-EMPTY:
// CHECK-NEXT:  [B0 (EXIT)]
// CHECK-NEXT:    Preds (1): B1
// Cleanups of an inner scope run before the cleanups of the outer scope.
void test_cleanup_in_nested_scope() {
  int a __attribute__((cleanup(cleanup_a)));
  {
    int b __attribute__((cleanup(cleanup_b)));
    int c;
  }
  int d __attribute__((cleanup(cleanup_d)));
}
