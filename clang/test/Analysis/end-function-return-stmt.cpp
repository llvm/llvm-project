//RUN: %clang_analyze_cc1 -analyzer-checker=debug.AnalysisOrder -analyzer-config debug.AnalysisOrder:EndFunction=true -analyzer-config cfg-lifetime=false,cfg-scopes=false %s 2>&1 | FileCheck %s

// At the end of a function, we can only obtain a ReturnStmt if the last
// CFGElement in the CFGBlock is a CFGStmt, CFGAutomaticObjDtor, or
// CFGCleanupFunction.

void noReturnStmt() {}

struct S {
  S();
  ~S();
};

int dtorAfterReturnStmt() {
  S s;
  return 0;
}

void cleanup_handler(int *p);

int cleanupAfterReturnStmt() {
  int x __attribute__((cleanup(cleanup_handler)));
  return 0;
}

S endsWithReturnStmt() {
  return S();
}

// endsWithReturnStmt()
// CHECK:      EndFunction
// CHECK-NEXT: ReturnStmt: yes
// CHECK-NEXT: CFGElement: CFGStmt

// cleanupAfterReturnStmt()
// CHECK:      EndFunction
// CHECK-NEXT: ReturnStmt: yes
// CHECK-NEXT: CFGElement: CFGCleanupFunction

// dtorAfterReturnStmt()
// CHECK:      EndFunction
// CHECK-NEXT: ReturnStmt: yes
// CHECK-NEXT: CFGElement: CFGAutomaticObjDtor

// noReturnStmt()
// CHECK:      EndFunction
// CHECK-NEXT: ReturnStmt: no
