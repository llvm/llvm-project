// RUN: fir-opt --function-attr="uwtable-kind=Async" %s | FileCheck %s --check-prefixes=CHECK,ASYNC
// RUN: fir-opt --function-attr="uwtable-kind=Sync" %s | FileCheck %s --check-prefixes=CHECK,SYNC
// RUN: fir-opt --function-attr="uwtable-kind=None" %s | FileCheck %s --check-prefixes=CHECK,NONE
// RUN: fir-opt --function-attr %s | FileCheck %s --check-prefixes=CHECK,NONE

// Only definitions get the attribute.
func.func private @_QPdecl()

func.func @_QPtest() {
  return
}

// CHECK-LABEL: func.func private @_QPdecl()
// CHECK-NOT:   llvm.uwtable_kind
// CHECK-LABEL: func.func @_QPtest()
// ASYNC-SAME:  llvm.uwtable_kind = #llvm.uwtableKind<async>
// SYNC-SAME:   llvm.uwtable_kind = #llvm.uwtableKind<sync>
// NONE-NOT:    llvm.uwtable_kind
