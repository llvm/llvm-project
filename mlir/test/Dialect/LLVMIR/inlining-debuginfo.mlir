// RUN: mlir-opt %s -inline -mlir-print-debuginfo | FileCheck %s
// RUN: mlir-opt %s -inline -mlir-print-debuginfo | mlir-translate -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

llvm.func @foo() -> !llvm.ptr

llvm.func @with_byval_arg(%ptr : !llvm.ptr { llvm.byval = f64 }) {
  llvm.return
}

// CHECK-LABEL: llvm.func @test_byval
llvm.func @test_byval() {
  // CHECK: %[[COPY:.+]] = llvm.alloca %{{.+}} x f64
  // CHECK-SAME: loc(#[[$LOC:.+]])
  // CHECK: %[[ORIG:.+]] = llvm.call @foo() : () -> !llvm.ptr loc(#[[$LOC]])
  %0 = llvm.call @foo() : () -> !llvm.ptr loc("inlining-debuginfo.mlir":14:2)
  // CHECK: "llvm.intr.memcpy"(%[[COPY]], %[[ORIG]]
  // CHECK-SAME: loc(#[[$LOC]])
  llvm.call @with_byval_arg(%0) : (!llvm.ptr) -> ()
  llvm.return
}

#file = #llvm.di_file<"test.c" in "/">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_C, file = #file, isOptimized = true>
#caller = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file, name = "caller", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#leaf = #llvm.di_subprogram<id = distinct[2]<>, compileUnit = #cu, scope = #file, name = "leaf", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#wrapper = #llvm.di_subprogram<id = distinct[3]<>, compileUnit = #cu, scope = #file, name = "debug_wrapper", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#wrapper_loc = loc(fused<#wrapper>["test.c":20:1])

llvm.func @leaf() attributes {no_inline} {
  llvm.return
} loc(fused<#leaf>["test.c":1:1])

llvm.func @wrapper() {
  llvm.call @leaf() : () -> () loc(unknown)
  llvm.return
} loc(unknown)

// LLVM-LABEL: define void @caller()
// LLVM-SAME: !dbg ![[$CALLER:[0-9]+]]
// LLVM: call void @leaf(), !dbg ![[$INLINED:[0-9]+]]
llvm.func @caller() {
  llvm.call @wrapper() : () -> () loc(unknown)
  llvm.return
} loc(fused<#caller>["test.c":10:1])

llvm.func @debug_wrapper() {
  llvm.call @leaf() : () -> () loc(#wrapper_loc)
  llvm.return
} loc(#wrapper_loc)

// LLVM-LABEL: define void @caller_without_scope()
// LLVM: call void @leaf(), !dbg ![[$NO_SCOPE:[0-9]+]]
llvm.func @caller_without_scope() {
  llvm.call @debug_wrapper() : () -> () loc(unknown)
  llvm.return
} loc(unknown)

// CHECK-DAG: #[[$LOC]] = loc("inlining-debuginfo.mlir":14:2)
// CHECK-DAG: loc("<unknown>":0:0)

// LLVM-DAG: ![[$INLINED]] = !DILocation(line: 0, scope: ![[$CALLER]])
// LLVM-DAG: ![[WRAPPER:[0-9]+]] = distinct !DISubprogram(name: "debug_wrapper",
// LLVM-DAG: ![[$NO_SCOPE]] = !DILocation(line: 20, column: 1, scope: ![[WRAPPER]])
