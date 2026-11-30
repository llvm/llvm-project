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

llvm.func @leaf() attributes {no_inline} {
  llvm.return
} loc(#leaf_loc)

llvm.func @wrapper() {
  llvm.call @leaf() : () -> () loc(unknown)
  llvm.return
} loc(unknown)

// CHECK-LABEL: llvm.func @caller()
// CHECK: llvm.call @leaf() : () -> () loc(#[[$INLINED:.+]])
// LLVM-LABEL: define void @caller()
// LLVM-SAME: !dbg ![[$CALLER:[0-9]+]]
// LLVM: call void @leaf(), !dbg ![[$INLINED:[0-9]+]]
llvm.func @caller() {
  llvm.call @wrapper() : () -> () loc(unknown)
  llvm.return
} loc(#caller_loc)

// CHECK-LABEL: llvm.func @debug_wrapper()
// CHECK: llvm.call @leaf() : () -> () loc(#[[$DEBUG_LOC:.+]])
llvm.func @debug_wrapper() {
  llvm.call @leaf() : () -> () loc(#wrapper_loc)
  llvm.return
} loc(#wrapper_loc)

// CHECK-LABEL: llvm.func @caller_without_scope()
// CHECK: llvm.call @leaf() : () -> () loc(#[[$DEBUG_LOC]])
// LLVM-LABEL: define void @caller_without_scope()
// LLVM: call void @leaf(), !dbg ![[$NO_SCOPE:[0-9]+]]
llvm.func @caller_without_scope() {
  llvm.call @debug_wrapper() : () -> () loc(unknown)
  llvm.return
} loc(unknown)

// LLVM-LABEL: define void @known_caller()
// LLVM-SAME: !dbg ![[$KNOWN_CALLER:[0-9]+]]
// LLVM: call void @leaf(), !dbg ![[$KNOWN_INLINED:[0-9]+]]
llvm.func @known_caller() {
  llvm.call @debug_wrapper() : () -> () loc("test.c":30:2)
  llvm.return
} loc(#known_caller_loc)

#file = #llvm.di_file<"test.c" in "/">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_C, file = #file, isOptimized = true>
#caller = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file, name = "caller", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#leaf = #llvm.di_subprogram<id = distinct[2]<>, compileUnit = #cu, scope = #file, name = "leaf", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#wrapper = #llvm.di_subprogram<id = distinct[3]<>, compileUnit = #cu, scope = #file, name = "debug_wrapper", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#known_caller = #llvm.di_subprogram<id = distinct[4]<>, compileUnit = #cu, scope = #file, name = "known_caller", file = #file, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#caller_loc = loc(fused<#caller>["test.c":10:1])
#leaf_loc = loc(fused<#leaf>["test.c":1:1])
#wrapper_loc = loc(fused<#wrapper>["test.c":20:1])
#known_caller_loc = loc(fused<#known_caller>["test.c":30:1])

// CHECK-DAG: #[[$LOC]] = loc("inlining-debuginfo.mlir":14:2)
// CHECK-DAG: #[[UNKNOWN:.+]] = loc(unknown)
// CHECK-DAG: #[[CALLSITE:.+]] = loc("<unknown>":0:0)
// CHECK-DAG: #[[$INLINED]] = loc(callsite(#[[UNKNOWN]] at #[[CALLSITE]]))

// LLVM-DAG: ![[$CALLER]] = distinct !DISubprogram(name: "caller",
// LLVM-DAG: ![[$INLINED]] = !DILocation(line: 0, scope: ![[$CALLER]])
// LLVM-DAG: ![[$KNOWN_CALLER]] = distinct !DISubprogram(name: "known_caller",
// LLVM-DAG: ![[$KNOWN_INLINED]] = !DILocation(line: 20, column: 1, scope: ![[WRAPPER:[0-9]+]], inlinedAt: ![[KNOWN_CALLSITE:[0-9]+]])
// LLVM-DAG: ![[WRAPPER]] = distinct !DISubprogram(name: "debug_wrapper",
// LLVM-DAG: ![[$NO_SCOPE]] = !DILocation(line: 20, column: 1, scope: ![[WRAPPER]])
// LLVM-DAG: ![[KNOWN_CALLSITE]] = !DILocation(line: 30, column: 2, scope: ![[$KNOWN_CALLER]])
