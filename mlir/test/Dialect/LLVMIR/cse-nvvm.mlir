// RUN: mlir-opt %s -cse -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: @nvvm_special_regs_clock
llvm.func @nvvm_special_regs_clock() -> !llvm.struct<(i32, i32)> {
  %0 = llvm.mlir.zero: !llvm.struct<(i32, i32)>
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.clock
  %1 = nvvm.read.ptx.sreg.clock : i32
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.clock
  %2 = nvvm.read.ptx.sreg.clock : i32
  %4 = llvm.insertvalue %1, %0[0]: !llvm.struct<(i32, i32)>
  %5 = llvm.insertvalue %2, %4[1]: !llvm.struct<(i32, i32)>
  llvm.return %5: !llvm.struct<(i32, i32)>
}

// CHECK-LABEL: @nvvm_special_regs_clock64
llvm.func @nvvm_special_regs_clock64() -> !llvm.struct<(i64, i64)> {
  %0 = llvm.mlir.zero: !llvm.struct<(i64, i64)>
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.clock64
  %1 = nvvm.read.ptx.sreg.clock64 : i64
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.clock64
  %2 = nvvm.read.ptx.sreg.clock64 : i64
  %4 = llvm.insertvalue %1, %0[0]: !llvm.struct<(i64, i64)>
  %5 = llvm.insertvalue %2, %4[1]: !llvm.struct<(i64, i64)>
  llvm.return %5: !llvm.struct<(i64, i64)>
}

// CHECK-LABEL: @nvvm_special_regs_globaltimer
llvm.func @nvvm_special_regs_globaltimer() -> !llvm.struct<(i64, i64)> {
  %0 = llvm.mlir.zero: !llvm.struct<(i64, i64)>
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.globaltimer
  %1 = nvvm.read.ptx.sreg.globaltimer : i64
  // CHECK:  {{.*}} = nvvm.read.ptx.sreg.globaltimer
  %2 = nvvm.read.ptx.sreg.globaltimer : i64
  %4 = llvm.insertvalue %1, %0[0]: !llvm.struct<(i64, i64)>
  %5 = llvm.insertvalue %2, %4[1]: !llvm.struct<(i64, i64)>
  llvm.return %5: !llvm.struct<(i64, i64)>
}

// -----

llvm.func @use(i1, i1)
llvm.func @write(!llvm.ptr<3>)

// CHECK-LABEL: llvm.func @check_layout_cse
llvm.func @check_layout_cse(%bar: !llvm.ptr<3>) {
  // CHECK: %[[RESULT:.*]] = nvvm.mbarrier.check_layout
  %a = nvvm.mbarrier.check_layout %bar layout = 0 : !llvm.ptr<3> -> i1
  %b = nvvm.mbarrier.check_layout %bar layout = 0 : !llvm.ptr<3> -> i1
  // CHECK-NOT: nvvm.mbarrier.check_layout
  // CHECK: llvm.call @use(%[[RESULT]], %[[RESULT]])
  llvm.call @use(%a, %b) : (i1, i1) -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func @check_layout_different_layouts
llvm.func @check_layout_different_layouts(%bar: !llvm.ptr<3>) {
  // CHECK: %[[FIRST:.*]] = nvvm.mbarrier.check_layout
  %a = nvvm.mbarrier.check_layout %bar layout = 0 : !llvm.ptr<3> -> i1
  // CHECK: %[[SECOND:.*]] = nvvm.mbarrier.check_layout {{.*}} layout = 1
  %b = nvvm.mbarrier.check_layout %bar layout = 1 : !llvm.ptr<3> -> i1
  // CHECK: llvm.call @use(%[[FIRST]], %[[SECOND]])
  llvm.call @use(%a, %b) : (i1, i1) -> ()
  llvm.return
}

// CHECK-LABEL: llvm.func @check_layout_intervening_write
llvm.func @check_layout_intervening_write(%bar: !llvm.ptr<3>) {
  // CHECK: %[[FIRST:.*]] = nvvm.mbarrier.check_layout
  %a = nvvm.mbarrier.check_layout %bar layout = 0 : !llvm.ptr<3> -> i1
  // CHECK: llvm.call @write
  llvm.call @write(%bar) : (!llvm.ptr<3>) -> ()
  // CHECK: %[[SECOND:.*]] = nvvm.mbarrier.check_layout
  %b = nvvm.mbarrier.check_layout %bar layout = 0 : !llvm.ptr<3> -> i1
  // CHECK: llvm.call @use(%[[FIRST]], %[[SECOND]])
  llvm.call @use(%a, %b) : (i1, i1) -> ()
  llvm.return
}
