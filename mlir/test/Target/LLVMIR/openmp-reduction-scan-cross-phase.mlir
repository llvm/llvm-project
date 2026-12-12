// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// Pure values defined before omp.scan and used after it are recomputed in the
// after-scan block, since the input and scan phases are sibling blocks.

omp.declare_reduction @add_i32 : i32 init {
^bb0(%arg0: i32):
  %0 = llvm.mlir.constant(0 : i32) : i32
  omp.yield(%0 : i32)
} combiner {
^bb0(%arg0: i32, %arg1: i32):
  %0 = llvm.add %arg0, %arg1 : i32
  omp.yield(%0 : i32)
}
llvm.func @scan_cross_use(%a : !llvm.ptr, %b : !llvm.ptr, %x : !llvm.ptr) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c100 = llvm.mlir.constant(100 : i32) : i32
  omp.parallel {
    omp.wsloop reduction(inscan @add_i32 %x -> %prv : !llvm.ptr) {
      omp.loop_nest (%i) : i32 = (%c1) to (%c100) inclusive step (%c1) {
        %idx = llvm.sext %i : i32 to i64
        %p = llvm.getelementptr %a[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %e = llvm.load %p : !llvm.ptr -> i32
        %v = llvm.load %prv : !llvm.ptr -> i32
        %s = llvm.add %v, %e : i32
        llvm.store %s, %prv : i32, !llvm.ptr
        omp.scan inclusive(%prv : !llvm.ptr)
        %r = llvm.load %prv : !llvm.ptr -> i32
        %q = llvm.getelementptr %b[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %r, %q : i32, !llvm.ptr
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @scan_cross_use..omp_par
// CHECK: omp.after.scan.bb{{[0-9]*}}:
// CHECK-NEXT: %[[IDX1:.+]] = sext i32 %{{.+}} to i64
// CHECK-NEXT: %[[R1:.+]] = load i32, ptr
// CHECK-NEXT: %[[Q1:.+]] = getelementptr [4 x i8], ptr %{{.+}}, i64 %[[IDX1]]
// CHECK-NEXT: store i32 %[[R1]], ptr %[[Q1]]
// CHECK: omp.after.scan.bb{{[0-9]*}}:
// CHECK-NEXT: %[[IDX2:.+]] = sext i32 %{{.+}} to i64
// CHECK-NEXT: %[[R2:.+]] = load i32, ptr
// CHECK-NEXT: %[[Q2:.+]] = getelementptr [4 x i8], ptr %{{.+}}, i64 %[[IDX2]]
// CHECK-NEXT: store i32 %[[R2]], ptr %[[Q2]]

// -----

// A combiner spanning multiple blocks: the prefix-scan result must be stored
// in the block where the combiner ends, not after its entry block's branch.

omp.declare_reduction @add_mb_i32 : i32 init {
^bb0(%arg0: i32):
  %0 = llvm.mlir.constant(0 : i32) : i32
  omp.yield(%0 : i32)
} combiner {
^bb0(%arg0: i32, %arg1: i32):
  llvm.br ^bb1
^bb1:
  %0 = llvm.add %arg0, %arg1 : i32
  omp.yield(%0 : i32)
}
llvm.func @scan_multiblock_combiner(%a : !llvm.ptr, %x : !llvm.ptr) {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c100 = llvm.mlir.constant(100 : i32) : i32
  omp.parallel {
    omp.wsloop reduction(inscan @add_mb_i32 %x -> %prv : !llvm.ptr) {
      omp.loop_nest (%i) : i32 = (%c1) to (%c100) inclusive step (%c1) {
        %v = llvm.load %prv : !llvm.ptr -> i32
        %e = llvm.load %a : !llvm.ptr -> i32
        %s = llvm.add %v, %e : i32
        llvm.store %s, %prv : i32, !llvm.ptr
        omp.scan inclusive(%prv : !llvm.ptr)
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}

// CHECK-LABEL: define internal void @scan_multiblock_combiner..omp_par
// CHECK: omp.inner.log.scan.body:
// CHECK: %[[RES:.+]] = add i32 %{{[0-9]+}}, %{{[0-9]+}}{{$}}
// CHECK-NEXT: br label %[[CONT:.+]]
// CHECK: [[CONT]]:
// CHECK-NEXT: %[[PHI:.+]] = phi i32 [ %[[RES]],
// CHECK-NEXT: store i32 %[[PHI]], ptr %arrayOffset
// CHECK: br i1 %{{.+}}, label %omp.inner.log.scan.body, label %omp.inner.log.scan.exit
