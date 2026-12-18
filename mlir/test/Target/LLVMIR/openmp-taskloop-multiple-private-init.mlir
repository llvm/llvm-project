// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

// Regression check for a taskloop with more than one firstprivate variable
// whose privatizer has an init region.

module {
  llvm.func @init_priv(!llvm.ptr, !llvm.ptr)
  llvm.func @use(!llvm.ptr, !llvm.ptr)

  omp.private {type = firstprivate} @ptr_firstprivate : !llvm.ptr init {
  ^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
    llvm.call @init_priv(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> ()
    omp.yield(%arg1 : !llvm.ptr)
  } copy {
  ^bb0(%arg0: !llvm.ptr, %arg1: !llvm.ptr):
    omp.yield(%arg1 : !llvm.ptr)
  }

  llvm.func @test(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c1 = llvm.mlir.constant(1 : i32) : i32
    %c2 = llvm.mlir.constant(2 : i32) : i32
    omp.taskloop.context private(@ptr_firstprivate %a -> %arg0, @ptr_firstprivate %b -> %arg1 : !llvm.ptr, !llvm.ptr) {
      omp.taskloop.wrapper {
        omp.loop_nest (%iv) : i32 = (%c1) to (%c2) inclusive step (%c1) {
          llvm.call @use(%arg0, %arg1) : (!llvm.ptr, !llvm.ptr) -> ()
          omp.yield
        }
      }
      omp.terminator
    } {omp.combined}
    llvm.return
  }
}

// CHECK-LABEL: define void @test(
// CHECK-SAME:     ptr %[[A:[^,]*]], ptr %[[B:[^)]*]])
// CHECK:      omp.private.init:
// CHECK:        %[[CTX:.*]] = tail call ptr @malloc(
// CHECK:        %[[GEP_A:.*]] = getelementptr {{.*}}ptr %[[CTX]]
// CHECK:        %[[GEP_B:.*]] = getelementptr {{.*}}ptr %[[CTX]]
// CHECK-NEXT:   call void @init_priv(ptr %[[A]], ptr %[[GEP_A]])
// CHECK-NEXT:   call void @init_priv(ptr %[[B]], ptr %[[GEP_B]])
// CHECK-NEXT:   br label %omp.private.copy
