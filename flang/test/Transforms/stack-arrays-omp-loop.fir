// RUN: fir-opt --stack-arrays %s | FileCheck %s
// RUN: fir-opt --allocation-placement %s | FileCheck %s

func.func private @use(!fir.ref<!fir.char<1,?>>)

// The body of an omp.loop_nest runs once per iteration. A stack allocation
// whose size is only known in the body must give its stack space back at the
// end of every iteration.
// FIXME: No stack save/restore is added, so the stack grows with every
// iteration.
func.func @omp_loop_nest_size_inside(%n: index) {
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  omp.parallel {
    omp.wsloop {
      omp.loop_nest (%iv) : index = (%c1) to (%c10) inclusive step (%c1) {
        %len = arith.addi %n, %iv : index
        %mem = fir.allocmem !fir.char<1,?>(%len : index)
        %ref = fir.convert %mem : (!fir.heap<!fir.char<1,?>>) -> !fir.ref<!fir.char<1,?>>
        fir.call @use(%ref) : (!fir.ref<!fir.char<1,?>>) -> ()
        fir.freemem %mem : !fir.heap<!fir.char<1,?>>
        omp.yield
      }
    }
    omp.terminator
  }
  return
}
// CHECK-LABEL: func.func @omp_loop_nest_size_inside(
// CHECK:         omp.loop_nest
// CHECK-NOT:         llvm.intr.stacksave
// CHECK:           fir.alloca !fir.char<1,?>
// CHECK:           fir.call @use
// CHECK-NOT:         llvm.intr.stackrestore
// CHECK:           omp.yield

// The size is known before the loop: the allocation is hoisted to the
// omp.parallel entry block and needs no stack save/restore.
func.func @omp_loop_nest_size_outside(%n: index) {
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  omp.parallel {
    %len = arith.addi %n, %c1 : index
    omp.wsloop {
      omp.loop_nest (%iv) : index = (%c1) to (%c10) inclusive step (%c1) {
        %mem = fir.allocmem !fir.char<1,?>(%len : index)
        %ref = fir.convert %mem : (!fir.heap<!fir.char<1,?>>) -> !fir.ref<!fir.char<1,?>>
        fir.call @use(%ref) : (!fir.ref<!fir.char<1,?>>) -> ()
        fir.freemem %mem : !fir.heap<!fir.char<1,?>>
        omp.yield
      }
    }
    omp.terminator
  }
  return
}
// CHECK-LABEL: func.func @omp_loop_nest_size_outside(
// CHECK:         omp.parallel {
// CHECK-NEXT:      arith.addi
// CHECK-NEXT:      fir.alloca !fir.char<1,?>
// CHECK:           omp.loop_nest
// CHECK-NOT:         llvm.intr.stacksave
// CHECK:           omp.yield
