! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=51 -o - %s | FileCheck %s


subroutine omp_tile03(lb, ub, inc)
  integer res, i, lb, ub, inc

  !$omp tile sizes(2)
  !$omp tile sizes(3)
  !$omp tile sizes(4)
  do i = lb, ub, inc
    res = i
  end do
  !$omp end tile
  !$omp end tile
  !$omp end tile

end subroutine omp_tile03


! CHECK:      func.func @_QPomp_tile03(%arg0: !fir.ref<i32> {fir.bindc_name = "lb"}, %arg1: !fir.ref<i32> {fir.bindc_name = "ub"}, %arg2: !fir.ref<i32> {fir.bindc_name = "inc"}) {
! CHECK-NEXT:   %0 = fir.dummy_scope : !fir.dscope
! CHECK-NEXT:   %1 = fir.alloca i32 <{bindc_name = "i", uniq_name = "_QFomp_tile03Ei"}>
! CHECK-NEXT:   %2:2 = hlfir.declare %1 uniq_name("_QFomp_tile03Ei") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-NEXT:   %3:2 = hlfir.declare %arg2 dummy_scope %0 arg 3 uniq_name("_QFomp_tile03Einc") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-NEXT:   %4:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFomp_tile03Elb") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-NEXT:   %5 = fir.alloca i32 <{bindc_name = "res", uniq_name = "_QFomp_tile03Eres"}>
! CHECK-NEXT:   %6:2 = hlfir.declare %5 uniq_name("_QFomp_tile03Eres") : (!fir.ref<i32>) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-NEXT:   %7:2 = hlfir.declare %arg1 dummy_scope %0 arg 2 uniq_name("_QFomp_tile03Eub") : (!fir.ref<i32>, !fir.dscope) -> (!fir.ref<i32>, !fir.ref<i32>)
! CHECK-NEXT:   %c2_i32 = arith.constant 2 : i32
! CHECK-NEXT:   %c3_i32 = arith.constant 3 : i32
! CHECK-NEXT:   %c4_i32 = arith.constant 4 : i32
! CHECK-NEXT:   %8 = fir.load %4#0 : !fir.ref<i32>
! CHECK-NEXT:   %9 = fir.load %7#0 : !fir.ref<i32>
! CHECK-NEXT:   %10 = fir.load %3#0 : !fir.ref<i32>
! CHECK-NEXT:   %c0_i32 = arith.constant 0 : i32
! CHECK-NEXT:   %c1_i32 = arith.constant 1 : i32
! CHECK-NEXT:   %11 = arith.cmpi slt, %10, %c0_i32 : i32
! CHECK-NEXT:   %12 = arith.subi %c0_i32, %10 : i32
! CHECK-NEXT:   %13 = arith.select %11, %12, %10 : i32
! CHECK-NEXT:   %14 = arith.select %11, %9, %8 : i32
! CHECK-NEXT:   %15 = arith.select %11, %8, %9 : i32
! CHECK-NEXT:   %16 = arith.subi %15, %14 : i32
! CHECK-NEXT:   %17 = arith.divui %16, %13 : i32
! CHECK-NEXT:   %18 = arith.addi %17, %c1_i32 overflow<nuw> : i32
! CHECK-NEXT:   %19 = arith.cmpi slt, %15, %14 : i32
! CHECK-NEXT:   %20 = arith.select %19, %c0_i32, %18 : i32
! CHECK-NEXT:   %canonloop = omp.new_cli
! CHECK-NEXT:   omp.canonical_loop(%canonloop) %iv : i32 in range(%20) {
! CHECK-NEXT:     %21 = arith.muli %iv, %10 : i32
! CHECK-NEXT:     %22 = arith.addi %8, %21 : i32
! CHECK-NEXT:     hlfir.assign %22 to %2#0 : i32, !fir.ref<i32>
! CHECK-NEXT:     %23 = fir.load %2#0 : !fir.ref<i32>
! CHECK-NEXT:     hlfir.assign %23 to %6#0 : i32, !fir.ref<i32>
! CHECK-NEXT:     omp.terminator
! CHECK-NEXT:   }
! CHECK-NEXT:   %grid1 = omp.new_cli
! CHECK-NEXT:   %intratile1 = omp.new_cli
! CHECK-NEXT:   omp.tile (%grid1, %intratile1) <- (%canonloop) sizes(%c4_i32 : i32)
! CHECK-NEXT:   %grid1_0 = omp.new_cli
! CHECK-NEXT:   %intratile1_1 = omp.new_cli
! CHECK-NEXT:   omp.tile (%grid1_0, %intratile1_1) <- (%grid1) sizes(%c3_i32 : i32)
! CHECK-NEXT:   %grid1_2 = omp.new_cli
! CHECK-NEXT:   %intratile1_3 = omp.new_cli
! CHECK-NEXT:   omp.tile (%grid1_2, %intratile1_3) <- (%grid1_0) sizes(%c2_i32 : i32)
! CHECK-NEXT:   return
! CHECK-NEXT: }
