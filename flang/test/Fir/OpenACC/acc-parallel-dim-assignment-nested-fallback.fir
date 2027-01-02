// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" %s --split-input-file | FileCheck %s

// CHECK-LABEL: @inner_
// CHECK: acc.kernel_environment
// CHECK: %[[C128:.*]] = arith.constant 128 : index
// CHECK: %[[C1000:.*]] = arith.constant 1000 : index
// CHECK: %[[PARWIDTH_BLOCK:.*]] = acc.par_width %[[C1000]] par_dim(#acc.par_dim<block_x>)
// CHECK: %[[PARWIDTH_THREAD:.*]] = acc.par_width %[[C128]] par_dim(#acc.par_dim<thread_x>)
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: acc.par_width %[[C1]] par_dim(#acc.par_dim<sequential>)
// CHECK: acc.compute_region launch(%{{.*}} = %[[PARWIDTH_BLOCK]], %{{.*}} = %[[PARWIDTH_THREAD]]) ins(%{{.*}}, %{{.*}}) {
// CHECK: scf.parallel {{.*}} {
// CHECK: scf.parallel {{.*}} {
// CHECK: scf.reduce
// CHECK: } {acc.par_dims = #acc<par_dims[block_x, thread_x]>}
// CHECK: scf.reduce
// CHECK: } {acc.par_dims = #acc<par_dims[sequential]>}
// CHECK: acc.yield
// CHECK: } <{origin = "acc.parallel"}>

func.func @inner_(%arg0: !fir.ref<!fir.array<8x8xi32>> {fir.bindc_name = "a"}) attributes {fir.internal_name = "_QPinner"} {
  %c8 = arith.constant 8 : index
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.shape %c8, %c8 : (index, index) -> !fir.shape<2>
  %2 = fir.declare %arg0(%1) dummy_scope %0 uniq_name("_QFinnerEa") : (!fir.ref<!fir.array<8x8xi32>>, !fir.shape<2>, !fir.dscope) -> !fir.ref<!fir.array<8x8xi32>>
  %alloca_1 = memref.alloca() {bindc_name = "n", uniq_name = "_QFinnerEn"} : memref<8xi32>
  %7 = fir.convert %alloca_1 : (memref<8xi32>) -> !fir.ref<!fir.array<8xi32>>
  %8 = fir.shape %c8 : (index) -> !fir.shape<1>
  %9 = fir.declare %7(%8) uniq_name("_QFinnerEn") : (!fir.ref<!fir.array<8xi32>>, !fir.shape<1>) -> !fir.ref<!fir.array<8xi32>>
  %10 = acc.copyin varPtr(%2 : !fir.ref<!fir.array<8x8xi32>>) dataClause(acc_copy) implicit(true) name("a") -> !fir.ref<!fir.array<8x8xi32>>
  %11 = acc.copyin varPtr(%9 : !fir.ref<!fir.array<8xi32>>) dataClause(acc_copy) implicit(true) name("n") -> !fir.ref<!fir.array<8xi32>>
  acc.kernel_environment dataOperands(%10, %11 : !fir.ref<!fir.array<8x8xi32>>, !fir.ref<!fir.array<8xi32>>) {
    acc.compute_region ins(%arg10 = %10, %arg11 = %11) : (!fir.ref<!fir.array<8x8xi32>>, !fir.ref<!fir.array<8xi32>>) {
      %c8_2 = arith.constant 8 : index
      %c0 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %12 = fir.convert %arg11 : (!fir.ref<!fir.array<8xi32>>) -> memref<8xi32>
      %13 = fir.convert %arg10 : (!fir.ref<!fir.array<8x8xi32>>) -> memref<8x8xi32>
      scf.parallel (%arg1) = (%c0) to (%c8_2) step (%c1) {
        %14 = arith.addi %arg1, %c1 : index
        %15 = arith.index_cast %14 : index to i32
        %16 = memref.load %12[%arg1] : memref<8xi32>
        %17 = arith.index_cast %16 : i32 to index
        scf.parallel (%arg2) = (%c0) to (%17) step (%c1) {
          memref.store %15, %13[%arg1, %arg2] : memref<8x8xi32>
          scf.reduce
        } {acc.par_dims = #acc<par_dims[block_x]>}
        scf.reduce
      } {acc.par_dims = #acc<par_dims[sequential]>}
      acc.yield
    } <{origin = "acc.parallel"}>
  }
  acc.copyout accPtr(%11 : !fir.ref<!fir.array<8xi32>>) to varPtr(%9 : !fir.ref<!fir.array<8xi32>>) dataClause(acc_copy) implicit(true) name("n")
  acc.copyout accPtr(%10 : !fir.ref<!fir.array<8x8xi32>>) to varPtr(%2 : !fir.ref<!fir.array<8x8xi32>>) dataClause(acc_copy) implicit(true) name("a")
  return
}
