// A gang loop whose trip count cannot be hoisted out of the compute region gets
// the grid width given by fallback-grid-dim: a positive width is used as is,
// and 0 selects the default block width.

// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" %s --split-input-file | FileCheck %s --check-prefix=DEFAULT
// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment{fallback-grid-dim=200}))" %s --split-input-file | FileCheck %s --check-prefix=GIVEN
// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment{fallback-grid-dim=0}))" %s --split-input-file | FileCheck %s --check-prefix=DEFAULT

// DEFAULT-LABEL: @unknown_tc
// DEFAULT: %[[C1000:.*]] = arith.constant 1000 : index
// DEFAULT: acc.par_width %[[C1000]] par_dim(#acc.par_dim<block_x>)

// GIVEN-LABEL: @unknown_tc
// GIVEN: %[[C200:.*]] = arith.constant 200 : index
// GIVEN: acc.par_width %[[C200]] par_dim(#acc.par_dim<block_x>)
func.func @unknown_tc() {
  %alloca = memref.alloca() {bindc_name = "n", uniq_name = "_QFEn"} : memref<i32>
  %0 = fir.convert %alloca : (memref<i32>) -> !fir.ref<i32>
  %1 = fir.declare %0 uniq_name("_QFEn") : (!fir.ref<i32>) -> !fir.ref<i32>
  %2 = acc.firstprivate_map varPtr(%1 : !fir.ref<i32>) -> !fir.ref<i32>
  acc.compute_region ins(%arg10 = %2) : (!fir.ref<i32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %alloca_1 = memref.alloca() : memref<i32>
    %3 = fir.convert %arg10 : (!fir.ref<i32>) -> memref<i32>
    %4 = memref.load %3[] : memref<i32>
    memref.store %4, %alloca_1[] : memref<i32>
    %5 = memref.load %alloca_1[] : memref<i32>
    %6 = arith.index_cast %5 : i32 to index
    %7 = arith.subi %6, %c1 : index
    %8 = arith.cmpi sge, %7, %c0 : index
    %9 = arith.index_cast %7 : index to i64
    %10 = math.absi %9 : i64
    %11 = arith.index_cast %10 : i64 to index
    %12 = arith.addi %11, %c1 : index
    %13 = arith.select %8, %12, %c0 : index
    scf.parallel (%arg0) = (%c0) to (%13) step (%c1) {
      scf.reduce
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}
