// RUN: fir-opt --acc-fir-to-memref %s | FileCheck %s --check-prefixes=CHECK,DEFAULT
// RUN: fir-opt --acc-fir-to-memref="preserve-logical-ops=true" %s | FileCheck %s --check-prefixes=CHECK,PRESERVE

// CHECK-LABEL: func.func @reduction_init_scalar
// CHECK:       %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[RED:.*]] = acc.reduction_init %[[CARG]] <add> : memref<i32> {
// CHECK:         %[[ALLOCA:.*]] = fir.alloca i32
// CHECK:         %[[YIELD_VAL:.*]] = fir.convert %[[ALLOCA]] : (!fir.ref<i32>) -> memref<i32>
// CHECK:         acc.yield %[[YIELD_VAL]] : memref<i32>
// CHECK:       }
// CHECK:       %[[RES:.*]] = fir.convert %[[RED]] : (memref<i32>) -> !fir.ref<i32>
// CHECK:       return %[[RES]] : !fir.ref<i32>
func.func @reduction_init_scalar(%arg0: !fir.ref<i32>) -> !fir.ref<i32> {
  %0 = acc.reduction_init %arg0 <add> : !fir.ref<i32> {
    %alloca = fir.alloca i32
    acc.yield %alloca : !fir.ref<i32>
  }
  return %0 : !fir.ref<i32>
}

// CHECK-LABEL: func.func @reduction_init_named
// CHECK:       %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[RED:.*]] = acc.reduction_init %[[CARG]] <add> : memref<i32> {
// CHECK:         acc.yield %{{.*}} : memref<i32>
// CHECK:       } {acc.var_name = #acc.var_name<"r">}
// CHECK:       fir.convert %[[RED]] : (memref<i32>) -> !fir.ref<i32>
func.func @reduction_init_named(%arg0: !fir.ref<i32> {fir.bindc_name = "r"}) -> !fir.ref<i32> {
  %0 = acc.reduction_init %arg0 <add> : !fir.ref<i32> {
    %alloca = fir.alloca i32
    acc.yield %alloca : !fir.ref<i32>
  } {acc.var_name = #acc.var_name<"r">}
  return %0 : !fir.ref<i32>
}

// CHECK-LABEL: func.func @reduction_init_pardims
// CHECK:       %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[RED:.*]] = acc.reduction_init %[[CARG]] <add> : memref<i32> {
// CHECK:         acc.yield %{{.*}} : memref<i32>
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>, acc.var_name = #acc.var_name<"r">}
// CHECK:       fir.convert %[[RED]] : (memref<i32>) -> !fir.ref<i32>
func.func @reduction_init_pardims(%arg0: !fir.ref<i32> {fir.bindc_name = "r"}) -> !fir.ref<i32> {
  %0 = acc.reduction_init %arg0 <add> : !fir.ref<i32> {
    %alloca = fir.alloca i32
    acc.yield %alloca : !fir.ref<i32>
  } {acc.par_dims = #acc<par_dims[block_x]>, acc.var_name = #acc.var_name<"r">}
  return %0 : !fir.ref<i32>
}

// No name on the op and no name derivable from a block argument's bindc_name:
// the converted reduction gets no acc.var_name.
// CHECK-LABEL: func.func @reduction_init_unnamed
// CHECK:       %[[RED:.*]] = acc.reduction_init %{{.*}} <add> : memref<i32> {
// CHECK-NOT:   acc.var_name
// CHECK:       }
func.func @reduction_init_unnamed(%arg0: !fir.ref<i32> {fir.bindc_name = "r"}) -> !fir.ref<i32> {
  %0 = acc.reduction_init %arg0 <add> : !fir.ref<i32> {
    %alloca = fir.alloca i32
    acc.yield %alloca : !fir.ref<i32>
  }
  return %0 : !fir.ref<i32>
}

// No acc.var_name on the op: the name is derived from the variable operand's
// fir.declare (mangled "_QFtestEr" -> "r").
// CHECK-LABEL: func.func @reduction_init_derived_name
// CHECK:       acc.reduction_init %{{.*}} <add> : memref<i32> {
// CHECK:       } {acc.var_name = #acc.var_name<"r">}
func.func @reduction_init_derived_name(%arg0: !fir.ref<i32>) -> !fir.ref<i32> {
  %0 = fir.dummy_scope : !fir.dscope
  %1 = fir.declare %arg0 dummy_scope %0 uniq_name("_QFtestEr") : (!fir.ref<i32>, !fir.dscope) -> !fir.ref<i32>
  %2 = acc.reduction_init %1 <add> : !fir.ref<i32> {
    %alloca = fir.alloca i32
    acc.yield %alloca : !fir.ref<i32>
  }
  return %2 : !fir.ref<i32>
}

// CHECK-LABEL: func.func @reduction_init_array
// CHECK:       %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<!fir.array<8xi32>>) -> memref<8xi32>
// CHECK:       %[[RED:.*]] = acc.reduction_init %[[CARG]] <add> : memref<8xi32> {
// CHECK:         acc.yield %{{.*}} : memref<8xi32>
// CHECK:       }
// CHECK:       fir.convert %[[RED]] : (memref<8xi32>) -> !fir.ref<!fir.array<8xi32>>
func.func @reduction_init_array(%arg0: !fir.ref<!fir.array<8xi32>>) -> !fir.ref<!fir.array<8xi32>> {
  %0 = acc.reduction_init %arg0 <add> : !fir.ref<!fir.array<8xi32>> {
    %alloca = fir.alloca !fir.array<8xi32>
    acc.yield %alloca : !fir.ref<!fir.array<8xi32>>
  }
  return %0 : !fir.ref<!fir.array<8xi32>>
}

// CHECK-LABEL: func.func @reduction_combine_scalar
// CHECK:       %[[C0:.*]] = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[C1:.*]] = fir.convert %arg1 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       acc.reduction_combine %[[C0]] into %[[C1]] <add> : memref<i32>
func.func @reduction_combine_scalar(%arg0: !fir.ref<i32>, %arg1: !fir.ref<i32>) {
  acc.reduction_combine %arg0 into %arg1 <add> : !fir.ref<i32>
  return
}

// CHECK-LABEL: func.func @reduction_combine_region_scalar
// CHECK-SAME:    %[[ARG0:.*]]: !fir.ref<i32>, %[[ARG1:.*]]: !fir.ref<i32>
// CHECK:       %[[C0:.*]] = fir.convert %[[ARG0]] : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[C1:.*]] = fir.convert %[[ARG1]] : (!fir.ref<i32>) -> memref<i32>
// CHECK:       acc.reduction_combine_region %[[C1]] into %[[C0]] : memref<i32> {
// CHECK:         %[[L0:.*]] = fir.load %[[ARG0]] : !fir.ref<i32>
// CHECK:         %[[L1:.*]] = fir.load %[[ARG1]] : !fir.ref<i32>
// CHECK:         %[[ADD:.*]] = arith.addi %[[L0]], %[[L1]] : i32
// CHECK:         fir.store %[[ADD]] to %[[ARG0]] : !fir.ref<i32>
// CHECK:       }
func.func @reduction_combine_region_scalar(%arg0: !fir.ref<i32>, %arg1: !fir.ref<i32>) {
  acc.reduction_combine_region %arg1 into %arg0 : !fir.ref<i32> {
    %0 = fir.load %arg0 : !fir.ref<i32>
    %1 = fir.load %arg1 : !fir.ref<i32>
    %2 = arith.addi %0, %1 : i32
    fir.store %2 to %arg0 : !fir.ref<i32>
    acc.yield
  }
  return
}

// CHECK-LABEL: func.func @reduction_combine_region_pardims
// CHECK:       %[[C0:.*]] = fir.convert %arg0 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       %[[C1:.*]] = fir.convert %arg1 : (!fir.ref<i32>) -> memref<i32>
// CHECK:       acc.reduction_combine_region %[[C1]] into %[[C0]] : memref<i32> {
// CHECK:       } {acc.par_dims = #acc<par_dims[block_x]>}
func.func @reduction_combine_region_pardims(%arg0: !fir.ref<i32>, %arg1: !fir.ref<i32>) {
  acc.reduction_combine_region %arg1 into %arg0 : !fir.ref<i32> {
    acc.yield
  } {acc.par_dims = #acc<par_dims[block_x]>}
  return
}

// 1-D box combine.
// CHECK-LABEL: func.func @reduction_box_combine
// CHECK:       %[[ADDR0:.*]] = fir.box_addr %arg0 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:       %[[ESIZ0:.*]] = fir.box_elesize %arg0 : (!fir.box<!fir.array<?xi32>>) -> index
// CHECK:       %[[C0_0:.*]] = arith.constant 0 : index
// CHECK:       %[[DIMS0:.*]]:3 = fir.box_dims %arg0, %[[C0_0]] : (!fir.box<!fir.array<?xi32>>, index) -> (index, index, index)
// CHECK:       %[[STR0:.*]] = arith.divsi %[[DIMS0]]#2, %[[ESIZ0]] : index
// CHECK:       %[[FLAT0:.*]] = fir.convert %[[ADDR0]] : (!fir.ref<!fir.array<?xi32>>) -> memref<?xi32>
// CHECK:       %[[MEM0:.*]] = memref.reinterpret_cast %[[FLAT0]] to offset: [{{.*}}], sizes: [%[[DIMS0]]#1], strides: [%[[STR0]]] : memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       %[[ADDR1:.*]] = fir.box_addr %arg1 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:       %[[ESIZ1:.*]] = fir.box_elesize %arg1 : (!fir.box<!fir.array<?xi32>>) -> index
// CHECK:       %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:       %[[DIMS1:.*]]:3 = fir.box_dims %arg1, %[[C0_1]] : (!fir.box<!fir.array<?xi32>>, index) -> (index, index, index)
// CHECK:       %[[STR1:.*]] = arith.divsi %[[DIMS1]]#2, %[[ESIZ1]] : index
// CHECK:       %[[FLAT1:.*]] = fir.convert %[[ADDR1]] : (!fir.ref<!fir.array<?xi32>>) -> memref<?xi32>
// CHECK:       %[[MEM1:.*]] = memref.reinterpret_cast %[[FLAT1]] to offset: [{{.*}}], sizes: [%[[DIMS1]]#1], strides: [%[[STR1]]] : memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       acc.reduction_combine %[[MEM0]] into %[[MEM1]] <add> : memref<?xi32, strided<[?], offset: ?>>
func.func @reduction_box_combine(%arg0: !fir.box<!fir.array<?xi32>>, %arg1: !fir.box<!fir.array<?xi32>>) {
  acc.reduction_combine %arg0 into %arg1 <add> : !fir.box<!fir.array<?xi32>>
  return
}

// 2-D box combine.
// CHECK-LABEL: func.func @reduction_box_combine_2d
// CHECK:       fir.box_addr %arg0 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.ref<!fir.array<?x?xi32>>
// CHECK:       %[[MEM0:.*]] = memref.reinterpret_cast
// CHECK-SAME:    memref<?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       fir.box_addr %arg1 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.ref<!fir.array<?x?xi32>>
// CHECK:       %[[MEM1:.*]] = memref.reinterpret_cast
// CHECK-SAME:    memref<?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       acc.reduction_combine %[[MEM0]] into %[[MEM1]] <add> : memref<?x?xi32, strided<[?, ?], offset: ?>>
func.func @reduction_box_combine_2d(%arg0: !fir.box<!fir.array<?x?xi32>>, %arg1: !fir.box<!fir.array<?x?xi32>>) {
  acc.reduction_combine %arg0 into %arg1 <add> : !fir.box<!fir.array<?x?xi32>>
  return
}

// 1-D box combine_region. destVar (%arg1) is converted first, then srcVar (%arg0).
// CHECK-LABEL: func.func @reduction_box_combine_region
// CHECK:       fir.box_addr %arg1 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:       %[[DEST:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       fir.box_addr %arg0 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:       %[[SRC:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       acc.reduction_combine_region %[[SRC]] into %[[DEST]] : memref<?xi32, strided<[?], offset: ?>>
func.func @reduction_box_combine_region(%arg0: !fir.box<!fir.array<?xi32>>, %arg1: !fir.box<!fir.array<?xi32>>) {
  acc.reduction_combine_region %arg0 into %arg1 : !fir.box<!fir.array<?xi32>> {
  }
  return
}

// 2-D box combine_region. destVar (%arg1) is converted first, then srcVar (%arg0).
// CHECK-LABEL: func.func @reduction_box_combine_region_2d
// CHECK:       fir.box_addr %arg1 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.ref<!fir.array<?x?xi32>>
// CHECK:       %[[DEST:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       fir.box_addr %arg0 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.ref<!fir.array<?x?xi32>>
// CHECK:       %[[SRC:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       acc.reduction_combine_region %[[SRC]] into %[[DEST]] : memref<?x?xi32, strided<[?, ?], offset: ?>>
func.func @reduction_box_combine_region_2d(%arg0: !fir.box<!fir.array<?x?xi32>>, %arg1: !fir.box<!fir.array<?x?xi32>>) {
  acc.reduction_combine_region %arg0 into %arg1 : !fir.box<!fir.array<?x?xi32>> {
  }
  return
}

// init -> combine_region chain: init result is already a memref, so only dest (%arg2) is extracted.
// CHECK-LABEL: func.func @reduction_box_init_combine_region
// CHECK:       fir.box_addr %arg0
// CHECK:       %[[PRIV:.*]] = acc.reduction_init
// CHECK-SAME:    memref<?xi32, strided<[?], offset: ?>>
// CHECK:       fir.box_addr %arg2
// CHECK:       %[[DEST:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       acc.reduction_combine_region %[[PRIV]] into %[[DEST]] : memref<?xi32, strided<[?], offset: ?>>
func.func @reduction_box_init_combine_region(
    %arg0: !fir.box<!fir.array<?xi32>>,
    %arg1: !fir.box<!fir.array<?xi32>>,
    %arg2: !fir.box<!fir.array<?xi32>>) {
  %priv = acc.reduction_init %arg0 <add> : !fir.box<!fir.array<?xi32>> {
    acc.yield %arg1 : !fir.box<!fir.array<?xi32>>
  }
  acc.reduction_combine_region %priv into %arg2 : !fir.box<!fir.array<?xi32>> {
  }
  return
}

// init -> combine chain: init result is already a memref, so only dest (%arg2) is extracted.
// CHECK-LABEL: func.func @reduction_box_init_combine
// CHECK:       fir.box_addr %arg0
// CHECK:       %[[PRIV:.*]] = acc.reduction_init
// CHECK-SAME:    memref<?xi32, strided<[?], offset: ?>>
// CHECK:       fir.box_addr %arg2
// CHECK:       %[[DEST:.*]] = memref.reinterpret_cast {{.*}} memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       acc.reduction_combine %[[PRIV]] into %[[DEST]] <add> : memref<?xi32, strided<[?], offset: ?>>
func.func @reduction_box_init_combine(
    %arg0: !fir.box<!fir.array<?xi32>>,
    %arg1: !fir.box<!fir.array<?xi32>>,
    %arg2: !fir.box<!fir.array<?xi32>>) {
  %0 = acc.reduction_init %arg0 <add> : !fir.box<!fir.array<?xi32>> {
    acc.yield %arg1 : !fir.box<!fir.array<?xi32>>
  }
  acc.reduction_combine %0 into %arg2 <add> : !fir.box<!fir.array<?xi32>>
  return
}

// 1-D box init: extracts both the init operand and the init-region yield value.
// CHECK-LABEL: func.func @reduction_box_array
// CHECK:       %[[ADDR0:.*]] = fir.box_addr %arg0 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:       %[[ESIZ0:.*]] = fir.box_elesize %arg0 : (!fir.box<!fir.array<?xi32>>) -> index
// CHECK:       %[[C0:.*]] = arith.constant 0 : index
// CHECK:       %[[DIMS0:.*]]:3 = fir.box_dims %arg0, %[[C0]] : (!fir.box<!fir.array<?xi32>>, index) -> (index, index, index)
// CHECK:       %[[STR0:.*]] = arith.divsi %[[DIMS0]]#2, %[[ESIZ0]] : index
// CHECK:       %[[FLAT0:.*]] = fir.convert %[[ADDR0]] : (!fir.ref<!fir.array<?xi32>>) -> memref<?xi32>
// CHECK:       %[[MEM0:.*]] = memref.reinterpret_cast %[[FLAT0]] to offset: [{{.*}}], sizes: [%[[DIMS0]]#1], strides: [%[[STR0]]] : memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:       %[[PRIV:.*]] = acc.reduction_init %[[MEM0]] <add> : memref<?xi32, strided<[?], offset: ?>> {
// CHECK:         %[[ADDR1:.*]] = fir.box_addr %arg1 : (!fir.box<!fir.array<?xi32>>) -> !fir.ref<!fir.array<?xi32>>
// CHECK:         %[[ESIZ1:.*]] = fir.box_elesize %arg1 : (!fir.box<!fir.array<?xi32>>) -> index
// CHECK:         %[[C0_1:.*]] = arith.constant 0 : index
// CHECK:         %[[DIMS1:.*]]:3 = fir.box_dims %arg1, %[[C0_1]] : (!fir.box<!fir.array<?xi32>>, index) -> (index, index, index)
// CHECK:         %[[STR1:.*]] = arith.divsi %[[DIMS1]]#2, %[[ESIZ1]] : index
// CHECK:         %[[FLAT1:.*]] = fir.convert %[[ADDR1]] : (!fir.ref<!fir.array<?xi32>>) -> memref<?xi32>
// CHECK:         %[[MEM1:.*]] = memref.reinterpret_cast %[[FLAT1]] to offset: [{{.*}}], sizes: [%[[DIMS1]]#1], strides: [%[[STR1]]] : memref<?xi32> to memref<?xi32, strided<[?], offset: ?>>
// CHECK:         acc.yield %[[MEM1]] : memref<?xi32, strided<[?], offset: ?>>
// CHECK:       }
func.func @reduction_box_array(
    %arg0: !fir.box<!fir.array<?xi32>>,
    %arg1: !fir.box<!fir.array<?xi32>>) {
  %0 = acc.reduction_init %arg0 <add> : !fir.box<!fir.array<?xi32>> {
    acc.yield %arg1 : !fir.box<!fir.array<?xi32>>
  }
  return
}

// 2-D box init: iterates dimensions in reverse Fortran order.
// CHECK-LABEL: func.func @reduction_box_array_2d
// CHECK:       fir.box_addr %arg0 : (!fir.box<!fir.array<?x?xi32>>) -> !fir.ref<!fir.array<?x?xi32>>
// CHECK:       fir.box_elesize %arg0 : (!fir.box<!fir.array<?x?xi32>>) -> index
// CHECK:       arith.constant 1 : index
// CHECK:       fir.box_dims %arg0, %{{.*}} : (!fir.box<!fir.array<?x?xi32>>, index) -> (index, index, index)
// CHECK:       arith.constant 0 : index
// CHECK:       fir.box_dims %arg0, %{{.*}} : (!fir.box<!fir.array<?x?xi32>>, index) -> (index, index, index)
// CHECK:       fir.convert %{{.*}} : (!fir.ref<!fir.array<?x?xi32>>) -> memref<?xi32>
// CHECK:       %[[MEM0:.*]] = memref.reinterpret_cast
// CHECK-SAME:    memref<?xi32> to memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       acc.reduction_init %[[MEM0]] <add> : memref<?x?xi32, strided<[?, ?], offset: ?>> {
// CHECK:         acc.yield %{{.*}} : memref<?x?xi32, strided<[?, ?], offset: ?>>
// CHECK:       }
func.func @reduction_box_array_2d(
    %arg0: !fir.box<!fir.array<?x?xi32>>,
    %arg1: !fir.box<!fir.array<?x?xi32>>) {
  %0 = acc.reduction_init %arg0 <add> : !fir.box<!fir.array<?x?xi32>> {
    acc.yield %arg1 : !fir.box<!fir.array<?x?xi32>>
  }
  return
}

// Ref-to-box combine: left untouched.
// CHECK-LABEL: func.func @reduction_ref_box_combine
// CHECK-NOT:   fir.box_addr
// CHECK-NOT:   memref.reinterpret_cast
// CHECK:       acc.reduction_combine %arg0 into %arg1 <add> : !fir.ref<!fir.box<!fir.array<?xi32>>>
// CHECK-NOT:   fir.box_addr
// CHECK-NOT:   memref.reinterpret_cast
func.func @reduction_ref_box_combine(
    %arg0: !fir.ref<!fir.box<!fir.array<?xi32>>>,
    %arg1: !fir.ref<!fir.box<!fir.array<?xi32>>>) {
  acc.reduction_combine %arg0 into %arg1 <add> : !fir.ref<!fir.box<!fir.array<?xi32>>>
  return
}

// Ref-to-box combine_region: left untouched.
// CHECK-LABEL: func.func @reduction_ref_box_combine_region
// CHECK-NOT:   fir.box_addr
// CHECK-NOT:   memref.reinterpret_cast
// CHECK:       acc.reduction_combine_region %arg0 into %arg1 : !fir.ref<!fir.box<!fir.array<?xi32>>>
// CHECK-NOT:   fir.box_addr
// CHECK-NOT:   memref.reinterpret_cast
func.func @reduction_ref_box_combine_region(
    %arg0: !fir.ref<!fir.box<!fir.array<?xi32>>>,
    %arg1: !fir.ref<!fir.box<!fir.array<?xi32>>>) {
  acc.reduction_combine_region %arg0 into %arg1 : !fir.ref<!fir.box<!fir.array<?xi32>>> {
  }
  return
}

// CHECK-LABEL: func.func @reduction_init_logical
// DEFAULT:     %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// DEFAULT:     %[[RED:.*]] = acc.reduction_init %[[CARG]] <land> : memref<i32>
// DEFAULT:       acc.yield %{{.*}} : memref<i32>
// DEFAULT:     fir.convert %[[RED]] : (memref<i32>) -> !fir.ref<!fir.logical<4>>
// PRESERVE:    %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE:    %[[RED:.*]] = acc.reduction_init %[[CARG]] <land> : memref<!fir.logical<4>>
// PRESERVE:      acc.yield %{{.*}} : memref<!fir.logical<4>>
// PRESERVE:    fir.convert %[[RED]] : (memref<!fir.logical<4>>) -> !fir.ref<!fir.logical<4>>
func.func @reduction_init_logical(%arg0: !fir.ref<!fir.logical<4>>) -> !fir.ref<!fir.logical<4>> {
  %0 = acc.reduction_init %arg0 <land> : !fir.ref<!fir.logical<4>> {
    %alloca = fir.alloca !fir.logical<4>
    acc.yield %alloca : !fir.ref<!fir.logical<4>>
  }
  return %0 : !fir.ref<!fir.logical<4>>
}

// CHECK-LABEL: func.func @reduction_init_logical_array
// DEFAULT:     %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8xi32>
// DEFAULT:     %[[RED:.*]] = acc.reduction_init %[[CARG]] <lor> : memref<8xi32>
// DEFAULT:       acc.yield %{{.*}} : memref<8xi32>
// DEFAULT:     fir.convert %[[RED]] : (memref<8xi32>) -> !fir.ref<!fir.array<8x!fir.logical<4>>>
// PRESERVE:    %[[CARG:.*]] = fir.convert %arg0 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8x!fir.logical<4>>
// PRESERVE:    %[[RED:.*]] = acc.reduction_init %[[CARG]] <lor> : memref<8x!fir.logical<4>>
// PRESERVE:      acc.yield %{{.*}} : memref<8x!fir.logical<4>>
// PRESERVE:    fir.convert %[[RED]] : (memref<8x!fir.logical<4>>) -> !fir.ref<!fir.array<8x!fir.logical<4>>>
func.func @reduction_init_logical_array(%arg0: !fir.ref<!fir.array<8x!fir.logical<4>>>) -> !fir.ref<!fir.array<8x!fir.logical<4>>> {
  %0 = acc.reduction_init %arg0 <lor> : !fir.ref<!fir.array<8x!fir.logical<4>>> {
    %alloca = fir.alloca !fir.array<8x!fir.logical<4>>
    acc.yield %alloca : !fir.ref<!fir.array<8x!fir.logical<4>>>
  }
  return %0 : !fir.ref<!fir.array<8x!fir.logical<4>>>
}

// CHECK-LABEL: func.func @reduction_combine_logical
// DEFAULT:     %[[CONV0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// DEFAULT:     %[[CONV1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// DEFAULT:     acc.reduction_combine %[[CONV0]] into %[[CONV1]] <land> : memref<i32>
// PRESERVE:    %[[CONV0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE:    %[[CONV1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE:    acc.reduction_combine %[[CONV0]] into %[[CONV1]] <land> : memref<!fir.logical<4>>
func.func @reduction_combine_logical(%arg0: !fir.ref<!fir.logical<4>>, %arg1: !fir.ref<!fir.logical<4>>) {
  acc.reduction_combine %arg0 into %arg1 <land> : !fir.ref<!fir.logical<4>>
  return
}

// CHECK-LABEL: func.func @reduction_combine_logical_array
// DEFAULT:     %[[CONV0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8xi32>
// DEFAULT:     %[[CONV1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8xi32>
// DEFAULT:     acc.reduction_combine %[[CONV0]] into %[[CONV1]] <lor> : memref<8xi32>
// PRESERVE:    %[[CONV0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8x!fir.logical<4>>
// PRESERVE:    %[[CONV1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.array<8x!fir.logical<4>>>) -> memref<8x!fir.logical<4>>
// PRESERVE:    acc.reduction_combine %[[CONV0]] into %[[CONV1]] <lor> : memref<8x!fir.logical<4>>
func.func @reduction_combine_logical_array(%arg0: !fir.ref<!fir.array<8x!fir.logical<4>>>, %arg1: !fir.ref<!fir.array<8x!fir.logical<4>>>) {
  acc.reduction_combine %arg0 into %arg1 <lor> : !fir.ref<!fir.array<8x!fir.logical<4>>>
  return
}

// CHECK-LABEL: func.func @reduction_combine_region_logical
// DEFAULT:     %[[CARG0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// DEFAULT:     %[[CARG1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.logical<4>>) -> memref<i32>
// DEFAULT:     acc.reduction_combine_region %[[CARG1]] into %[[CARG0]] : memref<i32>
// PRESERVE:    %[[CARG0:.*]] = fir.convert %arg0 : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE:    %[[CARG1:.*]] = fir.convert %arg1 : (!fir.ref<!fir.logical<4>>) -> memref<!fir.logical<4>>
// PRESERVE:    acc.reduction_combine_region %[[CARG1]] into %[[CARG0]] : memref<!fir.logical<4>>
func.func @reduction_combine_region_logical(%arg0: !fir.ref<!fir.logical<4>>, %arg1: !fir.ref<!fir.logical<4>>) {
  acc.reduction_combine_region %arg1 into %arg0 : !fir.ref<!fir.logical<4>> {
    %0 = fir.load %arg0 : !fir.ref<!fir.logical<4>>
    %1 = fir.load %arg1 : !fir.ref<!fir.logical<4>>
    %2 = fir.logical_and %0, %1 : !fir.logical<4>
    fir.store %2 to %arg0 : !fir.ref<!fir.logical<4>>
    acc.yield
  }
  return
}
