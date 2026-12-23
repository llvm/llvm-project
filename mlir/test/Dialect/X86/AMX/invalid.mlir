// RUN: mlir-opt %s -split-input-file -verify-diagnostics

func.func @tile_load_non_default_space(%a: memref<?x?xi8, 1>, %i: index) {
  // expected-error@+1 {{in the default memory space}}
  %v = x86.amx.tile_load %a[%i, %i] : memref<?x?xi8, 1> into !x86.amx.tile<16x64xi8>
  return
}

// -----

func.func @tile_store_non_default_space(%a: memref<?x?xi8, 1>, %i: index, %v: !x86.amx.tile<16x64xi8>) {
  // expected-error@+1 {{in the default memory space}}
  x86.amx.tile_store %a[%i, %i], %v : memref<?x?xi8, 1>, !x86.amx.tile<16x64xi8>
  return
}

// -----

func.func @tile_row_height() {
  // expected-error@+1 {{'x86.amx.tile_zero' op bad row height: 17}}
  %0 = x86.amx.tile_zero : !x86.amx.tile<17x16xbf16>
  return
}

// -----

func.func @tile_col_width() {
  // expected-error@+1 {{'x86.amx.tile_zero' op bad column width: 65}}
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x65xi8>
  return
}

// -----

func.func @tile_element_type() {
  // expected-error@+1 {{failed to verify 'elementType'}}
  %0 = x86.amx.tile_zero : !x86.amx.tile<8x8xi16>
  return
}

// -----

func.func @tile_rank() {
  // expected-error@+1 {{'x86.amx.tile_zero' op result #0 must be tile of}}
  %0 = x86.amx.tile_zero : !x86.amx.tile<32xi8>
  return
}

// -----

func.func @tile_col_4_byte_multiple() {
  // expected-error@+1 {{'x86.amx.tile_zero' op bad column width: 5}}
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x5xi8>
  return
}

// -----

func.func @load_base_tile_size(%arg0: memref<?x?xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_load' op bad column width: 68}}
  %1 = x86.amx.tile_load %arg0[%0, %0] : memref<?x?xf32> into !x86.amx.tile<16x17xf32>
  return
}

// -----

func.func @store_base_tile_size(%arg0: memref<?x?xf32>, %arg1: !x86.amx.tile<16x17xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_store' op bad column width: 68}}
  x86.amx.tile_store %arg0[%0, %0], %arg1 : memref<?x?xf32>, !x86.amx.tile<16x17xf32>
  return
}

// -----

func.func @load_base_index_size(%arg0: memref<?x?xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_load' op requires 2 indices}}
  %1 = x86.amx.tile_load %arg0[%0] : memref<?x?xf32> into !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @store_base_index_size(%arg0: memref<?x?xf32>, %arg1: !x86.amx.tile<16x16xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_store' op requires 2 indices}}
  x86.amx.tile_store %arg0[%0], %arg1 : memref<?x?xf32>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @load_base_rank(%arg0: memref<?xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_load' op requires at least 2D memref}}
  %1 = x86.amx.tile_load %arg0[%0] : memref<?xf32> into !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @store_base_rank(%arg0: memref<?xf32>, %arg1: !x86.amx.tile<16x16xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_store' op requires at least 2D memref}}
  x86.amx.tile_store %arg0[%0], %arg1 : memref<?xf32>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @load_base_non_unit_stride(%arg0: memref<?x?xf32, strided<[?, ?]>>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_load' op requires memref with unit innermost stride}}
  %1 = x86.amx.tile_load %arg0[%0, %0]
    : memref<?x?xf32, strided<[?, ?]>> into !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @store_base_non_unit_stride(%arg0: memref<?x?xf32, strided<[?, ?]>>,
    %arg1: !x86.amx.tile<16x16xf32>) {
  %0 = arith.constant 0 : index
  // expected-error@+1 {{'x86.amx.tile_store' op requires memref with unit innermost stride}}
  x86.amx.tile_store %arg0[%0, %0], %arg1
    : memref<?x?xf32, strided<[?, ?]>>, !x86.amx.tile<16x16xf32>
  return
}

// -----

func.func @mulf_shape() {
  %0 = x86.amx.tile_zero : !x86.amx.tile<8x8xbf16>
  %1 = x86.amx.tile_zero : !x86.amx.tile<8x8xbf16>
  %2 = x86.amx.tile_zero : !x86.amx.tile<4x4xf32>
  // expected-error@+1 {{'x86.amx.tile_mulf' op bad mult shape: 4 x 4 x 4}}
  %3 = x86.amx.tile_mulf %0, %1, %2 : !x86.amx.tile<8x8xbf16>, !x86.amx.tile<8x8xbf16>, !x86.amx.tile<4x4xf32>
  return
}

// -----

func.func @mulf_type_combination() {
  %0 = x86.amx.tile_zero : !x86.amx.tile<8x8xbf16>
  %1 = x86.amx.tile_zero : !x86.amx.tile<4x8xf16>
  %2 = x86.amx.tile_zero : !x86.amx.tile<8x4xf32>
  // expected-error@+1 {{'x86.amx.tile_mulf' op unsupported type combination}}
  %3 = x86.amx.tile_mulf %0, %1, %2 : !x86.amx.tile<8x8xbf16>, !x86.amx.tile<4x8xf16>, !x86.amx.tile<8x4xf32>
  return
}

// -----

func.func @muli_shape() {
  %0 = x86.amx.tile_zero : !x86.amx.tile<8x8xi8>
  %1 = x86.amx.tile_zero : !x86.amx.tile<8x8xi8>
  %2 = x86.amx.tile_zero : !x86.amx.tile<4x4xi32>
  // expected-error@+1 {{'x86.amx.tile_muli' op bad mult shape: 4 x 4 x 2}}
  %3 = x86.amx.tile_muli %0, %1, %2 : !x86.amx.tile<8x8xi8>, !x86.amx.tile<8x8xi8>, !x86.amx.tile<4x4xi32>
  return
}

// -----

func.func @muli_type_combination() {
  %0 = x86.amx.tile_zero : !x86.amx.tile<8x16xi8>
  %1 = x86.amx.tile_zero : !x86.amx.tile<8x16xi32>
  %2 = x86.amx.tile_zero : !x86.amx.tile<2x2xi32>
  // expected-error@+1 {{'x86.amx.tile_muli' op operand #1 must be tile of 8-bit signless integer values}}
  %3 = x86.amx.tile_muli %0, %1, %2 : !x86.amx.tile<8x16xi8>, !x86.amx.tile<8x16xi32>, !x86.amx.tile<2x2xi32>
  return
}

// -----

func.func @tile_mov_row_elem_mismatch(%row: index) {
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tile_mov_row' op result element type 'i32' does not match tile element type 'f32'}}
  %1 = x86.amx.tile_mov_row %0[%row] : !x86.amx.tile<16x16xf32> -> vector<16xi32>
  return
}

// -----

func.func @tile_mov_row_result_width(%row: index) {
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x32xbf16>
  // expected-error@+1 {{'x86.amx.tile_mov_row' op expected a 512-bit result vector}}
  %1 = x86.amx.tile_mov_row %0[%row] : !x86.amx.tile<16x32xbf16> -> vector<16xbf16>
  return
}

// -----

func.func @tile_mov_row_row_out_of_bounds() {
  %row = arith.constant 16 : index
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tile_mov_row' op row index 16 is out of bounds for tile with 16 rows}}
  %1 = x86.amx.tile_mov_row %0[%row] : !x86.amx.tile<16x16xf32> -> vector<16xf32>
  return
}

// -----

func.func @tile_mov_row_negative_row() {
  %row = arith.constant -1 : index
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tile_mov_row' op row index -1 is out of bounds for tile with 16 rows}}
  %1 = x86.amx.tile_mov_row %0[%row] : !x86.amx.tile<16x16xf32> -> vector<16xf32>
  return
}

// -----

func.func @tile_mov_row_scalable(%row: index) {
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tile_mov_row' op result #0 must be fixed-length vector of 32-bit float or 16-bit float or bfloat16 type or 32-bit signless integer or 8-bit signless integer or f8E4M3FN type or f8E5M2 type values of ranks 1, but got 'vector<[16]xf32>'}}
  %1 = x86.amx.tile_mov_row %0[%row] : !x86.amx.tile<16x16xf32> -> vector<[16]xf32>
  return
}
