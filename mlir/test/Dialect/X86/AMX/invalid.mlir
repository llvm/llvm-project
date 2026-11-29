// RUN: mlir-opt %s -split-input-file -verify-diagnostics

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

func.func @tilemovrow_tile_type(%rows: i16, %colsb: i16, %row: i32) {
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x32xbf16>
  // expected-error@+1 {{'x86.amx.tilemovrow' op operand #2 must be tile of 32-bit float or 32-bit signless integer values}}
  %1 = x86.amx.tilemovrow %rows, %colsb, %0, %row : (i16, i16, !x86.amx.tile<16x32xbf16>, i32) -> vector<16xi32>
  return
}

// -----

func.func @tilemovrow_result_type(%rows: i16, %colsb: i16, %row: i32) {
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tilemovrow' op result #0 must be vector of 32-bit signless integer values of length 16}}
  %1 = x86.amx.tilemovrow %rows, %colsb, %0, %row : (i16, i16, !x86.amx.tile<16x16xf32>, i32) -> vector<16xf32>
  return
}

// -----

func.func @tilemovrow_row_out_of_bounds(%rows: i16, %colsb: i16) {
  %row = arith.constant 16 : i32
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xf32>
  // expected-error@+1 {{'x86.amx.tilemovrow' op row index 16 is out of bounds for tile with 16 rows}}
  %1 = x86.amx.tilemovrow %rows, %colsb, %0, %row : (i16, i16, !x86.amx.tile<16x16xf32>, i32) -> vector<16xi32>
  return
}

// -----

func.func @tilemovrow_rows_mismatch(%colsb: i16, %row: i32) {
  %rows = arith.constant 8 : i16
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
  // expected-error@+1 {{'x86.amx.tilemovrow' op rows operand (8) does not match tile row dimension (16)}}
  %1 = x86.amx.tilemovrow %rows, %colsb, %0, %row : (i16, i16, !x86.amx.tile<16x16xi32>, i32) -> vector<16xi32>
  return
}

// -----

func.func @tilemovrow_colsb_mismatch(%rows: i16, %row: i32) {
  %colsb = arith.constant 32 : i16
  %0 = x86.amx.tile_zero : !x86.amx.tile<16x16xi32>
  // expected-error@+1 {{'x86.amx.tilemovrow' op colsb operand (32) does not match tile column size in bytes (64)}}
  %1 = x86.amx.tilemovrow %rows, %colsb, %0, %row : (i16, i16, !x86.amx.tile<16x16xi32>, i32) -> vector<16xi32>
  return
}
