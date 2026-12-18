// Test hlfir.transfer simplification.
// RUN: fir-opt %s --simplify-hlfir-intrinsics | FileCheck %s --check-prefixes=ALL,NOSE
// RUN: fir-opt %s --simplify-hlfir-intrinsics=allow-new-side-effects=true | FileCheck %s --check-prefixes=ALL,SE

// Scalar character result: evaluated in memory.
func.func @test_scalar_char(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_scalar_char(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>,
// NOSE:        hlfir.transfer
// SE:          %[[RES:.*]] = hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,8>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,8>>):
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          }
// SE:          return %[[RES]]

// Scalar character result longer than SOURCE: padded with zeros.
func.func @test_scalar_char_padded(%source: !fir.ref<i32>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i32>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_scalar_char_padded(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i32>,
// NOSE:        hlfir.transfer
// SE:          hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,8>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,8>>):
// SE:            %[[DB8:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[TAIL:.*]] = fir.coordinate_of %[[DB8]], %c4 : (!fir.ref<!fir.array<8xi8>>, index) -> !fir.ref<i8>
// SE:            %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:            "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c4_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<4xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>

// Big scalar character result: only the tail is zeroed, with a memset.
func.func @test_scalar_char_big(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.char<1,1000000>>) -> !hlfir.expr<!fir.char<1,1000000>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.char<1,1000000>>) -> !hlfir.expr<!fir.char<1,1000000>>
  return %0 : !hlfir.expr<!fir.char<1,1000000>>
}
// ALL-LABEL: func.func @test_scalar_char_big(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>,
// NOSE:        hlfir.transfer
// SE:          hlfir.eval_in_mem typeparams %{{.*}} : (index) -> !hlfir.expr<!fir.char<1,1000000>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.char<1,1000000>>):
// SE:            %[[DBALL:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,1000000>>) -> !fir.ref<!fir.array<1000000xi8>>
// SE:            %[[TAIL:.*]] = fir.coordinate_of %[[DBALL]], %c8 : (!fir.ref<!fir.array<1000000xi8>>, index) -> !fir.ref<i8>
// SE:            %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:            "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c999992_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:            %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[MEM]] : (!fir.ref<!fir.char<1,1000000>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

// Trivial result that is not loaded directly from SOURCE storage even if the
// SOURCE type is aligned enough: storage association can make SOURCE storage
// less aligned than its type.
func.func @test_scalar_trivial_aligned(%source: !fir.ref<f64>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<f64>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_aligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<f64>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial result without alignment requirement loaded directly from SOURCE
// storage.
func.func @test_scalar_trivial_byte(%source: !fir.ref<f64>) -> i8 {
  %mold = arith.constant 0 : i8
  %0 = hlfir.transfer %source, %mold : (!fir.ref<f64>, i8) -> i8
  return %0 : i8
}
// ALL-LABEL: func.func @test_scalar_trivial_byte(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<f64>) -> i8 {
// ALL:         %[[CAST:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<f64>) -> !fir.ref<i8>
// ALL:         %[[RES:.*]] = fir.load %[[CAST]] : !fir.ref<i8>
// ALL:         return %[[RES]] : i8

// Trivial result that cannot be loaded from SOURCE storage because
// it may not be aligned.
func.func @test_scalar_trivial_unaligned(%source: !fir.ref<!fir.char<1,8>>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.char<1,8>>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_unaligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.char<1,8>>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial result longer than SOURCE.
func.func @test_scalar_trivial_padded(%source: !fir.ref<i32>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i32>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_trivial_padded(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i32>) -> i64 {
// NOSE:        hlfir.transfer
// SE:          %[[TMP:.*]] = fir.alloca i64
// SE:          %[[DB8:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:          %[[TAIL:.*]] = fir.coordinate_of %[[DB8]], %c4 : (!fir.ref<!fir.array<8xi8>>, index) -> !fir.ref<i8>
// SE:          %[[TAILPTR:.*]] = fir.convert %[[TAIL]] : (!fir.ref<i8>) -> !llvm.ptr
// SE:          "llvm.intr.memset"(%[[TAILPTR]], %c0_i8, %c4_i64) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
// SE:          %[[SB:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:          %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<4xi8>>
// SE:          fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>
// SE:          %[[RES:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// SE:          return %[[RES]] : i64

// Trivial SOURCE value of the same size.
func.func @test_scalar_value(%source: f64) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (f64, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_scalar_value(
// ALL-SAME:    %[[SOURCE:.*]]: f64) -> i64 {
// ALL:         %[[RES:.*]] = arith.bitcast %[[SOURCE]] : f64 to i64
// ALL:         return %[[RES]] : i64

// Array result with one result element per SOURCE element.
func.func @test_array(%source: !fir.box<!fir.array<?x!fir.char<1,8>>>, %mold: !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?x!fir.char<1,8>>>, !fir.ref<!fir.array<10xi64>>) -> !hlfir.expr<?xi64>
  return %0 : !hlfir.expr<?xi64>
}
// ALL-LABEL: func.func @test_array(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.box<!fir.array<?x!fir.char<1,8>>>,
// SE:          %[[TMP:.*]] = fir.alloca i64
// ALL:         %[[DIMS:.*]]:3 = fir.box_dims %[[SOURCE]], %{{.*}}
// ALL:         %[[SHAPE:.*]] = fir.shape %[[DIMS]]#1 : (index) -> !fir.shape<1>
// ALL:         %[[RES:.*]] = hlfir.elemental %[[SHAPE]] unordered : (!fir.shape<1>) -> !hlfir.expr<?xi64> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[ELT:.*]] = hlfir.designate %[[SOURCE]] (%{{.*}}) typeparams %{{.*}} : (!fir.box<!fir.array<?x!fir.char<1,8>>>, index, index) -> !fir.ref<!fir.char<1,8>>
// NOSE:          %[[MOLD:.*]] = fir.zero_bits i64
// NOSE:          %[[VAL:.*]] = hlfir.transfer %[[ELT]], %[[MOLD]] : (!fir.ref<!fir.char<1,8>>, i64) -> i64
// SE:            %[[SB:.*]] = fir.convert %[[ELT]] : (!fir.ref<!fir.char<1,8>>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap
// SE:            %[[VAL:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// ALL:           hlfir.yield_element %[[VAL]] : i64
// ALL:         }
// ALL:         return %[[RES]] : !hlfir.expr<?xi64>

// SOURCE elements of the same size as the result elements, whose type is
// aligned enough: the result elements are not loaded directly from SOURCE
// storage because storage association can make it less aligned than its type.
func.func @test_array_same_size_aligned(%source: !fir.ref<!fir.array<10xf64>>, %mold: !fir.ref<!fir.array<1xi64>>) -> !hlfir.expr<10xi64> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10xf64>>, !fir.ref<!fir.array<1xi64>>) -> !hlfir.expr<10xi64>
  return %0 : !hlfir.expr<10xi64>
}
// ALL-LABEL: func.func @test_array_same_size_aligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<10xf64>>,
// SE:          %[[TMP:.*]] = fir.alloca i64
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<10xi64> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[ELT:.*]] = hlfir.designate %[[SOURCE]] (%[[I]])  : (!fir.ref<!fir.array<10xf64>>, index) -> !fir.ref<f64>
// NOSE:          %[[VAL:.*]] = hlfir.transfer %[[ELT]], %{{.*}} : (!fir.ref<f64>, i64) -> i64
// SE:            %[[SB:.*]] = fir.convert %[[ELT]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            %[[DB:.*]] = fir.convert %[[TMP]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[SB]] to %[[DB]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:            %[[VAL:.*]] = fir.load %[[TMP]] : !fir.ref<i64>
// ALL:           hlfir.yield_element %[[VAL]] : i64

// Array result with two result elements per SOURCE element: the contiguous
// SOURCE is addressed as an array of result elements. The result elements are
// copied from SOURCE bytes because SOURCE storage may be less aligned than its
// type.
func.func @test_array_split(%source: !fir.ref<!fir.array<2x3xf64>>, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<12xi32> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<2x3xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<12xi32>
  return %0 : !hlfir.expr<12xi32>
}
// ALL-LABEL: func.func @test_array_split(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<2x3xf64>>,
// ALL-DAG:     %[[C1:.*]] = arith.constant 1 : index
// ALL-DAG:     %[[C12:.*]] = arith.constant 12 : index
// SE:          %[[TMP:.*]] = fir.alloca i32
// ALL:         %[[SHAPE:.*]] = fir.shape %[[C12]] : (index) -> !fir.shape<1>
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.array<2x3xf64>>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %[[SHAPE]] unordered : (!fir.shape<1>) -> !hlfir.expr<12xi32> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[LIN:.*]] = arith.subi %[[I]], %[[C1]] overflow<nsw, nuw> : index
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %[[LIN]] : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// NOSE:          %[[MOLD:.*]] = fir.zero_bits i32
// NOSE:          %[[VAL:.*]] = hlfir.transfer %[[BYTES]], %[[MOLD]] : (!fir.ref<!fir.array<4xi8>>, i32) -> i32
// SE:            %[[TMPBYTES:.*]] = fir.convert %[[TMP]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:            fir.copy %[[BYTES]] to %[[TMPBYTES]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>
// SE:            %[[VAL:.*]] = fir.load %[[TMP]] : !fir.ref<i32>
// ALL:           hlfir.yield_element %[[VAL]] : i32

// Contiguous SOURCE with a descriptor: the base address from fir.box_addr is
// converted to a reference to an array of result elements.
func.func @test_array_split_contiguous_box(%arg0: !fir.box<!fir.array<?xf64>>, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %0 = fir.dummy_scope : !fir.dscope
  %1:2 = hlfir.declare %arg0 dummy_scope %0 arg 1 uniq_name("_QFtest_array_split_contiguous_boxEsource") fortran_attrs<contiguous> : (!fir.box<!fir.array<?xf64>>, !fir.dscope) -> (!fir.box<!fir.array<?xf64>>, !fir.box<!fir.array<?xf64>>)
  %2 = hlfir.transfer %1#0, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %2 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_contiguous_box(
// ALL-DAG:     %[[C1:.*]] = arith.constant 1 : index
// SE:          %[[TMP:.*]] = fir.alloca i32
// ALL:         %[[SOURCE:.*]]:2 = hlfir.declare {{.*}}fortran_attrs<contiguous>
// ALL:         %[[BASE:.*]] = fir.box_addr %[[SOURCE]]#1 : (!fir.box<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xf64>>
// ALL:         %[[VIEW:.*]] = fir.convert %[[BASE]] : (!fir.ref<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<?xi32> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[LIN:.*]] = arith.subi %[[I]], %[[C1]] overflow<nsw, nuw> : index
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %[[LIN]] : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// NOSE:          %[[VAL:.*]] = hlfir.transfer %[[BYTES]], %{{.*}} : (!fir.ref<!fir.array<4xi8>>, i32) -> i32
// SE:            %[[TMPBYTES:.*]] = fir.convert %[[TMP]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// SE:            fir.copy %[[BYTES]] to %[[TMPBYTES]] no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>
// SE:            %[[VAL:.*]] = fir.load %[[TMP]] : !fir.ref<i32>
// ALL:           hlfir.yield_element %[[VAL]] : i32

// Numeric sequence type SOURCE that may be storage associated at an address
// that is not aligned for its components: the result elements are not loaded
// with the alignment of their type.
func.func @test_array_split_sequence(%source: !fir.ref<!fir.type<pair,sequence{x:f64,y:f64}>>, %mold: !fir.ref<!fir.array<2xf64>>) -> !hlfir.expr<2xf64> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.type<pair,sequence{x:f64,y:f64}>>, !fir.ref<!fir.array<2xf64>>) -> !hlfir.expr<2xf64>
  return %0 : !hlfir.expr<2xf64>
}
// ALL-LABEL: func.func @test_array_split_sequence(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.type<pair,sequence{x:f64,y:f64}>>,
// SE:          %[[TMP:.*]] = fir.alloca f64
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.type<pair,sequence{x:f64,y:f64}>>) -> !fir.ref<!fir.array<?xf64>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<2xf64> {
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?xf64>>, index) -> !fir.ref<f64>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// NOSE:          %[[VAL:.*]] = hlfir.transfer %[[BYTES]], %{{.*}} : (!fir.ref<!fir.array<8xi8>>, f64) -> f64
// SE:            %[[TMPBYTES:.*]] = fir.convert %[[TMP]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:            fir.copy %[[BYTES]] to %[[TMPBYTES]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>
// SE:            %[[VAL:.*]] = fir.load %[[TMP]] : !fir.ref<f64>
// ALL:           hlfir.yield_element %[[VAL]] : f64

// Result elements without alignment requirement are loaded from SOURCE
// storage.
func.func @test_array_split_bytes(%source: !fir.ref<!fir.array<10xf64>>, %mold: !fir.ref<!fir.array<1xi8>>) -> !hlfir.expr<80xi8> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10xf64>>, !fir.ref<!fir.array<1xi8>>) -> !hlfir.expr<80xi8>
  return %0 : !hlfir.expr<80xi8>
}
// ALL-LABEL: func.func @test_array_split_bytes(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<10xf64>>,
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.array<10xf64>>) -> !fir.ref<!fir.array<?xi8>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<80xi8> {
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?xi8>>, index) -> !fir.ref<i8>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<i8>) -> !fir.ref<!fir.array<1xi8>>
// ALL:           %[[ELT:.*]] = fir.convert %[[BYTES]] : (!fir.ref<!fir.array<1xi8>>) -> !fir.ref<i8>
// ALL:           %[[VAL:.*]] = fir.load %[[ELT]] : !fir.ref<i8>
// ALL:           hlfir.yield_element %[[VAL]] : i8

// SOURCE that may not be contiguous: each SOURCE element is copied into the
// result storage, which requires new side effects.
func.func @test_array_split_not_contiguous(%source: !fir.box<!fir.array<?xf64>>, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_not_contiguous(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.box<!fir.array<?xf64>>,
// NOSE:        hlfir.transfer %[[SOURCE]]
// SE-DAG:      %[[C1:.*]] = arith.constant 1 : index
// SE-DAG:      %[[C2:.*]] = arith.constant 2 : index
// SE:          %[[DIMS:.*]]:3 = fir.box_dims %[[SOURCE]], %{{.*}} : (!fir.box<!fir.array<?xf64>>, index) -> (index, index, index)
// SE:          %[[EXT:.*]] = arith.muli %[[DIMS]]#1, %[[C2]] overflow<nsw, nuw> : index
// SE:          %[[SHAPE:.*]] = fir.shape %[[EXT]] : (index) -> !fir.shape<1>
// SE:          hlfir.eval_in_mem shape %[[SHAPE]] : (!fir.shape<1>) -> !hlfir.expr<?xi32> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.array<?xi32>>):
// SE:            fir.do_loop %[[I:.*]] = %[[C1]] to %[[DIMS]]#1 step %[[C1]] unordered {
// SE:              %[[LIN:.*]] = arith.subi %[[I]], %[[C1]] overflow<nsw, nuw> : index
// SE:              %[[FIRST:.*]] = arith.muli %[[LIN]], %[[C2]] overflow<nsw, nuw> : index
// SE:              %[[DST:.*]] = fir.coordinate_of %[[MEM]], %[[FIRST]] : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// SE:              %[[ELT:.*]] = hlfir.designate %[[SOURCE]] (%{{.*}})  : (!fir.box<!fir.array<?xf64>>, index) -> !fir.ref<f64>
// SE:              %[[SRCBYTES:.*]] = fir.convert %[[ELT]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:              %[[DSTBYTES:.*]] = fir.convert %[[DST]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<8xi8>>
// SE:              fir.copy %[[SRCBYTES]] to %[[DSTBYTES]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

func.func @test_array_split_not_contiguous_rank2_char(%source: !fir.box<!fir.array<?x?xf64>>, %mold: !fir.ref<!fir.array<1x!fir.char<1,4>>>) -> !hlfir.expr<?x!fir.char<1,4>> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<1x!fir.char<1,4>>>) -> !hlfir.expr<?x!fir.char<1,4>>
  return %0 : !hlfir.expr<?x!fir.char<1,4>>
}
// ALL-LABEL: func.func @test_array_split_not_contiguous_rank2_char(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.box<!fir.array<?x?xf64>>,
// NOSE:        hlfir.transfer %[[SOURCE]]
// SE-DAG:      %[[C1:.*]] = arith.constant 1 : index
// SE-DAG:      %[[C2:.*]] = arith.constant 2 : index
// SE-DAG:      %[[C4:.*]] = arith.constant 4 : index
// SE:          %[[DIMS0:.*]]:3 = fir.box_dims %[[SOURCE]], %{{.*}} : (!fir.box<!fir.array<?x?xf64>>, index) -> (index, index, index)
// SE:          %[[DIMS1:.*]]:3 = fir.box_dims %[[SOURCE]], %{{.*}} : (!fir.box<!fir.array<?x?xf64>>, index) -> (index, index, index)
// SE:          hlfir.eval_in_mem shape %{{.*}} typeparams %[[C4]] : (!fir.shape<1>, index) -> !hlfir.expr<?x!fir.char<1,4>> {
// SE:          ^bb0(%[[MEM:.*]]: !fir.ref<!fir.array<?x!fir.char<1,4>>>):
// SE:            fir.do_loop %[[J:.*]] = %[[C1]] to %[[DIMS1]]#1 step %[[C1]] unordered {
// SE:              fir.do_loop %[[I:.*]] = %[[C1]] to %[[DIMS0]]#1 step %[[C1]] unordered {
// SE:                %[[J0:.*]] = arith.subi %[[J]], %[[C1]] overflow<nsw, nuw> : index
// SE:                %[[COL:.*]] = arith.muli %[[J0]], %[[DIMS0]]#1 overflow<nsw, nuw> : index
// SE:                %[[I0:.*]] = arith.subi %[[I]], %[[C1]] overflow<nsw, nuw> : index
// SE:                %[[LIN:.*]] = arith.addi %[[COL]], %[[I0]] overflow<nsw, nuw> : index
// SE:                %[[FIRST:.*]] = arith.muli %[[LIN]], %[[C2]] overflow<nsw, nuw> : index
// SE:                %[[DST:.*]] = fir.coordinate_of %[[MEM]], %[[FIRST]] : (!fir.ref<!fir.array<?x!fir.char<1,4>>>, index) -> !fir.ref<!fir.char<1,4>>
// SE:                %[[ELT:.*]] = hlfir.designate %[[SOURCE]] (%{{.*}}, %{{.*}})  : (!fir.box<!fir.array<?x?xf64>>, index, index) -> !fir.ref<f64>
// SE:                %[[SRCBYTES:.*]] = fir.convert %[[ELT]] : (!fir.ref<f64>) -> !fir.ref<!fir.array<8xi8>>
// SE:                %[[DSTBYTES:.*]] = fir.convert %[[DST]] : (!fir.ref<!fir.char<1,4>>) -> !fir.ref<!fir.array<8xi8>>
// SE:                fir.copy %[[SRCBYTES]] to %[[DSTBYTES]] no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

// A unit stride section of a contiguous array is contiguous: it is addressed
// as an array of result elements from its first element.
func.func @test_array_split_section(%arg0: !fir.ref<!fir.array<?xf64>>, %n: index, %lo: index, %hi: index, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %c1 = arith.constant 1 : index
  %shape = fir.shape %n : (index) -> !fir.shape<1>
  %x:2 = hlfir.declare %arg0(%shape) uniq_name("x") : (!fir.ref<!fir.array<?xf64>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<?xf64>>)
  %ext = arith.subi %hi, %lo : index
  %sec_shape = fir.shape %ext : (index) -> !fir.shape<1>
  %sec = hlfir.designate %x#0 (%lo:%hi:%c1) shape %sec_shape : (!fir.box<!fir.array<?xf64>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
  %0 = hlfir.transfer %sec, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_section(
// ALL:         %[[SEC:.*]] = hlfir.designate %{{.*}} (%{{.*}}:%{{.*}}:%{{.*}})  shape %{{.*}} : (!fir.box<!fir.array<?xf64>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
// ALL:         %[[ADDR:.*]] = fir.box_addr %[[SEC]] : (!fir.box<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xf64>>
// ALL:         %[[VIEW:.*]] = fir.convert %[[ADDR]] : (!fir.ref<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<?xi32> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[LIN:.*]] = arith.subi %[[I]], %{{.*}} overflow<nsw, nuw> : index
// ALL:           %[[ELT:.*]] = fir.coordinate_of %[[VIEW]], %[[LIN]] : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// ALL:           fir.convert %[[ELT]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>

// A unit stride section of a column of a contiguous array is contiguous.
func.func @test_array_split_column_section(%arg0: !fir.ref<!fir.array<?x?xf64>>, %m: index, %n: index, %lo: index, %hi: index, %j: index, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %c1 = arith.constant 1 : index
  %shape = fir.shape %m, %n : (index, index) -> !fir.shape<2>
  %x:2 = hlfir.declare %arg0(%shape) uniq_name("x") : (!fir.ref<!fir.array<?x?xf64>>, !fir.shape<2>) -> (!fir.box<!fir.array<?x?xf64>>, !fir.ref<!fir.array<?x?xf64>>)
  %ext = arith.subi %hi, %lo : index
  %sec_shape = fir.shape %ext : (index) -> !fir.shape<1>
  %sec = hlfir.designate %x#0 (%lo:%hi:%c1, %j) shape %sec_shape : (!fir.box<!fir.array<?x?xf64>>, index, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
  %0 = hlfir.transfer %sec, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_column_section(
// ALL:         %[[SEC:.*]] = hlfir.designate %{{.*}} (%{{.*}}:%{{.*}}:%{{.*}}, %{{.*}})  shape %{{.*}} : (!fir.box<!fir.array<?x?xf64>>, index, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
// ALL:         %[[ADDR:.*]] = fir.box_addr %[[SEC]] : (!fir.box<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xf64>>
// ALL:         %[[VIEW:.*]] = fir.convert %[[ADDR]] : (!fir.ref<!fir.array<?xf64>>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<?xi32> {
// ALL:           fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>

// A section with a non unit stride is not contiguous.
func.func @test_array_split_strided_section(%arg0: !fir.ref<!fir.array<?xf64>>, %n: index, %lo: index, %hi: index, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %c2 = arith.constant 2 : index
  %shape = fir.shape %n : (index) -> !fir.shape<1>
  %x:2 = hlfir.declare %arg0(%shape) uniq_name("x") : (!fir.ref<!fir.array<?xf64>>, !fir.shape<1>) -> (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<?xf64>>)
  %ext = arith.subi %hi, %lo : index
  %sec_shape = fir.shape %ext : (index) -> !fir.shape<1>
  %sec = hlfir.designate %x#0 (%lo:%hi:%c2) shape %sec_shape : (!fir.box<!fir.array<?xf64>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
  %0 = hlfir.transfer %sec, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_strided_section(
// NOSE:        hlfir.transfer
// SE-NOT:      fir.box_addr
// SE:          hlfir.eval_in_mem
// SE:            fir.do_loop
// SE:              hlfir.designate %{{.*}} (%{{.*}})  : (!fir.box<!fir.array<?xf64>>, index) -> !fir.ref<f64>
// SE:              fir.copy %{{.*}} to %{{.*}} no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

// A section of an array that may not be contiguous may not be contiguous.
func.func @test_array_split_section_of_box(%arg0: !fir.box<!fir.array<?xf64>>, %lo: index, %hi: index, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32> {
  %c1 = arith.constant 1 : index
  %x:2 = hlfir.declare %arg0 uniq_name("x") : (!fir.box<!fir.array<?xf64>>) -> (!fir.box<!fir.array<?xf64>>, !fir.box<!fir.array<?xf64>>)
  %ext = arith.subi %hi, %lo : index
  %sec_shape = fir.shape %ext : (index) -> !fir.shape<1>
  %sec = hlfir.designate %x#0 (%lo:%hi:%c1) shape %sec_shape : (!fir.box<!fir.array<?xf64>>, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<?xf64>>
  %0 = hlfir.transfer %sec, %mold : (!fir.box<!fir.array<?xf64>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_array_split_section_of_box(
// NOSE:        hlfir.transfer
// SE-NOT:      fir.box_addr
// SE:          hlfir.eval_in_mem
// SE:            fir.do_loop
// SE:              hlfir.designate %{{.*}} (%{{.*}})  : (!fir.box<!fir.array<?xf64>>, index) -> !fir.ref<f64>
// SE:              fir.copy %{{.*}} to %{{.*}} no_overlap : !fir.ref<!fir.array<8xi8>>, !fir.ref<!fir.array<8xi8>>

// SOURCE type less aligned than the result type: the contiguous SOURCE is also
// addressed as an array of result elements.
func.func @test_array_split_unaligned(%source: !fir.ref<!fir.array<10x!fir.char<1,8>>>, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<20xi32> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10x!fir.char<1,8>>>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<20xi32>
  return %0 : !hlfir.expr<20xi32>
}
// ALL-LABEL: func.func @test_array_split_unaligned(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<10x!fir.char<1,8>>>,
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.array<10x!fir.char<1,8>>>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<20xi32> {
// ALL-NOT:       arith.divui
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// NOSE:          hlfir.transfer %[[BYTES]], %{{.*}} : (!fir.ref<!fir.array<4xi8>>, i32) -> i32
// SE:            fir.copy %[[BYTES]] to %{{.*}} no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>

// Array of characters result.
func.func @test_array_char(%source: !fir.ref<!fir.array<10xi64>>, %mold: !fir.ref<!fir.array<1x!fir.char<1,8>>>) -> !hlfir.expr<10x!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10xi64>>, !fir.ref<!fir.array<1x!fir.char<1,8>>>) -> !hlfir.expr<10x!fir.char<1,8>>
  return %0 : !hlfir.expr<10x!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_array_char(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<10xi64>>,
// ALL:         %[[RES:.*]] = hlfir.elemental %{{.*}} typeparams %{{.*}} unordered : (!fir.shape<1>, index) -> !hlfir.expr<10x!fir.char<1,8>> {
// ALL:         ^bb0(%[[I:.*]]: index):
// ALL:           %[[ELT:.*]] = hlfir.designate %[[SOURCE]] (%[[I]])  : (!fir.ref<!fir.array<10xi64>>, index) -> !fir.ref<i64>
// ALL:           %[[VIEW:.*]] = fir.convert %[[ELT]] : (!fir.ref<i64>) -> !fir.ref<!fir.char<1,8>>
// ALL:           hlfir.yield_element %[[VIEW]] : !fir.ref<!fir.char<1,8>>

// Scalar SOURCE and array MOLD.
func.func @test_array_scalar_source(%source: !fir.ref<i64>, %mold: !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<2xi32> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.ref<!fir.array<1xi32>>) -> !hlfir.expr<2xi32>
  return %0 : !hlfir.expr<2xi32>
}
// ALL-LABEL: func.func @test_array_scalar_source(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<i64>,
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<i64>) -> !fir.ref<!fir.array<?xi32>>
// ALL:         hlfir.elemental %{{.*}} unordered : (!fir.shape<1>) -> !hlfir.expr<2xi32> {
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?xi32>>, index) -> !fir.ref<i32>
// ALL:           %[[BYTES:.*]] = fir.convert %[[ADDR]] : (!fir.ref<i32>) -> !fir.ref<!fir.array<4xi8>>
// NOSE:          hlfir.transfer %[[BYTES]], %{{.*}} : (!fir.ref<!fir.array<4xi8>>, i32) -> i32
// SE:            fir.copy %[[BYTES]] to %{{.*}} no_overlap : !fir.ref<!fir.array<4xi8>>, !fir.ref<!fir.array<4xi8>>

// Array of characters result with two result elements per SOURCE element.
func.func @test_array_split_char(%source: !fir.ref<!fir.array<10xi64>>, %mold: !fir.ref<!fir.array<1x!fir.char<1,4>>>) -> !hlfir.expr<20x!fir.char<1,4>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10xi64>>, !fir.ref<!fir.array<1x!fir.char<1,4>>>) -> !hlfir.expr<20x!fir.char<1,4>>
  return %0 : !hlfir.expr<20x!fir.char<1,4>>
}
// ALL-LABEL: func.func @test_array_split_char(
// ALL-SAME:    %[[SOURCE:.*]]: !fir.ref<!fir.array<10xi64>>,
// ALL:         %[[VIEW:.*]] = fir.convert %[[SOURCE]] : (!fir.ref<!fir.array<10xi64>>) -> !fir.ref<!fir.array<?x!fir.char<1,4>>>
// ALL:         hlfir.elemental %{{.*}} typeparams %{{.*}} unordered : (!fir.shape<1>, index) -> !hlfir.expr<20x!fir.char<1,4>> {
// ALL:           %[[ADDR:.*]] = fir.coordinate_of %[[VIEW]], %{{.*}} : (!fir.ref<!fir.array<?x!fir.char<1,4>>>, index) -> !fir.ref<!fir.char<1,4>>
// ALL:           hlfir.yield_element %[[ADDR]] : !fir.ref<!fir.char<1,4>>

// Negative tests.

func.func @test_size(%source: !fir.ref<i64>, %mold: !fir.ref<i32>, %size: i32) -> !hlfir.expr<?xi32> {
  %0 = hlfir.transfer %source, %mold size %size : (!fir.ref<i64>, !fir.ref<i32>, i32) -> !hlfir.expr<?xi32>
  return %0 : !hlfir.expr<?xi32>
}
// ALL-LABEL: func.func @test_size(
// ALL:         hlfir.transfer

func.func @test_dynamic_size_source(%source: !fir.box<!fir.array<?xi64>>, %mold: !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>> {
  %0 = hlfir.transfer %source, %mold : (!fir.box<!fir.array<?xi64>>, !fir.ref<!fir.char<1,8>>) -> !hlfir.expr<!fir.char<1,8>>
  return %0 : !hlfir.expr<!fir.char<1,8>>
}
// ALL-LABEL: func.func @test_dynamic_size_source(
// ALL:         hlfir.transfer

func.func @test_dynamic_length_result(%source: !fir.ref<i64>, %mold: !fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>>
  return %0 : !hlfir.expr<!fir.char<1,?>>
}
// ALL-LABEL: func.func @test_dynamic_length_result(
// ALL:         hlfir.transfer

func.func @test_polymorphic_source(%source: !fir.class<!fir.type<t{i:i64}>>) -> i64 {
  %mold = arith.constant 0 : i64
  %0 = hlfir.transfer %source, %mold : (!fir.class<!fir.type<t{i:i64}>>, i64) -> i64
  return %0 : i64
}
// ALL-LABEL: func.func @test_polymorphic_source(
// ALL:         hlfir.transfer

func.func @test_descriptor_component(%source: !fir.ref<!fir.type<tptr{p:!fir.box<!fir.ptr<i32>>}>>, %mold: !fir.ref<!fir.char<1,24>>) -> !hlfir.expr<!fir.char<1,24>> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.type<tptr{p:!fir.box<!fir.ptr<i32>>}>>, !fir.ref<!fir.char<1,24>>) -> !hlfir.expr<!fir.char<1,24>>
  return %0 : !hlfir.expr<!fir.char<1,24>>
}
// ALL-LABEL: func.func @test_descriptor_component(
// ALL:         hlfir.transfer

func.func @test_polymorphic_mold(%source: !fir.ref<i64>, %mold: !fir.class<!fir.type<t{i:i64}>>) -> !hlfir.expr<!fir.type<t{i:i64}>?> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<i64>, !fir.class<!fir.type<t{i:i64}>>) -> !hlfir.expr<!fir.type<t{i:i64}>?>
  return %0 : !hlfir.expr<!fir.type<t{i:i64}>?>
}
// ALL-LABEL: func.func @test_polymorphic_mold(
// ALL:         hlfir.transfer

func.func @test_polymorphic_array_mold(%source: !fir.ref<!fir.array<2xi64>>, %mold: !fir.class<!fir.array<?x!fir.type<t{i:i64}>>>) -> !hlfir.expr<?x!fir.type<t{i:i64}>?> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<2xi64>>, !fir.class<!fir.array<?x!fir.type<t{i:i64}>>>) -> !hlfir.expr<?x!fir.type<t{i:i64}>?>
  return %0 : !hlfir.expr<?x!fir.type<t{i:i64}>?>
}
// ALL-LABEL: func.func @test_polymorphic_array_mold(
// ALL:         hlfir.transfer

func.func @test_array_mold_bigger(%source: !fir.ref<!fir.array<10xi32>>, %mold: !fir.ref<!fir.array<1xi64>>) -> !hlfir.expr<5xi64> {
  %0 = hlfir.transfer %source, %mold : (!fir.ref<!fir.array<10xi32>>, !fir.ref<!fir.array<1xi64>>) -> !hlfir.expr<5xi64>
  return %0 : !hlfir.expr<5xi64>
}
// ALL-LABEL: func.func @test_array_mold_bigger(
// ALL:         hlfir.transfer
