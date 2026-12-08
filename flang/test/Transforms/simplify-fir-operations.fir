// RUN: fir-opt --split-input-file --simplify-fir-operations %s | FileCheck --check-prefixes=ALL,NOOPT %s
// RUN: fir-opt --split-input-file --simplify-fir-operations=prefer-inline-implementation=true %s | FileCheck --check-prefixes=ALL,OPT %s
// RUN: fir-opt --split-input-file --simplify-fir-operations=prefer-inline-implementation=true --canonicalize %s | FileCheck --check-prefix=FOLD %s

func.func @test_none_innermost(%arg0: !fir.box<none>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.box<none>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_none_innermost(
// ALL-SAME:                                   %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<none>) -> i1 {
// ALL:           %[[VAL_1:.*]] = arith.constant 1 : i32
// ALL:           %[[VAL_2:.*]] = fir.call @_FortranAIsContiguousUpTo(%[[VAL_0]], %[[VAL_1]]) : (!fir.box<none>, i32) -> i1
// ALL:           return %[[VAL_2]] : i1

// -----

func.func @test_none_whole(%arg0: !fir.box<none>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.box<none>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_none_whole(
// ALL-SAME:                               %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<none>) -> i1 {
// ALL:           %[[VAL_1:.*]] = fir.call @_FortranAIsContiguous(%[[VAL_0]]) : (!fir.box<none>) -> i1
// ALL:           return %[[VAL_1]] : i1
// ALL:         }

// -----

func.func @test_array_innermost(%arg0: !fir.box<!fir.array<?xf32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.box<!fir.array<?xf32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_array_innermost(
// ALL-SAME:                                    %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<?xf32>>) -> i1 {
// NOOPT:           %[[VAL_1:.*]] = arith.constant 1 : i32
// NOOPT:           %[[VAL_2:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<?xf32>>) -> !fir.box<none>
// NOOPT:           %[[VAL_3:.*]] = fir.call @_FortranAIsContiguousUpTo(%[[VAL_2]], %[[VAL_1]]) : (!fir.box<none>, i32) -> i1
// NOOPT:           return %[[VAL_3]] : i1
// OPT-DAG:       %[[ZERO:.*]] = arith.constant 0 : index
// OPT-DAG:       %[[ONE:.*]] = arith.constant 1 : index
// OPT:           %[[ELESIZE:.*]] = fir.box_elesize %[[VAL_0]] : (!fir.box<!fir.array<?xf32>>) -> index
// OPT:           %[[DIMS0:.*]]:3 = fir.box_dims %[[VAL_0]], %[[ZERO]] : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
// OPT:           %[[STRIDE0:.*]] = arith.cmpi eq, %[[DIMS0]]#2, %[[ELESIZE]] : index
// OPT:           %[[UNIT0:.*]] = arith.cmpi eq, %[[DIMS0]]#1, %[[ONE]] : index
// OPT:           %[[CONTIG0:.*]] = arith.ori %[[STRIDE0]], %[[UNIT0]] : i1
// OPT:           %[[BYTES0:.*]] = arith.muli %[[ELESIZE]], %[[DIMS0]]#1 : index
// OPT:           %[[NOBYTES:.*]] = arith.cmpi eq, %[[BYTES0]], %[[ZERO]] : index
// OPT:           %[[RESULT:.*]] = arith.ori %[[CONTIG0]], %[[NOBYTES]] : i1
// OPT:           return %[[RESULT]] : i1

// -----

func.func @test_array_whole(%arg0: !fir.box<!fir.array<?xf32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.box<!fir.array<?xf32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_array_whole(
// ALL-SAME:                                %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<?xf32>>) -> i1 {
// NOOPT:           %[[VAL_1:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<?xf32>>) -> !fir.box<none>
// NOOPT:           %[[VAL_2:.*]] = fir.call @_FortranAIsContiguous(%[[VAL_1]]) : (!fir.box<none>) -> i1
// NOOPT:           return %[[VAL_2]] : i1
// OPT-DAG:       %[[ZERO:.*]] = arith.constant 0 : index
// OPT-DAG:       %[[ONE:.*]] = arith.constant 1 : index
// OPT:           %[[ELESIZE:.*]] = fir.box_elesize %[[VAL_0]] : (!fir.box<!fir.array<?xf32>>) -> index
// OPT:           %[[DIMS0:.*]]:3 = fir.box_dims %[[VAL_0]], %[[ZERO]] : (!fir.box<!fir.array<?xf32>>, index) -> (index, index, index)
// OPT:           %[[STRIDE0:.*]] = arith.cmpi eq, %[[DIMS0]]#2, %[[ELESIZE]] : index
// OPT:           %[[UNIT0:.*]] = arith.cmpi eq, %[[DIMS0]]#1, %[[ONE]] : index
// OPT:           %[[CONTIG0:.*]] = arith.ori %[[STRIDE0]], %[[UNIT0]] : i1
// OPT:           %[[BYTES0:.*]] = arith.muli %[[ELESIZE]], %[[DIMS0]]#1 : index
// OPT:           %[[NOBYTES:.*]] = arith.cmpi eq, %[[BYTES0]], %[[ZERO]] : index
// OPT:           %[[RESULT:.*]] = arith.ori %[[CONTIG0]], %[[NOBYTES]] : i1
// OPT:           return %[[RESULT]] : i1

// -----

// A descriptor may give a nonzero stride to zero-length character elements.
// The elements still occupy zero bytes, even when the extent is greater than one.
func.func @zero_length_elements(%box: !fir.box<!fir.array<?x!fir.char<1,0>>>) -> i1 {
  %whole = fir.is_contiguous_box %box whole : (!fir.box<!fir.array<?x!fir.char<1,0>>>) -> i1
  return %whole : i1
}
// FOLD-LABEL: func.func @zero_length_elements(
// FOLD-NEXT:    %[[TRUE:.*]] = arith.constant true
// FOLD-NEXT:    return %[[TRUE]] : i1

// -----

func.func @test_array_2d_innermost(%arg0: !fir.box<!fir.array<?x?xf32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.box<!fir.array<?x?xf32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_array_2d_innermost(
// ALL-SAME:                                       %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<?x?xf32>>) -> i1 {
// NOOPT:           %[[VAL_1:.*]] = arith.constant 1 : i32
// NOOPT:           %[[VAL_2:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<none>
// NOOPT:           %[[VAL_3:.*]] = fir.call @_FortranAIsContiguousUpTo(%[[VAL_2]], %[[VAL_1]]) : (!fir.box<none>, i32) -> i1
// NOOPT:           return %[[VAL_3]] : i1
// OPT-DAG:       %[[ZERO:.*]] = arith.constant 0 : index
// OPT-DAG:       %[[ONE:.*]] = arith.constant 1 : index
// OPT:           %[[ELESIZE:.*]] = fir.box_elesize %[[VAL_0]] : (!fir.box<!fir.array<?x?xf32>>) -> index
// OPT-NEXT:      %[[DIMS0:.*]]:3 = fir.box_dims %[[VAL_0]], %[[ZERO]] : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// OPT-NEXT:      %[[STRIDE0:.*]] = arith.cmpi eq, %[[DIMS0]]#2, %[[ELESIZE]] : index
// OPT-NEXT:      %[[UNIT0:.*]] = arith.cmpi eq, %[[DIMS0]]#1, %[[ONE]] : index
// OPT-NEXT:      %[[CONTIG0:.*]] = arith.ori %[[STRIDE0]], %[[UNIT0]] : i1
// OPT-NEXT:      %[[BYTES0:.*]] = arith.muli %[[ELESIZE]], %[[DIMS0]]#1 : index
// OPT-NEXT:      %[[NOBYTES:.*]] = arith.cmpi eq, %[[BYTES0]], %[[ZERO]] : index
// OPT-NEXT:      %[[RESULT:.*]] = arith.ori %[[CONTIG0]], %[[NOBYTES]] : i1
// OPT-NEXT:      return %[[RESULT]] : i1

// -----

func.func @test_array_2d_whole(%arg0: !fir.box<!fir.array<?x?xf32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.box<!fir.array<?x?xf32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_array_2d_whole(
// ALL-SAME:                                   %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<?x?xf32>>) -> i1 {
// NOOPT:           %[[VAL_1:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<none>
// NOOPT:           %[[VAL_2:.*]] = fir.call @_FortranAIsContiguous(%[[VAL_1]]) : (!fir.box<none>) -> i1
// NOOPT:           return %[[VAL_2]] : i1
// OPT-DAG:       %[[ZERO:.*]] = arith.constant 0 : index
// OPT-DAG:       %[[ONE:.*]] = arith.constant 1 : index
// OPT:           %[[ELESIZE:.*]] = fir.box_elesize %[[VAL_0]] : (!fir.box<!fir.array<?x?xf32>>) -> index
// OPT:           %[[DIMS0:.*]]:3 = fir.box_dims %[[VAL_0]], %[[ZERO]] : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// OPT:           %[[STRIDE0:.*]] = arith.cmpi eq, %[[DIMS0]]#2, %[[ELESIZE]] : index
// OPT:           %[[UNIT0:.*]] = arith.cmpi eq, %[[DIMS0]]#1, %[[ONE]] : index
// OPT:           %[[CONTIG0:.*]] = arith.ori %[[STRIDE0]], %[[UNIT0]] : i1
// OPT:           %[[BYTES0:.*]] = arith.muli %[[ELESIZE]], %[[DIMS0]]#1 : index
// OPT:           %[[DIMS1:.*]]:3 = fir.box_dims %[[VAL_0]], %[[ONE]] : (!fir.box<!fir.array<?x?xf32>>, index) -> (index, index, index)
// OPT:           %[[STRIDE1:.*]] = arith.cmpi eq, %[[DIMS1]]#2, %[[BYTES0]] : index
// OPT:           %[[UNIT1:.*]] = arith.cmpi eq, %[[DIMS1]]#1, %[[ONE]] : index
// OPT:           %[[CONTIG1:.*]] = arith.ori %[[STRIDE1]], %[[UNIT1]] : i1
// OPT:           %[[CONTIG:.*]] = arith.andi %[[CONTIG0]], %[[CONTIG1]] : i1
// OPT:           %[[BYTES1:.*]] = arith.muli %[[BYTES0]], %[[DIMS1]]#1 : index
// OPT:           %[[NOBYTES:.*]] = arith.cmpi eq, %[[BYTES1]], %[[ZERO]] : index
// OPT:           %[[RESULT:.*]] = arith.ori %[[CONTIG]], %[[NOBYTES]] : i1
// OPT:           return %[[RESULT]] : i1

// -----

func.func @test_assumed_rank_innermost(%arg0: !fir.box<!fir.array<*:f32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.box<!fir.array<*:f32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_assumed_rank_innermost(
// ALL-SAME:                                           %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<*:f32>>) -> i1 {
// ALL:           %[[VAL_1:.*]] = arith.constant 1 : i32
// ALL:           %[[VAL_2:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<*:f32>>) -> !fir.box<none>
// ALL:           %[[VAL_3:.*]] = fir.call @_FortranAIsContiguousUpTo(%[[VAL_2]], %[[VAL_1]]) : (!fir.box<none>, i32) -> i1
// ALL:           return %[[VAL_3]] : i1

// -----

func.func @test_assumed_rank_whole(%arg0: !fir.box<!fir.array<*:f32>>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 whole : (!fir.box<!fir.array<*:f32>>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_assumed_rank_whole(
// ALL-SAME:                                       %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<*:f32>>) -> i1 {
// ALL:           %[[VAL_1:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<*:f32>>) -> !fir.box<none>
// ALL:           %[[VAL_2:.*]] = fir.call @_FortranAIsContiguous(%[[VAL_1]]) : (!fir.box<none>) -> i1
// ALL:           return %[[VAL_2]] : i1
// ALL:         }

// -----

func.func @test_scalar_upoly(%arg0: !fir.class<none>) -> i1 {
  %0 = fir.is_contiguous_box %arg0 innermost : (!fir.class<none>) -> i1
  return %0 : i1
}
// ALL-LABEL:   func.func @test_scalar_upoly(
// ALL-SAME:                                 %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.class<none>) -> i1 {
// ALL:           %[[VAL_1:.*]] = arith.constant 1 : i32
// ALL:           %[[VAL_2:.*]] = fir.convert %[[VAL_0]] : (!fir.class<none>) -> !fir.box<none>
// ALL:           %[[VAL_3:.*]] = fir.call @_FortranAIsContiguousUpTo(%[[VAL_2]], %[[VAL_1]]) : (!fir.box<none>, i32) -> i1
// ALL:           return %[[VAL_3]] : i1

// -----

func.func @test_none(%arg0: !fir.box<none>) -> i16 {
  %0 = fir.box_total_elements %arg0 : (!fir.box<none>) -> i16
  return %0 : i16
}
// ALL-LABEL:   func.func @test_none(
// ALL-SAME:                         %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<none>) -> i16 {
// ALL:           %[[VAL_3:.*]] = arith.constant {{.*}} : i32
// ALL:           %[[VAL_1:.*]] = fir.address_of(@{{.*}}) : !fir.ref<!fir.char<1,{{.*}}>>
// ALL:           %[[VAL_4:.*]] = fir.convert %[[VAL_1]] : (!fir.ref<!fir.char<1,{{.*}}>>) -> !fir.ref<i8>
// ALL:           %[[VAL_5:.*]] = fir.call @_FortranASize(%[[VAL_0]], %[[VAL_4]], %[[VAL_3]]) : (!fir.box<none>, !fir.ref<i8>, i32) -> i64
// ALL:           %[[VAL_6:.*]] = fir.convert %[[VAL_5]] : (i64) -> i16
// ALL:           return %[[VAL_6]] : i16
// ALL:         }

// -----

func.func @test_array(%arg0: !fir.box<!fir.array<?x?xf32>>) -> i32 {
  %0 = fir.box_total_elements %arg0 : (!fir.box<!fir.array<?x?xf32>>) -> i32
  return %0 : i32
}
// ALL-LABEL:   func.func @test_array(
// ALL-SAME:                          %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<?x?xf32>>) -> i32 {
// ALL:           %[[VAL_3:.*]] = arith.constant {{.*}} : i32
// ALL:           %[[VAL_1:.*]] = fir.address_of({{.*}}) : !fir.ref<!fir.char<1,{{.*}}>>
// ALL:           %[[VAL_4:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<?x?xf32>>) -> !fir.box<none>
// ALL:           %[[VAL_5:.*]] = fir.convert %[[VAL_1]] : (!fir.ref<!fir.char<1,{{.*}}>>) -> !fir.ref<i8>
// ALL:           %[[VAL_6:.*]] = fir.call @_FortranASize(%[[VAL_4]], %[[VAL_5]], %[[VAL_3]]) : (!fir.box<none>, !fir.ref<i8>, i32) -> i64
// ALL:           %[[VAL_7:.*]] = fir.convert %[[VAL_6]] : (i64) -> i32
// ALL:           return %[[VAL_7]] : i32
// ALL:         }

// -----

func.func @test_assumed_rank(%arg0: !fir.box<!fir.array<*:f32>>) -> index {
  %0 = fir.box_total_elements %arg0 : (!fir.box<!fir.array<*:f32>>) -> index
  return %0 : index
}
// ALL-LABEL:   func.func @test_assumed_rank(
// ALL-SAME:                                 %[[VAL_0:[0-9]+|[a-zA-Z$._-][a-zA-Z0-9$._-]*]]: !fir.box<!fir.array<*:f32>>) -> index {
// ALL:           %[[VAL_3:.*]] = arith.constant {{.*}} : i32
// ALL:           %[[VAL_1:.*]] = fir.address_of({{.*}}) : !fir.ref<!fir.char<1,{{.*}}>>
// ALL:           %[[VAL_4:.*]] = fir.convert %[[VAL_0]] : (!fir.box<!fir.array<*:f32>>) -> !fir.box<none>
// ALL:           %[[VAL_5:.*]] = fir.convert %[[VAL_1]] : (!fir.ref<!fir.char<1,{{.*}}>>) -> !fir.ref<i8>
// ALL:           %[[VAL_6:.*]] = fir.call @_FortranASize(%[[VAL_4]], %[[VAL_5]], %[[VAL_3]]) : (!fir.box<none>, !fir.ref<i8>, i32) -> i64
// ALL:           %[[VAL_7:.*]] = fir.convert %[[VAL_6]] : (i64) -> index
// ALL:           return %[[VAL_7]] : index
// ALL:         }
