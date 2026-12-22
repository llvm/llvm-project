// RUN: fir-opt --add-debug-info --mlir-print-debuginfo %s | FileCheck %s

// Test that unsigned integer types emit DW_ATE_unsigned and are named
// unsigned(kind=N), while signless integer types emit DW_ATE_signed.

module {
func.func @unsigned(%arg0: ui8, %arg1: ui16, %arg2: ui32, %arg3: ui64, %arg4: ui128) {
  %0 = fir.alloca ui32 {bindc_name = "u_val", uniq_name = "_QFEu_val"}
  %1 = fircg.ext_declare %0 uniq_name("_QFEu_val") : (!fir.ref<ui32>) -> !fir.ref<ui32>
  return
}
func.func private @signed(%arg0: i32)
func.func private @unsigned_vec(%arg0: !fir.vector<4:ui32>)
}

// CHECK-DAG: #[[U8:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "unsigned(kind=1)", sizeInBits = 8, encoding = DW_ATE_unsigned>
// CHECK-DAG: #[[U16:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "unsigned(kind=2)", sizeInBits = 16, encoding = DW_ATE_unsigned>
// CHECK-DAG: #[[U32:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "unsigned(kind=4)", sizeInBits = 32, encoding = DW_ATE_unsigned>
// CHECK-DAG: #[[U64:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "unsigned(kind=8)", sizeInBits = 64, encoding = DW_ATE_unsigned>
// CHECK-DAG: #[[U128:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "unsigned(kind=16)", sizeInBits = 128, encoding = DW_ATE_unsigned>

// CHECK-DAG: #[[SUB:.*]] = #llvm.di_subprogram<{{.*}}name = "unsigned"{{.*}}>
// CHECK-DAG: #llvm.di_local_variable<scope = #[[SUB]], name = "u_val", file = #{{.*}}, line = {{[0-9]+}}, type = #[[U32]]>
// CHECK-DAG: #llvm.di_subroutine_type<{{.*}}types = #di_null_type, #[[U8]], #[[U16]], #[[U32]], #[[U64]], #[[U128]]>

// CHECK-DAG: #[[I32:.*]] = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "integer(kind=4)", sizeInBits = 32, encoding = DW_ATE_signed>
// CHECK-DAG: #llvm.di_subroutine_type<{{.*}}types = #di_null_type, #[[I32]]>

// CHECK-DAG: #[[UVEC:.*]] = #llvm.di_composite_type<tag = DW_TAG_array_type, name = "vector unsigned(kind=4) (4)", baseType = #[[U32]], flags = Vector, sizeInBits = 128, elements = #llvm.di_subrange<count = 4 : i64>>
// CHECK-DAG: #llvm.di_subroutine_type<{{.*}}types = #di_null_type, #[[UVEC]]>
