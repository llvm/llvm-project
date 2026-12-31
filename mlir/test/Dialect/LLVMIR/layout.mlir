// RUN: mlir-opt --pass-pipeline='builtin.module(func.func(test-data-layout-query),builtin.module(func.func(test-data-layout-query)))' --split-input-file --verify-diagnostics %s | FileCheck %s

module {
  // CHECK: @no_spec
  func.func @no_spec() {
    // CHECK: alignment = 8
    // CHECK: alloca_memory_space = 0
    // CHECK: bitsize = 64
    // CHECK: default_memory_space = 0
    // CHECK: endianness = ""
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: #dlti.function_pointer_alignment<0, function_dependent = false>,
    // CHECK: global_memory_space = 0
    // CHECK: index = 64
    // CHECK: legal_int_widths = array<i32>
    // CHECK: mangling_mode = ""
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 0
    // CHECK: size = 8
    // CHECK: stack_alignment = 0
    "test.data_layout_query"() : () -> !llvm.ptr
    // CHECK: alignment = 8
    // CHECK: alloca_memory_space = 0
    // CHECK: bitsize = 64
    // CHECK: default_memory_space = 0
    // CHECK: endianness = ""
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: #dlti.function_pointer_alignment<0, function_dependent = false>,
    // CHECK: global_memory_space = 0
    // CHECK: index = 64
    // CHECK: legal_int_widths = array<i32>
    // CHECK: mangling_mode = ""
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 0
    // CHECK: size = 8
    // CHECK: stack_alignment = 0
    "test.data_layout_query"() : () -> !llvm.ptr<3>
    // CHECK: alignment = 8
    // CHECK: alloca_memory_space = 0
    // CHECK: bitsize = 64
    // CHECK: default_memory_space = 0
    // CHECK: endianness = ""
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: #dlti.function_pointer_alignment<0, function_dependent = false>,
    // CHECK: global_memory_space = 0
    // CHECK: index = 64
    // CHECK: legal_int_widths = array<i32>
    // CHECK: mangling_mode = ""
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 0
    // CHECK: size = 8
    // CHECK: stack_alignment = 0
    "test.data_layout_query"() : () -> !llvm.ptr<5>
    return
  }
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[32, 32, 64]> : vector<3xi64>>,
  #dlti.dl_entry<!llvm.ptr<5>, dense<[64, 64, 64]> : vector<3xi64>>,
  #dlti.dl_entry<!llvm.ptr<4>, dense<[32, 64, 64, 24]> : vector<4xi64>>,
  #dlti.dl_entry<"dlti.endianness", "little">,
  #dlti.dl_entry<"dlti.default_memory_space", 7 : ui64>,
  #dlti.dl_entry<"dlti.alloca_memory_space", 5 : ui64>,
  #dlti.dl_entry<"dlti.global_memory_space", 2 : ui64>,
  #dlti.dl_entry<"dlti.program_memory_space", 3 : ui64>,
  #dlti.dl_entry<"dlti.stack_alignment", 128 : i64>,
  #dlti.dl_entry<"dlti.mangling_mode", "e">,
  #dlti.dl_entry<"dlti.legal_int_widths", array<i32: 32, 64>>,
  #dlti.dl_entry<"dlti.function_pointer_alignment",
                 "#dlti.function_pointer_alignment<32, function_dependent = true>">
>} {
  // CHECK: @spec
  func.func @spec() {
    // CHECK: alignment = 4
    // CHECK: alloca_memory_space = 5
    // CHECK: bitsize = 32
    // CHECK: default_memory_space = 7
    // CHECK: endianness = "little"
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: "#dlti.function_pointer_alignment<32, function_dependent = true>",
    // CHECK: global_memory_space = 2
    // CHECK: index = 32
    // CHECK: legal_int_widths = array<i32: 32, 64>
    // CHECK: mangling_mode = "e"
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 3
    // CHECK: size = 4
    // CHECK: stack_alignment = 128
    "test.data_layout_query"() : () -> !llvm.ptr
    // CHECK: alignment = 4
    // CHECK: alloca_memory_space = 5
    // CHECK: bitsize = 32
    // CHECK: default_memory_space = 7
    // CHECK: endianness = "little"
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: "#dlti.function_pointer_alignment<32, function_dependent = true>",
    // CHECK: global_memory_space = 2
    // CHECK: index = 32
    // CHECK: legal_int_widths = array<i32: 32, 64>
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 3
    // CHECK: size = 4
    // CHECK: stack_alignment = 128
    "test.data_layout_query"() : () -> !llvm.ptr<3>
    // CHECK: alignment = 8
    // CHECK: alloca_memory_space = 5
    // CHECK: bitsize = 64
    // CHECK: default_memory_space = 7
    // CHECK: endianness = "little"
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: "#dlti.function_pointer_alignment<32, function_dependent = true>",
    // CHECK: global_memory_space = 2
    // CHECK: index = 64
    // CHECK: legal_int_widths = array<i32: 32, 64>
    // CHECK: mangling_mode = "e"
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 3
    // CHECK: size = 8
    // CHECK: stack_alignment = 128
    "test.data_layout_query"() : () -> !llvm.ptr<5>
    // CHECK: alignment = 8
    // CHECK: alloca_memory_space = 5
    // CHECK: bitsize = 32
    // CHECK: default_memory_space = 7
    // CHECK: endianness = "little"
    // CHECK: function_pointer_alignment =
    // CHECK-SAME: "#dlti.function_pointer_alignment<32, function_dependent = true>",
    // CHECK: global_memory_space = 2
    // CHECK: index = 24
    // CHECK: legal_int_widths = array<i32: 32, 64>
    // CHECK: mangling_mode = "e"
    // CHECK: preferred = 8
    // CHECK: program_memory_space = 3
    // CHECK: size = 4
    // CHECK: stack_alignment = 128
    "test.data_layout_query"() : () -> !llvm.ptr<4>
    return
  }
}

// -----

// expected-error@below {{expected layout attribute for '!llvm.ptr' to be a dense integer elements attribute with 3 or 4 elements}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[64.0, 64.0, 64.0]> : vector<3xf32>>
>} {
  func.func @pointer() {
    return
  }
}

// -----

// expected-error@below {{preferred alignment is expected to be at least as large as ABI alignment}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[64, 64, 32]> : vector<3xi64>>
>} {
  func.func @pointer() {
    return
  }
}

// -----

// expected-error @below {{expected i64 parameters for '!llvm.ptr'}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[32, 32, 64]> : vector<3xi32>>
>} {
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>
>} {
  module attributes { dlti.dl_spec = #dlti.dl_spec<
    #dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>
  >} {
    // CHECK-LABEL: @nested_pointer_layout
    func.func @nested_pointer_layout() {
      // CHECK: alignment = 8
      // CHECK: bitsize = 64
      // CHECK: index = 64
      // CHECK: preferred = 8
      // CHECK: size = 8
      "test.data_layout_query"() : () -> !llvm.ptr
      return
    }
  }
}

// -----

// A new address space is checked against the enclosing !llvm.ptr entry.
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<32> : vector<3xi64>>
>} {
  module attributes { dlti.dl_spec = #dlti.dl_spec<
    #dlti.dl_entry<!llvm.ptr<5>, dense<[32, 16, 16]> : vector<3xi64>>
  >} {
    // CHECK-LABEL: @nested_pointer_layout_address_space_fallback
    func.func @nested_pointer_layout_address_space_fallback() {
      // CHECK: alignment = 2
      // CHECK: bitsize = 32
      // CHECK: index = 32
      // CHECK: preferred = 2
      // CHECK: size = 4
      "test.data_layout_query"() : () -> !llvm.ptr<5>
      return
    }
  }
}

// -----

// A new address space cannot change the size inherited from !llvm.ptr.
// expected-note@below {{enclosing op with data layout}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<32> : vector<3xi64>>
>} {
  // expected-error@below {{data layout does not combine with layouts of enclosing ops}}
  module attributes { dlti.dl_spec = #dlti.dl_spec<
    #dlti.dl_entry<!llvm.ptr<5>, dense<[64, 8, 8]> : vector<3xi64>>
  >} {
  }
}

// -----

module {
    // CHECK: @no_spec
    func.func @no_spec() {
        // simple case
        // CHECK: alignment = 4
        // CHECK: bitsize = 32
        // CHECK: index = 0
        // CHECK: preferred = 4
        // CHECK: size = 4
        "test.data_layout_query"() : () -> !llvm.struct<(i32)>

        // padding inbetween
        // CHECK: alignment = 8
        // CHECK: bitsize = 128
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 16
        "test.data_layout_query"() : () -> !llvm.struct<(i32, f64)>

        // padding at end of struct
        // CHECK: alignment = 8
        // CHECK: bitsize = 128
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 16
        "test.data_layout_query"() : () -> !llvm.struct<(f64, i32)>

         // packed
         // CHECK: alignment = 1
         // CHECK: bitsize = 96
         // CHECK: index = 0
         // CHECK: preferred = 8
         // CHECK: size = 12
         "test.data_layout_query"() : () -> !llvm.struct<packed (f64, i32)>

         // empty
         // CHECK: alignment = 1
         // CHECK: bitsize = 0
         // CHECK: index = 0
         // CHECK: preferred = 1
         // CHECK: size = 0
         "test.data_layout_query"() : () -> !llvm.struct<()>
         return
    }
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  i8 = dense<8> : vector<2xi64>,
  i24 = dense<[32, 64]> : vector<2xi64>,
  f80 = dense<128> : vector<2xi64>
>} {
  // CHECK-LABEL: @struct_element_allocation_size
  func.func @struct_element_allocation_size() {
    // The allocation size is the size rounded up to the ABI alignment.
    // CHECK: alignment = 16
    // CHECK-SAME: alloc_size = 16
    // CHECK-SAME: bitsize = 80
    // CHECK-SAME: size = 10
    "test.data_layout_query"() : () -> f80

    // CHECK: alignment = 4
    // CHECK-SAME: alloc_size = 4
    // CHECK-SAME: bitsize = 24
    // CHECK-SAME: preferred = 8
    // CHECK-SAME: size = 3
    "test.data_layout_query"() : () -> i24

    // Array elements are spaced by their allocation size.
    // CHECK: alignment = 16
    // CHECK-SAME: alloc_size = 32
    // CHECK-SAME: bitsize = 256
    // CHECK-SAME: size = 32
    "test.data_layout_query"() : () -> !llvm.array<2 x f80>

    // CHECK: alignment = 4
    // CHECK-SAME: alloc_size = 12
    // CHECK-SAME: bitsize = 96
    // CHECK-SAME: size = 12
    "test.data_layout_query"() : () -> !llvm.array<3 x i24>

    // A packed element still occupies its allocation size, including padding.
    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 128
    // CHECK-SAME: size = 16
    "test.data_layout_query"() : () -> !llvm.struct<packed (f80)>

    // The i8 follows the 16-byte allocation of f80, not its 10-byte store size.
    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 136
    // CHECK-SAME: size = 17
    "test.data_layout_query"() : () -> !llvm.struct<packed (f80, i8)>

    // Packing suppresses alignment gaps before elements and at the struct end.
    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 144
    // CHECK-SAME: size = 18
    "test.data_layout_query"() : () -> !llvm.struct<packed (i8, f80, i8)>

    // Unpacked structs also use element allocation sizes.
    // CHECK: alignment = 16
    // CHECK-SAME: bitsize = 256
    // CHECK-SAME: size = 32
    "test.data_layout_query"() : () -> !llvm.struct<(f80, i8)>

    // Integer allocation sizes use ABI alignment, not preferred alignment.
    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 40
    // CHECK-SAME: size = 5
    "test.data_layout_query"() : () -> !llvm.struct<packed (i24, i8)>

    // The corrected size propagates through nested structs and arrays.
    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 144
    // CHECK-SAME: size = 18
    "test.data_layout_query"() : () -> !llvm.struct<packed (struct<packed (f80, i8)>, i8)>

    // CHECK: alignment = 1
    // CHECK-SAME: bitsize = 272
    // CHECK-SAME: size = 34
    "test.data_layout_query"() : () -> !llvm.array<2 x struct<packed (f80, i8)>>
    return
  }
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[32, 32]> : vector<2xi64>>
>} {
    // CHECK: @spec
    func.func @spec() {
        // Strict alignment is applied
        // CHECK: alignment = 4
        // CHECK: bitsize = 16
        // CHECK: index = 0
        // CHECK: preferred = 4
        // CHECK: size = 2
        "test.data_layout_query"() : () -> !llvm.struct<(i16)>

        // No impact on structs that have stricter requirements
        // CHECK: alignment = 8
        // CHECK: bitsize = 128
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 16
        "test.data_layout_query"() : () -> !llvm.struct<(i32, f64)>

         // Only the preferred alignment of structs is affected
         // CHECK: alignment = 1
         // CHECK: bitsize = 32
         // CHECK: index = 0
         // CHECK: preferred = 4
         // CHECK: size = 4
         "test.data_layout_query"() : () -> !llvm.struct<packed (i16, i16)>

         // empty
         // CHECK: alignment = 4
         // CHECK: bitsize = 0
         // CHECK: index = 0
         // CHECK: preferred = 4
         // CHECK: size = 0
         "test.data_layout_query"() : () -> !llvm.struct<()>
         return
    }
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[32]> : vector<1xi64>>
>} {
    // CHECK: @spec_without_preferred
    func.func @spec_without_preferred() {
        // abi alignment is applied to both preferred and abi
        // CHECK: alignment = 4
        // CHECK: bitsize = 16
        // CHECK: preferred = 4
        // CHECK: size = 2
        "test.data_layout_query"() : () -> !llvm.struct<(i16)>
        return
    }
}

// -----

// expected-error@below {{unexpected layout attribute for struct '!llvm.struct<(i8)>'}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<(i8)>, dense<[64, 64]> : vector<2xi64>>
>} {
  func.func @struct() {
    return
  }
}

// -----

// expected-error@below {{expected layout attribute for '!llvm.struct<()>' to be a dense integer elements attribute of 1 or 2 elements}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[64, 64, 64]> : vector<3xi64>>
>} {
  func.func @struct() {
    return
  }
}

// -----

// expected-error@below {{preferred alignment is expected to be at least as large as ABI alignment}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[64, 32]> : vector<2xi64>>
>} {
  func.func @struct() {
    return
  }
}

// -----

module {
    // CHECK: @arrays
    func.func @arrays() {
        // simple case
        // CHECK: alignment = 4
        // CHECK: bitsize = 64
        // CHECK: index = 0
        // CHECK: preferred = 4
        // CHECK: size = 8
        "test.data_layout_query"() : () -> !llvm.array<2 x i32>

        // size 0
        // CHECK: alignment = 8
        // CHECK: bitsize = 0
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 0
        "test.data_layout_query"() : () -> !llvm.array<0 x f64>

        // alignment info matches element type
        // CHECK: alignment = 4
        // CHECK: bitsize = 64
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 8
        "test.data_layout_query"() : () -> !llvm.array<1 x i64>
        return
    }
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[64]> : vector<1xi64>>
>} {
    // CHECK: @overaligned
    func.func @overaligned() {
        // Over aligned element types are respected
        // CHECK: alignment = 8
        // CHECK: bitsize = 128
        // CHECK: preferred = 8
        // CHECK: size = 16
        "test.data_layout_query"() : () -> !llvm.array<2 x struct<(i8)>>
         return
    }
}

// -----

// expected-error @below {{expected i64 entries for '!llvm.struct<()>'}}
module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.struct<()>, dense<[64]> : vector<1xi32>>
>} {
}

// -----

module {
    // CHECK: @byte_types
    func.func @byte_types() {
        // 8-bit byte type: same width as i8
        // CHECK: alignment = 1
        // CHECK: bitsize = 8
        // CHECK: index = 0
        // CHECK: preferred = 1
        // CHECK: size = 1
        "test.data_layout_query"() : () -> !llvm.byte<8>

        // 16-bit byte type
        // CHECK: alignment = 2
        // CHECK: bitsize = 16
        // CHECK: index = 0
        // CHECK: preferred = 2
        // CHECK: size = 2
        "test.data_layout_query"() : () -> !llvm.byte<16>

        // 32-bit byte type: same width as i32/f32
        // CHECK: alignment = 4
        // CHECK: bitsize = 32
        // CHECK: index = 0
        // CHECK: preferred = 4
        // CHECK: size = 4
        "test.data_layout_query"() : () -> !llvm.byte<32>

        // 64-bit byte type: same width as i64/f64
        // CHECK: alignment = 8
        // CHECK: bitsize = 64
        // CHECK: index = 0
        // CHECK: preferred = 8
        // CHECK: size = 8
        "test.data_layout_query"() : () -> !llvm.byte<64>

        // 24-bit byte type: non-power-of-2 byte count (3 bytes), alignment rounds up to 4
        // CHECK: alignment = 4
        // CHECK: bitsize = 24
        // CHECK: index = 0
        // CHECK: preferred = 4
        // CHECK: size = 3
        "test.data_layout_query"() : () -> !llvm.byte<24>

        // 1-bit byte type: sub-byte, still takes up 1 byte in memory
        // CHECK: alignment = 1
        // CHECK: bitsize = 1
        // CHECK: index = 0
        // CHECK: preferred = 1
        // CHECK: size = 1
        "test.data_layout_query"() : () -> !llvm.byte<1>

        return
    }
}
