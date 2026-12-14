// Test that the pass creating a copy-in buffer and the pass placing existing
// allocations agree, because both read the policy recorded on the module. If
// they disagreed, a buffer put on the stack by the first would be moved back to
// the heap by the second (or the other way round), and the placement would
// depend on the order the passes happen to run in.

// A 64 byte threshold puts the 800 byte buffer on the heap, and it must stay
// there.
// RUN: fir-opt --inline-hlfir-copy --allocation-placement %s \
// RUN:   | FileCheck %s --check-prefix=SMALL

// A 4096 byte threshold puts it on the stack, and it must stay there.
// RUN: fir-opt --inline-hlfir-copy="small-array-threshold=4096" \
// RUN:   --allocation-placement="small-array-threshold=4096" %s \
// RUN:   | FileCheck %s --check-prefix=BIG
// RUN: fir-opt --convert-hlfir-to-fir %s \
// RUN:   | FileCheck %s --check-prefix=CODEGEN

module attributes {fir.allocation_policy =
                       #fir.allocation_policy<stack_arrays = false,
                           small_array_threshold = 64,
                           total_stack_limit = 4194304>,
                   fir.defaultkind = "a1c4d8i4l4r4", fir.kindmap = "",
                   dlti.dl_spec = #dlti.dl_spec<f80 = dense<128> : vector<2xi64>, i64 = dense<64> : vector<2xi64>, !llvm.struct<()> = dense<[8, 64]> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, "dlti.stack_alignment" = 128 : i64, "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.mangling_mode" = "e", "dlti.endianness" = "little">} {

func.func private @callee100(!fir.ref<!fir.array<100xf64>>) -> ()
func.func private @callee8(!fir.ref<!fir.array<8xf64>>) -> ()

// CODEGEN-LABEL: func.func @small_copy_in_buffer
// CODEGEN:         fir.alloca !fir.array<8xf64>
// CODEGEN:         fir.call @_FortranAShallowCopyDirect
// CODEGEN:         fir.call @callee8
// CODEGEN-NOT:     fir.allocmem
func.func @small_copy_in_buffer(%arg0: !fir.box<!fir.array<8xf64>>) {
  %0 = fir.alloca !fir.box<!fir.array<8xf64>>
  %1:3 = hlfir.copy_in %arg0 to %0 : (!fir.box<!fir.array<8xf64>>, !fir.ref<!fir.box<!fir.array<8xf64>>>) -> (!fir.box<!fir.array<8xf64>>, i1, i1)
  %2 = fir.box_addr %1#0 : (!fir.box<!fir.array<8xf64>>) -> !fir.ref<!fir.array<8xf64>>
  fir.call @callee8(%2) : (!fir.ref<!fir.array<8xf64>>) -> ()
  hlfir.copy_out %0, %1#1, %1#2 : (!fir.ref<!fir.box<!fir.array<8xf64>>>, i1, i1) -> ()
  return
}

// SMALL-LABEL:   func.func @copy_in_buffer
// SMALL:           fir.allocmem !fir.array<100xf64> <{bindc_name = ".tmp.copy_in"
// SMALL:           fir.freemem
// SMALL-NOT:       fir.alloca !fir.array<100xf64>

// BIG-LABEL:     func.func @copy_in_buffer
// BIG:             fir.alloca !fir.array<100xf64> <{bindc_name = ".tmp.copy_in"
// BIG-NOT:         fir.allocmem
// BIG-NOT:         fir.freemem
// CODEGEN-LABEL: func.func @copy_in_buffer
// CODEGEN-COUNT-1: fir.alloca !fir.box
// CODEGEN-NOT:     fir.alloca !fir.box
// CODEGEN:         fir.allocmem !fir.array<100xf64>
// CODEGEN:         fir.embox
// CODEGEN:         fir.call @_FortranAShallowCopyDirect
// CODEGEN:         fir.store %{{.*}} to %{{.*}} : !fir.ref<!fir.box<!fir.array<100xf64>>>
// CODEGEN-NOT:     fir.call @_FortranACopyInAssign
// CODEGEN:         fir.call @callee100
// CODEGEN:         fir.if
// CODEGEN:         fir.freemem
// CODEGEN-NOT:     fir.call @_FortranACopyOutAssign
func.func @copy_in_buffer(%arg0: !fir.box<!fir.array<?x?xf64>>, %arg1: !fir.ref<i32>) {
  %0 = fir.alloca !fir.box<!fir.array<100xf64>>
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %1 = fir.load %arg1 : !fir.ref<i32>
  %2 = fir.convert %1 : (i32) -> i64
  %3 = fir.shape %c100 : (index) -> !fir.shape<1>
  %4 = hlfir.designate %arg0 (%2, %c1:%c100:%c1)  shape %3 : (!fir.box<!fir.array<?x?xf64>>, i64, index, index, index, !fir.shape<1>) -> !fir.box<!fir.array<100xf64>>
  %5:3 = hlfir.copy_in %4 to %0 : (!fir.box<!fir.array<100xf64>>, !fir.ref<!fir.box<!fir.array<100xf64>>>) -> (!fir.box<!fir.array<100xf64>>, i1, i1)
  %6 = fir.box_addr %5#0 : (!fir.box<!fir.array<100xf64>>) -> !fir.ref<!fir.array<100xf64>>
  fir.call @callee100(%6) : (!fir.ref<!fir.array<100xf64>>) -> ()
  hlfir.copy_out %0, %5#1, %5#2 : (!fir.ref<!fir.box<!fir.array<100xf64>>>, i1, i1) -> ()
  return
}

// Copy-back uses a non-allocating runtime entry point before freeing the
// compiler-allocated buffer.
// CODEGEN-LABEL: func.func @copy_in_out_buffer
// CODEGEN:         fir.allocmem !fir.array<100xf64>
// CODEGEN:         fir.call @_FortranAShallowCopyDirect
// CODEGEN:         fir.call @callee100
// CODEGEN:         fir.if
// CODEGEN:           fir.call @_FortranACopyOutAssignDirect
// CODEGEN:         fir.if
// CODEGEN:           fir.freemem
// CODEGEN-NOT:     fir.call @_FortranACopy{{In|Out}}Assign
func.func @copy_in_out_buffer(%arg0: !fir.box<!fir.array<100xf64>>) {
  %0 = fir.alloca !fir.box<!fir.array<100xf64>>
  %1:3 = hlfir.copy_in %arg0 to %0 : (!fir.box<!fir.array<100xf64>>, !fir.ref<!fir.box<!fir.array<100xf64>>>) -> (!fir.box<!fir.array<100xf64>>, i1, i1)
  %2 = fir.box_addr %1#0 : (!fir.box<!fir.array<100xf64>>) -> !fir.ref<!fir.array<100xf64>>
  fir.call @callee100(%2) : (!fir.ref<!fir.array<100xf64>>) -> ()
  hlfir.copy_out %0, %1#1, %1#2 to %arg0 : (!fir.ref<!fir.box<!fir.array<100xf64>>>, i1, i1, !fir.box<!fir.array<100xf64>>) -> ()
  return
}

}
