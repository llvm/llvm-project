// RUN: fir-opt --cuf-convert %s | FileCheck %s

// Transfer from a dynamic-length character array into a descriptor. The
// descriptor built for the source must carry the length parameter.

module attributes {dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<!llvm.ptr, dense<64> : vector<4xi64>>, #dlti.dl_entry<i64, dense<64> : vector<2xi64>>, #dlti.dl_entry<"dlti.endianness", "little">>, llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  func.func @_QPs(%arg0: !fir.ref<!fir.box<!fir.ptr<!fir.array<?x!fir.char<1,64>>>>> {cuf.data_attr = #cuf.cuda<managed>, fir.bindc_name = "p"}, %n: index, %l: i32) {
    %c64 = arith.constant 64 : index
    %p = fir.declare %arg0 typeparams %c64 uniq_name("_QFsEp") fortran_attrs<pointer> data_attr(#cuf.cuda<managed>) : (!fir.ref<!fir.box<!fir.ptr<!fir.array<?x!fir.char<1,64>>>>>, index) -> !fir.ref<!fir.box<!fir.ptr<!fir.array<?x!fir.char<1,64>>>>>
    %mem = fir.allocmem !fir.array<?x!fir.char<1,?>>(%l : i32), %n {uniq_name = "_QFsEstr"}
    %ref = fir.convert %mem : (!fir.heap<!fir.array<?x!fir.char<1,?>>>) -> !fir.ref<!fir.array<?x!fir.char<1,?>>>
    %shape = fir.shape %n : (index) -> !fir.shape<1>
    %str = fir.declare %ref(%shape) typeparams %l uniq_name("_QFsEstr") : (!fir.ref<!fir.array<?x!fir.char<1,?>>>, !fir.shape<1>, i32) -> !fir.ref<!fir.array<?x!fir.char<1,?>>>
    cuf.data_transfer %str to %p, %shape : !fir.shape<1> transfer_kind(host_device) : !fir.ref<!fir.array<?x!fir.char<1,?>>>, !fir.ref<!fir.box<!fir.ptr<!fir.array<?x!fir.char<1,64>>>>>
    fir.freemem %mem : !fir.heap<!fir.array<?x!fir.char<1,?>>>
    return
  }

  // Transfer from an assumed-length character scalar, which is a fir.boxchar,
  // into a descriptor. The source descriptor must be built from the character
  // and its length, not from the fir.boxchar.
  func.func @_QPboxchar_src(%arg0: !fir.boxchar<1> {fir.bindc_name = "input"}, %arg1: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "parts"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %unbox:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %input = fir.declare %unbox#0 typeparams %unbox#1 dummy_scope %scope arg 1 uniq_name("_QFboxchar_srcEinput") : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %boxchar = fir.emboxchar %input, %unbox#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.boxchar<1>
    %parts = fir.declare %arg1 dummy_scope %scope arg 2 uniq_name("_QFboxchar_srcEparts") fortran_attrs<allocatable> data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>
    cuf.data_transfer %boxchar to %parts transfer_kind(host_device) : !fir.boxchar<1>, !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>
    return
  }

  // Same transfer from a fir.boxchar that is not the result of a
  // fir.emboxchar.
  func.func @_QPboxchar_arg_src(%arg0: !fir.boxchar<1> {fir.bindc_name = "input"}, %arg1: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "parts"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %parts = fir.declare %arg1 dummy_scope %scope arg 2 uniq_name("_QFboxchar_arg_srcEparts") fortran_attrs<allocatable> data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>, !fir.dscope) -> !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>
    cuf.data_transfer %arg0 to %parts transfer_kind(host_device) : !fir.boxchar<1>, !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>
    return
  }

  // Transfers of a scalar character with a run time length that lowering
  // passes as a descriptor.

  // To an array without a descriptor.
  func.func @_QPbox_src(%arg0: !fir.boxchar<1> {fir.bindc_name = "input"}, %arg1: !fir.ref<!fir.array<4x!fir.char<1,3>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "e"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %unbox:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %input = fir.declare %unbox#0 typeparams %unbox#1 dummy_scope %scope arg 1 uniq_name("_QFbox_srcEinput") : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %shape = fir.shape %c4 : (index) -> !fir.shape<1>
    %e = fir.declare %arg1(%shape) typeparams %c3 dummy_scope %scope arg 2 uniq_name("_QFbox_srcEe") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,3>>>
    %box = fir.embox %input typeparams %unbox#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
    cuf.data_transfer %box to %e transfer_kind(host_device) : !fir.box<!fir.char<1,?>>, !fir.ref<!fir.array<4x!fir.char<1,3>>>
    return
  }

  // Between two such scalars.
  func.func @_QPbox_src_box_dst(%arg0: !fir.boxchar<1> {fir.bindc_name = "output"}, %arg1: !fir.boxchar<1> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "c"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %unbox_c:2 = fir.unboxchar %arg1 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %c = fir.declare %unbox_c#0 typeparams %unbox_c#1 dummy_scope %scope arg 2 uniq_name("_QFbox_src_box_dstEc") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %unbox_o:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %output = fir.declare %unbox_o#0 typeparams %unbox_o#1 dummy_scope %scope arg 1 uniq_name("_QFbox_src_box_dstEoutput") : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %src = fir.embox %c typeparams %unbox_c#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
    %dst = fir.embox %output typeparams %unbox_o#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
    cuf.data_transfer %src to %dst transfer_kind(device_host) : !fir.box<!fir.char<1,?>>, !fir.box<!fir.char<1,?>>
    return
  }

  // From a fixed length character.
  func.func @_QPbox_dst(%arg0: !fir.boxchar<1> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "c"}, %arg1: !fir.ref<!fir.char<1,3>> {fir.bindc_name = "hc"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %unbox:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
    %c = fir.declare %unbox#0 typeparams %unbox#1 dummy_scope %scope arg 1 uniq_name("_QFbox_dstEc") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.char<1,?>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,?>>
    %c3 = arith.constant 3 : index
    %hc = fir.declare %arg1 typeparams %c3 dummy_scope %scope arg 2 uniq_name("_QFbox_dstEhc") : (!fir.ref<!fir.char<1,3>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,3>>
    %dst = fir.embox %c typeparams %unbox#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
    cuf.data_transfer %hc to %dst transfer_kind(host_device) : !fir.ref<!fir.char<1,3>>, !fir.box<!fir.char<1,?>>
    return
  }

  // Transfers of characters without a descriptor.

  // A scalar assigned to an array.
  func.func @_QPscalar_to_array(%arg0: !fir.ref<!fir.array<4x!fir.char<1,3>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "e"}, %arg1: !fir.ref<!fir.char<1,3>> {fir.bindc_name = "s"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %shape = fir.shape %c4 : (index) -> !fir.shape<1>
    %e = fir.declare %arg0(%shape) typeparams %c3 dummy_scope %scope arg 1 uniq_name("_QFscalar_to_arrayEe") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,3>>>
    %s = fir.declare %arg1 typeparams %c3 dummy_scope %scope arg 2 uniq_name("_QFscalar_to_arrayEs") : (!fir.ref<!fir.char<1,3>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,3>>
    cuf.data_transfer %s to %e transfer_kind(host_device) : !fir.ref<!fir.char<1,3>>, !fir.ref<!fir.array<4x!fir.char<1,3>>>
    return
  }

  // Different lengths.
  func.func @_QPdifferent_length(%arg0: !fir.ref<!fir.array<4x!fir.char<1,3>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "e"}, %arg1: !fir.ref<!fir.array<4x!fir.char<1,5>>> {fir.bindc_name = "w"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %c3 = arith.constant 3 : index
    %c5 = arith.constant 5 : index
    %c4 = arith.constant 4 : index
    %shape = fir.shape %c4 : (index) -> !fir.shape<1>
    %e = fir.declare %arg0(%shape) typeparams %c3 dummy_scope %scope arg 1 uniq_name("_QFdifferent_lengthEe") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,3>>>
    %w = fir.declare %arg1(%shape) typeparams %c5 dummy_scope %scope arg 2 uniq_name("_QFdifferent_lengthEw") : (!fir.ref<!fir.array<4x!fir.char<1,5>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,5>>>
    cuf.data_transfer %w to %e transfer_kind(host_device) : !fir.ref<!fir.array<4x!fir.char<1,5>>>, !fir.ref<!fir.array<4x!fir.char<1,3>>>
    return
  }

  // Run time lengths.
  func.func @_QPdynamic_length(%arg0: !fir.ref<!fir.array<4x!fir.char<1,?>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "e"}, %arg1: !fir.ref<!fir.array<4x!fir.char<1,?>>> {fir.bindc_name = "h"}, %le: index, %lh: index) {
    %scope = fir.dummy_scope : !fir.dscope
    %c4 = arith.constant 4 : index
    %shape = fir.shape %c4 : (index) -> !fir.shape<1>
    %e = fir.declare %arg0(%shape) typeparams %le dummy_scope %scope arg 1 uniq_name("_QFdynamic_lengthEe") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<4x!fir.char<1,?>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,?>>>
    %h = fir.declare %arg1(%shape) typeparams %lh dummy_scope %scope arg 2 uniq_name("_QFdynamic_lengthEh") : (!fir.ref<!fir.array<4x!fir.char<1,?>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,?>>>
    cuf.data_transfer %h to %e, %shape : !fir.shape<1> transfer_kind(host_device) : !fir.ref<!fir.array<4x!fir.char<1,?>>>, !fir.ref<!fir.array<4x!fir.char<1,?>>>
    return
  }

  // Same type on both sides: the bytes are copied, sized with the length.
  func.func @_QPsame_type(%arg0: !fir.ref<!fir.array<4x!fir.char<1,3>>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "e"}, %arg1: !fir.ref<!fir.array<4x!fir.char<1,3>>> {fir.bindc_name = "h"}, %arg2: !fir.ref<!fir.char<1,3>> {cuf.data_attr = #cuf.cuda<device>, fir.bindc_name = "dc"}, %arg3: !fir.ref<!fir.char<1,3>> {fir.bindc_name = "hc"}) {
    %scope = fir.dummy_scope : !fir.dscope
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %shape = fir.shape %c4 : (index) -> !fir.shape<1>
    %e = fir.declare %arg0(%shape) typeparams %c3 dummy_scope %scope arg 1 uniq_name("_QFsame_typeEe") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,3>>>
    %h = fir.declare %arg1(%shape) typeparams %c3 dummy_scope %scope arg 2 uniq_name("_QFsame_typeEh") : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>, index, !fir.dscope) -> !fir.ref<!fir.array<4x!fir.char<1,3>>>
    %dc = fir.declare %arg2 typeparams %c3 dummy_scope %scope arg 3 uniq_name("_QFsame_typeEdc") data_attr(#cuf.cuda<device>) : (!fir.ref<!fir.char<1,3>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,3>>
    %hc = fir.declare %arg3 typeparams %c3 dummy_scope %scope arg 4 uniq_name("_QFsame_typeEhc") : (!fir.ref<!fir.char<1,3>>, index, !fir.dscope) -> !fir.ref<!fir.char<1,3>>
    cuf.data_transfer %h to %e transfer_kind(host_device) : !fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.ref<!fir.array<4x!fir.char<1,3>>>
    cuf.data_transfer %dc to %hc transfer_kind(device_host) : !fir.ref<!fir.char<1,3>>, !fir.ref<!fir.char<1,3>>
    return
  }
}

// CHECK-LABEL: func.func @_QPs(
// CHECK-SAME:    %{{.*}}: !fir.ref<!fir.box<!fir.ptr<!fir.array<?x!fir.char<1,64>>>>> {{.*}}, %{{.*}}: index, %[[L:.*]]: i32)
// CHECK:         %[[STR:.*]] = fir.declare %{{.*}}(%[[SHAPE:.*]]) typeparams %[[L]]
// CHECK:         fir.embox %[[STR]](%[[SHAPE]]) typeparams %[[L]] : (!fir.ref<!fir.array<?x!fir.char<1,?>>>, !fir.shape<1>, i32) -> !fir.box<!fir.array<?x!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDesc

// CHECK-LABEL: func.func @_QPboxchar_src(
// CHECK:         %[[UNBOX:.*]]:2 = fir.unboxchar %{{.*}} : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
// CHECK:         %[[INPUT:.*]] = fir.declare %[[UNBOX]]#0 typeparams %[[UNBOX]]#1
// CHECK:         %[[SRC:.*]] = fir.embox %[[INPUT]] typeparams %[[UNBOX]]#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         fir.store %[[SRC]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDesc

// CHECK-LABEL: func.func @_QPboxchar_arg_src(
// CHECK-SAME:    %[[ARG:.*]]: !fir.boxchar<1> {{.*}}, %{{.*}}: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,?>>>>>
// CHECK:         %[[UNBOX:.*]]:2 = fir.unboxchar %[[ARG]] : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
// CHECK:         %[[SRC:.*]] = fir.embox %[[UNBOX]]#0 typeparams %[[UNBOX]]#1 : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         fir.store %[[SRC]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDesc

// CHECK-LABEL: func.func @_QPbox_src(
// CHECK:         %[[INPUT:.*]] = fir.declare %{{.*}} typeparams %[[LEN:.*]] dummy_scope %{{.*}} uniq_name("_QFbox_srcEinput")
// CHECK:         %[[E:.*]] = fir.declare %{{.*}}(%[[SHAPE:.*]]) typeparams %{{.*}} uniq_name("_QFbox_srcEe")
// CHECK:         %[[SRC:.*]] = fir.embox %[[INPUT]] typeparams %[[LEN]] : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         %[[DST:.*]] = fir.embox %[[E]](%[[SHAPE]]) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>) -> !fir.box<!fir.array<4x!fir.char<1,3>>>
// CHECK:         fir.store %[[DST]] to %{{.*}} : !fir.ref<!fir.box<!fir.array<4x!fir.char<1,3>>>>
// CHECK:         fir.store %[[SRC]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDescNoRealloc

// CHECK-LABEL: func.func @_QPbox_src_box_dst(
// CHECK:         %[[SRC:.*]] = fir.embox %{{.*}} typeparams %{{.*}} : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         %[[DST:.*]] = fir.embox %{{.*}} typeparams %{{.*}} : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         fir.store %[[SRC]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.store %[[DST]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDesc(

// CHECK-LABEL: func.func @_QPbox_dst(
// CHECK:         %[[HC:.*]] = fir.declare %{{.*}} uniq_name("_QFbox_dstEhc")
// CHECK:         %[[DST:.*]] = fir.embox %{{.*}} typeparams %{{.*}} : (!fir.ref<!fir.char<1,?>>, index) -> !fir.box<!fir.char<1,?>>
// CHECK:         %[[SRC:.*]] = fir.embox %[[HC]] : (!fir.ref<!fir.char<1,3>>) -> !fir.box<!fir.char<1,3>>
// CHECK:         fir.store %[[SRC]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,3>>>
// CHECK:         fir.store %[[DST]] to %{{.*}} : !fir.ref<!fir.box<!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDesc(

// CHECK-LABEL: func.func @_QPscalar_to_array(
// CHECK:         %[[E:.*]] = fir.declare %{{.*}}(%[[SHAPE:.*]]) typeparams %{{.*}} uniq_name("_QFscalar_to_arrayEe")
// CHECK:         %[[S:.*]] = fir.declare %{{.*}} uniq_name("_QFscalar_to_arrayEs")
// CHECK:         %[[SRC:.*]] = fir.embox %[[S]] : (!fir.ref<!fir.char<1,3>>) -> !fir.box<!fir.char<1,3>>
// CHECK:         %[[DST:.*]] = fir.embox %[[E]](%[[SHAPE]]) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>) -> !fir.box<!fir.array<4x!fir.char<1,3>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDescNoRealloc(
// CHECK-NOT:     _FortranACUFDataTransferPtrPtr

// CHECK-LABEL: func.func @_QPdifferent_length(
// CHECK:         fir.embox %{{.*}}(%{{.*}}) : (!fir.ref<!fir.array<4x!fir.char<1,5>>>, !fir.shape<1>) -> !fir.box<!fir.array<4x!fir.char<1,5>>>
// CHECK:         fir.embox %{{.*}}(%{{.*}}) : (!fir.ref<!fir.array<4x!fir.char<1,3>>>, !fir.shape<1>) -> !fir.box<!fir.array<4x!fir.char<1,3>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDescNoRealloc(
// CHECK-NOT:     _FortranACUFDataTransferPtrPtr

// CHECK-LABEL: func.func @_QPdynamic_length(
// CHECK-SAME:    %{{.*}}: !fir.ref<!fir.array<4x!fir.char<1,?>>> {{.*}}, %{{.*}}: !fir.ref<!fir.array<4x!fir.char<1,?>>> {{.*}}, %[[LE:.*]]: index, %[[LH:.*]]: index)
// CHECK:         fir.embox %{{.*}}(%{{.*}}) typeparams %[[LH]] : (!fir.ref<!fir.array<4x!fir.char<1,?>>>, !fir.shape<1>, index) -> !fir.box<!fir.array<4x!fir.char<1,?>>>
// CHECK:         fir.embox %{{.*}}(%{{.*}}) typeparams %[[LE]] : (!fir.ref<!fir.array<4x!fir.char<1,?>>>, !fir.shape<1>, index) -> !fir.box<!fir.array<4x!fir.char<1,?>>>
// CHECK:         fir.call @_FortranACUFDataTransferDescDescNoRealloc(
// CHECK-NOT:     _FortranACUFDataTransferPtrPtr

// CHECK-LABEL: func.func @_QPsame_type(
// CHECK:         %[[BYTES:.*]] = arith.muli %c4_i64{{.*}}, %c3_i64{{.*}} : i64
// CHECK:         fir.call @_FortranACUFDataTransferPtrPtr(%{{.*}}, %{{.*}}, %[[BYTES]], %{{.*}}, %{{.*}}, %{{.*}})
// CHECK:         fir.call @_FortranACUFDataTransferPtrPtr(%{{.*}}, %{{.*}}, %c3_i64{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
