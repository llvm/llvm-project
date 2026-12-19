// Test the conditions under which lower-hlfir-intrinsics removes a scalar
// hlfir.as_expr copy that is only read by an hlfir.assign or a character
// operation.
// RUN: fir-opt %s --lower-hlfir-intrinsics | FileCheck %s

fir.type_info @plain noinit nodestroy nofinal : !fir.type<plain{v:i32}>
fir.type_info @fin noinit nodestroy : !fir.type<fin{v:i32}>
fir.type_info @alloc_comp nofinal : !fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>

// The copy is removed when the assignment cannot affect its left-hand side
// before reading its right-hand side.
func.func @assign_plain(%arg0: !fir.ref<!fir.type<plain{v:i32}>>, %arg1: !fir.ref<!fir.type<plain{v:i32}>>) {
  %x:2 = hlfir.declare %arg0 uniq_name("x") : (!fir.ref<!fir.type<plain{v:i32}>>) -> (!fir.ref<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>)
  %y:2 = hlfir.declare %arg1 uniq_name("y") : (!fir.ref<!fir.type<plain{v:i32}>>) -> (!fir.ref<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>)
  %copy = hlfir.as_expr %x#0 : (!fir.ref<!fir.type<plain{v:i32}>>) -> !hlfir.expr<!fir.type<plain{v:i32}>>
  hlfir.assign %copy to %y#0 : !hlfir.expr<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>
  hlfir.destroy %copy : !hlfir.expr<!fir.type<plain{v:i32}>>
  return
}
// CHECK-LABEL:   func.func @assign_plain(
// CHECK:           %[[X:.*]]:2 = hlfir.declare %{{.*}} uniq_name("x")
// CHECK-NOT:       hlfir.as_expr
// CHECK:           hlfir.assign %[[X]]#0 to %{{.*}} : !fir.ref<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>
// CHECK-NOT:       hlfir.destroy
// CHECK:           return

// The left-hand side may be finalized before the right-hand side is read.
func.func @assign_final(%arg0: !fir.ref<!fir.type<fin{v:i32}>>, %arg1: !fir.ref<!fir.type<fin{v:i32}>>) {
  %x:2 = hlfir.declare %arg0 uniq_name("x") : (!fir.ref<!fir.type<fin{v:i32}>>) -> (!fir.ref<!fir.type<fin{v:i32}>>, !fir.ref<!fir.type<fin{v:i32}>>)
  %y:2 = hlfir.declare %arg1 uniq_name("y") : (!fir.ref<!fir.type<fin{v:i32}>>) -> (!fir.ref<!fir.type<fin{v:i32}>>, !fir.ref<!fir.type<fin{v:i32}>>)
  %copy = hlfir.as_expr %x#0 : (!fir.ref<!fir.type<fin{v:i32}>>) -> !hlfir.expr<!fir.type<fin{v:i32}>>
  hlfir.assign %copy to %y#0 : !hlfir.expr<!fir.type<fin{v:i32}>>, !fir.ref<!fir.type<fin{v:i32}>>
  hlfir.destroy %copy : !hlfir.expr<!fir.type<fin{v:i32}>>
  return
}
// CHECK-LABEL:   func.func @assign_final(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]

// The copy is removed for a compiler generated left-hand side, which is not
// finalized.
func.func @assign_final_temporary_lhs(%arg0: !fir.ref<!fir.type<fin{v:i32}>>, %arg1: !fir.ref<!fir.type<fin{v:i32}>>) {
  %x:2 = hlfir.declare %arg0 uniq_name("x") : (!fir.ref<!fir.type<fin{v:i32}>>) -> (!fir.ref<!fir.type<fin{v:i32}>>, !fir.ref<!fir.type<fin{v:i32}>>)
  %copy = hlfir.as_expr %x#0 : (!fir.ref<!fir.type<fin{v:i32}>>) -> !hlfir.expr<!fir.type<fin{v:i32}>>
  hlfir.assign %copy to %arg1 temporary_lhs : !hlfir.expr<!fir.type<fin{v:i32}>>, !fir.ref<!fir.type<fin{v:i32}>>
  hlfir.destroy %copy : !hlfir.expr<!fir.type<fin{v:i32}>>
  return
}
// CHECK-LABEL:   func.func @assign_final_temporary_lhs(
// CHECK:           %[[X:.*]]:2 = hlfir.declare %{{.*}} uniq_name("x")
// CHECK-NOT:       hlfir.as_expr
// CHECK:           hlfir.assign %[[X]]#0 to %{{.*}} temporary_lhs
// CHECK-NOT:       hlfir.destroy
// CHECK:           return

// The allocatable components of the left-hand side may be deallocated
// before the right-hand side is read (e.g. x = (x%next)).
func.func @assign_allocatable_component(%arg0: !fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>, %arg1: !fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>) {
  %x:2 = hlfir.declare %arg0 uniq_name("x") : (!fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>) -> (!fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>, !fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>)
  %y:2 = hlfir.declare %arg1 uniq_name("y") : (!fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>) -> (!fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>, !fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>)
  %copy = hlfir.as_expr %x#0 : (!fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>) -> !hlfir.expr<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>
  hlfir.assign %copy to %y#0 : !hlfir.expr<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>, !fir.ref<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>
  hlfir.destroy %copy : !hlfir.expr<!fir.type<alloc_comp{a:!fir.box<!fir.heap<!fir.array<?xi32>>>}>>
  return
}
// CHECK-LABEL:   func.func @assign_allocatable_component(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]

// The allocatable left-hand side may be deallocated before the right-hand
// side is read.
func.func @assign_realloc(%arg0: !fir.ref<!fir.char<1,4>>, %arg1: !fir.ref<!fir.box<!fir.heap<!fir.char<1,?>>>>) {
  %c4 = arith.constant 4 : index
  %x:2 = hlfir.declare %arg0 typeparams %c4 uniq_name("x") : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %a:2 = hlfir.declare %arg1 uniq_name("a") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.char<1,?>>>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.char<1,?>>>>, !fir.ref<!fir.box<!fir.heap<!fir.char<1,?>>>>)
  %copy = hlfir.as_expr %x#0 : (!fir.ref<!fir.char<1,4>>) -> !hlfir.expr<!fir.char<1,4>>
  hlfir.assign %copy to %a#0 realloc : !hlfir.expr<!fir.char<1,4>>, !fir.ref<!fir.box<!fir.heap<!fir.char<1,?>>>>
  hlfir.destroy %copy : !hlfir.expr<!fir.char<1,4>>
  return
}
// CHECK-LABEL:   func.func @assign_realloc(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to %{{.*}} realloc
// CHECK:           hlfir.destroy %[[COPY]]

// VOLATILE and ASYNCHRONOUS variables must be read when the copy is made.
func.func @volatile_character(%arg0: !fir.ref<!fir.char<1,4>>, %arg1: !fir.ref<!fir.char<1,4>>) {
  %c4 = arith.constant 4 : index
  %v:2 = hlfir.declare %arg0 typeparams %c4 uniq_name("v") fortran_attrs<volatile> : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %r:2 = hlfir.declare %arg1 typeparams %c4 uniq_name("r") : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %copy = hlfir.as_expr %v#0 : (!fir.ref<!fir.char<1,4>>) -> !hlfir.expr<!fir.char<1,4>>
  hlfir.assign %copy to %r#0 : !hlfir.expr<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>
  hlfir.destroy %copy : !hlfir.expr<!fir.char<1,4>>
  return
}
// CHECK-LABEL:   func.func @volatile_character(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]

func.func @volatile_dynamic_character(%arg0: !fir.boxchar<1>, %arg1: !fir.ref<!fir.char<1,4>>) {
  %c4 = arith.constant 4 : index
  %0:2 = fir.unboxchar %arg0 : (!fir.boxchar<1>) -> (!fir.ref<!fir.char<1,?>>, index)
  %v:2 = hlfir.declare %0#0 typeparams %0#1 uniq_name("v") fortran_attrs<volatile> : (!fir.ref<!fir.char<1,?>>, index) -> (!fir.boxchar<1>, !fir.ref<!fir.char<1,?>>)
  %r:2 = hlfir.declare %arg1 typeparams %c4 uniq_name("r") : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %copy = hlfir.as_expr %v#0 : (!fir.boxchar<1>) -> !hlfir.expr<!fir.char<1,?>>
  hlfir.assign %copy to %r#0 : !hlfir.expr<!fir.char<1,?>>, !fir.ref<!fir.char<1,4>>
  hlfir.destroy %copy : !hlfir.expr<!fir.char<1,?>>
  return
}
// CHECK-LABEL:   func.func @volatile_dynamic_character(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]

func.func @asynchronous_character(%arg0: !fir.ref<!fir.char<1,4>>, %arg1: !fir.ref<!fir.char<1,4>>) {
  %c4 = arith.constant 4 : index
  %v:2 = hlfir.declare %arg0 typeparams %c4 uniq_name("v") fortran_attrs<asynchronous> : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %r:2 = hlfir.declare %arg1 typeparams %c4 uniq_name("r") : (!fir.ref<!fir.char<1,4>>, index) -> (!fir.ref<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>)
  %copy = hlfir.as_expr %v#0 : (!fir.ref<!fir.char<1,4>>) -> !hlfir.expr<!fir.char<1,4>>
  hlfir.assign %copy to %r#0 : !hlfir.expr<!fir.char<1,4>>, !fir.ref<!fir.char<1,4>>
  hlfir.destroy %copy : !hlfir.expr<!fir.char<1,4>>
  return
}
// CHECK-LABEL:   func.func @asynchronous_character(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]

// A call receiving the descriptor of the allocatable whose element is copied
// may modify the element, although alias analysis does not relate the
// descriptor address to the element.
func.func private @modify_alloc(!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>)
func.func @call_with_descriptor(%arg0: !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>, %arg1: !fir.ref<!fir.char<1>>, %arg2: !fir.ref<i32>) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %s:2 = hlfir.declare %arg0 uniq_name("s") fortran_attrs<allocatable> : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>) -> (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>, !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>)
  %sub:2 = hlfir.declare %arg1 typeparams %c1 uniq_name("sub") : (!fir.ref<!fir.char<1>>, index) -> (!fir.ref<!fir.char<1>>, !fir.ref<!fir.char<1>>)
  %box = fir.load %s#0 : !fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>
  %elt = hlfir.designate %box (%c1) typeparams %c4 : (!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>, index, index) -> !fir.ref<!fir.char<1,4>>
  %copy = hlfir.as_expr %elt : (!fir.ref<!fir.char<1,4>>) -> !hlfir.expr<!fir.char<1,4>>
  fir.call @modify_alloc(%s#0) : (!fir.ref<!fir.box<!fir.heap<!fir.array<?x!fir.char<1,4>>>>>) -> ()
  %pos = hlfir.index %sub#0 in %copy : (!fir.ref<!fir.char<1>>, !hlfir.expr<!fir.char<1,4>>) -> i32
  hlfir.assign %pos to %arg2 : i32, !fir.ref<i32>
  hlfir.destroy %copy : !hlfir.expr<!fir.char<1,4>>
  return
}
// CHECK-LABEL:   func.func @call_with_descriptor(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           fir.call @modify_alloc(
// CHECK:           hlfir.associate %[[COPY]]
// CHECK:           hlfir.destroy %[[COPY]]

// A copy of a box address is kept: alias analysis relates the box address
// to the descriptor, not to its target modified by the store.
func.func @box_address_variable(%arg0: !fir.ref<!fir.type<plain{v:i32}>>, %arg1: !fir.type<plain{v:i32}>) {
  %tgt_raw = fir.alloca !fir.type<plain{v:i32}>
  %tgt:2 = hlfir.declare %tgt_raw uniq_name("tgt") fortran_attrs<target> : (!fir.ref<!fir.type<plain{v:i32}>>) -> (!fir.ref<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>)
  %ptr_raw = fir.alloca !fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>
  %ptr:2 = hlfir.declare %ptr_raw uniq_name("ptr") fortran_attrs<pointer> : (!fir.ref<!fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>>) -> (!fir.ref<!fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>>, !fir.ref<!fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>>)
  %box = fir.embox %tgt#0 : (!fir.ref<!fir.type<plain{v:i32}>>) -> !fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>
  fir.store %box to %ptr#0 : !fir.ref<!fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>>
  %copy = hlfir.as_expr %ptr#0 : (!fir.ref<!fir.box<!fir.ptr<!fir.type<plain{v:i32}>>>>) -> !hlfir.expr<!fir.type<plain{v:i32}>>
  fir.store %arg1 to %tgt#0 : !fir.ref<!fir.type<plain{v:i32}>>
  hlfir.assign %copy to %arg0 : !hlfir.expr<!fir.type<plain{v:i32}>>, !fir.ref<!fir.type<plain{v:i32}>>
  hlfir.destroy %copy : !hlfir.expr<!fir.type<plain{v:i32}>>
  return
}
// CHECK-LABEL:   func.func @box_address_variable(
// CHECK:           %[[COPY:.*]] = hlfir.as_expr
// CHECK:           fir.store %{{.*}} to %{{.*}} : !fir.ref<!fir.type<plain{v:i32}>>
// CHECK:           hlfir.assign %[[COPY]] to
// CHECK:           hlfir.destroy %[[COPY]]
