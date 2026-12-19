// Test code generation of hlfir.where when an inlined hlfir.elemental yields
// an hlfir.as_expr copy of a variable element (e.g. the element of a vector
// subscripted designator), and the removal of this copy by
// lower-hlfir-intrinsics when the variable can be assigned directly.
// RUN: fir-opt %s --lower-hlfir-ordered-assignments --lower-hlfir-intrinsics | FileCheck %s

fir.type_info @t noinit nodestroy nofinal : !fir.type<t{v:i32}>

// where (msk) de = dd(idx)
func.func @derived_assign(%arg0: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg1: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg2: !fir.ref<!fir.array<3xi64>>, %arg3: !fir.ref<!fir.array<3x!fir.logical<4>>>) {
  %c3 = arith.constant 3 : index
  %0 = fir.shape %c3 : (index) -> !fir.shape<1>
  %dd:2 = hlfir.declare %arg0(%0) uniq_name("dd") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %de:2 = hlfir.declare %arg1(%0) uniq_name("de") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %idx:2 = hlfir.declare %arg2(%0) uniq_name("idx") : (!fir.ref<!fir.array<3xi64>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3xi64>>, !fir.ref<!fir.array<3xi64>>)
  %msk:2 = hlfir.declare %arg3(%0) uniq_name("msk") : (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.ref<!fir.array<3x!fir.logical<4>>>)
  hlfir.where {
    hlfir.yield %msk#0 : !fir.ref<!fir.array<3x!fir.logical<4>>>
  } do {
    hlfir.region_assign {
      %1 = hlfir.elemental %0 unordered : (!fir.shape<1>) -> !hlfir.expr<3x!fir.type<t{v:i32}>> {
      ^bb0(%i: index):
        %3 = hlfir.designate %idx#0 (%i) : (!fir.ref<!fir.array<3xi64>>, index) -> !fir.ref<i64>
        %4 = fir.load %3 : !fir.ref<i64>
        %5 = hlfir.designate %dd#0 (%4) : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
        %6 = hlfir.as_expr %5 : (!fir.ref<!fir.type<t{v:i32}>>) -> !hlfir.expr<!fir.type<t{v:i32}>>
        hlfir.yield_element %6 : !hlfir.expr<!fir.type<t{v:i32}>> cleanup {
          hlfir.destroy %6 : !hlfir.expr<!fir.type<t{v:i32}>>
        }
      }
      hlfir.yield %1 : !hlfir.expr<3x!fir.type<t{v:i32}>> cleanup {
        hlfir.destroy %1 : !hlfir.expr<3x!fir.type<t{v:i32}>>
      }
    } to {
      hlfir.yield %de#0 : !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>
    }
  }
  return
}
// CHECK-LABEL:   func.func @derived_assign(
// CHECK-NOT:       hlfir.elemental
// CHECK:           fir.do_loop %[[I:.*]] =
// CHECK:             fir.if
// CHECK:               %[[ELT:.*]] = hlfir.designate %{{.*}} (%{{.*}})  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK-NOT:           hlfir.as_expr
// CHECK:               %[[LHS:.*]] = hlfir.designate %{{.*}} (%[[I]])  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, index) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK:               hlfir.assign %[[ELT]] to %[[LHS]] : !fir.ref<!fir.type<t{v:i32}>>, !fir.ref<!fir.type<t{v:i32}>>
// CHECK-NOT:           hlfir.destroy %{{.*}} : !hlfir.expr<!fir.type<t{v:i32}>>
// CHECK-NOT:       hlfir.destroy %{{.*}} : !hlfir.expr<3x

// where (msk) de = (dd(idx)): the hlfir.as_expr is needed by hlfir.no_reassoc.
func.func @derived_parens(%arg0: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg1: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg2: !fir.ref<!fir.array<3xi64>>, %arg3: !fir.ref<!fir.array<3x!fir.logical<4>>>) {
  %c3 = arith.constant 3 : index
  %0 = fir.shape %c3 : (index) -> !fir.shape<1>
  %dd:2 = hlfir.declare %arg0(%0) uniq_name("dd") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %de:2 = hlfir.declare %arg1(%0) uniq_name("de") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %idx:2 = hlfir.declare %arg2(%0) uniq_name("idx") : (!fir.ref<!fir.array<3xi64>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3xi64>>, !fir.ref<!fir.array<3xi64>>)
  %msk:2 = hlfir.declare %arg3(%0) uniq_name("msk") : (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.ref<!fir.array<3x!fir.logical<4>>>)
  hlfir.where {
    hlfir.yield %msk#0 : !fir.ref<!fir.array<3x!fir.logical<4>>>
  } do {
    hlfir.region_assign {
      %1 = hlfir.elemental %0 unordered : (!fir.shape<1>) -> !hlfir.expr<3x!fir.type<t{v:i32}>> {
      ^bb0(%i: index):
        %3 = hlfir.designate %idx#0 (%i) : (!fir.ref<!fir.array<3xi64>>, index) -> !fir.ref<i64>
        %4 = fir.load %3 : !fir.ref<i64>
        %5 = hlfir.designate %dd#0 (%4) : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
        %6 = hlfir.as_expr %5 : (!fir.ref<!fir.type<t{v:i32}>>) -> !hlfir.expr<!fir.type<t{v:i32}>>
        hlfir.yield_element %6 : !hlfir.expr<!fir.type<t{v:i32}>> cleanup {
          hlfir.destroy %6 : !hlfir.expr<!fir.type<t{v:i32}>>
        }
      }
      %2 = hlfir.elemental %0 unordered : (!fir.shape<1>) -> !hlfir.expr<3x!fir.type<t{v:i32}>> {
      ^bb0(%i: index):
        %3 = hlfir.apply %1, %i : (!hlfir.expr<3x!fir.type<t{v:i32}>>, index) -> !hlfir.expr<!fir.type<t{v:i32}>>
        %4 = hlfir.no_reassoc %3 : !hlfir.expr<!fir.type<t{v:i32}>>
        hlfir.yield_element %4 : !hlfir.expr<!fir.type<t{v:i32}>>
      }
      hlfir.yield %2 : !hlfir.expr<3x!fir.type<t{v:i32}>> cleanup {
        hlfir.destroy %2 : !hlfir.expr<3x!fir.type<t{v:i32}>>
        hlfir.destroy %1 : !hlfir.expr<3x!fir.type<t{v:i32}>>
      }
    } to {
      hlfir.yield %de#0 : !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>
    }
  }
  return
}
// CHECK-LABEL:   func.func @derived_parens(
// CHECK-NOT:       hlfir.elemental
// CHECK:           fir.do_loop %[[I:.*]] =
// CHECK:             fir.if
// CHECK:               %[[ELT:.*]] = hlfir.designate %{{.*}} (%{{.*}})  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK:               %[[VAL:.*]] = hlfir.as_expr %[[ELT]] : (!fir.ref<!fir.type<t{v:i32}>>) -> !hlfir.expr<!fir.type<t{v:i32}>>
// CHECK:               %[[PAREN:.*]] = hlfir.no_reassoc %[[VAL]] : !hlfir.expr<!fir.type<t{v:i32}>>
// CHECK:               %[[LHS:.*]] = hlfir.designate %{{.*}} (%[[I]])  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, index) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK:               hlfir.assign %[[PAREN]] to %[[LHS]] : !hlfir.expr<!fir.type<t{v:i32}>>, !fir.ref<!fir.type<t{v:i32}>>
// CHECK-NEXT:          hlfir.destroy %[[VAL]] : !hlfir.expr<!fir.type<t{v:i32}>>
// CHECK-NOT:       hlfir.destroy %{{.*}} : !hlfir.expr<3x

// A read of memory between the hlfir.as_expr and the assignment does not
// prevent assigning from the variable directly.
func.func @derived_read_after_as_expr(%arg0: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg1: !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, %arg2: !fir.ref<!fir.array<3xi64>>, %arg3: !fir.ref<!fir.array<3x!fir.logical<4>>>) {
  %c3 = arith.constant 3 : index
  %0 = fir.shape %c3 : (index) -> !fir.shape<1>
  %dd:2 = hlfir.declare %arg0(%0) uniq_name("dd") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %de:2 = hlfir.declare %arg1(%0) uniq_name("de") : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>)
  %idx:2 = hlfir.declare %arg2(%0) uniq_name("idx") : (!fir.ref<!fir.array<3xi64>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3xi64>>, !fir.ref<!fir.array<3xi64>>)
  %msk:2 = hlfir.declare %arg3(%0) uniq_name("msk") : (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<3x!fir.logical<4>>>, !fir.ref<!fir.array<3x!fir.logical<4>>>)
  hlfir.where {
    hlfir.yield %msk#0 : !fir.ref<!fir.array<3x!fir.logical<4>>>
  } do {
    hlfir.region_assign {
      %1 = hlfir.elemental %0 unordered : (!fir.shape<1>) -> !hlfir.expr<3x!fir.type<t{v:i32}>> {
      ^bb0(%i: index):
        %3 = hlfir.designate %idx#0 (%i) : (!fir.ref<!fir.array<3xi64>>, index) -> !fir.ref<i64>
        %4 = fir.load %3 : !fir.ref<i64>
        %5 = hlfir.designate %dd#0 (%4) : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
        %6 = hlfir.as_expr %5 : (!fir.ref<!fir.type<t{v:i32}>>) -> !hlfir.expr<!fir.type<t{v:i32}>>
        %7 = fir.load %3 : !fir.ref<i64>
        hlfir.yield_element %6 : !hlfir.expr<!fir.type<t{v:i32}>> cleanup {
          hlfir.destroy %6 : !hlfir.expr<!fir.type<t{v:i32}>>
        }
      }
      hlfir.yield %1 : !hlfir.expr<3x!fir.type<t{v:i32}>> cleanup {
        hlfir.destroy %1 : !hlfir.expr<3x!fir.type<t{v:i32}>>
      }
    } to {
      hlfir.yield %de#0 : !fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>
    }
  }
  return
}
// CHECK-LABEL:   func.func @derived_read_after_as_expr(
// CHECK-NOT:       hlfir.elemental
// CHECK:           fir.do_loop %[[I:.*]] =
// CHECK:             fir.if
// CHECK:               %[[ELT:.*]] = hlfir.designate %{{.*}} (%{{.*}})  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, i64) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK-NOT:           hlfir.as_expr
// CHECK:               %[[LHS:.*]] = hlfir.designate %{{.*}} (%[[I]])  : (!fir.ref<!fir.array<3x!fir.type<t{v:i32}>>>, index) -> !fir.ref<!fir.type<t{v:i32}>>
// CHECK:               hlfir.assign %[[ELT]] to %[[LHS]] : !fir.ref<!fir.type<t{v:i32}>>, !fir.ref<!fir.type<t{v:i32}>>
// CHECK-NOT:           hlfir.destroy %{{.*}} : !hlfir.expr<!fir.type<t{v:i32}>>

// The hlfir.as_expr copy is kept when the variable may be modified before the
// assignment, here by the evaluation of the left-hand side.
func.func @lhs_modifies_copied_variable(%out: !fir.ref<!fir.array<1x!fir.char<1>>>, %mask: !fir.ref<!fir.array<1x!fir.logical<4>>>) {
  %one = arith.constant 1 : index
  %s = fir.shape %one : (index) -> !fir.shape<1>
  %tmp = fir.alloca !fir.char<1>
  %tmpd:2 = hlfir.declare %tmp typeparams %one uniq_name("tmp") : (!fir.ref<!fir.char<1>>, index) -> (!fir.ref<!fir.char<1>>, !fir.ref<!fir.char<1>>)
  %a = fir.string_lit "A"(1) : !fir.char<1>
  %b = fir.string_lit "B"(1) : !fir.char<1>
  %dst:2 = hlfir.declare %out(%s) typeparams %one uniq_name("out") : (!fir.ref<!fir.array<1x!fir.char<1>>>, !fir.shape<1>, index) -> (!fir.ref<!fir.array<1x!fir.char<1>>>, !fir.ref<!fir.array<1x!fir.char<1>>>)
  %msk:2 = hlfir.declare %mask(%s) uniq_name("mask") : (!fir.ref<!fir.array<1x!fir.logical<4>>>, !fir.shape<1>) -> (!fir.ref<!fir.array<1x!fir.logical<4>>>, !fir.ref<!fir.array<1x!fir.logical<4>>>)
  hlfir.forall lb {
    hlfir.yield %one : index
  } ub {
    hlfir.yield %one : index
  } (%once: index) {
    hlfir.where {
      hlfir.yield %msk#0 : !fir.ref<!fir.array<1x!fir.logical<4>>>
    } do {
      hlfir.region_assign {
        %v = hlfir.elemental %s typeparams %one : (!fir.shape<1>, index) -> !hlfir.expr<1x!fir.char<1>> {
        ^bb0(%i: index):
          fir.store %a to %tmpd#0 : !fir.ref<!fir.char<1>>
          %x = hlfir.as_expr %tmpd#0 : (!fir.ref<!fir.char<1>>) -> !hlfir.expr<!fir.char<1>>
          hlfir.yield_element %x : !hlfir.expr<!fir.char<1>> cleanup {
            hlfir.destroy %x : !hlfir.expr<!fir.char<1>>
          }
        }
        hlfir.yield %v : !hlfir.expr<1x!fir.char<1>> cleanup {
          hlfir.destroy %v : !hlfir.expr<1x!fir.char<1>>
        }
      } to {
        fir.store %b to %tmpd#0 : !fir.ref<!fir.char<1>>
        hlfir.yield %dst#0 : !fir.ref<!fir.array<1x!fir.char<1>>>
      }
    }
  }
  return
}
// CHECK-LABEL:   func.func @lhs_modifies_copied_variable(
// CHECK:           %[[TMP:.*]] = fir.alloca !fir.char<1>
// CHECK:           %[[TMPD:.*]]:2 = hlfir.declare %[[TMP]]
// CHECK:           fir.store %{{.*}} to %[[TMPD]]#0 : !fir.ref<!fir.char<1>>
// CHECK:           %[[COPY:.*]] = hlfir.as_expr %[[TMPD]]#0 : (!fir.ref<!fir.char<1>>) -> !hlfir.expr<!fir.char<1>>
// CHECK:           fir.store %{{.*}} to %[[TMPD]]#0 : !fir.ref<!fir.char<1>>
// CHECK:           hlfir.assign %[[COPY]] to %{{.*}} : !hlfir.expr<!fir.char<1>>, !fir.ref<!fir.char<1>>
// CHECK:           hlfir.destroy %[[COPY]] : !hlfir.expr<!fir.char<1>>
