// The copy of a LOCAL or LOCAL_INIT variable of a fir.do_concurrent.loop is
// storage of its own, so it does not alias other variables.

// RUN: fir-opt %s -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis))' --mlir-disable-threading 2>&1 | FileCheck %s --check-prefix=ALIAS
// RUN: fir-opt %s -pass-pipeline='builtin.module(func.func(test-fir-alias-analysis-modref))' --mlir-disable-threading -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODREF

//   subroutine test(a, b)
//     real :: a(100), b(:)
//     integer :: l, m
//     do concurrent (i = 1:100) local(l) local_init(m)
//       l = 5
//       a(i) = 0
//       b(i) = 0
//     end do
//   end subroutine

// ALIAS-LABEL: Testing : "test"
// ALIAS-DAG: l_outer#0 <-> l#0: NoAlias
// ALIAS-DAG: m_outer#0 <-> m#0: NoAlias
// ALIAS-DAG: i#0 <-> l#0: NoAlias
// ALIAS-DAG: l#0 <-> m#0: NoAlias
// ALIAS-DAG: l#0 <-> l_conv#0: MustAlias
// ALIAS-DAG: l#0 <-> a_elem#0: NoAlias
// ALIAS-DAG: m#0 <-> a_elem#0: NoAlias
// ALIAS-DAG: l#0 <-> b_elem#0: NoAlias

// MODREF-LABEL: Testing : "test"
// MODREF-DAG: store_a -> l#0: NoModRef
// MODREF-DAG: store_a -> m#0: NoModRef
// MODREF-DAG: store_b -> l#0: NoModRef
// MODREF-DAG: store_l -> l#0: Mod
// MODREF-DAG: store_l -> l_conv#0: Mod
// MODREF-DAG: store_l -> m#0: NoModRef
// MODREF-DAG: store_l -> a_elem#0: NoModRef

// The copy is a block argument of the loop body, also when it is used in a
// region nested in the body. An op with such a region writes the copy only
// if an op in the region does.
//
//   subroutine nested(a, flag)
//     real :: a(100)
//     logical :: flag
//     integer :: l
//     do concurrent (i = 1:100) local(l)
//       if (flag) then
//         l = 5
//         a(i) = 0
//       end if
//       do j = 1, 10
//         a(j) = 0
//       end do
//     end do
//   end subroutine

// ALIAS-LABEL: Testing : "nested"
// ALIAS-DAG: l_outer#0 <-> l#0: NoAlias
// ALIAS-DAG: l#0 <-> a_in_if#0: NoAlias
// ALIAS-DAG: l#0 <-> a_in_loop#0: NoAlias

// MODREF-LABEL: Testing : "nested"
// MODREF-DAG: if_op -> l#0: Mod
// MODREF-DAG: if_op -> l_outer#0: NoModRef
// MODREF-DAG: store_a_in_if -> l#0: NoModRef
// MODREF-DAG: do_loop -> l#0: NoModRef
// MODREF-DAG: store_a_in_loop -> l#0: NoModRef

fir.local {type = local} @l_local : i32
fir.local {type = local_init} @m_local_init : i32 copy {
^bb0(%from: !fir.ref<i32>, %to: !fir.ref<i32>):
  %0 = fir.load %from : !fir.ref<i32>
  fir.store %0 to %to : !fir.ref<i32>
  fir.yield(%to : !fir.ref<i32>)
}
func.func @test(%a_arg: !fir.ref<!fir.array<100xf32>>, %b_arg: !fir.box<!fir.array<?xf32>>) {
  %c1 = arith.constant 1 : index
  %c100 = arith.constant 100 : index
  %five = arith.constant 5 : i32
  %zero = arith.constant 0.000000e+00 : f32
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %a = fir.declare %a_arg(%shape) dummy_scope %scope arg 1 uniq_name("a") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %b = fir.declare %b_arg dummy_scope %scope arg 2 uniq_name("b") : (!fir.box<!fir.array<?xf32>>, !fir.dscope) -> !fir.box<!fir.array<?xf32>>
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") {test.ptr = "l_outer"} : (!fir.ref<i32>) -> !fir.ref<i32>
  %m_alloca = fir.alloca i32
  %m_outer = fir.declare %m_alloca uniq_name("m") {test.ptr = "m_outer"} : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    %i_alloca = fir.alloca i32
    %i_addr = fir.declare %i_alloca uniq_name("i") {test.ptr = "i"} : (!fir.ref<i32>) -> !fir.ref<i32>
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_local %l_outer -> %l_arg, @m_local_init %m_outer -> %m_arg : !fir.ref<i32>, !fir.ref<i32>) {
      %l = fir.declare %l_arg uniq_name("l") {test.ptr = "l"} : (!fir.ref<i32>) -> !fir.ref<i32>
      %m = fir.declare %m_arg uniq_name("m") {test.ptr = "m"} : (!fir.ref<i32>) -> !fir.ref<i32>
      %l_conv = fir.convert %l {test.ptr = "l_conv"} : (!fir.ref<i32>) -> !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      %a_elem = fir.array_coor %a(%shape) %i {test.ptr = "a_elem"} : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
      %b_elem = fir.array_coor %b %i {test.ptr = "b_elem"} : (!fir.box<!fir.array<?xf32>>, i64) -> !fir.ref<f32>
      fir.store %five to %l {test.ptr = "store_l"} : !fir.ref<i32>
      fir.store %zero to %a_elem {test.ptr = "store_a"} : !fir.ref<f32>
      fir.store %zero to %b_elem {test.ptr = "store_b"} : !fir.ref<f32>
    }
  }
  return
}

func.func @nested(%a_arg: !fir.ref<!fir.array<100xf32>>, %flag: i1) {
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %c100 = arith.constant 100 : index
  %five = arith.constant 5 : i32
  %zero = arith.constant 0.000000e+00 : f32
  %scope = fir.dummy_scope : !fir.dscope
  %shape = fir.shape %c100 : (index) -> !fir.shape<1>
  %a = fir.declare %a_arg(%shape) dummy_scope %scope arg 1 uniq_name("a") : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, !fir.dscope) -> !fir.ref<!fir.array<100xf32>>
  %l_alloca = fir.alloca i32
  %l_outer = fir.declare %l_alloca uniq_name("l") {test.ptr = "l_outer"} : (!fir.ref<i32>) -> !fir.ref<i32>
  fir.do_concurrent {
    fir.do_concurrent.loop (%iv) = (%c1) to (%c100) step (%c1) local(@l_local %l_outer -> %l_arg : !fir.ref<i32>) {
      %l = fir.declare %l_arg uniq_name("l") {test.ptr = "l"} : (!fir.ref<i32>) -> !fir.ref<i32>
      %i = fir.convert %iv : (index) -> i64
      fir.if %flag {
        fir.store %five to %l : !fir.ref<i32>
        %a_in_if = fir.array_coor %a(%shape) %i {test.ptr = "a_in_if"} : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
        fir.store %zero to %a_in_if {test.ptr = "store_a_in_if"} : !fir.ref<f32>
      } {test.ptr = "if_op"}
      fir.do_loop %j = %c1 to %c10 step %c1 attributes {test.ptr = "do_loop"} {
        %j64 = fir.convert %j : (index) -> i64
        %a_in_loop = fir.array_coor %a(%shape) %j64 {test.ptr = "a_in_loop"} : (!fir.ref<!fir.array<100xf32>>, !fir.shape<1>, i64) -> !fir.ref<f32>
        fir.store %zero to %a_in_loop {test.ptr = "store_a_in_loop"} : !fir.ref<f32>
      }
    }
  }
  return
}
