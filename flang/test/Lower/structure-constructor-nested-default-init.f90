! Test lowering of structure constructors that omit a component of derived
! type whose type has default initialization (F'2023 7.5.10 p3): the component
! gets the default initialization of its type.
! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s
! Also compile to LLVM IR, so that a crash in the passes after HLFIR on the
! nested default initialization values fails this test.
! RUN: %flang_fc1 -emit-llvm %s -o /dev/null

module m_nested_default_init
  type inner
    integer :: x = 1
  end type
  type outer
    type(inner) :: comp
    type(inner) :: comps(2)
    integer :: n = 5
  end type

  ! Static initialization: the value of 'comp' is built from the default
  ! initialization of 'inner'.
  type(outer) :: g = outer()

contains

  ! Runtime structure constructor.
  subroutine runtime(o, k)
    type(outer), intent(out) :: o
    integer, intent(in) :: k
    o = outer(n=k)
  end subroutine
end module

! The runtime constructor initializes the temporary, then assigns each
! component; 'comp' and 'comps' get the default initialization of 'inner'.
! CHECK-LABEL: func.func @_QMm_nested_default_initPruntime(
! CHECK:   %[[TEMP:.*]]:2 = hlfir.declare %{{.*}} uniq_name("ctor.temp")
! CHECK:   fir.call @_FortranAInitialize(
! CHECK:   %[[COMP:.*]] = hlfir.designate %[[TEMP]]#0{"comp"}
! CHECK:   %[[RO:.*]] = fir.address_of(@[[INNER_INIT:_QQro._QMm_nested_default_initTinner.[0-9]+]])
! CHECK:   %[[RODECL:.*]]:2 = hlfir.declare %[[RO]]
! CHECK:   hlfir.assign %[[RODECL]]#0 to %[[COMP]] temporary_lhs
! CHECK:   %[[COMPS:.*]] = hlfir.designate %[[TEMP]]#0{"comps"}
! CHECK:   %[[ROS:.*]] = fir.address_of(@[[INNERS_INIT:_QQro.2x_QMm_nested_default_initTinner.[0-9]+]])
! CHECK:   %[[ROSDECL:.*]]:2 = hlfir.declare %[[ROS]]
! CHECK:   hlfir.assign %[[ROSDECL]]#0 to %[[COMPS]] temporary_lhs
! CHECK:   %[[N:.*]] = hlfir.designate %[[TEMP]]#0{"n"}
! CHECK:   hlfir.assign %{{.*}} to %[[N]] temporary_lhs

! CHECK-LABEL: fir.global @_QMm_nested_default_initEg :
! CHECK:   %[[C1:.*]] = arith.constant 1 : i32
! CHECK:   %[[INNER:.*]] = fir.insert_value %{{.*}}, %[[C1]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]
! CHECK:   %[[G1:.*]] = fir.insert_value %{{.*}}, %[[INNER]], ["comp", !fir.type<_QMm_nested_default_initTouter{{.*}}>]
! CHECK:   %[[C1A:.*]] = arith.constant 1 : i32
! CHECK:   %[[E0:.*]] = fir.insert_value %{{.*}}, %[[C1A]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]
! CHECK:   %[[A0:.*]] = fir.insert_value %{{.*}}, %[[E0]], [0 : index]
! CHECK:   %[[C1B:.*]] = arith.constant 1 : i32
! CHECK:   %[[E1:.*]] = fir.insert_value %{{.*}}, %[[C1B]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]
! CHECK:   %[[A1:.*]] = fir.insert_value %[[A0]], %[[E1]], [1 : index]
! CHECK:   %[[G2:.*]] = fir.insert_value %[[G1]], %[[A1]], ["comps", !fir.type<_QMm_nested_default_initTouter{{.*}}>]
! CHECK:   %[[C5:.*]] = arith.constant 5 : i32
! CHECK:   %[[G3:.*]] = fir.insert_value %[[G2]], %[[C5]], ["n", !fir.type<_QMm_nested_default_initTouter{{.*}}>]
! CHECK:   fir.has_value %[[G3]]

! CHECK: fir.global internal @[[INNER_INIT]] constant
! CHECK:   %[[C1C:.*]] = arith.constant 1 : i32
! CHECK:   fir.insert_value %{{.*}}, %[[C1C]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]

! CHECK: fir.global internal @[[INNERS_INIT]]
! CHECK:   %[[C1D:.*]] = arith.constant 1 : i32
! CHECK:   %[[S0:.*]] = fir.insert_value %{{.*}}, %[[C1D]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]
! CHECK:   fir.insert_value %{{.*}}, %[[S0]], [0 : index]
! CHECK:   %[[C1E:.*]] = arith.constant 1 : i32
! CHECK:   %[[S1:.*]] = fir.insert_value %{{.*}}, %[[C1E]], ["x", !fir.type<_QMm_nested_default_initTinner{x:i32}>]
! CHECK:   fir.insert_value %{{.*}}, %[[S1]], [1 : index]
