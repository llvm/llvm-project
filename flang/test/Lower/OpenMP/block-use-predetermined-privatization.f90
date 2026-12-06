! RUN: %flang_fc1 -emit-hlfir -fopenmp %s -o - | FileCheck %s

module m
  integer :: n
end module

program p
  integer :: i

  !$omp parallel do
  do i=1,2
    block
      use m
      do n=1,2
      end do
    end block
  end do
end program p

! Verify the privatizer recipe for the module variable is created.
! CHECK: omp.private {type = private} @[[N_PRIV:.*QMmEn_private.*]] : i32
! CHECK: omp.private {type = private} @[[I_PRIV:.*Ei_private.*]] : i32

! CHECK-LABEL: func.func @_QQmain()
! CHECK:         %[[I_ALLOC:.*]] = fir.alloca i32 <{bindc_name = "i"
! CHECK:         %[[I_DECL:.*]]:2 = hlfir.declare %[[I_ALLOC]] uniq_name("_QFEi")
! CHECK:         omp.parallel {

! Verify the module variable is instantiated inside the parallel region.
! CHECK:           %[[N_ADDR:.*]] = fir.address_of(@_QMmEn) : !fir.ref<i32>
! CHECK:           %[[N_DECL:.*]]:2 = hlfir.declare %[[N_ADDR]] uniq_name("_QMmEn")

! Verify the wsloop privatizes both i and n.
! CHECK:           omp.wsloop private(@[[I_PRIV]] %[[I_DECL]]#0 -> %{{.*}}, @[[N_PRIV]] %[[N_DECL]]#0 -> %{{.*}} : !fir.ref<i32>, !fir.ref<i32>) {
! CHECK:             omp.loop_nest (%{{.*}}) : i32 =
! CHECK:               fir.do_loop
! CHECK:               omp.yield
! CHECK:           }
! CHECK:           omp.terminator
! CHECK:         }

! A name that is use-associated in a nested BLOCK must keep binding to the
! use-associated module variable even when the enclosing scoping unit declares a
! symbol with the same name. Rebinding the reference to the host symbol makes the
! BLOCK read the host variable instead of the module variable.
module m1
  integer :: i = 111
end module

subroutine block_use_assoc_shadows_host()
  implicit none
  integer :: i
  !$omp parallel
  i = 222
  block
    use m1, only: i
    print *, i
  end block
  !$omp end parallel
end subroutine

! CHECK-LABEL: func.func @_QPblock_use_assoc_shadows_host()
! CHECK:         %[[H1_ALLOC:.*]] = fir.alloca i32 <{bindc_name = "i"
! CHECK:         %[[H1_DECL:.*]]:2 = hlfir.declare %[[H1_ALLOC]] uniq_name("_QFblock_use_assoc_shadows_hostEi")
! CHECK:         omp.parallel {

! The assignment in the parallel region still refers to the host variable.
! CHECK:           hlfir.assign %{{.*}} to %[[H1_DECL]]#0 : i32, !fir.ref<i32>

! The BLOCK body binds i to the module variable, and the item handed to the
! list-directed output call is the value loaded from that variable.
! CHECK:           %[[M1_I:.*]] = fir.address_of(@_QMm1Ei) : !fir.ref<i32>
! CHECK:           %[[M1_I_DECL:.*]]:2 = hlfir.declare %[[M1_I]] uniq_name("_QMm1Ei")
! CHECK:           %[[IO:.*]] = fir.call @_FortranAioBeginExternalListOutput(
! CHECK:           %[[PRINTED:.*]] = fir.load %[[M1_I_DECL]]#0 : !fir.ref<i32>
! CHECK:           fir.call @_FortranAioOutputInteger32(%[[IO]], %[[PRINTED]])
! CHECK:           omp.terminator
! CHECK:         }
! Verify the module global exists.
! CHECK: fir.global @_QMmEn : i32
