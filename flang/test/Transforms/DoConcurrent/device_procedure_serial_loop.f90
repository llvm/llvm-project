! REQUIRES: amdgpu-registered-target

! Tests that, when mapping `do concurrent` to the device, the device module
! keeps a serial copy of a converted loop next to the `omp.target` generated
! for it. A procedure that contains a loop can be called from device code, e.g.
! from another device-mapped loop, and the `omp.target` is not executed there.
! The host module has no use for the copy.

! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-targets=amdgcn-amd-amdhsa   \
! RUN:   -fdo-concurrent-to-openmp=device %s -o -                           \
! RUN: | FileCheck %s --check-prefix=HOST

! RUN: %flang_fc1 -triple amdgcn-amd-amdhsa -emit-hlfir -fopenmp            \
! RUN:   -fopenmp-is-target-device -fdo-concurrent-to-openmp=device %s -o - \
! RUN: | FileCheck %s --check-prefix=DEVICE

module ops_m
  implicit none
contains
  pure subroutine scale_vec(x, y)
    real, intent(in) :: x(:)
    real, intent(out) :: y(:)
    integer :: i
    do concurrent (i = 1:size(x))
      y(i) = 2.0 * x(i)
    end do
  end subroutine
end module

! HOST-LABEL: func.func @_QMops_mPscale_vec
! HOST-NOT:     fir.do_concurrent
! HOST:         omp.target
! HOST-NOT:     fir.do_concurrent
! HOST:         return

! DEVICE-LABEL: func.func @_QMops_mPscale_vec

! The serial copy has its own iteration variable.
! DEVICE:         fir.do_concurrent {
! DEVICE-NEXT:      %[[I_ALLOC:.*]] = fir.alloca i32 <{bindc_name = "i"}>
! DEVICE-NEXT:      %[[I_DECL:.*]]:2 = hlfir.declare %[[I_ALLOC]]
! DEVICE-NEXT:      fir.do_concurrent.loop (%[[IV:.*]]) = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
! DEVICE-NEXT:        %[[IV_CONV:.*]] = fir.convert %[[IV]] : (index) -> i32
! DEVICE-NEXT:        fir.store %[[IV_CONV]] to %[[I_DECL]]#0 : !fir.ref<i32>
! DEVICE:             hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>
! DEVICE:           }
! DEVICE-NEXT:    }

! DEVICE:         omp.target
! DEVICE:           omp.teams {
! DEVICE-NEXT:        omp.parallel {
! DEVICE:               omp.distribute {
! DEVICE-NEXT:            omp.wsloop {
! DEVICE-NEXT:              omp.loop_nest
! DEVICE:                     hlfir.assign %{{.*}} to %{{.*}} : f32, !fir.ref<f32>

! The loop is not converted a second time.
! DEVICE-NOT:     omp.target
! DEVICE:         return
