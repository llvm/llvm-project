! Complex division in an atomic update region is lowered to complex.div
! rather than a runtime call, so that the region computes its result as a value.
! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s
! RUN: %flang_fc1 -emit-hlfir -fopenacc %s -o - | FileCheck %s

!CHECK-LABEL: @_QPatomic_complex_div
!CHECK:   acc.atomic.update %{{.*}} : !fir.ref<complex<f32>> {
!CHECK:   ^bb0(%[[ARG4:.*]]: complex<f32>):
!CHECK-NOT: fir.call
!CHECK:     %[[DIV4:.*]] = complex.div %[[ARG4]], %{{.*}} {{.*}}: complex<f32>
!CHECK:     acc.yield %[[DIV4]] : complex<f32>
!CHECK:   }
!CHECK:   acc.atomic.update %{{.*}} : !fir.ref<complex<f64>> {
!CHECK:   ^bb0(%[[ARG8:.*]]: complex<f64>):
!CHECK-NOT: fir.call
!CHECK:     %[[DIV8:.*]] = complex.div %{{.*}}, %[[ARG8]] {{.*}}: complex<f64>
!CHECK:     acc.yield %[[DIV8]] : complex<f64>
!CHECK:   }
!CHECK:   acc.atomic.capture {
!CHECK:     acc.atomic.update %{{.*}} : !fir.ref<complex<f32>> {
!CHECK-NOT:   fir.call
!CHECK:       complex.div
!CHECK:     }
!CHECK:     acc.atomic.read
!CHECK:   }
! Outside the atomic constructs, the runtime call is still used.
!CHECK:   fir.call @__divsc3
subroutine atomic_complex_div(a, b, c, d, v)
  complex(4) :: a, b, v
  complex(8) :: c, d
  !$acc atomic update
  a = a / b
  !$acc atomic update
  c = d / c
  !$acc atomic capture
  a = a / b
  v = a
  !$acc end atomic
  v = a / b
end subroutine
