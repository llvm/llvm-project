! Test that the default boundary of a simplified EOSHIFT of characters is
! blank padded to the length of the ARRAY elements, since the hlfir.elemental
! may be inlined into its consumers, and the boundary value is then used
! without being assigned into a padded result temporary. The boundary is a
! stack buffer, so EOSHIFT is not simplified when the length is not constant.
! RUN: bbc -emit-hlfir -o - %s | fir-opt --simplify-hlfir-intrinsics --inline-elementals | FileCheck %s

subroutine eoshift_index(a, r)
  character(10), intent(in) :: a(:)
  integer, intent(out) :: r(:)
  r = index(eoshift(a, 1), " ")
end subroutine
! CHECK-LABEL: func.func @_QPeoshift_index(
! CHECK-NOT:     hlfir.eoshift
! CHECK:         %[[BLANK:.*]] = fir.alloca !fir.char<1,10> <{bindc_name = ".chrtmp"}>
! CHECK:         fir.do_loop
! CHECK:           fir.store %{{.*}} to %{{.*}} : !fir.ref<!fir.char<1>>
! CHECK:         }
! CHECK:         %[[BOUNDARY:.*]] = fir.emboxchar %[[BLANK]], %{{.*}} : (!fir.ref<!fir.char<1,10>>, index) -> !fir.boxchar<1>
! CHECK:         hlfir.elemental %{{.*}} typeparams %{{.*}} unordered : (!fir.shape<1>, index) -> !hlfir.expr<?x!fir.char<1,10>> {
! CHECK:           fir.if %{{.*}} -> (!fir.boxchar<1>) {
! CHECK:           } else {
! CHECK:             fir.result %[[BOUNDARY]] : !fir.boxchar<1>
! CHECK:           }

subroutine eoshift_index_assumed_len(a, r)
  character(*), intent(in) :: a(:)
  integer, intent(out) :: r(:)
  r = index(eoshift(a, 1), " ")
end subroutine
! CHECK-LABEL: func.func @_QPeoshift_index_assumed_len(
! CHECK-NOT:     fir.alloca !fir.char
! CHECK:         hlfir.eoshift %{{.*}} : (!fir.box<!fir.array<?x!fir.char<1,?>>>, i32) -> !hlfir.expr<?x!fir.char<1,?>>
! CHECK-NOT:     fir.alloca !fir.char
! CHECK:         return
