! Test that a simplified CHARACTER EOSHIFT whose default BOUNDARY may be
! needed uses a blank-filled boundary of length LEN(ARRAY). The boundary is a
! stack buffer, so EOSHIFT is left to the runtime when the length is not
! constant.
! RUN: bbc -emit-hlfir -o - %s | fir-opt --simplify-hlfir-intrinsics | FileCheck %s

subroutine eoshift_index(a, r)
  character(10), intent(in) :: a(:)
  integer, intent(out) :: r(:)
  r = index(eoshift(a, 1), " ")
end subroutine
! CHECK-LABEL: func.func @_QPeoshift_index(
! CHECK-DAG:     %[[C9:.*]] = arith.constant 9 : index
! CHECK-DAG:     %[[SPACE_CODE:.*]] = arith.constant 32 : i8
! CHECK-DAG:     %[[C0:.*]] = arith.constant 0 : index
! CHECK-DAG:     %[[C1:.*]] = arith.constant 1 : index
! CHECK-DAG:     %[[C10:.*]] = arith.constant 10 : index
! CHECK-NOT:     hlfir.eoshift
! CHECK:         %[[BLANK:.*]] = fir.alloca !fir.char<1,10> <{bindc_name = ".chrtmp"}>
! CHECK:         %[[UNDEF:.*]] = fir.undefined !fir.char<1>
! CHECK:         %[[SPACE:.*]] = fir.insert_value %[[UNDEF]], %[[SPACE_CODE]], [0 : index] : (!fir.char<1>, i8) -> !fir.char<1>
! CHECK:         fir.do_loop %[[I:.*]] = %[[C0]] to %[[C9]] step %[[C1]] {
! CHECK:           %[[CHARS:.*]] = fir.convert %[[BLANK]] : (!fir.ref<!fir.char<1,10>>) -> !fir.ref<!fir.array<10x!fir.char<1>>>
! CHECK:           %[[ADDR:.*]] = fir.coordinate_of %[[CHARS]], %[[I]] : (!fir.ref<!fir.array<10x!fir.char<1>>>, index) -> !fir.ref<!fir.char<1>>
! CHECK:           fir.store %[[SPACE]] to %[[ADDR]] : !fir.ref<!fir.char<1>>
! CHECK:         }
! CHECK:         %[[BOUNDARY:.*]] = fir.emboxchar %[[BLANK]], %[[C10]] : (!fir.ref<!fir.char<1,10>>, index) -> !fir.boxchar<1>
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
