! Test the storage allocated for rank-2 array sections in private, firstprivate
! and reduction recipes, and the views used by the copy and combiner regions.

! RUN: bbc -fopenacc -emit-hlfir %s -o - | FileCheck %s

! A non-contiguous section: the combiner must access both sides through
! descriptors.
! CHECK-LABEL: acc.reduction.recipe @reduction_add_section_lb1.ub2xlb1.ub2_ref_4x3xi32 : !fir.ref<!fir.array<4x3xi32>> reduction_operator <add> init {
! CHECK:         %[[ALLOC:.*]] = fir.alloca !fir.array<4x2xi32> <{bindc_name = "acc.reduction.init"}>
! CHECK:         fir.convert %[[ALLOC]] : (!fir.ref<!fir.array<4x2xi32>>) -> !fir.ref<!fir.array<4x3xi32>>
! CHECK:       } combiner {
! CHECK:       ^bb0(%[[DST:.*]]: !fir.ref<!fir.array<4x3xi32>>, %[[SRC:.*]]: !fir.ref<!fir.array<4x3xi32>>):
! CHECK:         %[[SRC_SEC:.*]] = hlfir.designate %[[SRC]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.box<!fir.array<2x2xi32>>
! CHECK:         %[[DST_SEC:.*]] = hlfir.designate %[[DST]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.box<!fir.array<2x2xi32>>
! CHECK:         %[[SRC_ELT:.*]] = hlfir.designate %[[SRC_SEC]] (%{{.*}}, %{{.*}})  : (!fir.box<!fir.array<2x2xi32>>, index, index) -> !fir.ref<i32>
! CHECK:         %[[DST_ELT:.*]] = hlfir.designate %[[DST_SEC]] (%{{.*}}, %{{.*}})  : (!fir.box<!fir.array<2x2xi32>>, index, index) -> !fir.ref<i32>
! CHECK:         acc.reduction_combine %[[SRC_ELT]] into %[[DST_ELT]] <add> : !fir.ref<i32>

! A contiguous section: the copy keeps using contiguous references.
! CHECK-LABEL: acc.firstprivate.recipe @firstprivatization_section_lb0.ub3xlb1.ub2_ref_4x3xi32 : !fir.ref<!fir.array<4x3xi32>> init {
! CHECK:         %[[ALLOC:.*]] = fir.alloca !fir.array<4x2xi32> <{bindc_name = "acc.private.init"}>
! CHECK:         fir.convert %[[ALLOC]] : (!fir.ref<!fir.array<4x2xi32>>) -> !fir.ref<!fir.array<4x3xi32>>
! CHECK:       } copy {
! CHECK:       ^bb0(%[[SRC:.*]]: !fir.ref<!fir.array<4x3xi32>>, %[[DST:.*]]: !fir.ref<!fir.array<4x3xi32>>):
! CHECK:         %[[SRC_SEC:.*]] = hlfir.designate %[[SRC]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.ref<!fir.array<4x2xi32>>
! CHECK:         %[[DST_SEC:.*]] = hlfir.designate %[[DST]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.ref<!fir.array<4x2xi32>>
! CHECK:         hlfir.assign %[[SRC_SEC]] to %[[DST_SEC]] temporary_lhs : !fir.ref<!fir.array<4x2xi32>>, !fir.ref<!fir.array<4x2xi32>>

! A non-contiguous section: the leading dimension of the storage keeps the
! whole extent, and the copy accesses both sides through descriptors.
! CHECK-LABEL: acc.firstprivate.recipe @firstprivatization_section_lb1.ub2xlb1.ub2_ref_4x3xi32 : !fir.ref<!fir.array<4x3xi32>> init {
! CHECK:         %[[ALLOC:.*]] = fir.alloca !fir.array<4x2xi32> <{bindc_name = "acc.private.init"}>
! CHECK-NOT:     hlfir.designate
! CHECK:         fir.convert %[[ALLOC]] : (!fir.ref<!fir.array<4x2xi32>>) -> !fir.ref<!fir.array<4x3xi32>>
! CHECK:       } copy {
! CHECK:       ^bb0(%[[SRC:.*]]: !fir.ref<!fir.array<4x3xi32>>, %[[DST:.*]]: !fir.ref<!fir.array<4x3xi32>>):
! CHECK:         %[[SRC_SEC:.*]] = hlfir.designate %[[SRC]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.box<!fir.array<2x2xi32>>
! CHECK:         %[[DST_SEC:.*]] = hlfir.designate %[[DST]] ({{.*}}) shape %{{.*}} : (!fir.ref<!fir.array<4x3xi32>>, index, index, index, index, index, index, !fir.shape<2>) -> !fir.box<!fir.array<2x2xi32>>
! CHECK:         hlfir.assign %[[SRC_SEC]] to %[[DST_SEC]] temporary_lhs : !fir.box<!fir.array<2x2xi32>>, !fir.box<!fir.array<2x2xi32>>

! A section of an allocatable: the leading extent comes from the descriptor.
! CHECK-LABEL: acc.private.recipe @"privatization_section_?x?_ref_box_heap_UxUxi32" : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xi32>>>> init {
! CHECK:       ^bb0(%[[REF:.*]]: !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xi32>>>>, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %{{.*}}: index):
! CHECK:         %[[BOX:.*]] = fir.load %[[REF]] : !fir.ref<!fir.box<!fir.heap<!fir.array<?x?xi32>>>>
! CHECK:         arith.select
! CHECK:         %[[EXT1:.*]] = arith.select
! CHECK:         %[[DIMS0:.*]]:3 = fir.box_dims %[[BOX]], %{{.*}} : (!fir.box<!fir.heap<!fir.array<?x?xi32>>>, index) -> (index, index, index)
! CHECK:         fir.allocmem !fir.array<?x?xi32>, %[[DIMS0]]#1, %[[EXT1]] <{bindc_name = "acc.private.init"

! The last dimension of the section has extent 1, so the first dimension is the
! last non-unit dimension and is not inflated.
! CHECK-LABEL: acc.private.recipe @privatization_section_lb2.ub3xlb4.ub4_ref_100x100xi32 : !fir.ref<!fir.array<100x100xi32>> init {
! CHECK:         %[[ALLOC:.*]] = fir.alloca !fir.array<2x1xi32> <{bindc_name = "acc.private.init"}>
! CHECK:         fir.convert %[[ALLOC]] : (!fir.ref<!fir.array<2x1xi32>>) -> !fir.ref<!fir.array<100x100xi32>>

! CHECK-LABEL: acc.private.recipe @privatization_section_lb9.ub99xlb2.ub7_ref_100x10xi32 : !fir.ref<!fir.array<100x10xi32>> init {
! CHECK:         %[[ALLOC:.*]] = fir.alloca !fir.array<100x6xi32> <{bindc_name = "acc.private.init"}>
! CHECK:         fir.convert %[[ALLOC]] : (!fir.ref<!fir.array<100x6xi32>>) -> !fir.ref<!fir.array<100x10xi32>>

subroutine private_section_2d(a)
  integer :: a(100, 10)
  !$acc parallel loop private(a(10:100, 3:8))
  do i = 1, 10
    a(10, 3) = i
  end do
end subroutine

subroutine private_section_unit_last_dim(a)
  integer :: a(100, 100)
  !$acc parallel loop private(a(3:4, 5:5))
  do i = 1, 10
    a(3, 5) = i
  end do
end subroutine

subroutine private_section_2d_allocatable(a)
  integer, allocatable :: a(:, :)
  !$acc parallel loop private(a(10:100, 3:8))
  do i = 1, 10
    a(10, 3) = i
  end do
end subroutine

subroutine firstprivate_noncontiguous_section(a)
  integer :: a(4, 3)
  !$acc parallel loop firstprivate(a(2:3, 2:3))
  do i = 1, 10
    a(2, 2) = a(3, 3) + i
  end do
end subroutine

subroutine firstprivate_contiguous_section(a)
  integer :: a(4, 3)
  !$acc parallel loop firstprivate(a(1:4, 2:3))
  do i = 1, 10
    a(2, 2) = a(3, 3) + i
  end do
end subroutine

subroutine reduction_noncontiguous_section(a)
  integer :: a(4, 3)
  !$acc parallel loop reduction(+:a(2:3, 2:3))
  do i = 1, 10
    a(2, 2) = a(2, 2) + i
  end do
end subroutine
