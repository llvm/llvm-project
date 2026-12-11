! RUN: %flang_fc1 -fdebug-dump-symbols %s | FileCheck %s
! A zero-size component is aligned like any other component, so that the
! derived type size and the offsets of the following components (as recorded
! in the runtime type info) agree with the layout of the lowered record type.
module m_zero_comp_offset
  type t
    character(1) :: c
    real(8) :: r0(0)
    character(1) :: d
  end type
end module
! CHECK: .c.t, {{.*}}component(name=.n.d,{{[^)]*}}offset=8_8,
! CHECK-SAME: {{.*}}component(name=.n.r0,{{[^)]*}}offset=8_8,
! CHECK: .dt.t, {{.*}}sizeinbytes=16_8,
! CHECK: DerivedType scope: t size=16 alignment=8
! CHECK-NEXT: c size=1 offset=0:
! CHECK-NEXT: d size=1 offset=8:
