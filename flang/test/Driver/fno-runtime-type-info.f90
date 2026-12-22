! Check that -fno-runtime-type-info suppresses the generation of runtime
! derived type information tables.

!RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s --check-prefix=RTTI
!RUN: %flang_fc1 -emit-hlfir -fno-runtime-type-info %s -o - \
!RUN:   | FileCheck %s --check-prefix=NORTTI \
!RUN:       --implicit-check-not=fir.global \
!RUN:       --implicit-check-not=fir.type_info \
!RUN:       --implicit-check-not=__fortran_type_info

module m
  type :: t
    integer :: n
   contains
    procedure :: tbp
    final :: fin
  end type
  type, extends(t) :: ext
    real :: x
  end type
 contains
  subroutine tbp(this)
    class(t), intent(in) :: this
  end subroutine
  subroutine fin(this)
    type(t), intent(inout) :: this
  end subroutine
end module

!RTTI-DAG: fir.global linkonce_odr @_QMmE.c.t {{.*}}_QM__fortran_type_infoTcomponent
!RTTI-DAG: fir.global linkonce_odr @_QMmE.v.t {{.*}}_QM__fortran_type_infoTbinding
!RTTI-DAG: fir.global linkonce_odr @_QMmE.s.t {{.*}}_QM__fortran_type_infoTspecialbinding
!RTTI-DAG: fir.global linkonce_odr @_QMmE.dt.t {{.*}}_QM__fortran_type_infoTderivedtype
!RTTI-DAG: fir.global linkonce_odr @_QMmE.dt.ext {{.*}}_QM__fortran_type_infoTderivedtype
!RTTI-DAG: fir.type_info @_QMmTt

!NORTTI-LABEL: func.func @_QMmPtbp(
!NORTTI-LABEL: func.func @_QMmPfin(
