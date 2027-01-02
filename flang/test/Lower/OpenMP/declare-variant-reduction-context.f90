! Calls in the combiner and initializer of a DECLARE REDUCTION are resolved in
! the construct context of the directive.

! RUN: rm -rf %t && split-file %s %t && cd %t
! RUN: %flang_fc1 -fsyntax-only -fopenmp -fopenmp-version=60 defs.f90
! RUN: %flang_fc1 -emit-hlfir -fopenmp -fopenmp-version=60 use.f90 -o - | \
! RUN:   FileCheck use.f90

!--- defs.f90
module red_defs
  !$omp declare reduction(myadd: integer: omp_out = omp_out + omp_in) &
  !$omp& initializer(omp_priv = init_val())
contains
  pure integer function init_val()
    init_val = 0
  end function

  pure integer function par_init_val()
    par_init_val = 7
  end function
end module

!--- use.f90
! The imported reduction is declared outside any construct. It is materialized
! at its first use, here inside PARALLEL, but that PARALLEL is not in its
! context. A reduction declared in a BLOCK inside PARALLEL is resolved in
! PARALLEL.
! CHECK-LABEL: omp.declare_reduction @_QQMred_useFblock_reductionB1blkadd_i32
! CHECK: fir.call @_QMred_defsPpar_init_val()
! CHECK-LABEL: omp.declare_reduction @_QQMred_defsmyadd_i32
! CHECK: fir.call @_QMred_defsPinit_val()
! CHECK-LABEL: func.func @_QMred_usePimported_reduction(
! CHECK: omp.parallel
! CHECK: omp.wsloop
! CHECK-SAME: reduction(@_QQMred_defsmyadd_i32
module red_use
  use red_defs
  !$omp declare variant(init_val: par_init_val) match(construct={parallel})
contains
  subroutine imported_reduction(n, total)
    integer :: n, total, i
    !$omp parallel
    !$omp do reduction(myadd: total)
    do i = 1, n
      total = total + i
    end do
    !$omp end parallel
  end subroutine

  subroutine block_reduction(n, total)
    integer :: n, total, i
    !$omp parallel
    block
      !$omp declare reduction(blkadd: integer: omp_out = omp_out + omp_in) &
      !$omp& initializer(omp_priv = init_val())
      !$omp do reduction(blkadd: total)
      do i = 1, n
        total = total + i
      end do
    end block
    !$omp end parallel
  end subroutine
end module
