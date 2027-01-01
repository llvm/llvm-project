! RUN: rm -rf %t && mkdir -p %t
! RUN: %flang_fc1 -fsyntax-only -cpp -DMODULE -module-dir %t %s
! RUN: %flang_fc1 -emit-hlfir -cpp -module-dir %t -o - %s | FileCheck %s
! The alignment of a module variable is recorded in the module file, so the
! declaration of the variable in another compilation that uses the module
! carries the same alignment as its definition.

#ifdef MODULE
module align_use_mod
  !dir$ align(128) :: modvar
  real :: modvar(100)
  !dir$ align(32) :: scalar_var
  real(8) :: scalar_var
end module
#else
subroutine test_use()
  use align_use_mod
  modvar = 1.0
  scalar_var = 2.0
end subroutine
! CHECK-LABEL: func.func @_QPtest_use
! CHECK-DAG: fir.address_of(@_QMalign_use_modEmodvar)
! CHECK-DAG: fir.address_of(@_QMalign_use_modEscalar_var)
! CHECK-DAG: fir.global @_QMalign_use_modEmodvar <{alignment = 128 : i64}> : !fir.array<100xf32>
! CHECK-DAG: fir.global @_QMalign_use_modEscalar_var <{alignment = 32 : i64}> : f64
#endif
