! With -fbuilding-intrinsic-modules, no global is emitted for
! NUMERIC_STORAGE_SIZE since its value depends on the options in effect where
! the module is used.
! REQUIRES: module-independent

! RUN: rm -rf %t && mkdir -p %t
! RUN: %flang_fc1 -emit-hlfir -fbuilding-intrinsic-modules -module-dir %t %s -o - | FileCheck %s --implicit-check-not=numeric_storage_size

! CHECK: fir.global linkonce_odr @_QMnss_modECiss constant : i32

module nss_mod
  intrinsic :: __builtin_numeric_storage_size
  integer, parameter :: numeric_storage_size = __builtin_numeric_storage_size()
  integer, parameter :: iss = storage_size(1)
end module
