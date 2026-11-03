! REQUIRES: x86-registered-target
! RUN: %flang_fc1 -triple x86_64-pc-windows-msvc -emit-hlfir -o - %s | FileCheck %s
! RUN: not %flang_fc1 -triple x86_64-pc-windows-msvc -cpp -DTOO_BIG -emit-hlfir -o - %s 2>&1 | FileCheck %s --check-prefix=ERROR
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -cpp -DTOO_BIG -emit-hlfir -o - %s | FileCheck %s --check-prefix=ELF
! A COFF object file cannot express a section alignment above 8192 bytes: that
! value is accepted on a global, a larger one is an error on a COFF target and
! fine elsewhere.

module coff_ok
  !dir$ align(8192) :: ok
  real :: ok(100)
end module
! CHECK: fir.global @_QMcoff_okEok <{alignment = 8192 : i64}>

#ifdef TOO_BIG
module coff_bad
  !dir$ align(16384) :: bad
  real :: bad(100)
end module
! ERROR: error: {{.*}}: !DIR$ ALIGN(16384) on 'bad' exceeds the largest alignment a COFF object file can express (8192)
! ELF: fir.global @_QMcoff_badEbad <{alignment = 16384 : i64}>
#endif
