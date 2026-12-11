! REQUIRES: x86-registered-target
! RUN: %flang_fc1 -triple x86_64-pc-windows-msvc -emit-hlfir -o - %s | FileCheck %s
! RUN: not %flang_fc1 -triple x86_64-pc-windows-msvc -cpp -DTOO_BIG -emit-hlfir -o - %s 2>&1 | FileCheck %s --check-prefix=ERROR --implicit-check-not="LLVM ERROR"
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -cpp -DTOO_BIG -emit-hlfir -o - %s | FileCheck %s --check-prefix=ELF
! A COFF object file cannot express a section alignment above 8192 bytes: that
! value is accepted on a variable lowered to a global, a larger one is an
! error on a COFF target and fine elsewhere. The limit is on sections, so it
! does not concern a stack variable.

module coff_ok
  !dir$ align(8192) :: ok
  real :: ok(100)
end module
! CHECK-DAG: fir.global @_QMcoff_okEok <{alignment = 8192 : i64}>

subroutine coff_stack()
  !dir$ align(16384) :: on_stack
  real :: on_stack(100)
  call use_real(on_stack)
end subroutine
! CHECK-DAG: fir.alloca !fir.array<100xf32> <{alignment = 16384 : i64, bindc_name = "on_stack"

#ifdef TOO_BIG
! Every offending variable is reported.
module coff_bad
  !dir$ align(16384) :: bad
  real :: bad(100)
  !dir$ align(32768) :: worse
  real :: worse(100)
end module
subroutine coff_saved()
  !dir$ align(16384) :: kept
  real, save :: kept(100)
  call use_real(kept)
end subroutine
! ERROR-DAG: error: !DIR$ ALIGN(16384) on 'bad' exceeds the largest alignment a COFF object file can express (8192)
! ERROR-DAG: error: !DIR$ ALIGN(32768) on 'worse' exceeds the largest alignment a COFF object file can express (8192)
! ERROR-DAG: error: !DIR$ ALIGN(16384) on 'kept' exceeds the largest alignment a COFF object file can express (8192)
! ELF-DAG: fir.global @_QMcoff_badEbad <{alignment = 16384 : i64}>
! ELF-DAG: fir.global @_QMcoff_badEworse <{alignment = 32768 : i64}>
! ELF-DAG: fir.global internal @_QFcoff_savedEkept <{alignment = 16384 : i64}>
#endif
