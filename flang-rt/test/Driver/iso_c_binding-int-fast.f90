! The kinds of C_INT_FAST16_T and C_INT_FAST32_T must match the size of the
! companion C processor's int_fast16_t and int_fast32_t.

! UNSUPPORTED: offload-cuda

! RUN: split-file %s %t
! RUN: %clang %isysroot -c %t/cfile.c -o %t/cfile.o
! RUN: %flang %isysroot -L"%libdir" %t/ffile.f90 %t/cfile.o -o %t/int-fast
! RUN: %t/int-fast | FileCheck %s

! CHECK: fast16: PASS
! CHECK: fast32: PASS
! CHECK: ufast16: PASS
! CHECK: ufast32: PASS

!--- ffile.f90
program int_fast
  use iso_c_binding
  implicit none
  interface
    integer(c_size_t) function sizeof_int_fast16() bind(c)
      import :: c_size_t
    end function
    integer(c_size_t) function sizeof_int_fast32() bind(c)
      import :: c_size_t
    end function
  end interface

  call check("fast16", c_int_fast16_t, sizeof_int_fast16())
  call check("fast32", c_int_fast32_t, sizeof_int_fast32())
  call check("ufast16", c_uint_fast16_t, sizeof_int_fast16())
  call check("ufast32", c_uint_fast32_t, sizeof_int_fast32())

contains
  subroutine check(name, kind, csize)
    character(*), intent(in) :: name
    integer, intent(in) :: kind
    integer(c_size_t), intent(in) :: csize
    if (kind == csize) then
      print '(A,": PASS")', name
    else
      print '(A,": FAIL kind=",I0," sizeof=",I0)', name, kind, csize
    end if
  end subroutine
end program

!--- cfile.c
#include <stddef.h>
#include <stdint.h>

size_t sizeof_int_fast16(void) { return sizeof(int_fast16_t); }
size_t sizeof_int_fast32(void) { return sizeof(int_fast32_t); }
