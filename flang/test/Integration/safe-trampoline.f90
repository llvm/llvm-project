!===----------------------------------------------------------------------===!
! This directory can be used to add Integration tests involving multiple
! stages of the compiler (for eg. from Fortran to LLVM IR). It should not
! contain executable tests. We should only add tests here sparingly and only
! if there is no other way to test. Repeat this message in each test that is
! added to this directory and sub-directories.
!===----------------------------------------------------------------------===!

! RUN: %flang_fc1 -fsafe-trampoline -emit-llvm -o - %s | FileCheck %s
!
! Test that -fsafe-trampoline generates calls to the runtime
! trampoline pool instead of stack-based trampolines.
!
! Test cases cover trampolines at the top-level block, used inside an IF block,
! and used inside a DO loop.

! Test 5 (issue #223705): module-level procedure pointer initialized to null()
! emits fir.emboxproc inside a fir.global, which must be lowered without error.
! CHECK: @_QMproc_ptr_modEcurrent_callback = global ptr null

! CHECK-LABEL: define {{.*}}@host_
! CHECK: call {{.*}}@_FortranATrampolineInit
! CHECK: call {{.*}}@_FortranATrampolineAdjust
! CHECK: call {{.*}}@_FortranATrampolineFree

! CHECK-LABEL: define {{.*}}@host_in_if_
! CHECK: call {{.*}}@_FortranATrampolineInit
! CHECK: call {{.*}}@_FortranATrampolineAdjust
! CHECK: call {{.*}}@_FortranATrampolineFree

! CHECK-LABEL: define {{.*}}@host_in_do_loop_
! CHECK: call {{.*}}@_FortranATrampolineInit
! CHECK: call {{.*}}@_FortranATrampolineAdjust
! CHECK: call {{.*}}@_FortranATrampolineFree

! CHECK-LABEL: define {{.*}}@host_branch_
! CHECK: call {{.*}}@_FortranATrampolineInit
! CHECK: call {{.*}}@_FortranATrampolineAdjust
! CHECK: call {{.*}}@_FortranATrampolineFree

! Test 5 (issue #223705):
! CHECK-LABEL: define {{.*}}@_QMproc_ptr_modPset_callback
! CHECK: store ptr %{{.*}}, ptr @_QMproc_ptr_modEcurrent_callback

module other
  abstract interface
     function callback()
       integer :: callback
     end function callback
  end interface
  contains
  subroutine foo(fptr)
    procedure(callback), pointer :: fptr
    print *, fptr()
  end subroutine foo
  subroutine bar(fproc)
    procedure(callback) :: fproc
    print *, fproc()
  end subroutine bar
end module other

! Test 1: trampoline at top-level block (baseline).
subroutine host(local)
  use other
  integer :: local
  procedure(callback), pointer :: fptr
  fptr => callee
  call foo(fptr)
  return

  contains

  function callee()
    integer :: callee
    callee = local
  end function callee
end subroutine host

! Test 2: trampoline used inside an IF block.
subroutine host_in_if(local, flag)
  use other
  integer :: local
  logical :: flag
  procedure(callback), pointer :: fptr
  fptr => callee
  if (flag) then
    call foo(fptr)
  end if
  return

  contains

  function callee()
    integer :: callee
    callee = local
  end function callee
end subroutine host_in_if

! Test 3: trampoline used inside a DO loop.
subroutine host_in_do_loop(local, n)
  use other
  integer :: local
  integer :: n
  integer :: i
  procedure(callback), pointer :: fptr
  fptr => callee
  do i = 1, n
    call foo(fptr)
  end do
  return

  contains

  function callee()
    integer :: callee
    callee = local + i
  end function callee
end subroutine host_in_do_loop

! Test 4: emboxproc generated inside a branch (internal procedure passed
! directly as actual argument inside an IF block).
subroutine host_branch(local, flag)
  use other
  integer :: local
  logical :: flag
  if (flag) call bar(callee)
  return

  contains

  function callee()
    integer :: callee
    callee = local
  end function callee
end subroutine host_branch

module proc_ptr_mod
  implicit none
  abstract interface
    subroutine proc_cb()
    end subroutine proc_cb
  end interface
  procedure(proc_cb), pointer :: current_callback => null()
contains
  subroutine set_callback(new_callback)
    procedure(proc_cb) :: new_callback
    current_callback => new_callback
  end subroutine set_callback
end module proc_ptr_mod

! Test 6 (issue #252156): a module procedure assigned to a procedure pointer
! component of a local derived type in the main program. Under
! -fsafe-trampoline the emboxproc must be rewritten, not reach codegen.
module ptr_comp_mod
  implicit none
  type :: t
    procedure(f), pointer, nopass :: p => null()
  end type
contains
  real function f(x)
    real, intent(in) :: x
    f = 2.0 * x
  end function f
end module ptr_comp_mod

program main
  use ptr_comp_mod, only: t, f
  implicit none
  type(t) :: s
  call host(10)
  call host_in_if(20, .true.)
  call host_in_do_loop(30, 3)
  call host_branch(40, .true.)
  s%p => f
  print *, s%p(2.0)
end program main

! CHECK-LABEL: define void @_QQmain()
! CHECK: store ptr @_QMptr_comp_modPf
