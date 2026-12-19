! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck %s
! Lowering of the !DIR$ ALIGN directive on local, automatic, SAVEd, module and
! main program variables.

module align_mod
  !dir$ align(128) :: modvar
  real :: modvar(100)
  !dir$ align(16) :: small_align
  real :: small_align(100)
  !dir$ align(32) :: scalar_var
  real(8) :: scalar_var
end module

subroutine test_local()
  !dir$ align(64) :: a
  real :: a(10)
  !dir$ attributes align : 32 :: b
  real(8) :: b
  call use_real(a)
  call use_real8(b)
end subroutine
! CHECK-LABEL: func.func @_QPtest_local
! CHECK-DAG: %[[A:.*]] = fir.alloca !fir.array<10xf32> <{alignment = 64 : i64, bindc_name = "a", uniq_name = "_QFtest_localEa"}>
! CHECK-DAG: %[[B:.*]] = fir.alloca f64 <{alignment = 32 : i64, bindc_name = "b", uniq_name = "_QFtest_localEb"}>
! CHECK-DAG: hlfir.declare %[[A]]({{.*}}) {{.*}}uniq_name("_QFtest_localEa")
! CHECK-DAG: hlfir.declare %[[B]] {{.*}}uniq_name("_QFtest_localEb")

subroutine test_automatic(n)
  integer :: n
  !dir$ align(64) :: a
  real :: a(n)
  call use_real(a)
end subroutine
! CHECK-LABEL: func.func @_QPtest_automatic
! CHECK: %[[A:.*]] = fir.alloca !fir.array<?xf32>, %{{.*}} <{alignment = 64 : i64, bindc_name = "a", uniq_name = "_QFtest_automaticEa"}>
! CHECK: hlfir.declare %[[A]]({{.*}}) {{.*}}uniq_name("_QFtest_automaticEa")

! An implicitly typed variable that a specification statement declares.
subroutine test_implicit()
  !dir$ align(64) :: v, w
  dimension v(10)
  save w
  call use_real(v)
  call use_scalar(w)
end subroutine
! CHECK-LABEL: func.func @_QPtest_implicit
! CHECK: %[[V:.*]] = fir.alloca !fir.array<10xf32> <{alignment = 64 : i64, bindc_name = "v", uniq_name = "_QFtest_implicitEv"}>
! CHECK: hlfir.declare %[[V]]({{.*}}) {{.*}}uniq_name("_QFtest_implicitEv")
! CHECK: fir.address_of(@_QFtest_implicitEw)

subroutine test_save()
  !dir$ align(16) :: s
  integer, save :: s(4)
  call use_int(s)
end subroutine
! CHECK-LABEL: func.func @_QPtest_save
! CHECK: fir.address_of(@_QFtest_saveEs)
! CHECK: hlfir.declare {{.*}}uniq_name("_QFtest_saveEs")

! The copy-in buffer made for a non-contiguous section of an aligned array
! stands in for the array at the call site, so it is aligned the same way.
subroutine test_copy_in(n)
  integer :: n
  !dir$ align(64) :: a
  real :: a(100)
  interface
    subroutine f(x, m)
      integer :: m
      real :: x(m)
    end subroutine
  end interface
  call f(a(1:n:2), n / 2)
end subroutine
! CHECK-LABEL: func.func @_QPtest_copy_in
! CHECK: %[[COPY:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} alignment(64) : (!fir.box<!fir.array<?xf32>>
! CHECK: %[[ADDR:.*]] = fir.box_addr %[[COPY]]#0
! CHECK: fir.call @_QPf(%[[ADDR]],

! An ASSOCIATE name for the whole array designates the array: the copy-in
! buffer of a section of it is aligned. An association with a section of the
! array is another entity, and makes no promise.
subroutine test_copy_in_associate(n)
  integer :: n
  !dir$ align(64) :: a
  real :: a(100)
  interface
    subroutine f(x, m)
      integer :: m
      real :: x(m)
    end subroutine
  end interface
  associate (whole => a, part => a(1:50))
    call f(whole(1:n:2), n / 2)
    call f(part(1:n:2), n / 2)
  end associate
end subroutine
! CHECK-LABEL: func.func @_QPtest_copy_in_associate
! CHECK: %[[WHOLE:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} alignment(64) : (!fir.box<!fir.array<?xf32>>
! CHECK: %[[WHOLE_ADDR:.*]] = fir.box_addr %[[WHOLE]]#0
! CHECK: fir.call @_QPf(%[[WHOLE_ADDR]],
! CHECK: %[[PART:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} : (!fir.box<!fir.array<?xf32>>
! CHECK: %[[PART_ADDR:.*]] = fir.box_addr %[[PART]]#0
! CHECK: fir.call @_QPf(%[[PART_ADDR]],

! A section that ends in a substring range or in a complex part is a section
! of the aligned array too.
subroutine test_copy_in_substring(n)
  integer :: n
  !dir$ align(64) :: c
  character(8) :: c(100)
  interface
    subroutine fc(x, m)
      integer :: m
      character(4) :: x(m)
    end subroutine
  end interface
  call fc(c(1:n:2)(1:4), n / 2)
end subroutine
! CHECK-LABEL: func.func @_QPtest_copy_in_substring
! CHECK: %[[COPY:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} alignment(64) : (!fir.box<!fir.array<?x!fir.char<1,4>>>
! CHECK: %[[ADDR:.*]] = fir.box_addr %[[COPY]]#0
! CHECK: %[[CAST:.*]] = fir.convert %[[ADDR]]
! CHECK: %[[CHAR:.*]] = fir.emboxchar %[[CAST]],
! CHECK: fir.call @_QPfc(%[[CHAR]],

subroutine test_copy_in_complex_part(n)
  integer :: n
  !dir$ align(64) :: z
  complex :: z(100)
  interface
    subroutine f(x, m)
      integer :: m
      real :: x(m)
    end subroutine
  end interface
  call f(z(1:n:2)%re, n / 2)
end subroutine
! CHECK-LABEL: func.func @_QPtest_copy_in_complex_part
! CHECK: %[[COPY:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} alignment(64) : (!fir.box<!fir.array<?xf32>>
! CHECK: %[[ADDR:.*]] = fir.box_addr %[[COPY]]#0
! CHECK: fir.call @_QPf(%[[ADDR]],

! A variable in COMMON storage keeps no alignment request: its copy-in buffer
! carries none either.
subroutine test_common(n)
  integer :: n
  !dir$ align(64) :: c
  real :: c(100)
  common /blk/ c
  interface
    subroutine f(x, m)
      integer :: m
      real :: x(m)
    end subroutine
  end interface
  call f(c(1:n:2), n / 2)
end subroutine
! CHECK-LABEL: func.func @_QPtest_common
! CHECK: %[[COPY:.*]]:3 = hlfir.copy_in %{{[0-9]+}} to %{{[0-9]+}} : (!fir.box<!fir.array<?xf32>>
! CHECK-NOT: alignment
! CHECK: %[[ADDR:.*]] = fir.box_addr %[[COPY]]#0
! CHECK-NOT: alignment
! CHECK: fir.call @_QPf(%[[ADDR]],

subroutine test_use()
  use align_mod
  modvar = 1.0
  scalar_var = 2.0
end subroutine
! CHECK-LABEL: func.func @_QPtest_use
! CHECK-DAG: hlfir.declare {{.*}}uniq_name("_QMalign_modEmodvar")
! CHECK-DAG: hlfir.declare {{.*}}uniq_name("_QMalign_modEscalar_var")

! An array of the main program is lowered to a global.
program test_main
  !dir$ align(128) :: m
  real :: m(10)
  call use_real(m)
end program
! CHECK-LABEL: func.func @_QQmain
! CHECK: fir.address_of(@_QFEm)

! Globals are emitted after the functions. The 64-byte array default is a
! floor: a request above it wins, one below it does not lower it. Scalars get
! exactly what was requested.
! CHECK-DAG: fir.global @_QMalign_modEmodvar <{alignment = 128 : i64}> : !fir.array<100xf32>
! CHECK-DAG: fir.global @_QMalign_modEsmall_align <{alignment = 64 : i64}> : !fir.array<100xf32>
! CHECK-DAG: fir.global @_QMalign_modEscalar_var <{alignment = 32 : i64}> : f64
! CHECK-DAG: fir.global internal @_QFtest_implicitEw <{alignment = 64 : i64}> : f32
! CHECK-DAG: fir.global internal @_QFtest_saveEs <{alignment = 64 : i64}> : !fir.array<4xi32>
! CHECK-DAG: fir.global internal @_QFEm <{alignment = 128 : i64}> : !fir.array<10xf32>
