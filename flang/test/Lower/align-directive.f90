! RUN: bbc -emit-hlfir -o - %s | FileCheck %s
! Lowering of the !DIR$ ALIGN directive on local, automatic, SAVEd and module
! variables.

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

! Copies that stand in for an aligned variable at a call site: the copy-in
! buffer of a non-contiguous section, and the copy made for a parenthesized
! whole variable. An expression temporary is not aligned.
subroutine test_call(n)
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
  call f((a), 100)
  call f(a + 1.0, 100)
end subroutine
! CHECK-LABEL: func.func @_QPtest_call
! CHECK: hlfir.copy_in %{{.*}} to %{{.*}} alignment(64) : (!fir.box<!fir.array<?xf32>>
! CHECK: fir.call @_QPf(
! CHECK: %[[COPY:.*]] = fir.allocmem !fir.array<100xf32> <{alignment = 64 : i64, bindc_name = ".tmp.aligned_copy"
! CHECK: %[[COPY_DECL:.*]] = fir.declare %[[COPY]]({{.*}}) uniq_name(".tmp.aligned_copy")
! CHECK: hlfir.assign %{{.*}} to %[[COPY_DECL]] : !hlfir.expr<100xf32>, !fir.heap<!fir.array<100xf32>>
! CHECK: fir.call @_QPf(
! CHECK: hlfir.end_associate %[[COPY_DECL]], %true
! CHECK: hlfir.elemental
! CHECK: hlfir.associate %{{.*}}({{.*}}) {adapt.valuebyref} : (!hlfir.expr<100xf32>
! CHECK: fir.call @_QPf(
! CHECK-NOT: .tmp.aligned_copy

! A VALUE dummy argument receives a copy of the actual argument: the copy of
! an aligned array, or of a section of it, is aligned the same way.
subroutine test_value()
  !dir$ align(64) :: a
  real :: a(100)
  interface
    subroutine g(x)
      real, value :: x(100)
    end subroutine
    subroutine h(x)
      real, value :: x(50)
    end subroutine
  end interface
  call g(a)
  call h(a(1:100:2))
end subroutine
! CHECK-LABEL: func.func @_QPtest_value
! CHECK: %[[WHOLE:.*]] = fir.allocmem !fir.array<100xf32> <{alignment = 64 : i64, bindc_name = ".tmp.aligned_copy"
! CHECK: %[[WHOLE_DECL:.*]] = fir.declare %[[WHOLE]]({{.*}}) uniq_name(".tmp.aligned_copy")
! CHECK: hlfir.assign %{{.*}} to %[[WHOLE_DECL]] : !fir.ref<!fir.array<100xf32>>, !fir.heap<!fir.array<100xf32>>
! CHECK: fir.call @_QPg(
! CHECK: hlfir.end_associate %[[WHOLE_DECL]], %true
! CHECK: %[[SECTION:.*]] = fir.allocmem !fir.array<50xf32> <{alignment = 64 : i64, bindc_name = ".tmp.aligned_copy"
! CHECK: %[[SECTION_DECL:.*]] = fir.declare %[[SECTION]]({{.*}}) uniq_name(".tmp.aligned_copy")
! CHECK: hlfir.assign %{{.*}} to %[[SECTION_DECL]] : !fir.box<!fir.array<50xf32>>, !fir.heap<!fir.array<50xf32>>
! CHECK: fir.call @_QPh(
! CHECK: hlfir.end_associate %[[SECTION_DECL]], %true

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
! CHECK: hlfir.copy_in %{{.*}} to %{{.*}} : (!fir.box<!fir.array<?xf32>>
! CHECK-NOT: alignment
! CHECK: fir.call @_QPf(

subroutine test_use()
  use align_mod
  modvar = 1.0
  scalar_var = 2.0
end subroutine
! CHECK-LABEL: func.func @_QPtest_use
! CHECK-DAG: hlfir.declare {{.*}}uniq_name("_QMalign_modEmodvar")
! CHECK-DAG: hlfir.declare {{.*}}uniq_name("_QMalign_modEscalar_var")

! Globals are emitted after the functions. The 64-byte array default is a
! floor: a request above it wins, one below it does not lower it. Scalars get
! exactly what was requested.
! CHECK-DAG: fir.global @_QMalign_modEmodvar <{alignment = 128 : i64}> : !fir.array<100xf32>
! CHECK-DAG: fir.global @_QMalign_modEsmall_align <{alignment = 64 : i64}> : !fir.array<100xf32>
! CHECK-DAG: fir.global @_QMalign_modEscalar_var <{alignment = 32 : i64}> : f64
! CHECK-DAG: fir.global internal @_QFtest_implicitEw <{alignment = 64 : i64}> : f32
! CHECK-DAG: fir.global internal @_QFtest_saveEs <{alignment = 64 : i64}> : !fir.array<4xi32>
