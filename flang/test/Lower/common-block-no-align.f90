! RUN: %flang_fc1 -emit-hlfir -o - %s | FileCheck --check-prefix=ALIGN %s
! RUN: %flang_fc1 -fno-align-commons -emit-hlfir -o - %s | FileCheck --check-prefix=NOALIGN %s

! Test the type of initialized COMMON blocks. By default the members are padded
! and the padding is an explicit i8 array in the tuple. With -fno-align-commons
! the members are not padded. LLVM would add padding for alignment between the
! members of a tuple, so the global is a packed record instead. A BIND(C)
! COMMON block is padded in both modes.

! ALIGN-DAG: fir.global @blk_ <{alignment = 8 : i64}> : tuple<f32, !fir.array<4xi8>, f64>
! NOALIGN-DAG: fir.global @blk_ <{alignment = 8 : i64}> : !fir.type<_QBTblk_<{m0:f32,m1:f64}>>

! An uninitialized member between two initialized ones is a gap filled by i8s.
! ALIGN-DAG: fir.global @gap_ <{alignment = 4 : i64}> : tuple<i32, !fir.array<4xi8>, i32>
! NOALIGN-DAG: fir.global @gap_ <{alignment = 4 : i64}> : !fir.type<_QBTgap_<{m0:i32,m1:!fir.array<4xi8>,m2:i32}>>

! ALIGN-DAG: fir.global @cb <{alignment = 8 : i64}> : tuple<!fir.char<1>, !fir.array<7xi8>, f64>
! NOALIGN-DAG: fir.global @cb <{alignment = 8 : i64}> : tuple<!fir.char<1>, !fir.array<7xi8>, f64>

block data bd1
  real :: x = 1.0
  double precision :: y = 2.0d0
  common /blk/ x, y
end block data

block data bd2
  integer :: a = 1, b, c = 3
  common /gap/ a, b, c
end block data

block data bd3
  use iso_c_binding
  character(kind=c_char) :: c1 = 'a'
  real(c_double) :: d1 = 42.0d0
  common /cb/ c1, d1
  bind(c, name="cb") :: /cb/
end block data
