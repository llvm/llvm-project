! RUN: %flang_fc1 -emit-llvm -o - %s | FileCheck %s

! CHECK-LABEL: vector_always
subroutine vector_always
  integer :: a(10)
  !dir$ vector always
  ! CHECK:   br i1 {{.*}}, label {{.*}}, label {{.*}}
  ! CHECK-NOT: !llvm.loop
  ! CHECK:   br label {{.*}}, !llvm.loop ![[ANNOTATION:.*]]
  do i=1,10
     a(i)=i
  end do
end subroutine vector_always

! CHECK-LABEL: no_vector
subroutine no_vector
  integer :: a(10)
  !dir$ novector
  ! CHECK:   br i1 {{.*}}, label {{.*}}, label {{.*}}
  ! CHECK-NOT: !llvm.loop
  ! CHECK:   br label {{.*}}, !llvm.loop ![[ANNOTATION2:.*]]
  do i=1,10
     a(i)=i
  end do
end subroutine no_vector

! CHECK-LABEL: simd
subroutine simd
  integer :: a(10)
  !dir$ simd
  ! CHECK:   br i1 {{.*}}, label {{.*}}, label {{.*}}
  ! CHECK-NOT: !llvm.loop
  ! CHECK:   br label {{.*}}, !llvm.loop ![[ANNOTATION]]
  do i=1,10
     a(i)=i
  end do
end subroutine simd

! CHECK-LABEL: vector_length
subroutine vector_length
  integer :: a(10)
  !dir$ vector vectorlength(4,fixed)
  ! CHECK:   br i1 {{.*}}, label {{.*}}, label {{.*}}
  ! CHECK-NOT: !llvm.loop
  ! CHECK:   br label {{.*}}, !llvm.loop ![[ANNOTATION4:.*]]
  do i=1,10
     a(i)=i
  end do
end subroutine vector_length

! CHECK: ![[ANNOTATION]] = distinct !{![[ANNOTATION]], ![[VECTORIZE:.*]], ![[FP_UNSAFE:[0-9]+]]}
! CHECK: ![[VECTORIZE]] = !{!"llvm.loop.vectorize.enable"}
! CHECK: ![[FP_UNSAFE]] = !{!"llvm.loop.vectorize.fp_unsafe.enable"}
! CHECK: ![[ANNOTATION2]] = distinct !{![[ANNOTATION2]], ![[VECTORIZE2:.*]]}
! CHECK: ![[VECTORIZE2]] = !{!"llvm.loop.vectorize.disable"}
! CHECK: ![[ANNOTATION4]] = distinct !{![[ANNOTATION4]], ![[VECTORIZE]], ![[SCALABLE:[0-9]+]], ![[WIDTH:[0-9]+]], ![[FP_UNSAFE]]}
! CHECK: ![[SCALABLE]] = !{!"llvm.loop.vectorize.scalable.disable"}
! CHECK: ![[WIDTH]] = !{!"llvm.loop.vectorize.width", i32 4}
