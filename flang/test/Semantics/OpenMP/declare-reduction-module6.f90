!RUN: %flang_fc1 -fdebug-dump-symbols -fopenmp -fopenmp-version=60 %s 2>&1 | FileCheck %s

!Check that the renamed type 'q' is properly instantiated in the main
!program scope.

!CHECK: MainProgram scope
!CHECK: myred: UserReductionDetails TYPE(q(k=4_4))
!CHECK: q: Use from pt in pdt_m
!CHECK: DerivedType scope: size=4 alignment=4 instantiation of q(k=4_4)
!CHECK:   k: TypeParam type:INTEGER(4) Kind init:4_4
!CHECK:   v size=4 offset=0: ObjectEntity type: INTEGER(4) init:0_4

module pdt_m
  type :: pt(k)
    integer, kind :: k
    integer(k) :: v = 0
  end type
  !$omp declare reduction(myred : pt(4) : omp_out%v = omp_out%v + omp_in%v) &
  !$omp   initializer(omp_priv = pt(4)(0))
end module
program p
  use pdt_m, q => pt
  type(q(4)) :: a
  a%v = 7
  print *, a%v
end program
