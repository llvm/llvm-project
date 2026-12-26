!RUN: rm -rf %t && mkdir -p %t
!RUN: %flang_fc1 -fopenmp -fsyntax-only -J%t -DSTEP=1 %s
!RUN: %flang_fc1 -fopenmp -fsyntax-only -J%t -DSTEP=2 %s 2>&1 | FileCheck %s --check-prefix=MODFILE --allow-empty
!RUN: not %flang_fc1 -fopenmp -fsyntax-only -J%t -DSTEP=3 %s 2>&1 | FileCheck %s --check-prefix=COLLIDE

! Reproducers for the two problems at the MakeSymbol call in
! AddUseForOpenMPIdentifiers (flang/lib/Semantics/resolve-names.cpp).  The
! reduction symbol synthesized there for a renamed or partial import of a
! DECLARE REDUCTION
!   (a) keeps the referenced module's original directives, so the module file
!       it produces names types that are not visible under those names, and
!   (b) is created with MakeSymbol even when the only-list has already made a
!       local symbol of the same name.
!
! Both are now fixed; STEP=2 and STEP=3 guard against them regressing.  (b)
! was fixed by rejecting the name outright rather than by making the import
! work, since a USE list is plain Fortran and an OpenMP identifier declared by
! a "declare ..." directive may only be used in OpenMP contexts.
!
! The module names are deliberately unusual: flang searches the current
! directory for module files, and lit runs with the test's build directory as
! the working directory, so a common name such as "m1" is shadowed by the
! m1.mod another test in this directory leaves behind.

#if STEP == 1

module drur_defs
  type :: drur_t1
    integer :: v = 0
  end type
  type :: drur_t2
    integer :: v = 0
  end type
  !$omp declare reduction(adder : drur_t1, drur_t2 : &
  !$omp&                  omp_out%v = omp_out%v + omp_in%v)
end module

! Re-export both types under different names.  The reduction symbol
! synthesized in this module still refers to drur_defs' original type names.
module drur_renamed
  use drur_defs, only: u1 => drur_t1, u2 => drur_t2
end module

#elif STEP == 2

! (a) FIXED.  The module file written for drur_renamed used to carry
! drur_defs' original DECLARE REDUCTION verbatim, naming drur_t1/drur_t2,
! which drur_renamed does not have under those names - so it could not be read
! back at all, failing inside the .mod with "Derived type 'drur_t1' not
! found".  PutUserReduction now emits only directives whose source scope is
! the owning module, so this compiles.
!MODFILE-NOT: error:
subroutine use_renamed
  use drur_renamed
end subroutine

#elif STEP == 3

! (b) FIXED.  Naming the reduction in the only-list used to collide with the
! local symbol the only-list had already created, reporting "'adder' is
! already declared in this scoping unit" at a location inside the module file.
! It is now rejected directly, at the offending name in this source.
!COLLIDE: {{.*}}declare-reduction-use-rename.F90:{{.*}} error: 'adder' cannot be specified in a USE statement
subroutine use_only
  use drur_defs, only: adder, drur_t1, u2 => drur_t2
end subroutine

#endif
