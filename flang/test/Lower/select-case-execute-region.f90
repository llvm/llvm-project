! Test the lowering of a structured SELECT CASE construct, which no branch
! enters or leaves, in an scf.execute_region of its own.
! RUN: bbc -pft-test -o /dev/null %s | FileCheck %s --check-prefix=PFT
! RUN: bbc -emit-hlfir %s -o - | FileCheck %s
! RUN: bbc -emit-hlfir -wrap-unstructured-constructs-in-execute-region=false %s -o - | FileCheck %s --check-prefix=NOWRAP

! The SELECT CASE construct is structured, so the DO construct around it is too.
subroutine wrapped_in_loop(n, a, tag)
  integer :: n, tag, i
  real :: a(n)
  do i = 1, n
    select case (tag + i)
    case (1)
      a(i) = 1
    case default
      a(i) = 0
    end select
  end do
end subroutine

! PFT-LABEL: Subroutine wrapped_in_loop
! PFT:         <<DoConstruct>>
! PFT:           <<CaseConstruct>>
! PFT:           <<End CaseConstruct>>
! PFT:         <<End DoConstruct>>

! CHECK-LABEL: func.func @_QPwrapped_in_loop
! CHECK:         fir.do_loop
! CHECK:           scf.execute_region {
! CHECK:             %[[SEL:.*]] = arith.addi
! CHECK:             fir.select_case %[[SEL]] : i32
! CHECK:             scf.yield
! CHECK:           }
! CHECK:         }

! Without wrapping, the SELECT CASE construct is unstructured, and so is the DO
! construct around it.
! NOWRAP-LABEL: func.func @_QPwrapped_in_loop
! NOWRAP-NOT:     fir.do_loop
! NOWRAP-NOT:     scf.execute_region
! NOWRAP:         fir.select_case
! NOWRAP:         return

! The cleanups of a CHARACTER selector are generated before the scf.yield of
! the region.
subroutine character_selector(s, n)
  character(*) :: s
  integer :: n
  select case (trim(s))
  case ('a')
    n = 1
  case default
    n = 0
  end select
end subroutine

! CHECK-LABEL: func.func @_QPcharacter_selector
! CHECK:         scf.execute_region {
! CHECK:           %[[TRIM:.*]] = hlfir.char_trim
! CHECK:           %[[ASSOC:.*]]:3 = hlfir.associate %[[TRIM]]
! CHECK:           hlfir.cmpchar
! CHECK:           hlfir.end_associate %[[ASSOC]]#1, %[[ASSOC]]#2
! CHECK-NEXT:      hlfir.destroy %[[TRIM]]
! CHECK-NEXT:      scf.yield
! CHECK:         }
! CHECK-NEXT:    return

! A branch from after the construct to the SELECT CASE statement leaves the
! construct structured. The branch targets the block before the region.
subroutine branch_from_outside(n)
  integer :: n
10 select case (n)
  case (1)
    n = 2
  case default
    n = n - 1
  end select
  if (n > 3) goto 10
end subroutine

! PFT-LABEL: Subroutine branch_from_outside
! PFT:         <<CaseConstruct>>
! PFT:           SelectCaseStmt
! PFT:         <<End CaseConstruct>>
! PFT:         ^GotoStmt!

! CHECK-LABEL: func.func @_QPbranch_from_outside
! CHECK:         cf.br ^[[SELECT:.*]]
! CHECK:       ^[[SELECT]]:
! CHECK-NEXT:    scf.execute_region {
! CHECK:           fir.select_case
! CHECK:           scf.yield
! CHECK:         }
! CHECK:         cf.cond_br %{{.*}}, ^[[GOTO:.*]], ^{{.*}}
! CHECK:       ^[[GOTO]]:
! CHECK-NEXT:    cf.br ^[[SELECT]]

! A branch from one of its blocks to the SELECT CASE statement makes the
! construct unstructured, so it is not in a region.
subroutine branch_to_select_case(n)
  integer :: n
10 select case (n)
  case (1)
    n = n + 1
    goto 10
  case default
    n = 0
  end select
end subroutine

! PFT-LABEL: Subroutine branch_to_select_case
! PFT:         <<CaseConstruct!>>

! CHECK-LABEL: func.func @_QPbranch_to_select_case
! CHECK-NOT:     scf.execute_region
! CHECK:         fir.select_case
! CHECK:         return

! A branch out of one of its blocks makes the construct unstructured too.
subroutine branch_out(n)
  integer :: n
  select case (n)
  case (1)
    goto 20
  case default
    n = 0
  end select
  n = 2
20 continue
end subroutine

! PFT-LABEL: Subroutine branch_out
! PFT:         <<CaseConstruct!>>

! CHECK-LABEL: func.func @_QPbranch_out
! CHECK-NOT:     scf.execute_region
! CHECK:         fir.select_case
! CHECK:         return
