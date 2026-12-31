! RUN: %python %S/test_errors.py %s %flang_fc1

! An accessible entity in the referenced module is associated with one or more
! accessed entities, each with its own identifier. These identifiers are
! • the identifier of the entity in the referenced module if that identifier
!   appears as an only-use-name or as the defined-operator of a generic-spec
!   in any only for that module,
! • each of the local-names or local-defined-operators that the entity is given
!   in any rename for that module, and
! • the identifier of the entity in the referenced module if that identifier
!   does not appear as a use-name or use-defined-operator in any rename for
!   that module.

module m
  interface operator(.x.)
    function foo(x, y)
      integer :: foo
      integer, intent(in) :: x, y
    end
  end interface
end

program p
  use m, operator(.y.) => operator(.x.)
  use m
  integer :: a, b, c
  a = 1
  b = 2
! Regardless of 'use m' without renames, .x. does appear in a rename for m,
! hence it's renamed to .y.
!ERROR: No operator .X. defined for INTEGER(4) and INTEGER(4)
  c = a .x. b
end
