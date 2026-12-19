! RUN: %python %S/test_errors.py %s %flang_fc1
! Check for new semantic errors from misuse of the DEC STRUCTURE extension
program main
  !ERROR: Derived type '/undeclared/' not found
  record /undeclared/ var
  structure /s/
    !ERROR: A STRUCTURE cannot contain a RECORD of itself
    record /s/ attemptToRecurse
    !ERROR: not yet implemented: support for UNION
    union
      map
        integer j
      end map
      map
        real x
      end map
    end union
  end structure
end
