! RUN: %python %S/test_errors.py %s %flang_fc1
! Test that RECORD /name/ resolves a STRUCTURE brought into scope via USE.
! https://github.com/llvm/llvm-project/issues/228150

module mod_with_structure
  structure /rs/
    integer a /88/
  end structure
  record /rs/ mod_var
end module

subroutine test_use_associated_structure
  use mod_with_structure
  ! No error: /rs/ is USE-associated and must be usable in RECORD.
  record /rs/ local
  local%a = 42
end subroutine

subroutine test_recursive_structure_rejected
  structure /t/
    !ERROR: /t/ is not a known STRUCTURE
    record /t/ nested
    integer n
  end structure
end subroutine

subroutine test_nested_recursive_structure_rejected
  structure /a/
    integer n
    structure /b/ q
      !ERROR: /a/ is not a known STRUCTURE
      record /a/ back
    end structure
  end structure
end subroutine

subroutine test_sibling_structure
  structure /s1/
    integer a
  end structure
  structure /s2/
    record /s1/ x
  end structure
  record /s2/ y
  y%x%a = 1
end subroutine

subroutine test_host_associated_structure
  structure /h/
    integer a
  end structure
  call internal
contains
  subroutine internal
    record /h/ v
    v%a = 1
  end subroutine
end subroutine

subroutine test_use_associated_structure_as_component
  use mod_with_structure
  structure /outer/
    record /rs/ inner
  end structure
  record /outer/ o
  o%inner%a = 1
end subroutine

subroutine test_multiple_records
  use mod_with_structure
  record /rs/ a, b ! second use hits the already-instantiated path
  record /rs/ c(10)
  a%a = c(1)%a
end subroutine

subroutine test_dummy(d)
  use mod_with_structure
  record /rs/ d
end subroutine

function test_function_result()
  use mod_with_structure
  record /rs/ test_function_result
end function

subroutine test_use_and_host
  use mod_with_structure
contains
  subroutine inner
    record /rs/ x ! USE-associated in the host
    x%a = 1
  end subroutine
end subroutine

subroutine test_two_components_of_use_associated_type
  use mod_with_structure
  structure /u/
    record /rs/ f1, f2
  end structure
end subroutine

subroutine test_ordinary_type_rejected
  type t
    integer :: x
  end type
  !ERROR: Derived type '/t/' not found
  record /t/ s
end subroutine
