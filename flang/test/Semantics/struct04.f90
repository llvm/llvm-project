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
    !ERROR: A STRUCTURE cannot contain a RECORD of itself
    record /t/ nested
    integer n
  end structure
end subroutine

subroutine test_nested_recursive_structure_rejected
  structure /a/
    integer n
    structure /b/ q
      !ERROR: A STRUCTURE cannot contain a RECORD of itself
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

subroutine test_forward_pointer_to_later_structure_rejected
  structure /s/
    !ERROR: Derived type '/t/' was used but never defined
    !ERROR: The derived type '/t/' was forward-referenced but not defined
    record /t/, pointer :: p
  end structure
  structure /t/
    integer k
  end structure
end subroutine

subroutine test_nested_recursive_pointer_rejected
  structure /a/
    integer n
    structure /b/ q
      !ERROR: A STRUCTURE cannot contain a RECORD of itself
      record /a/, pointer :: p
    end structure
  end structure
end subroutine

subroutine test_use_associated_structure_in_nested_structure
  use mod_with_structure
  structure /outer2/
    structure /mid/ mm
      record /rs/ r
    end structure
  end structure
  record /outer2/ o
  o%mm%r%a = 1
end subroutine

module mod_with_nested_structure
  structure /a/
    integer n
    structure /b/ q
      integer k
    end structure
  end structure
end module

subroutine test_use_associated_nested_structure
  use mod_with_nested_structure
  record /b/ w
  structure /c/
    record /b/ cb
    record /a/ ca
  end structure
  record /c/ z
  w%k = 1
  z%cb%k = 2
  z%ca%q%k = 3
end subroutine
