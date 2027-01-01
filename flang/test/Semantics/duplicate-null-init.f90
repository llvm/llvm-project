! RUN: %python %S/test_errors.py %s %flang_fc1
! Duplicate declarations of pointers initialized with NULL() must not crash.
! https://github.com/llvm/llvm-project/issues/257905

subroutine object
  integer, pointer :: p => null()
  !ERROR: POINTER attribute was already specified on 'p'
  !ERROR: The type of 'p' has already been declared as INTEGER(4)
  integer, pointer :: p => null()
end subroutine

subroutine procedure_pointer
  integer, external, pointer :: p => null()
  !ERROR: EXTERNAL attribute was already specified on 'p'
  !ERROR: POINTER attribute was already specified on 'p'
  !ERROR: The type of 'p' has already been declared as INTEGER(4)
  integer, external, pointer :: p => null()
end subroutine

subroutine target_then_null
  integer, target, save :: t
  integer, pointer :: p => t
  !ERROR: POINTER attribute was already specified on 'p'
  !ERROR: The type of 'p' has already been declared as INTEGER(4)
  integer, pointer :: p => null()
end subroutine
