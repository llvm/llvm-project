! Test that the conditional arguments (F2023 R1526) that lowering doesn't
! support yet stop with a "not yet implemented" message.
! RUN: split-file %s %t
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/type.f90 2>&1 | FileCheck %s --check-prefix=TYPE
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/pointer.f90 2>&1 | FileCheck %s --check-prefix=POINTER
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/pointer-dummy.f90 2>&1 | FileCheck %s --check-prefix=POINTER-DUMMY
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/min.f90 2>&1 | FileCheck %s --check-prefix=CUSTOM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/ishftc.f90 2>&1 | FileCheck %s --check-prefix=CUSTOM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/associated.f90 2>&1 | FileCheck %s --check-prefix=CUSTOM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/statement-function.f90 2>&1 | FileCheck %s --check-prefix=STMT-FUNCTION
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/enumeration.f90 2>&1 | FileCheck %s --check-prefix=ENUMERATION
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fcoarray -o - %t/coindexed.f90 2>&1 | FileCheck %s --check-prefix=COINDEXED
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -fcoarray -o - %t/lcobound.f90 2>&1 | FileCheck %s --check-prefix=COARRAY-DESCRIPTOR
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -x cuda -fopenacc -o - %t/cuda-device.f90 2>&1 | FileCheck %s --check-prefix=CUDA-DEVICE
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/where.f90 2>&1 | FileCheck %s --check-prefix=WHERE
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/maxloc-dim.f90 2>&1 | FileCheck %s --check-prefix=LOC-DIM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/minloc-dim.f90 2>&1 | FileCheck %s --check-prefix=LOC-DIM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/findloc-dim.f90 2>&1 | FileCheck %s --check-prefix=LOC-DIM
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/int.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-INT
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/max1.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-MAX1
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/cmplx.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-CMPLX
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/max-kinds.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-MAX
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/sign-kinds.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-SIGN
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/bessel-jn.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-BESSEL-JN
! RUN: %not_todo_cmd %flang_fc1 -emit-hlfir -o - %t/boz.f90 2>&1 | FileCheck %s --check-prefix=INTRINSIC-BOZ

!--- type.f90
subroutine test(flag, a, b)
  interface
    subroutine takes_char(x)
      character(*), intent(in) :: x
    end subroutine
  end interface
  logical :: flag
  character(4) :: a, b
  call takes_char((flag ? a : b))
end subroutine
! TYPE: not yet implemented: conditional argument that is not a scalar of numeric or logical type

!--- pointer.f90
subroutine test(flag, p, q)
  interface
    subroutine takes_int(x)
      integer, intent(in) :: x
    end subroutine
  end interface
  logical :: flag
  integer, pointer :: p, q
  call takes_int((flag ? p : q))
end subroutine
! POINTER: not yet implemented: conditional argument with a POINTER or ALLOCATABLE consequent-arg

!--- pointer-dummy.f90
subroutine test(flag, x, y)
  interface
    subroutine takes_pointer(p)
      integer, pointer, intent(in) :: p
    end subroutine
  end interface
  logical :: flag
  integer, target :: x, y
  call takes_pointer((flag ? x : y))
end subroutine
! POINTER-DUMMY: not yet implemented: conditional argument associated with a POINTER or ALLOCATABLE dummy argument

!--- min.f90
! The OPTIONAL argument selects the custom lowering of MIN, which would drop
! the conditional argument.
subroutine test(flag, a, b, c, d, opt, r)
  logical :: flag
  integer :: a, b, c, d, r
  integer, optional :: opt
  r = min(a, b, opt, (flag ? c : d))
end subroutine
! CUSTOM: not yet implemented: conditional argument in MIN, MAX, ISHFTC or ASSOCIATED with dynamically optional arguments

!--- ishftc.f90
! SIZE may be absent at run time, which needs the custom lowering of ISHFTC.
subroutine test(flag, i, n, opt, r)
  logical :: flag
  integer :: i, n, r
  integer, optional :: opt
  r = ishftc(i, 1, (flag ? opt : n))
end subroutine

!--- associated.f90
subroutine test(flag, p, t, opt, r)
  logical :: flag, r
  integer, pointer :: p
  integer, target :: t
  integer, target, optional :: opt
  r = associated(p, (flag ? opt : t))
end subroutine

!--- statement-function.f90
subroutine test(flag, x, y, r)
  logical :: flag
  integer :: x, y, r, sf, a
  sf(a) = a + 1
  r = sf((flag ? x : y))
end subroutine
! STMT-FUNCTION: not yet implemented: conditional argument in a statement function reference

!--- enumeration.f90
subroutine test(flag, c1, c2, r)
  enumeration type :: color
    enumerator :: red, green, blue
  end enumeration type
  logical :: flag
  type(color) :: c1, c2, r
  r = next((flag ? c1 : c2))
end subroutine
! ENUMERATION: not yet implemented: conditional argument of enumeration type

!--- coindexed.f90
! A coindexed object is on another image (F2023 5.4.7 p7).
module m
  integer :: a(2)[*], b(2)[*]
end module
subroutine test(flag)
  use m
  interface
    subroutine takes_int(x)
      integer, intent(in) :: x
    end subroutine
  end interface
  logical :: flag
  call takes_int((flag ? a(1)[1] : b(1)))
end subroutine
! COINDEXED: not yet implemented: conditional argument with a coindexed consequent-arg

!--- lcobound.f90
! The descriptor that LCOBOUND takes gets its corank from the expression of
! the argument, which a conditional argument doesn't have.
module m
  integer :: c[*], d[*]
end module
subroutine test(flag)
  use m
  logical :: flag
  print *, lcobound((flag ? c : d))
end subroutine
! COARRAY-DESCRIPTOR: not yet implemented: conditional argument with a coarray consequent-arg as an argument of an intrinsic that requires a descriptor

!--- cuda-device.f90
! Inside the data construct, an expression that denotes x is associated with a
! DEVICE dummy argument through the device copy of x.
subroutine test(flag, x, y)
  interface
    subroutine takes_device(a)
      integer, device :: a
    end subroutine
  end interface
  logical :: flag
  integer :: x, y
  !$acc data copyin(x, y)
  call takes_device((flag ? x : y))
  !$acc end data
end subroutine
! CUDA-DEVICE: not yet implemented: conditional argument associated with a CUDA DEVICE dummy argument inside an OpenACC data construct

!--- where.f90
! Inside WHERE, a non-elemental function reference is evaluated once, without
! mask control (F2023 10.2.3.2 p9). In a consequent, it must also be evaluated
! only if that consequent is chosen (F2023 15.5.2.3 p2). Lowering can't
! schedule that yet. The same limit exists for a branch of a conditional
! expression: https://github.com/llvm/llvm-project/issues/250682.
subroutine test(flag, r, y)
  logical :: flag
  real :: r(10), y
  where (r > 0.) r = max(r, (flag ? sum(r) : y))
end subroutine
! WHERE: not yet implemented: conditionally evaluated non-elemental function reference inside WHERE

!--- maxloc-dim.f90
! With DIM=, the result of MAXLOC, MINLOC, and FINDLOC has one dimension less
! than ARRAY. Without it, the result is a vector with one element for each
! dimension of ARRAY (F2023 16.9.137). Shape analysis takes a conditional DIM=
! for an absent one.
subroutine test(flag, a, d)
  logical :: flag
  real :: a(2, 3)
  integer :: d
  print *, maxloc(a, dim=(flag ? 1 : d))
end subroutine
! LOC-DIM: not yet implemented: conditional argument as DIM= of MAXLOC, MINLOC or FINDLOC

!--- minloc-dim.f90
subroutine test(flag, a, d)
  logical :: flag
  real :: a(2, 3)
  integer :: d
  print *, minloc(a, (flag ? 1 : d))
end subroutine

!--- findloc-dim.f90
subroutine test(flag, a, d)
  logical :: flag
  real :: a(2, 3)
  integer :: d
  print *, findloc(a, 5., (flag ? 1 : d))
end subroutine

!--- int.f90
! Semantic analysis rewrites a reference to INT, REAL, and the like into a
! conversion, so lowering has no handler for them. It leaves a reference that
! has a conditional argument as it is.
subroutine test(flag, x, y)
  logical :: flag
  real :: x, y
  print *, int((flag ? x : y))
end subroutine
! INTRINSIC-INT: not yet implemented: conditional argument of intrinsic INT{{$}}

!--- max1.f90
! MAX1 is MAX with a conversion of the result to INTEGER.
subroutine test(flag, x, y, z)
  logical :: flag
  real :: x, y, z
  print *, max1((flag ? x : y), z)
end subroutine
! INTRINSIC-MAX1: not yet implemented: conditional argument of intrinsic MAX1{{$}}

!--- cmplx.f90
! CMPLX of a COMPLEX is a conversion too.
subroutine test(flag, z, w)
  logical :: flag
  complex :: z, w
  print *, cmplx((flag ? z : w), kind=8)
end subroutine
! INTRINSIC-CMPLX: not yet implemented: conditional argument of intrinsic CMPLX when an argument requires a type conversion

!--- max-kinds.f90
! As an extension, the arguments of MAX may have different kinds. Semantic
! analysis converts them to the kind of the result, but not in a reference
! that has a conditional argument.
subroutine test(flag, x, y, d)
  logical :: flag
  real :: x, y
  real(8) :: d
  print *, max((flag ? x : y), d)
end subroutine
! INTRINSIC-MAX: not yet implemented: conditional argument of intrinsic MAX when an argument requires a type conversion

!--- sign-kinds.f90
! B of SIGN may have another kind than A (F2023 16.9.189). The lowering of
! SIGN for INTEGER arguments needs both in the kind of the result.
subroutine test(flag, i, k, l)
  logical :: flag
  integer :: i
  integer(8) :: k, l
  print *, sign(i, (flag ? k : l))
end subroutine
! INTRINSIC-SIGN: not yet implemented: conditional argument of intrinsic SIGN when an argument requires a type conversion

!--- bessel-jn.f90
! The order of BESSEL_JN may have any INTEGER kind (F2023 16.9.41). The
! runtime function takes an INTEGER(4).
subroutine test(flag, k, l, x)
  logical :: flag
  integer(8) :: k, l
  real :: x
  print *, bessel_jn((flag ? k : l), x)
end subroutine
! INTRINSIC-BESSEL-JN: not yet implemented: conditional argument of intrinsic BESSEL_JN when an argument requires a type conversion

!--- boz.f90
! Semantic analysis gives a BOZ literal constant the type that its dummy
! argument needs, but not in a reference that has a conditional argument.
subroutine test(flag, i, j, k)
  logical :: flag
  integer :: i, j, k
  print *, merge_bits((flag ? i : j), z'ff', k)
end subroutine
! INTRINSIC-BOZ: not yet implemented: conditional argument of intrinsic MERGE_BITS when an argument requires a type conversion
