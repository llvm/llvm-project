!RUN: %python %S/test_errors.py %s %flang_fc1
! C838: an assumed-rank variable may not be the target of a pointer assignment

subroutine remap(a)
  integer, target :: a(..)
  integer, pointer :: p(:)
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p(1:6) => a
end

subroutine remap_contiguous(a)
  integer, target, contiguous :: a(..)
  integer, pointer :: p(:)
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p(1:6) => a
end

subroutine no_remap(a)
  integer, target :: a(..)
  integer, pointer :: p(:)
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p => a
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p(2:) => a
end

subroutine ptr_and_alloc(a, b)
  integer, pointer :: a(..)
  integer, allocatable, target :: b(..)
  integer, pointer :: p(:)
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p(1:6) => a
  !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
  p(1:6) => b
end

subroutine rank_default(a)
  integer, target, contiguous :: a(..)
  integer, pointer :: p(:)
  select rank (a)
  rank (1)
    p(1:size(a)) => a ! ok
  rank (2)
    p(1:size(a)) => a ! ok
  rank default
    !ERROR: The target of a pointer assignment must not be an assumed-rank dummy argument
    p(1:6) => a
  end select
end

module m
  interface
    subroutine takes_ptr(x)
      integer, pointer :: x(..)
    end
  end interface
 contains
  subroutine forward_ptr(x)
    integer, pointer :: x(..)
    call takes_ptr(x) ! ok: assumed-rank actual to assumed-rank dummy
  end
end
