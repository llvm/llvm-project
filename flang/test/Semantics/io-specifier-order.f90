! RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic
! A unit without UNIT= must be the first specifier (e.g. F2023 C1204).
module m
  type t
    integer :: v
  end type
  interface operator(==)
    module procedure eq
  end interface
contains
  integer function eq(a, b)
    type(t), intent(in) :: a
    integer, intent(in) :: b
    eq = a%v + b
  end function
end module

program io_specifier_order
  integer :: ios, n, unit
  namelist /group/ n

  !ERROR: A unit without UNIT= must be the first specifier
  open(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  close(status='keep', 15)
  !ERROR: A unit without UNIT= must be the first specifier
  endfile(err=100, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  inquire(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  backspace(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  rewind(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  flush(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  wait(iostat=ios, 15)
  ! A variable named "unit" in the wrong position is not the UNIT= keyword.
  !ERROR: A unit without UNIT= must be the first specifier
  inquire(iostat=ios, unit)
  !ERROR: If NEWUNIT appears, UNIT must not appear
  !ERROR: If NEWUNIT appears, FILE or STATUS must also appear
  !ERROR: A unit without UNIT= must be the first specifier
  open(newunit=n, 10)

  open(15, iostat=ios)
  open(iostat=ios, unit=15)
  open(unit, iostat=ios)
  close(15, iostat=ios)
  close(iostat=ios, unit=15)
  write(15, *, iostat=ios)
  write(unit, *) n
  write(unit=15, fmt=*, iostat=ios)
  write(15, group)
  write(unit=15, nml=group)
  read(15, *, iostat=ios) n
  read(unit=15, fmt=*, iostat=ios) n
  read(15, group)
  read(unit=15, nml=group)
  endfile(15, iostat=ios)
  endfile(iostat=ios, unit=15)
  inquire(15, iostat=ios)
  inquire(iostat=ios, unit=15)
  backspace(iostat=ios, unit=15)
  rewind(iostat=ios, unit=15)
  flush(iostat=ios, unit=15)
  wait(iostat=ios, unit=15)
100 continue
end program

! A unit expression that begins with "unit ==" is not the UNIT= keyword.
subroutine unit_expression
  use m
  type(t) :: unit
  integer :: ios
  open(unit == 5, iostat=ios)
  write(unit == 5, *) 42
end subroutine
