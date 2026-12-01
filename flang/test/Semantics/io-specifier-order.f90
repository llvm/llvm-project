! RUN: %python %S/test_errors.py %s %flang_fc1 -pedantic
program io_specifier_order
  integer :: ios, n
  namelist /group/ n

  !ERROR: A unit without UNIT= must be the first specifier
  open(iostat=ios, 15)
  !ERROR: A unit without UNIT= must be the first specifier
  close(status='keep', 15)
  !PORTABILITY: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=15, *, iostat=ios)
  !PORTABILITY: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  read(unit=15, *, iostat=ios) n
  !PORTABILITY: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=15, group)
  !PORTABILITY: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  read(unit=15, group)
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

  open(15, iostat=ios)
  open(iostat=ios, unit=15)
  close(15, iostat=ios)
  close(iostat=ios, unit=15)
  write(15, *, iostat=ios)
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
