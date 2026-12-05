! RUN: %flang_fc1 -fsyntax-only -pedantic %s 2>&1 | FileCheck %s --implicit-check-not=portability: --implicit-check-not=error:
! RUN: %flang_fc1 -fsyntax-only -Wpositional-format-after-unit-keyword %s 2>&1 | FileCheck %s --implicit-check-not=portability: --implicit-check-not=error:
! RUN: %flang_fc1 -fsyntax-only %s 2>&1 | FileCheck %s --allow-empty --check-prefix=DEFAULT
! UNIT= followed by a format or namelist group name without FMT= or NML=
! (F2023 C1218, C1219) is accepted, with an optional portability warning.
! DEFAULT-NOT: portability:
! DEFAULT-NOT: error:
program io_specifier_order_portability
  integer :: n
  character(20) :: buf
  namelist /group/ n
  n = 1
  ! CHECK: [[@LINE+1]]:14: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=6, *) n
  ! CHECK: [[@LINE+1]]:13: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  read(unit=5, *) n
  ! CHECK: [[@LINE+1]]:3: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=*, *) n
  ! CHECK: [[@LINE+1]]:3: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  read(unit=*, *) n
  ! CHECK: [[@LINE+1]]:14: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=buf, *) n
  ! CHECK: [[@LINE+1]]:14: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=6, 100) n
  ! CHECK: [[@LINE+1]]:14: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=6, '(i4)') n
  ! CHECK: [[@LINE+1]]:14: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  write(unit=6, group)
  ! CHECK: [[@LINE+1]]:13: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  read(unit=5, group)
  ! The message points at the unit, not at the statement label.
  ! CHECK: [[@LINE+1]]:17: portability: A format or namelist group name without FMT= or NML= should not follow UNIT= [-Wpositional-format-after-unit-keyword]
  10 write(unit=6, &
       *) n

  ! No message when the unit is positional or the format or namelist has its keyword.
  write(6, *) n
  write(unit=6, fmt=*) n
  write(fmt=*, unit=6) n
  write(unit=6, nml=group)
100 format(i4)
end program
