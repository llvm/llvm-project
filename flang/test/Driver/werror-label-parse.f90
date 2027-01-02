! A warning from the parser that -Werror makes fatal is labeled "error:". The
! -fdebug-measure-parse-tree action reports these messages itself, so check it
! as well as the usual path.

! RUN: %flang_fc1 -fdebug-measure-parse-tree -pedantic %s 2>&1 | FileCheck %s --check-prefix=WARN --implicit-check-not=error:
! WARN: portability: nonstandard usage: signed mult-operand

! RUN: not %flang_fc1 -fsyntax-only -pedantic -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=portability:
! RUN: not %flang_fc1 -fdebug-measure-parse-tree -pedantic -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=portability:
! ERR: error: Could not parse
! ERR: error: nonstandard usage: signed mult-operand [-Werror]

program p
  integer :: x
  x = 2*-3
end
