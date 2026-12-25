! A #warning has no -W group name. When -Werror makes it fatal it is labeled
! "error:" with a bare "[-Werror]" suffix. The message comes from the scanner;
! see werror-label-parse.f90 for one from the parser.

! RUN: %flang_fc1 -fsyntax-only %s 2>&1 | FileCheck %s --check-prefix=WARN --implicit-check-not=error:
! WARN: warning: #warning this is promoted

! RUN: not %flang_fc1 -fsyntax-only -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=warning:
! RUN: not %flang_fc1 -fdebug-measure-parse-tree -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=warning:
! ERR: error: Could not scan
! ERR: error: #warning this is promoted [-Werror]

#warning this is promoted
program p
end
