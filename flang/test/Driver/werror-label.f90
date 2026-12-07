! A warning that -Werror makes fatal is labeled "error:", so the message that
! failed the compilation is easy to find. The group name is kept.

! Without -Werror, warnings are labeled as before.
! RUN: %flang_fc1 -fsyntax-only -pedantic %s 2>&1 | FileCheck %s --check-prefix=WARN --implicit-check-not=error:
! WARN: warning: Attribute 'SAVE' cannot be used more than once [-Wredundant-attribute]
! WARN: portability: Character in intrinsic function ichar should have length one [-Wportability]

! With -Werror, every warning and portability message is an error.
! RUN: not %flang_fc1 -fsyntax-only -pedantic -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=warning: --implicit-check-not=portability:
! ERR: error: Semantic errors in
! ERR: error: Attribute 'SAVE' cannot be used more than once [-Werror,-Wredundant-attribute]
! ERR: error: Character in intrinsic function ichar should have length one [-Werror,-Wportability]

! The driver gives the same result.
! RUN: not %flang -fsyntax-only -pedantic -Werror %s 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=warning: --implicit-check-not=portability:

subroutine werrorLabel
  integer, save, save :: x
  x = 1
  print *, ichar('ab')
end
