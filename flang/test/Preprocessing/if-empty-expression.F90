! RUN: rm -rf %t && split-file %s %t

! Group A, raw empty expressions, expect failure + diagnostic at directive
! RUN: not %flang_fc1 -fsyntax-only %t/a1.F90 2>&1 | FileCheck %s --check-prefix=A1
! RUN: not %flang_fc1 -fsyntax-only %t/a2.F90 2>&1 | FileCheck %s --check-prefix=A2
! RUN: not %flang_fc1 -fsyntax-only %t/a3.F90 2>&1 | FileCheck %s --check-prefix=A3
! RUN: not %flang_fc1 -fsyntax-only %t/a4.F90 2>&1 | FileCheck %s --check-prefix=A4
! RUN: not %flang_fc1 -fsyntax-only %t/a5.F90 2>&1 | FileCheck %s --check-prefix=A5
! RUN: not %flang_fc1 -fsyntax-only %t/a6.F90 2>&1 | FileCheck %s --check-prefix=A6
! RUN: not %flang_fc1 -fsyntax-only %t/a7.F90 2>&1 | FileCheck %s --check-prefix=A7
! RUN: not %flang_fc1 -fsyntax-only %t/a8.F90 2>&1 | FileCheck %s --check-prefix=A8

! Group B, macro-expanded empty expressions, expect failure + diagnostic at macro
! RUN: not %flang_fc1 -fsyntax-only %t/b1.F90 2>&1 | FileCheck %s --check-prefix=B1
! RUN: not %flang_fc1 -fsyntax-only %t/b2.F90 2>&1 | FileCheck %s --check-prefix=B2

! Group C, inactive #elif branches, expect exit code 0
! RUN: %flang_fc1 -fsyntax-only %t/c1.F90
! RUN: %flang_fc1 -fsyntax-only %t/c2.F90

!--- a1.F90
#if
#endif
end

! A1: a1.F90:1:2: error: empty expression
! A1-NEXT: #if

!--- a2.F90
#if 0
#elif
#endif
end

! A2: a2.F90:2:2: error: empty expression
! A2-NEXT: #elif

!--- a3.F90
! The whitespace after the if directive is intentional
#if 
#endif
end

! A3: a3.F90:2:2: error: empty expression
! A3-NEXT: #if

!--- a4.F90
#if /* hello world */
#endif
end

! A4: a4.F90:1:2: error: empty expression
! A4-NEXT: #if

!--- a5.F90
#if \

#endif
end

! A5: a5.F90:1:2: error: empty expression
! A5-NEXT: #if

!--- a6.h
#if 0
#elif
#else
#endif
end

!--- a6.F90
#include "a6.h"

! A6: a6.h:2:2: error: empty expression
! A6-NEXT: #elif

!--- a7.F90
#if  
#elif  
#elif  
#endif  
end  

! A7: a7.F90:1:2: error: empty expression
! A7: a7.F90:2:2: error: empty expression
! A7: a7.F90:3:2: error: empty expression

!--- a8.F90
    #if
    #endif
end

! A8: a8.F90:1:6: error: empty expression
! A8-NEXT: #if

!--- b1.F90
#define EMPTY
#if EMPTY
#endif
end

! B1: b1.F90:2:5: error: empty expression
! B1-NEXT: #if EMPTY

!--- b2.F90
#define EMPTY
#if 0
#elif EMPTY
#endif
end

! B2: b2.F90:3:7: error: empty expression
! B2-NEXT: #elif EMPTY

!--- c1.F90
#if 1
#elif
#endif
end

!--- c2.F90
#if 0
#if 1
#elif
#endif
#endif
end
