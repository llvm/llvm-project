! An integer constant in #if larger than 2**64 - 1 is diagnosed rather than
! crashing the preprocessor.
! RUN: not %flang -E %s 2>&1 | FileCheck %s
! CHECK: error: Integer constant '18446744073709551616' is too large

#if 18446744073709551616
rejected
#endif
end
