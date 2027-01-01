! RUN: not %flang_fc1 -fsyntax-only %s 2>&1 | FileCheck %s
#define F(
! CHECK: error: #define: malformed argument list
#define G(   
! CHECK: error: #define: malformed argument list
#define H(x
! CHECK: error: #define: malformed argument list
end