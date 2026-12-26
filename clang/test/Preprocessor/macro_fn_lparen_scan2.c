// RUN: %clang_cc1 -E %s | FileCheck %s

// CHECK: FUNC (3 +1);

#define F(a) a 
#define FUNC(a) (a+1) 

F(FUNC) FUNC (3); /* final token sequence is FUNC(3+1) */ 

