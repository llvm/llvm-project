; RUN: not llubi --entry-function=sdiv_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_ZERO
; RUN: not llubi --entry-function=sdiv_large_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_LARGE_ZERO
; RUN: not llubi --entry-function=sdiv_poison_evl_false_mask --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_POISON_EVL_FALSE_MASK
; RUN: not llubi --entry-function=udiv_large_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_LARGE_ZERO
; RUN: not llubi --entry-function=udiv_poison_evl_false_mask --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_POISON_EVL_FALSE_MASK
; RUN: not llubi --entry-function=srem_large_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_LARGE_ZERO
; RUN: not llubi --entry-function=srem_poison_evl_false_mask --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_POISON_EVL_FALSE_MASK
; RUN: not llubi --entry-function=urem_large_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_LARGE_ZERO
; RUN: not llubi --entry-function=urem_poison_evl_false_mask --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_POISON_EVL_FALSE_MASK
; RUN: not llubi --entry-function=sdiv_large_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_LARGE_OVERFLOW
; RUN: not llubi --entry-function=sdiv_poison_evl_masked_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_POISON_EVL_MASKED_OVERFLOW
; RUN: not llubi --entry-function=srem_large_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_LARGE_OVERFLOW
; RUN: not llubi --entry-function=srem_poison_evl_masked_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_POISON_EVL_MASKED_OVERFLOW
; RUN: not llubi --entry-function=udiv_unsigned_evl_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_UNSIGNED_EVL_ZERO
; RUN: not llubi --entry-function=urem_large_poison_mask --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_LARGE_POISON_MASK
; RUN: not llubi --entry-function=udiv_poison_evl_masked_poison_rhs --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_POISON_EVL_MASKED_POISON_RHS
; RUN: not llubi --entry-function=sdiv_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_POISON
; RUN: not llubi --entry-function=udiv_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_ZERO
; RUN: not llubi --entry-function=udiv_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_POISON
; RUN: not llubi --entry-function=srem_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_ZERO
; RUN: not llubi --entry-function=srem_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_POISON
; RUN: not llubi --entry-function=urem_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_ZERO
; RUN: not llubi --entry-function=urem_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_POISON
; RUN: not llubi --entry-function=sdiv_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_OVERFLOW
; RUN: not llubi --entry-function=srem_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_OVERFLOW
; RUN: not llubi --entry-function=arith_evl_poison_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=ARITH_EVL_POISON_ZERO
; RUN: not llubi --entry-function=sdiv_mask_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_MASK_ZERO
; RUN: not llubi --entry-function=sdiv_mask_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_MASK_POISON
; RUN: not llubi --entry-function=udiv_mask_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_MASK_ZERO
; RUN: not llubi --entry-function=udiv_mask_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=UDIV_MASK_POISON
; RUN: not llubi --entry-function=srem_mask_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_MASK_ZERO
; RUN: not llubi --entry-function=srem_mask_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_MASK_POISON
; RUN: not llubi --entry-function=urem_mask_zero --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_MASK_ZERO
; RUN: not llubi --entry-function=urem_mask_poison --verbose < %s 2>&1 | FileCheck %s --check-prefix=UREM_MASK_POISON
; RUN: not llubi --entry-function=sdiv_mask_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_MASK_OVERFLOW
; RUN: not llubi --entry-function=sdiv_mask_poison_lhs --verbose < %s 2>&1 | FileCheck %s --check-prefix=SDIV_MASK_POISON_LHS
; RUN: not llubi --entry-function=srem_mask_overflow --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_MASK_OVERFLOW
; RUN: not llubi --entry-function=srem_mask_poison_lhs --verbose < %s 2>&1 | FileCheck %s --check-prefix=SREM_MASK_POISON_LHS

define void @sdiv_zero() {
; SDIV_ZERO: Entering function: sdiv_zero
; SDIV_ZERO-NEXT: Stacktrace:
; SDIV_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat (i1 true), i32 2) at @sdiv_zero <stdin>:{{[0-9]+}}
; SDIV_ZERO-NEXT: Immediate UB detected: Division by zero.
; SDIV_ZERO-NEXT: error: Execution of function 'sdiv_zero' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat(i1 true), i32 2)
  ret void
}

define void @sdiv_poison() {
; SDIV_POISON: Entering function: sdiv_poison
; SDIV_POISON-NEXT: Stacktrace:
; SDIV_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 10), <2 x i32> poison, <2 x i1> splat (i1 true), i32 1) at @sdiv_poison <stdin>:{{[0-9]+}}
; SDIV_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; SDIV_POISON-NEXT: error: Execution of function 'sdiv_poison' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 10), <2 x i32> poison, <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @udiv_zero() {
; UDIV_ZERO: Entering function: udiv_zero
; UDIV_ZERO-NEXT: Stacktrace:
; UDIV_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat (i1 true), i32 2) at @udiv_zero <stdin>:{{[0-9]+}}
; UDIV_ZERO-NEXT: Immediate UB detected: Division by zero.
; UDIV_ZERO-NEXT: error: Execution of function 'udiv_zero' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat(i1 true), i32 2)
  ret void
}

define void @udiv_poison() {
; UDIV_POISON: Entering function: udiv_poison
; UDIV_POISON-NEXT: Stacktrace:
; UDIV_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 10), <2 x i32> poison, <2 x i1> splat (i1 true), i32 1) at @udiv_poison <stdin>:{{[0-9]+}}
; UDIV_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; UDIV_POISON-NEXT: error: Execution of function 'udiv_poison' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 10), <2 x i32> poison, <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @srem_zero() {
; SREM_ZERO: Entering function: srem_zero
; SREM_ZERO-NEXT: Stacktrace:
; SREM_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat (i1 true), i32 2) at @srem_zero <stdin>:{{[0-9]+}}
; SREM_ZERO-NEXT: Immediate UB detected: Division by zero.
; SREM_ZERO-NEXT: error: Execution of function 'srem_zero' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat(i1 true), i32 2)
  ret void
}

define void @srem_poison() {
; SREM_POISON: Entering function: srem_poison
; SREM_POISON-NEXT: Stacktrace:
; SREM_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 10), <2 x i32> poison, <2 x i1> splat (i1 true), i32 1) at @srem_poison <stdin>:{{[0-9]+}}
; SREM_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; SREM_POISON-NEXT: error: Execution of function 'srem_poison' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 10), <2 x i32> poison, <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @urem_zero() {
; UREM_ZERO: Entering function: urem_zero
; UREM_ZERO-NEXT: Stacktrace:
; UREM_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat (i1 true), i32 2) at @urem_zero <stdin>:{{[0-9]+}}
; UREM_ZERO-NEXT: Immediate UB detected: Division by zero.
; UREM_ZERO-NEXT: error: Execution of function 'urem_zero' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 10), <2 x i32> <i32 1, i32 0>, <2 x i1> splat(i1 true), i32 2)
  ret void
}

define void @urem_poison() {
; UREM_POISON: Entering function: urem_poison
; UREM_POISON-NEXT: Stacktrace:
; UREM_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 10), <2 x i32> poison, <2 x i1> splat (i1 true), i32 1) at @urem_poison <stdin>:{{[0-9]+}}
; UREM_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; UREM_POISON-NEXT: error: Execution of function 'urem_poison' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 10), <2 x i32> poison, <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @sdiv_overflow() {
; SDIV_OVERFLOW: Entering function: sdiv_overflow
; SDIV_OVERFLOW-NEXT: Stacktrace:
; SDIV_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> splat (i1 true), i32 1) at @sdiv_overflow <stdin>:{{[0-9]+}}
; SDIV_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow.
; SDIV_OVERFLOW-NEXT: error: Execution of function 'sdiv_overflow' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @srem_overflow() {
; SREM_OVERFLOW: Entering function: srem_overflow
; SREM_OVERFLOW-NEXT: Stacktrace:
; SREM_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> splat (i1 true), i32 1) at @srem_overflow <stdin>:{{[0-9]+}}
; SREM_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow. LHS: -2147483648, RHS: -1
; SREM_OVERFLOW-NEXT: error: Execution of function 'srem_overflow' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> splat(i1 true), i32 1)
  ret void
}

define void @arith_evl_poison_zero() {
; ARITH_EVL_POISON_ZERO: Entering function: arith_evl_poison_zero
; ARITH_EVL_POISON_ZERO-NEXT: Stacktrace:
; ARITH_EVL_POISON_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> splat (i1 true), i32 poison) at @arith_evl_poison_zero <stdin>:{{[0-9]+}}
; ARITH_EVL_POISON_ZERO-NEXT: Immediate UB detected: Division by zero.
; ARITH_EVL_POISON_ZERO-NEXT: error: Execution of function 'arith_evl_poison_zero' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> splat(i1 true), i32 poison)
  ret void
}

define void @sdiv_mask_zero() {
; SDIV_MASK_ZERO: Entering function: sdiv_mask_zero
; SDIV_MASK_ZERO-NEXT: Stacktrace:
; SDIV_MASK_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2) at @sdiv_mask_zero <stdin>:{{[0-9]+}}
; SDIV_MASK_ZERO-NEXT: Immediate UB detected: Division by zero.
; SDIV_MASK_ZERO-NEXT: error: Execution of function 'sdiv_mask_zero' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @sdiv_mask_poison() {
; SDIV_MASK_POISON: Entering function: sdiv_mask_poison
; SDIV_MASK_POISON-NEXT: Stacktrace:
; SDIV_MASK_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2) at @sdiv_mask_poison <stdin>:{{[0-9]+}}
; SDIV_MASK_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; SDIV_MASK_POISON-NEXT: error: Execution of function 'sdiv_mask_poison' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @udiv_mask_zero() {
; UDIV_MASK_ZERO: Entering function: udiv_mask_zero
; UDIV_MASK_ZERO-NEXT: Stacktrace:
; UDIV_MASK_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2) at @udiv_mask_zero <stdin>:{{[0-9]+}}
; UDIV_MASK_ZERO-NEXT: Immediate UB detected: Division by zero.
; UDIV_MASK_ZERO-NEXT: error: Execution of function 'udiv_mask_zero' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @udiv_mask_poison() {
; UDIV_MASK_POISON: Entering function: udiv_mask_poison
; UDIV_MASK_POISON-NEXT: Stacktrace:
; UDIV_MASK_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2) at @udiv_mask_poison <stdin>:{{[0-9]+}}
; UDIV_MASK_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; UDIV_MASK_POISON-NEXT: error: Execution of function 'udiv_mask_poison' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @srem_mask_zero() {
; SREM_MASK_ZERO: Entering function: srem_mask_zero
; SREM_MASK_ZERO-NEXT: Stacktrace:
; SREM_MASK_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2) at @srem_mask_zero <stdin>:{{[0-9]+}}
; SREM_MASK_ZERO-NEXT: Immediate UB detected: Division by zero.
; SREM_MASK_ZERO-NEXT: error: Execution of function 'srem_mask_zero' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @srem_mask_poison() {
; SREM_MASK_POISON: Entering function: srem_mask_poison
; SREM_MASK_POISON-NEXT: Stacktrace:
; SREM_MASK_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2) at @srem_mask_poison <stdin>:{{[0-9]+}}
; SREM_MASK_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; SREM_MASK_POISON-NEXT: error: Execution of function 'srem_mask_poison' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @urem_mask_zero() {
; UREM_MASK_ZERO: Entering function: urem_mask_zero
; UREM_MASK_ZERO-NEXT: Stacktrace:
; UREM_MASK_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2) at @urem_mask_zero <stdin>:{{[0-9]+}}
; UREM_MASK_ZERO-NEXT: Immediate UB detected: Division by zero.
; UREM_MASK_ZERO-NEXT: error: Execution of function 'urem_mask_zero' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 0>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @urem_mask_poison() {
; UREM_MASK_POISON: Entering function: urem_mask_poison
; UREM_MASK_POISON-NEXT: Stacktrace:
; UREM_MASK_POISON-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2) at @urem_mask_poison <stdin>:{{[0-9]+}}
; UREM_MASK_POISON-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; UREM_MASK_POISON-NEXT: error: Execution of function 'urem_mask_poison' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 8), <2 x i32> <i32 2, i32 poison>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @sdiv_mask_overflow() {
; SDIV_MASK_OVERFLOW: Entering function: sdiv_mask_overflow
; SDIV_MASK_OVERFLOW-NEXT: Stacktrace:
; SDIV_MASK_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> <i32 8, i32 -2147483648>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2) at @sdiv_mask_overflow <stdin>:{{[0-9]+}}
; SDIV_MASK_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow.
; SDIV_MASK_OVERFLOW-NEXT: error: Execution of function 'sdiv_mask_overflow' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> <i32 8, i32 -2147483648>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @sdiv_mask_poison_lhs() {
; SDIV_MASK_POISON_LHS: Entering function: sdiv_mask_poison_lhs
; SDIV_MASK_POISON_LHS-NEXT: Stacktrace:
; SDIV_MASK_POISON_LHS-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> <i32 8, i32 poison>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2) at @sdiv_mask_poison_lhs <stdin>:{{[0-9]+}}
; SDIV_MASK_POISON_LHS-NEXT: Immediate UB detected: Signed division overflow (refine LHS to INT_MIN).
; SDIV_MASK_POISON_LHS-NEXT: error: Execution of function 'sdiv_mask_poison_lhs' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> <i32 8, i32 poison>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @srem_mask_overflow() {
; SREM_MASK_OVERFLOW: Entering function: srem_mask_overflow
; SREM_MASK_OVERFLOW-NEXT: Stacktrace:
; SREM_MASK_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> <i32 8, i32 -2147483648>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2) at @srem_mask_overflow <stdin>:{{[0-9]+}}
; SREM_MASK_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow. LHS: -2147483648, RHS: -1
; SREM_MASK_OVERFLOW-NEXT: error: Execution of function 'srem_mask_overflow' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> <i32 8, i32 -2147483648>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

define void @srem_mask_poison_lhs() {
; SREM_MASK_POISON_LHS: Entering function: srem_mask_poison_lhs
; SREM_MASK_POISON_LHS-NEXT: Stacktrace:
; SREM_MASK_POISON_LHS-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> <i32 8, i32 poison>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2) at @srem_mask_poison_lhs <stdin>:{{[0-9]+}}
; SREM_MASK_POISON_LHS-NEXT: Immediate UB detected: Signed division overflow (refine LHS to INT_MIN).
; SREM_MASK_POISON_LHS-NEXT: error: Execution of function 'srem_mask_poison_lhs' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> <i32 8, i32 poison>, <2 x i32> <i32 2, i32 -1>, <2 x i1> <i1 true, i1 poison>, i32 2)
  ret void
}

; Invalid EVL does not suppress div/rem UB. Poison EVL makes even false
; mask lanes poison in the effective mask.

define void @sdiv_large_zero() {
; SDIV_LARGE_ZERO: Entering function: sdiv_large_zero
; SDIV_LARGE_ZERO-NEXT: Stacktrace:
; SDIV_LARGE_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> splat (i1 true), i32 3) at @sdiv_large_zero <stdin>:{{[0-9]+}}
; SDIV_LARGE_ZERO-NEXT: Immediate UB detected: Division by zero.
; SDIV_LARGE_ZERO-NEXT: error: Execution of function 'sdiv_large_zero' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @sdiv_poison_evl_false_mask() {
; SDIV_POISON_EVL_FALSE_MASK: Entering function: sdiv_poison_evl_false_mask
; SDIV_POISON_EVL_FALSE_MASK-NEXT: Stacktrace:
; SDIV_POISON_EVL_FALSE_MASK-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> zeroinitializer, i32 poison) at @sdiv_poison_evl_false_mask <stdin>:{{[0-9]+}}
; SDIV_POISON_EVL_FALSE_MASK-NEXT: Immediate UB detected: Division by zero.
; SDIV_POISON_EVL_FALSE_MASK-NEXT: error: Execution of function 'sdiv_poison_evl_false_mask' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @udiv_large_zero() {
; UDIV_LARGE_ZERO: Entering function: udiv_large_zero
; UDIV_LARGE_ZERO-NEXT: Stacktrace:
; UDIV_LARGE_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> splat (i1 true), i32 3) at @udiv_large_zero <stdin>:{{[0-9]+}}
; UDIV_LARGE_ZERO-NEXT: Immediate UB detected: Division by zero.
; UDIV_LARGE_ZERO-NEXT: error: Execution of function 'udiv_large_zero' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @udiv_poison_evl_false_mask() {
; UDIV_POISON_EVL_FALSE_MASK: Entering function: udiv_poison_evl_false_mask
; UDIV_POISON_EVL_FALSE_MASK-NEXT: Stacktrace:
; UDIV_POISON_EVL_FALSE_MASK-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> zeroinitializer, i32 poison) at @udiv_poison_evl_false_mask <stdin>:{{[0-9]+}}
; UDIV_POISON_EVL_FALSE_MASK-NEXT: Immediate UB detected: Division by zero.
; UDIV_POISON_EVL_FALSE_MASK-NEXT: error: Execution of function 'udiv_poison_evl_false_mask' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @srem_large_zero() {
; SREM_LARGE_ZERO: Entering function: srem_large_zero
; SREM_LARGE_ZERO-NEXT: Stacktrace:
; SREM_LARGE_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> splat (i1 true), i32 3) at @srem_large_zero <stdin>:{{[0-9]+}}
; SREM_LARGE_ZERO-NEXT: Immediate UB detected: Division by zero.
; SREM_LARGE_ZERO-NEXT: error: Execution of function 'srem_large_zero' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @srem_poison_evl_false_mask() {
; SREM_POISON_EVL_FALSE_MASK: Entering function: srem_poison_evl_false_mask
; SREM_POISON_EVL_FALSE_MASK-NEXT: Stacktrace:
; SREM_POISON_EVL_FALSE_MASK-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> zeroinitializer, i32 poison) at @srem_poison_evl_false_mask <stdin>:{{[0-9]+}}
; SREM_POISON_EVL_FALSE_MASK-NEXT: Immediate UB detected: Division by zero.
; SREM_POISON_EVL_FALSE_MASK-NEXT: error: Execution of function 'srem_poison_evl_false_mask' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @urem_large_zero() {
; UREM_LARGE_ZERO: Entering function: urem_large_zero
; UREM_LARGE_ZERO-NEXT: Stacktrace:
; UREM_LARGE_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> splat (i1 true), i32 3) at @urem_large_zero <stdin>:{{[0-9]+}}
; UREM_LARGE_ZERO-NEXT: Immediate UB detected: Division by zero.
; UREM_LARGE_ZERO-NEXT: error: Execution of function 'urem_large_zero' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @urem_poison_evl_false_mask() {
; UREM_POISON_EVL_FALSE_MASK: Entering function: urem_poison_evl_false_mask
; UREM_POISON_EVL_FALSE_MASK-NEXT: Stacktrace:
; UREM_POISON_EVL_FALSE_MASK-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> zeroinitializer, i32 poison) at @urem_poison_evl_false_mask <stdin>:{{[0-9]+}}
; UREM_POISON_EVL_FALSE_MASK-NEXT: Immediate UB detected: Division by zero.
; UREM_POISON_EVL_FALSE_MASK-NEXT: error: Execution of function 'urem_poison_evl_false_mask' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @sdiv_large_overflow() {
; SDIV_LARGE_OVERFLOW: Entering function: sdiv_large_overflow
; SDIV_LARGE_OVERFLOW-NEXT: Stacktrace:
; SDIV_LARGE_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> splat (i1 true), i32 3) at @sdiv_large_overflow <stdin>:{{[0-9]+}}
; SDIV_LARGE_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow.
; SDIV_LARGE_OVERFLOW-NEXT: error: Execution of function 'sdiv_large_overflow' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @sdiv_poison_evl_masked_overflow() {
; SDIV_POISON_EVL_MASKED_OVERFLOW: Entering function: sdiv_poison_evl_masked_overflow
; SDIV_POISON_EVL_MASKED_OVERFLOW-NEXT: Stacktrace:
; SDIV_POISON_EVL_MASKED_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> zeroinitializer, i32 poison) at @sdiv_poison_evl_masked_overflow <stdin>:{{[0-9]+}}
; SDIV_POISON_EVL_MASKED_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow.
; SDIV_POISON_EVL_MASKED_OVERFLOW-NEXT: error: Execution of function 'sdiv_poison_evl_masked_overflow' failed.
  %r = call <2 x i32> @llvm.vp.sdiv.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @srem_large_overflow() {
; SREM_LARGE_OVERFLOW: Entering function: srem_large_overflow
; SREM_LARGE_OVERFLOW-NEXT: Stacktrace:
; SREM_LARGE_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> splat (i1 true), i32 3) at @srem_large_overflow <stdin>:{{[0-9]+}}
; SREM_LARGE_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow. LHS: -2147483648, RHS: -1
; SREM_LARGE_OVERFLOW-NEXT: error: Execution of function 'srem_large_overflow' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> splat(i1 true), i32 3)
  ret void
}

define void @srem_poison_evl_masked_overflow() {
; SREM_POISON_EVL_MASKED_OVERFLOW: Entering function: srem_poison_evl_masked_overflow
; SREM_POISON_EVL_MASKED_OVERFLOW-NEXT: Stacktrace:
; SREM_POISON_EVL_MASKED_OVERFLOW-NEXT: #0   %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat (i32 -2147483648), <2 x i32> splat (i32 -1), <2 x i1> zeroinitializer, i32 poison) at @srem_poison_evl_masked_overflow <stdin>:{{[0-9]+}}
; SREM_POISON_EVL_MASKED_OVERFLOW-NEXT: Immediate UB detected: Signed division overflow. LHS: -2147483648, RHS: -1
; SREM_POISON_EVL_MASKED_OVERFLOW-NEXT: error: Execution of function 'srem_poison_evl_masked_overflow' failed.
  %r = call <2 x i32> @llvm.vp.srem.v2i32(<2 x i32> splat(i32 -2147483648), <2 x i32> splat(i32 -1), <2 x i1> zeroinitializer, i32 poison)
  ret void
}

define void @udiv_unsigned_evl_zero() {
; UDIV_UNSIGNED_EVL_ZERO: Entering function: udiv_unsigned_evl_zero
; UDIV_UNSIGNED_EVL_ZERO-NEXT: Stacktrace:
; UDIV_UNSIGNED_EVL_ZERO-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> splat (i1 true), i32 -1) at @udiv_unsigned_evl_zero <stdin>:{{[0-9]+}}
; UDIV_UNSIGNED_EVL_ZERO-NEXT: Immediate UB detected: Division by zero.
; UDIV_UNSIGNED_EVL_ZERO-NEXT: error: Execution of function 'udiv_unsigned_evl_zero' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 true), i32 -1)
  ret void
}

define void @urem_large_poison_mask() {
; UREM_LARGE_POISON_MASK: Entering function: urem_large_poison_mask
; UREM_LARGE_POISON_MASK-NEXT: Stacktrace:
; UREM_LARGE_POISON_MASK-NEXT: #0   %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat (i32 8), <2 x i32> zeroinitializer, <2 x i1> poison, i32 3) at @urem_large_poison_mask <stdin>:{{[0-9]+}}
; UREM_LARGE_POISON_MASK-NEXT: Immediate UB detected: Division by zero.
; UREM_LARGE_POISON_MASK-NEXT: error: Execution of function 'urem_large_poison_mask' failed.
  %r = call <2 x i32> @llvm.vp.urem.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 0), <2 x i1> splat(i1 poison), i32 3)
  ret void
}

define void @udiv_poison_evl_masked_poison_rhs() {
; UDIV_POISON_EVL_MASKED_POISON_RHS: Entering function: udiv_poison_evl_masked_poison_rhs
; UDIV_POISON_EVL_MASKED_POISON_RHS-NEXT: Stacktrace:
; UDIV_POISON_EVL_MASKED_POISON_RHS-NEXT: #0   %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat (i32 8), <2 x i32> poison, <2 x i1> zeroinitializer, i32 poison) at @udiv_poison_evl_masked_poison_rhs <stdin>:{{[0-9]+}}
; UDIV_POISON_EVL_MASKED_POISON_RHS-NEXT: Immediate UB detected: Division by zero (refine RHS to 0).
; UDIV_POISON_EVL_MASKED_POISON_RHS-NEXT: error: Execution of function 'udiv_poison_evl_masked_poison_rhs' failed.
  %r = call <2 x i32> @llvm.vp.udiv.v2i32(<2 x i32> splat(i32 8), <2 x i32> splat(i32 poison), <2 x i1> zeroinitializer, i32 poison)
  ret void
}
