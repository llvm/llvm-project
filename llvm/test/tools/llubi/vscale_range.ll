; RUN: llubi --verbose --entry-function=compat < %s 2>&1 | FileCheck %s --check-prefix=COMPAT
; RUN: llubi --verbose --vscale=8 --entry-function=compat_unbounded < %s 2>&1 | FileCheck %s --check-prefix=COMPAT-UNBOUNDED
; RUN: not llubi --verbose --entry-function=entry_low < %s 2>&1 | FileCheck %s --check-prefix=ENTRY-LOW
; RUN: not llubi --verbose --entry-function=entry_high < %s 2>&1 | FileCheck %s --check-prefix=ENTRY-HIGH
; RUN: not llubi --verbose --entry-function=entry_unbounded_low < %s 2>&1 | FileCheck %s --check-prefix=ENTRY-UNBOUNDED-LOW
; RUN: not llubi --verbose --entry-function=direct_call < %s 2>&1 | FileCheck %s --check-prefix=DIRECT-CALL
; RUN: not llubi --verbose --entry-function=indirect_call < %s 2>&1 | FileCheck %s --check-prefix=INDIRECT-CALL
; RUN: not llubi --verbose --entry-function=decl_call < %s 2>&1 | FileCheck %s --check-prefix=DECL-CALL
; RUN: not llubi --verbose --entry-function=oracle_call < %s 2>&1 | FileCheck %s --check-prefix=ORACLE-CALL

@fp_high_2 = global ptr @callee_high_2
@buf = global [4 x i32] zeroinitializer

define void @callee_exact_4() vscale_range(4) {
  ret void
}

define void @callee_min_4_unbounded() vscale_range(4, 0) {
  ret void
}

define void @callee_4_16() vscale_range(4, 16) {
  ret void
}

define void @callee_1_4() vscale_range(1, 4) {
  ret void
}

define void @callee_no_attr() {
  ret void
}

define void @callee_exact_8() vscale_range(8) {
  ret void
}

define void @callee_high_2() vscale_range(1, 2) {
  ret void
}

declare void @ext_vscale() vscale_range(8, 16)

define void @compat() vscale_range(2, 8) {
; COMPAT: Entering function: compat
; COMPAT-NEXT: Entering function: callee_exact_4
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: callee_exact_4
; COMPAT-NEXT:   call void @callee_exact_4()
; COMPAT-NEXT: Entering function: callee_min_4_unbounded
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: callee_min_4_unbounded
; COMPAT-NEXT:   call void @callee_min_4_unbounded()
; COMPAT-NEXT: Entering function: callee_4_16
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: callee_4_16
; COMPAT-NEXT:   call void @callee_4_16()
; COMPAT-NEXT: Entering function: callee_1_4
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: callee_1_4
; COMPAT-NEXT:   call void @callee_1_4()
; COMPAT-NEXT: Entering function: callee_no_attr
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: callee_no_attr
; COMPAT-NEXT:   call void @callee_no_attr()
; COMPAT-NEXT:   ret void
; COMPAT-NEXT: Exiting function: compat
  call void @callee_exact_4()
  call void @callee_min_4_unbounded()
  call void @callee_4_16()
  call void @callee_1_4()
  call void @callee_no_attr()
  ret void
}

define void @compat_unbounded() vscale_range(4, 0) {
; COMPAT-UNBOUNDED: Entering function: compat_unbounded
; COMPAT-UNBOUNDED-NEXT:   ret void
; COMPAT-UNBOUNDED-NEXT: Exiting function: compat_unbounded
  ret void
}

define void @entry_low() vscale_range(8, 16) {
; ENTRY-LOW-NOT: Entering function:
; ENTRY-LOW-NOT: Stacktrace:
; ENTRY-LOW: Immediate UB detected: The vscale value 4 violates vscale_range(8,16) attribute on @entry_low.
; ENTRY-LOW-NEXT: error: Execution of function 'entry_low' failed.
  ret void
}

define void @entry_high() vscale_range(1, 2) {
; ENTRY-HIGH-NOT: Entering function:
; ENTRY-HIGH-NOT: Stacktrace:
; ENTRY-HIGH: Immediate UB detected: The vscale value 4 violates vscale_range(1,2) attribute on @entry_high.
; ENTRY-HIGH-NEXT: error: Execution of function 'entry_high' failed.
  ret void
}

define void @entry_unbounded_low() vscale_range(8, 0) {
; ENTRY-UNBOUNDED-LOW-NOT: Entering function:
; ENTRY-UNBOUNDED-LOW-NOT: Stacktrace:
; ENTRY-UNBOUNDED-LOW: Immediate UB detected: The vscale value 4 violates vscale_range(8,0) attribute on @entry_unbounded_low.
; ENTRY-UNBOUNDED-LOW-NEXT: error: Execution of function 'entry_unbounded_low' failed.
  ret void
}

define void @direct_call() {
; DIRECT-CALL: Entering function: direct_call
; DIRECT-CALL-NEXT: Stacktrace:
; DIRECT-CALL-NEXT: #0   call void @callee_exact_8() at @direct_call <stdin>:{{[0-9]+}}
; DIRECT-CALL-NEXT: Immediate UB detected: The vscale value 4 violates vscale_range(8,8) attribute on @callee_exact_8.
; DIRECT-CALL-NEXT: error: Execution of function 'direct_call' failed.
  call void @callee_exact_8()
  ret void
}

define void @indirect_call() {
; INDIRECT-CALL: Entering function: indirect_call
; INDIRECT-CALL-NEXT:   %p = load ptr, ptr @fp_high_2, align 8 => ptr 0x{{[0-9A-F]+}} [@callee_high_2]
; INDIRECT-CALL-NEXT: Stacktrace:
; INDIRECT-CALL-NEXT: #0   call void %p() at @indirect_call <stdin>:{{[0-9]+}}
; INDIRECT-CALL-NEXT: Immediate UB detected: The vscale value 4 violates vscale_range(1,2) attribute on @callee_high_2.
; INDIRECT-CALL-NEXT: error: Execution of function 'indirect_call' failed.
  %p = load ptr, ptr @fp_high_2
  call void %p()
  ret void
}

define void @decl_call() {
; DECL-CALL: Entering function: decl_call
; DECL-CALL-NEXT: Stacktrace:
; DECL-CALL-NEXT: #0   call void @ext_vscale() at @decl_call <stdin>:{{[0-9]+}}
; DECL-CALL-NEXT: Immediate UB detected: The vscale value 4 violates vscale_range(8,16) attribute on @ext_vscale.
; DECL-CALL-NEXT: error: Execution of function 'decl_call' failed.
  call void @ext_vscale()
  ret void
}

define internal i64 @oracle_vscale() memory(none) nounwind nosync willreturn "oracle-function" vscale_range(8, 16) {
  ret i64 16
}

define void @oracle_call() {
; ORACLE-CALL: Entering function: oracle_call
; ORACLE-CALL-NEXT: Stacktrace:
; ORACLE-CALL-NEXT: #0   %r = call <4 x i32> (ptr, i1, ...) @llvm.speculative.load.v4i32.p0(ptr @buf, i1 false, ptr @oracle_vscale) at @oracle_call <stdin>:{{[0-9]+}}
; ORACLE-CALL-NEXT: Immediate UB detected: The vscale value 4 violates vscale_range(8,16) attribute on @oracle_vscale.
; ORACLE-CALL-NEXT: error: Execution of function 'oracle_call' failed.
  %r = call <4 x i32> (ptr, i1, ...) @llvm.speculative.load.v4i32.p0(ptr @buf, i1 false, ptr @oracle_vscale)
  ret void
}
