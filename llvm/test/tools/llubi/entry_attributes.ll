; RUN: llubi --verbose --entry-function=param_poison_attrs < %s 2>&1 | FileCheck %s --check-prefix=PARAM-POISON
; RUN: llubi --verbose --entry-function=param_align_fail < %s 2>&1 | FileCheck %s --check-prefix=PARAM-ALIGN
; RUN: llubi --verbose --entry-function=param_valid_attrs < %s 2>&1 | FileCheck %s --check-prefix=PARAM-VALID
; RUN: not llubi --verbose --entry-function=param_noundef_ub < %s 2>&1 | FileCheck %s --check-prefix=PARAM-NOUNDEF
; RUN: not llubi --verbose --entry-function=param_deref_ub < %s 2>&1 | FileCheck %s --check-prefix=PARAM-DEREF
; RUN: llubi --verbose --entry-function=param_byval_valid < %s 2>&1 | FileCheck %s --check-prefix=PARAM-BYVAL
; RUN: not llubi --verbose --entry-function=param_byval_tail_call_ub < %s 2>&1 | FileCheck %s --check-prefix=PARAM-BYVAL-TAIL
; RUN: not llubi --verbose --entry-function=param_byval_null_ub < %s 2>&1 | FileCheck %s --check-prefix=PARAM-BYVAL-NULL
; RUN: not llubi --verbose --entry-function=ret_range_poison < %s 2>&1 | FileCheck %s --check-prefix=RET-RANGE
; RUN: not llubi --verbose --entry-function=ret_noundef_ub < %s 2>&1 | FileCheck %s --check-prefix=RET-NOUNDEF
; RUN: not llubi --verbose --entry-function=ret_deref_alloca_ub < %s 2>&1 | FileCheck %s --check-prefix=RET-DEREF
; RUN: not llubi --verbose --entry-function=entry_noreturn_ub < %s 2>&1 | FileCheck %s --check-prefix=NORETURN

define void @param_poison_attrs(i32 range(i32 4, 8) %a, ptr nonnull %p, float nofpclass(zero) %f) {
; PARAM-POISON: Entering function: param_poison_attrs
; PARAM-POISON-NEXT:   i32 %a = poison
; PARAM-POISON-NEXT:   ptr %p = poison
; PARAM-POISON-NEXT:   float %f = poison
; PARAM-POISON-NEXT:   ret void
; PARAM-POISON-NEXT: Exiting function: param_poison_attrs
  ret void
}

define i32 @param_align_fail(i32 %argc, ptr align 16 %argv) {
; PARAM-ALIGN: Entering function: param_align_fail
; PARAM-ALIGN-NEXT:   i32 %argc = i32 1
; PARAM-ALIGN-NEXT:   ptr %argv = poison
; PARAM-ALIGN-NEXT:   ret i32 0
; PARAM-ALIGN-NEXT: Exiting function: param_align_fail
  ret i32 0
}

define i32 @param_valid_attrs(i32 noundef range(i32 1, 10) %argc, ptr noundef nonnull align 8 dereferenceable(8) %argv) {
; PARAM-VALID: Entering function: param_valid_attrs
; PARAM-VALID-NEXT:   i32 %argc = i32 1
; PARAM-VALID-NEXT:   ptr %argv = ptr 0x8 [argv]
; PARAM-VALID-NEXT:   ret i32 0
; PARAM-VALID-NEXT: Exiting function: param_valid_attrs
  ret i32 0
}

define void @param_noundef_ub(i32 noundef range(i32 4, 8) %a) {
; PARAM-NOUNDEF-NOT: Entering function:
; PARAM-NOUNDEF-NOT: Stacktrace:
; PARAM-NOUNDEF: Immediate UB detected: The value poison violates noundef attribute.
; PARAM-NOUNDEF-NEXT: error: Execution of function 'param_noundef_ub' failed.
  ret void
}

define void @param_deref_ub(ptr dereferenceable(4) %p) {
; PARAM-DEREF-NOT: Entering function:
; PARAM-DEREF-NOT: Stacktrace:
; PARAM-DEREF: Immediate UB detected: The value ptr 0x0 [nullary] violates dereferenceable(4) attribute.
; PARAM-DEREF-NEXT: error: Execution of function 'param_deref_ub' failed.
  ret void
}

define void @noop() {
  ret void
}

define i32 @param_byval_valid(i32 %argc, ptr byval(ptr) %argv) {
; PARAM-BYVAL: Entering function: param_byval_valid
; PARAM-BYVAL-NEXT:   i32 %argc = i32 1
; PARAM-BYVAL-NEXT:   ptr %argv = ptr 0x28 [argv]
; PARAM-BYVAL-NEXT: Entering function: noop
; PARAM-BYVAL-NEXT:   ret void
; PARAM-BYVAL-NEXT: Exiting function: noop
; PARAM-BYVAL-NEXT:   tail call void @noop()
; PARAM-BYVAL-NEXT:   %p = load ptr, ptr %argv, align 8 => ptr 0x20 [argv_str]
; PARAM-BYVAL-NEXT:   store ptr null, ptr %argv, align 8
; PARAM-BYVAL-NEXT:   %p2 = load ptr, ptr %argv, align 8 => ptr 0x0 [nullary]
; PARAM-BYVAL-NEXT:   ret i32 0
; PARAM-BYVAL-NEXT: Exiting function: param_byval_valid
  tail call void @noop()
  %p = load ptr, ptr %argv
  store ptr null, ptr %argv
  %p2 = load ptr, ptr %argv
  ret i32 0
}

define i32 @read(ptr %p) {
  %v = load i32, ptr %p
  ret i32 %v
}

define i32 @param_byval_tail_call_ub(i32 %argc, ptr byval(i32) %argv) {
; PARAM-BYVAL-TAIL: Entering function: param_byval_tail_call_ub
; PARAM-BYVAL-TAIL-NEXT:   i32 %argc = i32 1
; PARAM-BYVAL-TAIL-NEXT:   ptr %argv = ptr [[ADDR:0x[0-9A-F]+]] [argv]
; PARAM-BYVAL-TAIL-NEXT: Entering function: read
; PARAM-BYVAL-TAIL-NEXT:   ptr %p = ptr [[ADDR]] [argv (inaccessible)]
; PARAM-BYVAL-TAIL-NEXT: Stacktrace:
; PARAM-BYVAL-TAIL-NEXT: #0   %v = load i32, ptr %p, align 4 at @read <stdin>:{{[0-9]+}}
; PARAM-BYVAL-TAIL-NEXT: #1   %v = tail call i32 @read(ptr %argv) at @param_byval_tail_call_ub <stdin>:{{[0-9]+}}
; PARAM-BYVAL-TAIL-NEXT: Immediate UB detected: Try to access an inaccessible memory object: ptr [[ADDR]] [argv (inaccessible)].
; PARAM-BYVAL-TAIL-NEXT: error: Execution of function 'param_byval_tail_call_ub' failed.
  %v = tail call i32 @read(ptr %argv)
  ret i32 %v
}

define void @param_byval_null_ub(ptr byval(i32) %p) {
; PARAM-BYVAL-NULL-NOT: Entering function:
; PARAM-BYVAL-NULL-NOT: Stacktrace:
; PARAM-BYVAL-NULL: Immediate UB detected: Invalid memory access via a pointer with nullary provenance.
; PARAM-BYVAL-NULL-NEXT: error: Execution of function 'param_byval_null_ub' failed.
  ret void
}

define range(i32 0, 2) i32 @ret_range_poison() {
; RET-RANGE: Entering function: ret_range_poison
; RET-RANGE-NEXT:   ret i32 5
; RET-RANGE-NEXT: Exiting function: ret_range_poison
; RET-RANGE-NEXT: error: Execution of function 'ret_range_poison' resulted in poison return value.
  ret i32 5
}

define noundef i32 @ret_noundef_ub() {
; RET-NOUNDEF: Entering function: ret_noundef_ub
; RET-NOUNDEF-NEXT:   ret i32 poison
; RET-NOUNDEF-NEXT: Exiting function: ret_noundef_ub
; RET-NOUNDEF-NEXT: Immediate UB detected: The value poison violates noundef attribute.
; RET-NOUNDEF-NEXT: error: Execution of function 'ret_noundef_ub' failed.
  ret i32 poison
}

define dereferenceable(4) ptr @ret_deref_alloca_ub() {
; RET-DEREF: Entering function: ret_deref_alloca_ub
; RET-DEREF-NEXT:   %a = alloca i32, align 4 => ptr 0x8 [a]
; RET-DEREF-NEXT:   ret ptr %a
; RET-DEREF-NEXT: Exiting function: ret_deref_alloca_ub
; RET-DEREF-NEXT: Immediate UB detected: The value ptr 0x8 [a (dangling)] violates dereferenceable(4) attribute.
; RET-DEREF-NEXT: error: Execution of function 'ret_deref_alloca_ub' failed.
  %a = alloca i32
  ret ptr %a
}

define void @entry_noreturn_ub() noreturn {
; NORETURN: Entering function: entry_noreturn_ub
; NORETURN-NEXT:   ret void
; NORETURN-NEXT: Exiting function: entry_noreturn_ub
; NORETURN-NEXT: Immediate UB detected: Return from a noreturn function/callsite.
; NORETURN-NEXT: error: Execution of function 'entry_noreturn_ub' failed.
  ret void
}
