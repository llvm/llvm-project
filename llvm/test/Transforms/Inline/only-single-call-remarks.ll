; RUN: opt -S -passes='cgscc(inline<only-single-call>)' \
; RUN:     -pass-remarks-missed=inline -inline-remark-attribute < %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix=ONLY-EARLY

; RUN: opt -disable-output -passes='cgscc(inline<only-single-call>),cgscc(inline)' \
; RUN:     -pass-remarks-missed=inline < %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix=TWO-PASS

; RUN: opt -disable-output -passes='cgscc(inline<only-single-call>),cgscc(inline)' \
; RUN:     -cgscc-inline-replay=/dev/null -pass-remarks-missed=inline < %s 2>&1 \
; RUN:     | FileCheck %s --check-prefix=TWO-PASS

; RUN: opt -disable-output -passes='cgscc(inline<only-single-call>,function(sroa,instcombine)),cgscc(inline)' \
; RUN:     -pass-remarks=inline -pass-remarks-missed=inline \
; RUN:     < %s 2>&1 | FileCheck %s --check-prefix=SIMPLIFY

; ONLY-EARLY-NOT: remark:
; ONLY-EARLY-NOT: inline-remark

; TWO-PASS: remark: <unknown>:0:0: 'callee_costly' not inlined into 'caller_costly' because too costly to inline
; TWO-PASS-NOT: 'callee_costly' not inlined into 'caller_costly'

; SIMPLIFY-NOT: 'callee_simplifiable' not inlined into 'caller_simplifiable'
; SIMPLIFY: remark: <unknown>:0:0: 'callee_simplifiable' inlined into 'caller_simplifiable'
; SIMPLIFY-NOT: 'callee_simplifiable' not inlined into 'caller_simplifiable'

define i32 @caller_costly(i32 %x) {
  %r = call i32 @callee_costly(i32 %x) "function-inline-cost"="20000"
  ret i32 %r
}

define internal i32 @callee_costly(i32 %x) {
  %a = add i32 %x, 1
  ret i32 %a
}

define i32 @caller_simplifiable(i1 %cond, i32 %x) {
  br i1 %cond, label %hot, label %cold, !prof !0

hot:
  ret i32 %x

cold:
  %r = call i32 @callee_simplifiable(i32 %x)
  ret i32 %r
}

define internal i32 @callee_simplifiable(i32 %x) {
  %p = alloca i32, align 4
  store i32 %x, ptr %p, align 4
  %v0 = load i32, ptr %p, align 4
  %v1 = add i32 %v0, 1
  %v2 = add i32 %v1, 2
  %v3 = add i32 %v2, 3
  %v4 = add i32 %v3, 4
  %v5 = add i32 %v4, 5
  %v6 = add i32 %v5, 6
  %v7 = add i32 %v6, 7
  %v8 = add i32 %v7, 8
  %v9 = add i32 %v8, 9
  %v10 = add i32 %v9, 10
  %v11 = add i32 %v10, 11
  %v12 = add i32 %v11, 12
  ret i32 %v12
}

!0 = !{!"branch_weights", i32 1000, i32 1}
