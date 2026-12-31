;; Test the function attribute "patchable-function-entry".
; RUN: llc -mtriple=sparc < %s | FileCheck %s --check-prefixes=CHECK,V8
; RUN: llc -mtriple=sparcv9 < %s | FileCheck %s --check-prefixes=CHECK,V9
; RUN: llc -mtriple=sparcv9 -filetype=obj < %s | llvm-objdump -d - \
; RUN:   | FileCheck %s --check-prefix=OBJ
; RUN: llc -mtriple=sparc -mcpu=leon3 -mattr=+fix-tn0010 < %s \
; RUN:   | FileCheck %s --check-prefix=TN0010

define void @f0() "patchable-function-entry"="0" {
; CHECK-LABEL: f0:
; CHECK-NEXT:  .Lfunc_begin0:
; CHECK:       ! %bb.0:
; CHECK-NEXT:    retl
; CHECK-NOT:   .section __patchable_function_entries
  ret void
}

define void @f1() "patchable-function-entry"="1" {
; CHECK-LABEL: f1:
; CHECK-NEXT:  .Lfunc_begin1:
; CHECK:       ! %bb.0:
; CHECK-NEXT:    nop
; CHECK-NEXT:    retl
; CHECK-NEXT:    nop
; CHECK:       .section __patchable_function_entries,"awo",@progbits,f1{{$}}
; V8:          .p2align 2
; V8-NEXT:     .word .Lfunc_begin1
; V9:          .p2align 3
; V9-NEXT:     .xword .Lfunc_begin1
  ret void
}

$f5 = comdat any
define void @f5() "patchable-function-entry"="5" comdat {
; CHECK-LABEL:   f5:
; CHECK-NEXT:    .Lfunc_begin2:
; CHECK:         ! %bb.0:
; CHECK-COUNT-5:   nop
; CHECK-NEXT:      retl
; CHECK:         .section __patchable_function_entries,"awoG",@progbits,f5,f5,comdat{{$}}
; V8:            .p2align 2
; V8-NEXT:       .word .Lfunc_begin2
; V9:            .p2align 3
; V9-NEXT:       .xword .Lfunc_begin2
  ret void
}

;; -fpatchable-function-entry=3,2
;; "patchable-function-prefix" emits data before the function entry label.
define void @f3_2() "patchable-function-entry"="1" "patchable-function-prefix"="2" {
; CHECK-LABEL:   .type f3_2,@function
; CHECK-NEXT:    .Ltmp0:
; CHECK-COUNT-2:   nop
; CHECK-NEXT:    f3_2: ! @f3_2
; CHECK:         ! %bb.0:
; CHECK-NEXT:      nop
; V8-NEXT:         add %sp, -112, %sp
; V9-NEXT:         add %sp, -144, %sp
;; .size does not include the prefix.
; CHECK:      .Lfunc_end3:
; CHECK-NEXT: .size f3_2, .Lfunc_end3-f3_2
; CHECK:      .section __patchable_function_entries,"awo",@progbits,f3_2{{$}}
; V8:         .p2align 2
; V8-NEXT:    .word .Ltmp0
; V9:         .p2align 3
; V9-NEXT:    .xword .Ltmp0
  %frame = alloca i8, i32 16
  ret void
}

;; -fpatchable-function-entry=2,2
;; The NOPs before the label don't keep the function from starting with an
;; atomic instruction.
define i32 @f2_2(ptr %p, i32 %v) "patchable-function-entry"="0" "patchable-function-prefix"="2" {
; TN0010-LABEL: f2_2:
; TN0010:       ! %bb.0:
; TN0010-NEXT:    nop
; TN0010-NEXT:    swap [%o0], %o1
  %r = atomicrmw xchg ptr %p, i32 %v monotonic
  ret i32 %r
}

; OBJ:      <f1>:
; OBJ-NEXT:   01 00 00 00   nop
; OBJ-NEXT:   81 c3 e0 08   retl
; OBJ-NEXT:   01 00 00 00   nop
