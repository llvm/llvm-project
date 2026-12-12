; RUN: llc < %s -mtriple=sparc | FileCheck %s --check-prefix=ABS32
; RUN: llc < %s -mtriple=sparcv9 | FileCheck %s --check-prefix=ABS64
; RUN: llc < %s -mtriple=sparc -relocation-model=pic | FileCheck %s --check-prefix=PIC
; RUN: llc < %s -mtriple=sparcv9 -relocation-model=pic | FileCheck %s --check-prefix=PIC

; Static code stores absolute addresses in the table. PIC stores offsets from
; the start of the table, which become PC-relative relocations.
; The function is the one in 2007-05-09-JumpTables.ll, which checks the code
; that uses the table.

; ABS32:      .LJTI0_0:
; ABS32-NEXT: .word .LBB0_{{[0-9]+}}
; ABS32-NEXT: .word .LBB0_{{[0-9]+}}
; ABS32-NEXT: .word .LBB0_{{[0-9]+}}
; ABS32-NEXT: .word .LBB0_{{[0-9]+}}

; ABS64:      .LJTI0_0:
; ABS64-NEXT: .xword .LBB0_{{[0-9]+}}
; ABS64-NEXT: .xword .LBB0_{{[0-9]+}}
; ABS64-NEXT: .xword .LBB0_{{[0-9]+}}
; ABS64-NEXT: .xword .LBB0_{{[0-9]+}}

; PIC:      .LJTI0_0:
; PIC-NEXT: .word .LBB0_{{[0-9]+}}-.LJTI0_0
; PIC-NEXT: .word .LBB0_{{[0-9]+}}-.LJTI0_0
; PIC-NEXT: .word .LBB0_{{[0-9]+}}-.LJTI0_0
; PIC-NEXT: .word .LBB0_{{[0-9]+}}-.LJTI0_0


define i32 @foo(i32 %f) nounwind {
entry:
	switch i32 %f, label %bb14 [
		 i32 0, label %UnifiedReturnBlock
		 i32 1, label %bb4
		 i32 2, label %bb7
		 i32 3, label %bb10
	]

bb4:		; preds = %entry
	ret i32 2

bb7:		; preds = %entry
	ret i32 5

bb10:		; preds = %entry
	ret i32 9

bb14:		; preds = %entry
	ret i32 0

UnifiedReturnBlock:		; preds = %entry
	ret i32 1
}
