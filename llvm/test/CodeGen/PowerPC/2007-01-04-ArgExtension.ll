; RUN: llc -verify-machineinstrs < %s -mtriple=ppc32-- | FileCheck %s

; CHECK-LABEL: p1:
; CHECK: extsb
; CHECK: extsh
define i32 @p1(i8 %c, i16 %s) {
entry:
        %tmp = sext i8 %c to i32                ; <i32> [#uses=1]
        %tmp1 = sext i16 %s to i32              ; <i32> [#uses=1]
        %tmp2 = add i32 %tmp1, %tmp             ; <i32> [#uses=1]
        ret i32 %tmp2
}
