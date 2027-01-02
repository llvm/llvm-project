; Check MSVC's /GS (Buffer Security Check) heuristic, selected by the
; "stack-protector-gs-buffer" function attribute.
;
; Under this heuristic an alloca is a GS buffer, and so requires a protector,
; unless the frontend marked it with "stack-protector" metadata saying it is not
; one (2) or opting it out (0). Nothing is inferred from the alloca's type. An
; alloca with no marker is a buffer, so losing a marker can only add protection.
;
; RUN: llc -mtriple=x86_64-pc-windows-msvc < %s | FileCheck %s

declare void @use(ptr)
declare void @make(ptr sret([64 x i8]))

;; --- Unmarked allocas --------------------------------------------------------

; With no marker an alloca is a buffer, whatever its type.
; CHECK-LABEL: unmarked_array:
; CHECK:         __security_cookie
define void @unmarked_array() #0 {
  %a = alloca [64 x i8]
  call void @use(ptr %a)
  ret void
}

; CHECK-LABEL: unmarked_scalar:
; CHECK:         __security_cookie
define void @unmarked_scalar() #0 {
  %a = alloca i32
  call void @use(ptr %a)
  ret void
}

;; --- Not a buffer ------------------------------------------------------------

; Unlike sspstrong, merely taking a local's address does not protect a function
; once the frontend has said it is not a buffer.
; CHECK-LABEL: not_buffer_scalar:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @not_buffer_scalar() #0 {
  %a = alloca i32, !stack-protector !2
  call void @use(ptr %a)
  ret void
}

; The marker is what matters, not the type: an array marked 2 is not protected.
; CHECK-LABEL: not_buffer_array:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @not_buffer_array() #0 {
  %a = alloca [64 x i8], !stack-protector !2
  call void @use(ptr %a)
  ret void
}

; A variadic function is protected like any other, and one with nothing but
; allocas that are not buffers is not.
; CHECK-LABEL: variadic_not_buffer:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @variadic_not_buffer(i32 %n, ...) #0 {
  %a = alloca [64 x i8], !stack-protector !2
  call void @use(ptr %a)
  ret void
}

; An indirect return slot that the frontend says is not a buffer is not
; protected.
; CHECK-LABEL: sret_not_buffer:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @sret_not_buffer() #0 {
  %a = alloca [64 x i8], !stack-protector !2
  call void @make(ptr sret([64 x i8]) %a)
  ret void
}

;; --- Marked as a buffer ------------------------------------------------------

; CHECK-LABEL: marked_small:
; CHECK:         __security_cookie
define void @marked_small() #0 {
  %a = alloca [6 x i8], !stack-protector !1, !stack-protector-layout !3
  call void @use(ptr %a)
  ret void
}

; CHECK-LABEL: marked_large:
; CHECK:         __security_cookie
define void @marked_large() #0 {
  %a = alloca [64 x i8], !stack-protector !1, !stack-protector-layout !4
  call void @use(ptr %a)
  ret void
}

; The mark is what matters, not the type: an i32 carrying it is protected.
; CHECK-LABEL: marked_scalar:
; CHECK:         __security_cookie
define void @marked_scalar() #0 {
  %a = alloca i32, !stack-protector !1, !stack-protector-layout !3
  call void @use(ptr %a)
  ret void
}

; A value this version does not know is read as 1.
; CHECK-LABEL: marked_unknown_value:
; CHECK:         __security_cookie
define void @marked_unknown_value() #0 {
  %a = alloca i32, !stack-protector !6
  call void @use(ptr %a)
  ret void
}

; A marked alloca is protected even when all it does is receive a call's
; indirect return value. cl.exe leaves such a slot alone; the frontend can say
; so by marking it 2.
; CHECK-LABEL: sret_slot:
; CHECK:         __security_cookie
define void @sret_slot() #0 {
  %a = alloca [64 x i8], !stack-protector !1, !stack-protector-layout !4
  call void @make(ptr sret([64 x i8]) %a)
  ret void
}

; CHECK-LABEL: variadic:
; CHECK:         __security_cookie
define void @variadic(i32 %n, ...) #0 {
  %a = alloca [64 x i8], !stack-protector !1, !stack-protector-layout !4
  call void @use(ptr %a)
  ret void
}

;; --- Opt out -----------------------------------------------------------------

; A zero mark opts out, as it does in every other mode.
; CHECK-LABEL: marked_ignore:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @marked_ignore() #0 {
  %a = alloca [64 x i8], !stack-protector !0
  call void @use(ptr %a)
  ret void
}

;; --- Layout metadata ---------------------------------------------------------

; The layout class is not a request for protection: an alloca that is not a
; buffer is not protected however it says it would be laid out.
; CHECK-LABEL: layout_not_buffer:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @layout_not_buffer() #0 {
  %a = alloca [64 x i8], !stack-protector !2, !stack-protector-layout !4
  call void @use(ptr %a)
  ret void
}

; Nor does it override an opt-out.
; CHECK-LABEL: layout_with_ignore:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @layout_with_ignore() #0 {
  %a = alloca [64 x i8], !stack-protector !0, !stack-protector-layout !4
  call void @use(ptr %a)
  ret void
}

; A buffer needs no layout metadata; it is laid out by size.
; CHECK-LABEL: marked_without_layout:
; CHECK:         __security_cookie
define void @marked_without_layout() #0 {
  %a = alloca [64 x i8], !stack-protector !1
  call void @use(ptr %a)
  ret void
}

; An operand that is not "small" or "large" is ignored.
; CHECK-LABEL: marked_bad_layout:
; CHECK:         __security_cookie
define void @marked_bad_layout() #0 {
  %a = alloca [64 x i8], !stack-protector !1, !stack-protector-layout !5
  call void @use(ptr %a)
  ret void
}

;; --- alloca ------------------------------------------------------------------

; The backend does not look at an alloca's element count either: an unmarked
; alloca is a buffer however it is sized, and a marked one is whatever it is
; marked.
; CHECK-LABEL: unmarked_dynamic_alloca:
; CHECK:         __security_cookie
define void @unmarked_dynamic_alloca(i64 %n) #0 {
  %a = alloca i8, i64 %n
  call void @use(ptr %a)
  ret void
}

; CHECK-LABEL: not_buffer_dynamic_alloca:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @not_buffer_dynamic_alloca(i64 %n) #0 {
  %a = alloca i8, i64 %n, !stack-protector !2
  call void @use(ptr %a)
  ret void
}

; CHECK-LABEL: marked_dynamic_alloca:
; CHECK:         __security_cookie
define void @marked_dynamic_alloca(i64 %n) #0 {
  %a = alloca i8, i64 %n, !stack-protector !1, !stack-protector-layout !4
  call void @use(ptr %a)
  ret void
}

; Even a small constant-sized alloca is a GS buffer.
; CHECK-LABEL: marked_small_alloca:
; CHECK:         __security_cookie
define void @marked_small_alloca() #0 {
  %a = alloca i8, i64 3, !stack-protector !1, !stack-protector-layout !3
  call void @use(ptr %a)
  ret void
}

; The GCC-compatible strong heuristic still protects every alloca call.
; CHECK-LABEL: strong_dynamic_alloca:
; CHECK:         __security_cookie
define void @strong_dynamic_alloca(i64 %n) #2 {
  %a = alloca i8, i64 %n
  call void @use(ptr %a)
  ret void
}

;; --- Other modes -------------------------------------------------------------

; sspreq overrides the heuristic entirely.
; CHECK-LABEL: sspreq_wins:
; CHECK:         __security_cookie
define void @sspreq_wins(i32 %n, ...) #1 {
  %a = alloca i32, !stack-protector !2
  call void @use(ptr %a)
  ret void
}

; Without the attribute, sspstrong keeps the GCC-compatible heuristic and does
; protect a small array.
; CHECK-LABEL: strong_still_protects:
; CHECK:         __security_cookie
define void @strong_still_protects() #2 {
  %a = alloca [4 x i8]
  call void @use(ptr %a)
  ret void
}

; The buffer marker is honoured under the other heuristics too: sspstrong would
; not protect this function on its own.
; CHECK-LABEL: strong_honours_buffer:
; CHECK:         __security_cookie
define void @strong_honours_buffer() #2 {
  %a = alloca i32, !stack-protector !1, !stack-protector-layout !3
  store i32 0, ptr %a
  ret void
}

; An alloca that is not a buffer is not protected for being an array, so the
; array rule of sspstrong does not apply to it.
; CHECK-LABEL: strong_not_buffer_array:
; CHECK-NOT:     __security_cookie
; CHECK:       .seh_endproc
define void @strong_not_buffer_array() #2 {
  %a = alloca [4 x i8], !stack-protector !2
  store i8 0, ptr %a
  ret void
}

; The rest of the sspstrong heuristic still applies to it, for instance the
; rule about a local having had its address taken.
; CHECK-LABEL: strong_not_buffer_address_taken:
; CHECK:         __security_cookie
define void @strong_not_buffer_address_taken() #2 {
  %a = alloca i32, !stack-protector !2
  call void @use(ptr %a)
  ret void
}

;; A value too wide for 64 bits is an unknown value too. Truncating it would
;; turn this one into 0, which opts out.
; CHECK-LABEL: wide_value:
; CHECK:         __security_cookie
define void @wide_value() #0 {
  %a = alloca i32, !stack-protector !7
  call void @use(ptr %a)
  ret void
}

attributes #0 = { sspstrong uwtable "stack-protector-gs-buffer"="true" }
attributes #1 = { sspreq uwtable "stack-protector-gs-buffer"="true" }
attributes #2 = { sspstrong uwtable }

!0 = !{i32 0}
!1 = !{i32 1}
!2 = !{i32 2}
!3 = !{!"small"}
!4 = !{!"large"}
!5 = !{!"huge"}
!6 = !{i32 7}
!7 = !{i128 18446744073709551616}
