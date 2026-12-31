; RUN: llc < %s -mtriple=thumbv7-linux-gnueabi | FileCheck %s
; RUN: llc < %s -mtriple=thumbv7-linux-gnueabi \
; RUN:   -relocation-model=pic | FileCheck --check-prefix=PIC %s


@i = dso_local thread_local global i32 15		; <ptr> [#uses=2]

; CHECK-LABEL: f:
; CHECK: __aeabi_read_tp
; CHECK: i(TPOFF)
; PIC-LABEL: f:
; PIC: __tls_get_addr
define dso_local i32 @f() {
entry:
	%tmp1 = load i32, ptr @i		; <i32> [#uses=1]
	ret i32 %tmp1
}

define dso_local ptr @g() {
entry:
	ret ptr @i
}
