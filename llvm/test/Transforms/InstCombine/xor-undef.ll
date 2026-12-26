; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; CHECK-LABEL: define{{.*}} @f(
; CHECK: ret <2 x i64> zeroinitializer
define <2 x i64> @f() {
	%tmp = xor <2 x i64> undef, undef
        ret <2 x i64> %tmp
}
