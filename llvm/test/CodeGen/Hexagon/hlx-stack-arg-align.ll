; RUN: llc -mtriple=hexagon -mcpu=hexagonv85 -mattr=+hvxv85,+hvx-length128b,+hlx < %s | FileCheck %s --check-prefixes=CHECK,HLX
; RUN: llc -mtriple=hexagon -mcpu=hexagonv85 -mattr=+hvxv85,+hvx-length128b < %s | FileCheck %s
; RUN: llc -mtriple=hexagon -mcpu=hexagonv85 -mattr=+hvxv85,+hvx-length128b,+hlx -stop-before=prolog-epilog < %s \
; RUN:   | llc -mtriple=hexagon -mcpu=hexagonv85 -mattr=+hvxv85,+hvx-length128b,+hlx -x mir -run-pass=prolog-epilog \
; RUN:   | FileCheck %s --check-prefix=MIR

; With +hlx, the scalar stack alignment is recomputed from the frame objects to
; skip the 2048-byte HLX objects on the VTCM stack. Outgoing stack arguments
; and alignstack need alignment that is not tied to a frame object; check that
; the frame is still realigned, as without +hlx. Incoming stack arguments are
; aligned by the caller and are not covered here.
; The MIR RUN checks that the alignment survives MIR serialization.
; The CHECKs are hand-written; do not regenerate them.

%struct.V = type { <32 x i32> }

declare void @use(ptr)
declare void @use_hlx(ptr)
declare void @take_byval(ptr byval(%struct.V) align 128)
declare void @take_vecs(<32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>, <32 x i32>)

; Outgoing HVX vector on the stack (the 17th vector argument): stored with
; vmem(r29+#0).
; CHECK-LABEL: pass_vecs:
; CHECK: r29 = and(r29,#-128)
; CHECK: vmem(r29+#0) =
; MIR-LABEL: name: pass_vecs
; MIR: outgoingArgAlign: 128
; MIR: $r29 = A2_andir $r29, -128
define void @pass_vecs(<32 x i32> %x) {
  call void @take_vecs(<32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x)
  ret void
}

; Outgoing byval copy with 128-byte alignment.
; CHECK-LABEL: pass_byval:
; CHECK: r29 = and(r29,#-128)
; CHECK: call take_byval
; MIR-LABEL: name: pass_byval
; MIR: outgoingArgAlign: 128
; MIR: $r29 = A2_andir $r29, -128
define void @pass_byval(ptr %p) {
  call void @take_byval(ptr byval(%struct.V) align 128 %p)
  ret void
}

; An incoming byval argument passed on as byval: the outgoing copy needs the
; alignment.
; CHECK-LABEL: fwd_byval:
; CHECK: r29 = and(r29,#-128)
; CHECK: call take_byval
define void @fwd_byval(ptr byval(%struct.V) align 128 %a) {
  call void @take_byval(ptr byval(%struct.V) align 128 %a)
  ret void
}

; CHECK-LABEL: align_stack:
; CHECK: r29 = and(r29,#-64)
; MIR-LABEL: name: align_stack
; MIR: $r29 = A2_andir $r29, -64
define void @align_stack(ptr %p) alignstack(64) {
  call void @use(ptr %p)
  ret void
}

; An HLX local on the VTCM stack plus an HVX stack argument: the scalar stack
; is realigned to 128 only, not to the 2048 alignment of the HLX object.
; HLX-LABEL: hlx_local_and_vecs:
; HLX: vallocframe
; HLX: r29 = and(r29,#-128)
; HLX-NOT: -2048
; HLX: vmem(r29+#0) =
; HLX-LABEL: .Lfunc_end
define void @hlx_local_and_vecs(<32 x i32> %x) {
  %l = alloca <512 x i32>, align 2048
  call void @use_hlx(ptr %l)
  call void @take_vecs(<32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x, <32 x i32> %x)
  ret void
}
