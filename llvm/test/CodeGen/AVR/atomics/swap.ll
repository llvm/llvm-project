; RUN: llc -mattr=avr6 < %s -mtriple=avr | FileCheck %s

; CHECK-LABEL: atomic_swap8
; CHECK:      in r0, 63
; CHECK-NEXT: cli
; CHECK-NEXT: ld [[OLD:r[0-9]+]], [[RR:(X|Y|Z)]]
; CHECK-NEXT: out 63, r0
; CHECK:      in r0, 63
; CHECK-NEXT: cli
; CHECK-NEXT: ld [[RD:r[0-9]+]], [[RR]]
; CHECK-NEXT: cp [[RD]], [[OLD]]
; CHECK-NEXT: brne [[DONE:.LBB[0-9_]+]]
; CHECK:      st [[RR]], [[RR1:r[0-9]+]]
; CHECK-NEXT: [[DONE]]:
; CHECK:      out 63, r0
define i8 @atomic_swap8(ptr %foo) {
  %val = atomicrmw xchg ptr %foo, i8 13 seq_cst
  ret i8 %val
}

; CHECK-LABEL: atomic_swap16
; CHECK:      in r0, 63
; CHECK-NEXT: cli
; CHECK-NEXT: ld [[OLDL:r[0-9]+]], [[RR:(X|Y|Z)]]
; CHECK-NEXT: ldd [[OLDH:r[0-9]+]], [[RR]]+1
; CHECK-NEXT: out 63, r0
; CHECK:      in r0, 63
; CHECK-NEXT: cli
; CHECK-NEXT: ld [[RDL:r[0-9]+]], [[RR]]
; CHECK-NEXT: ldd [[RDH:r[0-9]+]], [[RR]]+1
; CHECK-NEXT: cp [[RDL]], [[OLDL]]
; CHECK-NEXT: cpc [[RDH]], [[OLDH]]
; CHECK-NEXT: brne [[DONE:.LBB[0-9_]+]]
; CHECK:      std [[RR]]+1, [[RR1H:r[0-9]+]]
; CHECK-NEXT: st [[RR]], [[RR1L:r[0-9]+]]
; CHECK-NEXT: [[DONE]]:
; CHECK:      out 63, r0
define i16 @atomic_swap16(ptr %foo) {
  %val = atomicrmw xchg ptr %foo, i16 13 seq_cst
  ret i16 %val
}

; CHECK-LABEL: atomic_swap32
; CHECK: call __atomic_exchange_4
define i32 @atomic_swap32(ptr %foo) {
  %val = atomicrmw xchg ptr %foo, i32 13 seq_cst
  ret i32 %val
}

; CHECK-LABEL: atomic_swap64
; CHECK: call __atomic_exchange_8
define i64 @atomic_swap64(ptr %foo) {
  %val = atomicrmw xchg ptr %foo, i64 13 seq_cst
  ret i64 %val
}

