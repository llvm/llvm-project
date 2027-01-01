; RUN: llc < %s -mtriple=avr -mcpu=atmega328p | FileCheck %s

; Load a flash pointer from flash.
define ptr addrspace(1) @load_flash_pointer(ptr addrspace(1) %p) addrspace(1) {
; CHECK-LABEL: load_flash_pointer:
; CHECK:       movw r30, r24
; CHECK-NEXT:  lpm r24, Z+
; CHECK-NEXT:  lpm r25, Z
; CHECK-NEXT:  ret
  %v = load ptr addrspace(1), ptr addrspace(1) %p, align 1
  ret ptr addrspace(1) %v
}
