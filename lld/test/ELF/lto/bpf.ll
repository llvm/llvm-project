; REQUIRES: bpf
;; Test we can infer the e_machine value EM_BPF from a bitcode file.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llvm-as el.ll -o el.bc
; RUN: ld.lld -r el.bc -o el
; RUN: llvm-readobj -h el | FileCheck %s --check-prefixes=CHECK,LE
; RUN: llvm-as eb.ll -o eb.bc
; RUN: ld.lld -r eb.bc -o eb
; RUN: llvm-readobj -h eb | FileCheck %s --check-prefixes=CHECK,BE

; CHECK:  Class: 64-bit
; LE:     DataEncoding: LittleEndian
; BE:     DataEncoding: BigEndian
; CHECK:  Machine: EM_BPF

;; For BPF, LTO does not place each function/variable in its own section:
;; libbpf requires subprograms to be in .text and treats .data.*, .rodata.*
;; and .bss.* sections as separate maps.
; RUN: llvm-as sec.ll -o sec.bc
; RUN: ld.lld -r el.bc sec.bc -o sec.o
; RUN: llvm-readelf -S sec.o | FileCheck %s --check-prefix=SEC
; RUN: llvm-objdump -dr sec.o | FileCheck %s --check-prefix=DISASM

; SEC:      .text   PROGBITS
; SEC-NEXT: .rel.text
; SEC-NEXT: xdp     PROGBITS
; SEC-NEXT: .relxdp
; SEC-NEXT: .data   PROGBITS
; SEC-NEXT: .rodata PROGBITS
; SEC-NEXT: .bss    NOBITS

; DISASM:      <prog>:
; DISASM:      call
; DISASM-NEXT: R_BPF_64_32 .text{{$}}
; DISASM:      call
; DISASM-NEXT: R_BPF_64_32 gfunc

;--- el.ll
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfel"

define void @_start() {
  ret void
}

;--- eb.ll
target datalayout = "E-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfeb"

define void @_start() {
  ret void
}

;--- sec.ll
target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
target triple = "bpfel"

@gv = dso_local global i32 1
@cv = dso_local constant i32 2
@bv = internal global i32 0

define internal i32 @lfunc(i32 %x) noinline {
  %v = load volatile i32, ptr @bv
  %r = add i32 %x, %v
  ret i32 %r
}

define dso_local i32 @gfunc(i32 %x) noinline {
  %v = load volatile i32, ptr @gv
  %c = load volatile i32, ptr @cv
  %m = mul i32 %x, %v
  %r = add i32 %m, %c
  ret i32 %r
}

define dso_local i32 @prog(ptr %ctx) section "xdp" {
  %a = call i32 @lfunc(i32 1)
  %b = call i32 @gfunc(i32 %a)
  ret i32 %b
}
