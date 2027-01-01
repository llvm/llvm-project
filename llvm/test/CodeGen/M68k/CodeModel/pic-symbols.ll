; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68000 -verify-machineinstrs -relocation-model=pic -code-model=medium | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68000 -verify-machineinstrs -relocation-model=pic -code-model=large | FileCheck %s
; RUN: llc < %s -mtriple=m68k-linux-gnu -mcpu=M68020 -verify-machineinstrs -relocation-model=pic -code-model=large | FileCheck %s

; The offset of a symbol from the GOT has no relocation, so it is never used.

; CHECK-NOT: @GOTOFF

@l = internal global i32 0
@g = external global i32

define i32 @local() nounwind {
; CHECK-LABEL: local:
; CHECK: (l,%pc)
  %v = load volatile i32, ptr @l
  ret i32 %v
}

define i32 @global() nounwind {
; CHECK-LABEL: global:
; CHECK: (g@GOTPCREL,%pc)
  %v = load volatile i32, ptr @g
  ret i32 %v
}

define i32 @table(i32 %i) nounwind {
; CHECK-LABEL: table:
; CHECK: (.LJTI2_0,%pc)
; CHECK: .LJTI2_0:
; CHECK-NEXT: .long .LBB2_{{[0-9]+}}-.LJTI2_0
entry:
  switch i32 %i, label %d [ i32 0, label %a
                            i32 1, label %b
                            i32 2, label %c
                            i32 3, label %e
                            i32 4, label %f ]
a:
  ret i32 7
b:
  ret i32 35
c:
  ret i32 -4
d:
  ret i32 91
e:
  ret i32 18
f:
  ret i32 63
}
