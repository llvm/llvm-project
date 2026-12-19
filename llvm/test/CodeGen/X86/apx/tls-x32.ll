; RUN: llc %s -mtriple=x86_64-linux-gnux32 -mattr=+egpr,+ndd,+nf \
; RUN:   --relocation-model=pic -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s

; x32 reaches an initial-exec TLS variable with a 32-bit add, so the
; "Suppress APX for relocation" pass has to cover the 32-bit forms as well.
; Without that, R_X86_64_GOTTPOFF lands on an EVEX (NDD or NF) instruction,
; which a linker without APX support relaxes by rewriting the opcode byte,
; producing an invalid EVEX instruction.

; CHECK-LABEL: <g>:
; CHECK-NOT: {nf}
; CHECK: movl (%rip), %edi
; CHECK-NEXT: R_X86_64_GOTTPOFF x-0x4
; CHECK-NOT: {nf}
; CHECK: addl (%rip), %esi
; CHECK-NEXT: R_X86_64_GOTTPOFF y-0x4

@x = thread_local(initialexec) global i32 1
@y = thread_local(initialexec) global i32 2

declare void @use(ptr, ptr)

define void @g() {
  call void @use(ptr @x, ptr @y)
  ret void
}
