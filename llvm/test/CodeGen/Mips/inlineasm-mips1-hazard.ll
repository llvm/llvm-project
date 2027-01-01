; RUN: llc -mtriple=mips -mcpu=mips1 -filetype=obj < %s \
; RUN:   | llvm-objdump -d -z --no-show-raw-insn - | FileCheck %s

; Inline assembly is assembled in .set reorder mode, so hazards inside it get
; nops, and so does a load at its end before the code that follows. HI/LO
; hazards across either end of inline assembly get nops too.

define void @load_at_end(ptr %p) {
; CHECK-LABEL: <load_at_end>:
; CHECK:         lw $2, 0x0($4)
; CHECK-NEXT:    nop
; CHECK-NEXT:    addiu $1, $2, 0x1
; CHECK-NEXT:    jr $ra
; CHECK-NEXT:    sw $1, 0x0($4)
  %v = call i32 asm sideeffect "lw $0, 0($1)", "={$2},r"(ptr %p)
  %r = add i32 %v, 1
  store i32 %r, ptr %p
  ret void
}

define i32 @load_use(ptr %p) {
; CHECK-LABEL: <load_use>:
; CHECK:         lw $2, 0x0($4)
; CHECK-NEXT:    nop
; CHECK-NEXT:    addu $2, $2, $2
  %v = call i32 asm sideeffect "lw $0, 0($1)\0Aaddu $0, $0, $0", "={$2},r"(ptr %p)
  ret i32 %v
}

; An mflo at the end of inline assembly, then a multiply.
define i32 @asm_read_then_mult(i32 %c) {
; CHECK-LABEL: <asm_read_then_mult>:
; CHECK:         mflo $2
; CHECK-NEXT:    nop
; CHECK-NEXT:    nop
; CHECK-NEXT:    mult $2, $4
; CHECK-NEXT:    mflo $2
; The ~{$1} clobber keeps the output off $at, which the assembler warns about.
  %lo = call i32 asm sideeffect "mflo $0", "=r,~{$1}"()
  %m = mul i32 %lo, %c
  ret i32 %m
}

; An mfhi, then inline assembly that writes LO.
define i32 @read_then_asm_write(i32 %a, i32 %b) {
; CHECK-LABEL: <read_then_asm_write>:
; CHECK:         multu $4, $5
; CHECK-NEXT:    mfhi $2
; CHECK-NEXT:    nop
; CHECK-NEXT:    nop
; CHECK-NEXT:    mtlo $5
  %a64 = zext i32 %a to i64
  %b64 = zext i32 %b to i64
  %p = mul i64 %a64, %b64
  %h64 = lshr i64 %p, 32
  %h = trunc i64 %h64 to i32
  call void asm sideeffect "mtlo $0", "r,~{lo},~{hi}"(i32 %b)
  ret i32 %h
}

; The same, with inline assembly that writes LO without saying so.
define i32 @read_then_asm_write_undeclared(i32 %a, i32 %b) {
; CHECK-LABEL: <read_then_asm_write_undeclared>:
; CHECK:         multu $4, $5
; CHECK-NEXT:    mfhi $2
; CHECK-NEXT:    nop
; CHECK-NEXT:    nop
; CHECK-NEXT:    mtlo $5
  %a64 = zext i32 %a to i64
  %b64 = zext i32 %b to i64
  %p = mul i64 %a64, %b64
  %h64 = lshr i64 %p, 32
  %h = trunc i64 %h64 to i32
  call void asm sideeffect "mtlo $0", "r"(i32 %b)
  ret i32 %h
}
