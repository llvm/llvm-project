; RUN: llc -mtriple=arm64-apple-macosx -o - %s | FileCheck %s --check-prefix=MACHO
; RUN: llc -mtriple=aarch64-linux-gnu -o - %s | FileCheck %s --check-prefix=ELF

; A function with a variable-sized object and a realigned stack reaches its
; locals through the frame base pointer (X19 on AArch64), which frame lowering
; writes in the prologue with `mov x19, sp`. The register allocator reserves
; X19 and relies on it surviving every call, so a function that is given this
; register MUST preserve it for its caller.
;
; preserve_none's callee-saved set is CSR_AArch64_NoneRegs == (add LR, FP) and
; omits X19. Without frame lowering saving the base pointer regardless of the
; convention's callee-saved set, the prologue's `mov x19, sp` destroys the
; caller's base pointer (the same physical register) and the caller reads its
; locals through a dead register -- a segfault with no diagnostic.
;
; Frame lowering now saves and restores the base pointer whenever the function
; has one and the convention does not already preserve it. On MachO the GPR
; callee-saves must come in pairs for compact unwind, so X19 is saved together
; with its pair X20; on ELF it is saved on its own.

define preserve_nonecc void @pn_bp(i64 %n) {
; MACHO-LABEL: pn_bp:
; MACHO:         stp x20, x19, [sp
; MACHO:         mov x19, sp
; MACHO:         ldp x20, x19, [sp
; MACHO:         ret
;
; ELF-LABEL: pn_bp:
; ELF:         str x19, [sp
; ELF:         mov x19, sp
; ELF:         ldr x19, [sp
; ELF:         ret
entry:
  %p = alloca i32, i64 %n            ; variable-sized object -> base pointer
  %q = alloca i32, align 64          ; over-aligned local   -> realignment
  call void @sink(ptr %p, ptr %q)
  ret void
}

; The control: the same body under the platform convention, where X19 is
; callee-saved already and the prologue brackets it. This confirms the base
; pointer is a real X19 user and the check above is not vacuous.

define void @c_bp(i64 %n) {
; MACHO-LABEL: c_bp:
; MACHO:         stp x20, x19, [sp
; MACHO:         mov x19, sp
; MACHO:         ldp x20, x19, [sp
; MACHO:         ret
;
; ELF-LABEL: c_bp:
; ELF:         str x19, [sp
; ELF:         mov x19, sp
; ELF:         ldr x19, [sp
; ELF:         ret
entry:
  %p = alloca i32, i64 %n
  %q = alloca i32, align 64
  call void @sink(ptr %p, ptr %q)
  ret void
}

declare void @sink(ptr, ptr)
