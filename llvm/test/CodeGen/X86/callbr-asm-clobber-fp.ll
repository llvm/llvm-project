; RUN: split-file %s %t
; RUN: not llc -mtriple=x86_64-unknown-linux-gnu -verify-machineinstrs \
; RUN:   -o /dev/null %t/fp.ll 2>&1 \
; RUN:   | FileCheck %t/fp.ll --implicit-check-not=error:
; RUN: not llc -mtriple=i386-pc-windows-gnu -verify-machineinstrs \
; RUN:   -o /dev/null %t/bp.ll 2>&1 \
; RUN:   | FileCheck %t/bp.ll --implicit-check-not=error:

; An asm that clobbers the frame or base pointer while the function uses it, or
; that takes an input in one, has the register saved before the asm, or before
; the input's copy, and restored after it. An asm goto can't have that: it can
; leave for an indirect target from inside the asm, so there's no one place
; after it for the restore, and an indirect path would run with the wrong
; register (#233074). Report an error instead, as GCC does for the frame
; pointer. callbr-asm-clobber-fp-saved.ll has the asms that need no error.

;--- fp.ll
declare void @use(ptr)

; CHECK: error: asm goto cannot use or clobber the frame pointer
define void @test_asm_goto_clobbers_fp() "frame-pointer"="all" {
entry:
  %x = alloca i32, align 4
  callbr void asm sideeffect "", "!i,~{rbp},~{dirflag},~{fpsr},~{flags}"()
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  call void @use(ptr %x)
  ret void
}

; Reading the frame pointer before the asm, as llvm.frameaddress does, doesn't
; make the asm's clobber of it harmless.
; CHECK: error: asm goto cannot use or clobber the frame pointer
define void @test_asm_goto_clobbers_fp_after_read() "frame-pointer"="all" {
entry:
  %x = alloca i32, align 4
  %fa = call ptr @llvm.frameaddress.p0(i32 0)
  callbr void asm sideeffect "", "r,!i,~{rbp},~{dirflag},~{fpsr},~{flags}"(ptr %fa)
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  call void @use(ptr %x)
  ret void
}

; An input in the frame pointer register overwrites it for the asm.
; CHECK: error: asm goto cannot use or clobber the frame pointer
define void @test_asm_goto_fp_input(i64 %v) "frame-pointer"="all" {
entry:
  %x = alloca i32, align 4
  callbr void asm sideeffect "", "{rbp},!i,~{dirflag},~{fpsr},~{flags}"(i64 %v)
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  call void @use(ptr %x)
  ret void
}

;--- bp.ll
; The stack is only 4-byte aligned here, so a dynamic alloca with 16-byte
; alignment needs a base pointer, esi. ELF targets don't use one when an asm
; clobbers it.
declare void @use(ptr)

; CHECK: error: asm goto cannot use or clobber the base pointer
define void @test_asm_goto_clobbers_bp(i32 %n) {
entry:
  %x = alloca i8, i32 %n, align 16
  callbr void asm sideeffect "", "!i,~{esi},~{dirflag},~{fpsr},~{flags}"()
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  ret void
}

; CHECK: error: asm goto cannot use or clobber the frame and base pointers
define void @test_asm_goto_clobbers_fp_and_bp(i32 %n) {
entry:
  %x = alloca i8, i32 %n, align 16
  callbr void asm sideeffect "", "!i,~{ebp},~{esi},~{dirflag},~{fpsr},~{flags}"()
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  ret void
}

; Only the base pointer needs a restore here. The asm reads the frame pointer,
; which llvm.frameaddress gives it, but doesn't clobber it.
; CHECK: error: asm goto cannot use or clobber the base pointer
define void @test_asm_goto_clobbers_bp_after_fp_read(i32 %n) {
entry:
  %x = alloca i8, i32 %n, align 16
  %fa = call ptr @llvm.frameaddress.p0(i32 0)
  callbr void asm sideeffect "", "r,!i,~{esi},~{dirflag},~{fpsr},~{flags}"(ptr %fa)
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  ret void
}

; An input in the base pointer register overwrites it for the asm.
; CHECK: error: asm goto cannot use or clobber the base pointer
define void @test_asm_goto_bp_input(i32 %n, i32 %v) {
entry:
  %x = alloca i8, i32 %n, align 16
  callbr void asm sideeffect "", "{esi},!i,~{dirflag},~{fpsr},~{flags}"(i32 %v)
          to label %a [label %b]
a:
  call void @use(ptr %x)
  ret void
b:
  ret void
}
