; Test the trap emitted after a noreturn call for each exception model.
; Windows unwind info needs a trap only when the call would otherwise end a
; function or funclet.

; RUN: split-file %s %t
; RUN: llc -mtriple=aarch64-windows-gnu < %t/noreturn.ll | FileCheck --check-prefix=SEH %s
; RUN: llc -mtriple=aarch64-windows-gnu -trap-unreachable < %t/noreturn.ll | FileCheck --check-prefix=SEH %s
; RUN: llc -mtriple=aarch64-windows-gnu -exception-model=dwarf < %t/noreturn.ll | FileCheck --check-prefix=DWARF %s
; RUN: llc -mtriple=aarch64-linux-gnu < %t/noreturn.ll | FileCheck --check-prefix=ELF %s
; RUN: llc -mtriple=aarch64-windows-msvc < %t/funclet.ll | FileCheck --check-prefix=FUNCLET %s
; RUN: llc -mtriple=aarch64-windows-msvc -trap-unreachable < %t/funclet.ll | FileCheck --check-prefix=FUNCLET %s
; RUN: llc -mtriple=aarch64-windows-msvc < %t/nested-throw.ll | FileCheck --check-prefix=NESTED %s
; RUN: llc -mtriple=aarch64-windows-msvc -trap-unreachable < %t/nested-throw.ll | FileCheck --check-prefix=NESTED-TRAP %s

;--- noreturn.ll
declare void @abort() noreturn
declare void @exit(i32) noreturn

; With -trap-unreachable, the trap is not emitted twice.
; SEH-LABEL: f:
; SEH:       bl abort
; SEH-NEXT:  brk #0x1
; SEH-NEXT:  .seh_endfunclet

; DWARF-LABEL: f:
; DWARF:       bl abort
; DWARF-NEXT:  .cfi_endproc

; ELF-LABEL: f:
; ELF:       bl abort
; ELF-NEXT:  .Lfunc_end0:
define void @f() {
  call void @abort()
  unreachable
}

; The first call is followed by more of the function, so it needs no trap.
; SEH-LABEL:      g:
; SEH:            bl abort
; SEH:            bl exit
; SEH-NEXT:       brk #0x1
; SEH-NEXT:       .seh_endfunclet

; DWARF-LABEL: g:
; DWARF:       bl abort
; DWARF-NEXT:  .LBB1_2:
; DWARF:       bl exit
; DWARF-NEXT:  .cfi_endproc

; ELF-LABEL: g:
; ELF:       bl abort
; ELF-NEXT:  .LBB1_2:
; ELF:       bl exit
; ELF-NEXT:  .Lfunc_end1:
define void @g(i32 %x) {
entry:
  %c = icmp eq i32 %x, 0
  br i1 %c, label %a, label %b
a:
  call void @abort()
  unreachable
b:
  call void @exit(i32 1)
  unreachable
}

;--- funclet.ll
declare void @may_throw()
declare void @abort() noreturn
declare i32 @__CxxFrameHandler3(...)

; Each catch funclet ends with the noreturn call, so each needs a trap.
; FUNCLET-LABEL: "?catch$2@?0?h@4HA":
; FUNCLET:       bl abort
; FUNCLET-NEXT:  brk #0x1
; FUNCLET-NEXT:  .seh_endfunclet
; FUNCLET-LABEL: "?catch$3@?0?h@4HA":
; FUNCLET:       bl abort
; FUNCLET-NEXT:  brk #0x1
; FUNCLET-NEXT:  .Lfunc_end0:
define void @h() personality ptr @__CxxFrameHandler3 {
entry:
  invoke void @may_throw() to label %ret unwind label %dispatch
dispatch:
  %cs = catchswitch within none [label %catch1, label %catch2] unwind to caller
catch1:
  %p1 = catchpad within %cs [ptr null, i32 0, ptr null]
  call void @abort() [ "funclet"(token %p1) ]
  unreachable
catch2:
  %p2 = catchpad within %cs [ptr null, i32 64, ptr null]
  call void @abort() [ "funclet"(token %p2) ]
  unreachable
ret:
  ret void
}

;--- nested-throw.ll
@typeinfo = external global ptr
declare void @throw(ptr, ptr) noreturn
declare i32 @__CxxFrameHandler3(...)

; The invoke has exceptional successors and an empty normal continuation.
; Its return address must stay in the catch funclet, not the next funclet.
; NESTED-LABEL: "?catch$4@?0?nested@4HA":
; NESTED:       bl throw
; NESTED-NEXT:  .Ltmp{{[0-9]+}}:{{.*}}EH_LABEL
; NESTED:       brk #0x1
; NESTED-NOT:   .seh_endfunclet
; NESTED:       .Lfunc_end0:
; NESTED-TRAP-LABEL: "?catch$4@?0?nested@4HA":
; NESTED-TRAP:       bl throw
; NESTED-TRAP-NEXT:  .Ltmp{{[0-9]+}}:{{.*}}EH_LABEL
; NESTED-TRAP:       brk #0x1
; NESTED-TRAP-NOT:   brk
; NESTED-TRAP:       .seh_endfunclet
define void @nested() personality ptr @__CxxFrameHandler3 {
entry:
  %slot = alloca i32
  invoke void @throw(ptr %slot, ptr @typeinfo)
          to label %unreachable unwind label %dispatch
dispatch:
  %cs = catchswitch within none [label %catch1] unwind label %dispatch2
catch1:
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  invoke void @throw(ptr %slot, ptr @typeinfo) [ "funclet"(token %cp) ]
          to label %unreachable unwind label %dispatch2
dispatch2:
  %cs2 = catchswitch within none [label %catch2] unwind to caller
catch2:
  %cp2 = catchpad within %cs2 [ptr null, i32 64, ptr null]
  catchret from %cp2 to label %ret
ret:
  ret void
unreachable:
  unreachable
}
