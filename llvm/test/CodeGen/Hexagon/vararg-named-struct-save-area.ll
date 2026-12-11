; RUN: llc -mtriple=hexagon-unknown-linux-musl < %s | FileCheck %s

; Call being modeled: struct_on_stack(t, 42) with t = {1, 2, 3}
;   t  = named struct, passed on the stack at S+0..11
;   42 = variadic int, passed in r0 (the named struct used no registers)
;
; The callee saves r0..r5 in a 24-byte register save area. All six registers
; hold variadic arguments.
;
; After the fix: the register save area is S-8 .. S+15. cur points at its first
; slot (r0). end and overflow are just past r5, at S+16. There are no stack
; varargs.
;
;   high addresses
;   S+16                                           <- end, overflow
;   S+12    r5  ]
;   S+8     r4  ]
;   S+4     r3  ]  register save area (24 bytes)
;   S+0     r2  ]  (written by the callee's prologue)
;   S-4     r1  ]
;   S-8     r0 = 42  ]                             <- cur
;   S-12    padding word of the copy of t          (not in the save area)
;   S-16    t.c = 3   (callee's copy of t)
;   S-20    t.b = 2
;   S-24    t.a = 1
;           ----------- S = caller's SP at the call -----------
;
; Before the fix: the save area is [S-12, S+12). cur points at the padding word,
; and end and overflow are at S+12, the r5 slot, which is outside the area.
;
;   high addresses
;   S+12    r5 (outside the save area)             <- end, overflow
;   S+8     r4  ]
;   S+4     r3  ]  register save area as the
;   S+0     r2  ]  pre-fix va_list sees it
;   S-4     r1  ]
;   S-8     r0 = 42  ]
;   S-12    padding word  ]                        <- cur

; CHECK-LABEL: struct_on_stack:
; CHECK-DAG: r2 = add(r29,#32)
; CHECK-DAG: r3 = add(r29,#56)

%struct.triple = type { i32, i32, i32 }
%struct.__va_list_tag = type { ptr, ptr, ptr }

define void @struct_on_stack(ptr byval(%struct.triple) align 4 %t, ...) {
  %ap = alloca [1 x %struct.__va_list_tag], align 8
  call void @llvm.va_start(ptr %ap)
  call void @llvm.va_end(ptr %ap)
  ret void
}

declare void @llvm.va_start(ptr)
declare void @llvm.va_end(ptr)
