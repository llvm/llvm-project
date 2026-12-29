; REQUIRES: aarch64
;; Test GNU_PROPERTY_1_FRAME_CHAIN emission and merging under FullLTO and ThinLTO.

; RUN: rm -rf %t && split-file %s %t && cd %t
; RUN: llvm-as good.ll -o good.bc
; RUN: llvm-as bad-survives.ll -o bad-survives.bc
; RUN: llvm-as bad-inlined.ll -o bad-inlined.bc
; RUN: llvm-as bad-dead.ll -o bad-dead.bc
; RUN: llvm-as caller.ll -o caller.bc
; RUN: opt -module-summary good.ll -o good.thin.bc
; RUN: opt -module-summary bad-survives.ll -o bad-survives.thin.bc
; RUN: opt -module-summary bad-dead.ll -o bad-dead.thin.bc
; RUN: llvm-mc -filetype=obj -triple=aarch64 native-fc.s -o native-fc.o
; RUN: llvm-mc -filetype=obj -triple=aarch64 native-no-fc.s -o native-no-fc.o

;; 1. FullLTO & ThinLTO where all emitted functions preserve the frame chain.
; RUN: ld.lld good.bc -o out.full --fatal-warnings
; RUN: llvm-readelf -n out.full | FileCheck %s --check-prefix=FC
; RUN: ld.lld good.thin.bc -o out.thin --fatal-warnings
; RUN: llvm-readelf -n out.thin | FileCheck %s --check-prefix=FC

;; 2. Surviving frame-pointer="none" function clears the bit and triggers -z frame-chain-report=error.
; RUN: ld.lld good.bc bad-survives.bc --shared -o out.bad.full.so --fatal-warnings
; RUN: llvm-readelf -n out.bad.full.so | count 0
; RUN: not ld.lld good.bc bad-survives.bc --shared -z frame-chain-report=error -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ERR-LTO

; RUN: ld.lld good.thin.bc bad-survives.thin.bc --shared -o out.bad.thin.so --fatal-warnings
; RUN: llvm-readelf -n out.bad.thin.so | count 0
; RUN: not ld.lld good.thin.bc bad-survives.thin.bc --shared -z frame-chain-report=error -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ERR-LTO

;; 3. FullLTO cross-module inlining: frame-pointer="none" callee is inlined into a
;;    frame-pointer="non-leaf" caller and eliminated -> property is preserved.
; RUN: ld.lld caller.bc bad-inlined.bc -o out.inlined --fatal-warnings
; RUN: llvm-readelf -n out.inlined | FileCheck %s --check-prefix=FC

;; 4. Dead code elimination (FullLTO & ThinLTO): unreferenced frame-pointer="none"
;;    function is eliminated before codegen -> property is preserved.
; RUN: ld.lld good.bc bad-dead.bc -o out.dead.full --fatal-warnings
; RUN: llvm-readelf -n out.dead.full | FileCheck %s --check-prefix=FC
; RUN: ld.lld good.thin.bc bad-dead.thin.bc -o out.dead.thin --fatal-warnings
; RUN: llvm-readelf -n out.dead.thin | FileCheck %s --check-prefix=FC

;; 5. Mixing LTO bitcode with native .o files.
; RUN: ld.lld good.bc native-fc.o -o out.mix.ok --fatal-warnings
; RUN: llvm-readelf -n out.mix.ok | FileCheck %s --check-prefix=FC
; RUN: ld.lld good.bc native-no-fc.o -o out.mix.no --fatal-warnings
; RUN: llvm-readelf -n out.mix.no | count 0
; RUN: not ld.lld good.bc native-no-fc.o -z frame-chain-report=error -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ERR-NATIVE

; FC:      Displaying notes found in: .note.gnu.property
; FC-NEXT:   Owner                 Data size       Description
; FC-NEXT:   GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
; FC-NEXT:     Properties:  generic feature: frame-chain

; ERR-LTO: error: {{.*}}: -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property
; ERR-NATIVE: error: native-no-fc.o: -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property

;--- good.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

define void @_start() "frame-pointer"="non-leaf" {
  ret void
}

;--- bad-survives.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

define void @bad() noinline "frame-pointer"="none" {
  ret void
}

;--- caller.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

declare i32 @helper(i32)

define i32 @_start() "frame-pointer"="non-leaf" {
  %r = call i32 @helper(i32 42)
  ret i32 %r
}

;--- bad-inlined.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

define i32 @helper(i32 %x) "frame-pointer"="none" {
  %y = add i32 %x, 1
  ret i32 %y
}

;--- bad-dead.ll
target datalayout = "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128"
target triple = "aarch64-unknown-linux-gnu"

define void @unused() "frame-pointer"="none" {
  ret void
}

;--- native-fc.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0

.text
.globl native_ok
native_ok:
  ret

;--- native-no-fc.s
.text
.globl native_bad
native_bad:
  ret
