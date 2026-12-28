; RUN: not --crash llc -mcpu=mips64r6 -mtriple=mipsel -target-abi n64 -relocation-model=static < %s 2>%t
; RUN: FileCheck %s < %t
; RUN: not --crash llc -mcpu=mips64r2 -mtriple=mips -target-abi o32 -relocation-model=static < %s 2>%t
; RUN: FileCheck %s < %t

; The call makes the interrupt handler save HI and LO before the error is
; reported.

; CHECK: LLVM ERROR: "interrupt" attribute is only supported for the O32 ABI on MIPS32R2+ at the present time.
define i32 @isr_sw0() #0 {
  call void @write()
  ret i32 0
}

declare void @write()

attributes #0 = { "interrupt"="sw0" }
