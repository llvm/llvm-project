; RUN: split-file %s %t
; RUN: llc -mtriple=mips64el-unknown-linux-gnuabi64 -relocation-model=pic \
; RUN:   < %t/local.ll | FileCheck %s --check-prefix=LOCAL
; RUN: llc -mtriple=mips64el-unknown-linux-gnuabin32 -relocation-model=pic \
; RUN:   < %t/local.ll | FileCheck %s --check-prefix=LOCAL
; RUN: llc -mtriple=mips64el-unknown-linux-gnuabi64 -relocation-model=pic \
; RUN:   -mips-tail-calls=1 < %t/external.ll | FileCheck %s --check-prefix=N64
; RUN: llc -mtriple=mips64el-unknown-linux-gnuabin32 -relocation-model=pic \
; RUN:   -mips-tail-calls=1 < %t/external.ll | FileCheck %s --check-prefix=N32
; RUN: llc -mtriple=mips64el-unknown-linux-gnuabi64 -relocation-model=pic \
; RUN:   -mattr=+xgot < %t/external.ll | FileCheck %s --check-prefix=XGOT

; N32 and N64 have $gp callee-saved, so a lazy binding stub would see the
; wrong $gp after a tail call. A musttail call to a preemptible function loads
; the callee's address with %got_disp, or %got_hi/%got_lo with -mxgot, instead
; of %call16, so that the linker does not make a stub for it. Other calls to
; preemptible functions are not tail calls.

;--- local.ll
declare hidden i32 @hidden(i32)

define i32 @test_hidden(i32 %x) {
; LOCAL-LABEL: test_hidden:
; LOCAL-NOT:   jalr
; LOCAL:       jr $25
  %ret = musttail call i32 @hidden(i32 %x)
  ret i32 %ret
}

define internal i32 @internal(i32 %x) {
  ret i32 %x
}

define i32 @test_internal(i32 %x) {
; LOCAL-LABEL: test_internal:
; LOCAL-NOT:   jalr
; LOCAL:       jr $25
  %ret = musttail call i32 @internal(i32 %x)
  ret i32 %ret
}

;--- external.ll
declare i32 @external(i32)

define i32 @test_external(i32 %x) {
; N64-LABEL: test_external:
; N64:         ld $25, %got_disp(external)($1)
; N64-NEXT:    .reloc .Ltmp0, R_MIPS_JALR, external
; N64-NEXT:  .Ltmp0:
; N64-NEXT:    jr $25
;
; N32-LABEL: test_external:
; N32:         lw $25, %got_disp(external)($1)
; N32-NEXT:    .reloc .Ltmp0, R_MIPS_JALR, external
; N32-NEXT:  .Ltmp0:
; N32-NEXT:    jr $25
;
; XGOT-LABEL: test_external:
; XGOT:         lui $2, %got_hi(external)
; XGOT-NEXT:    daddu $1, $2, $1
; XGOT-NEXT:    ld $25, %got_lo(external)($1)
; XGOT-NEXT:    .reloc .Ltmp0, R_MIPS_JALR, external
; XGOT-NEXT:  .Ltmp0:
; XGOT-NEXT:    jr $25
  %ret = musttail call i32 @external(i32 %x)
  ret i32 %ret
}

define weak i32 @weak(i32 %x) {
  ret i32 %x
}

define i32 @test_weak(i32 %x) {
; N64-LABEL: test_weak:
; N64:         ld $25, %got_disp(weak)($1)
; N64-NEXT:    .reloc .Ltmp1, R_MIPS_JALR, weak
; N64-NEXT:  .Ltmp1:
; N64-NEXT:    jr $25
;
; N32-LABEL: test_weak:
; N32:         lw $25, %got_disp(weak)($1)
; N32-NEXT:    .reloc .Ltmp1, R_MIPS_JALR, weak
; N32-NEXT:  .Ltmp1:
; N32-NEXT:    jr $25
  %ret = musttail call i32 @weak(i32 %x)
  ret i32 %ret
}

define i32 @test_tail(i32 %x) {
; N64-LABEL: test_tail:
; N64:         ld $25, %call16(external)($gp)
; N64:         jalr $25
;
; N32-LABEL: test_tail:
; N32:         lw $25, %call16(external)($gp)
; N32:         jalr $25
  %ret = tail call i32 @external(i32 %x)
  ret i32 %ret
}
