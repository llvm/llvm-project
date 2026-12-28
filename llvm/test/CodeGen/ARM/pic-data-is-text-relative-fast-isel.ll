; RUN: llc -mtriple=thumbv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -O0 -fast-isel -fast-isel-abort=1 -arm-force-fast-isel -o - %s | FileCheck %s

@local_data = internal global i32 0

define ptr @local_data_addr() {
entry:
  ret ptr @local_data
}

; CHECK-LABEL: local_data_addr:
; CHECK: {{.*}}r9
; CHECK: .long local_data(GOT)
; CHECK-NOT: local_data(GOT_PREL)
