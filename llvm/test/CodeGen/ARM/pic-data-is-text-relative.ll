; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,TEXTREL
; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=true -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,TEXTREL
; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,GOT
; RUN: llc -mtriple=thumbv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,GOT
; RUN: llc -mtriple=armebv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,GOT
; RUN: llc -mtriple=thumbv6m-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -fast-isel=false -o - %s | FileCheck %s --check-prefixes=COMMON,GOT
; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -mattr=+long-calls -fast-isel=false -o - %s | FileCheck %s --check-prefix=LONG
; RUN: llc -mtriple=armv7-unknown-none-eabi -relocation-model=pic -pic-data-is-text-relative=false -filetype=obj -o %t.o %s
; RUN: llvm-readobj --relocations --arch-specific %t.o | FileCheck %s --check-prefix=OBJ

; TEXTREL: .eabi_attribute 15, 1
; TEXTREL: .eabi_attribute 14, 0

; GOT: .eabi_attribute 15, 2
; GOT: .eabi_attribute 14, 1

; OBJ-DAG: R_ARM_GOT_BREL local_data
; OBJ-DAG: R_ARM_GOT_BREL local_const
; OBJ-DAG: R_ARM_GOT_BREL external_data
; OBJ-DAG: R_ARM_GOT_BREL hidden_data
; OBJ-DAG: R_ARM_GOT_BREL weak_data
; OBJ-DAG: R_ARM_GOT_BREL external_function
; OBJ-NOT: R_ARM_GOT_BREL local_function
; OBJ: TagName: ABI_PCS_R9_use
; OBJ: Description: Static Base
; OBJ: TagName: ABI_PCS_RW_data
; OBJ: Description: SB-relative

@local_data = internal global i32 0
@local_const = internal constant i32 1
@external_data = external global i32
@hidden_data = external hidden global i32
@weak_data = weak global i32 0

declare void @external_function()

define internal i32 @local_function() {
entry:
  ret i32 0
}

define ptr @local_data_addr() {
entry:
  ret ptr @local_data
}

define ptr @local_const_addr() {
entry:
  ret ptr @local_const
}

define ptr @external_data_addr() {
entry:
  ret ptr @external_data
}

define ptr @hidden_data_addr() {
entry:
  ret ptr @hidden_data
}

define ptr @weak_data_addr() {
entry:
  ret ptr @weak_data
}

define ptr @local_function_addr() {
entry:
  ret ptr @local_function
}

define ptr @external_function_addr() {
entry:
  ret ptr @external_function
}

define void @call_external_function() {
entry:
  call void @external_function()
  ret void
}

; TEXTREL-LABEL: local_data_addr:
; TEXTREL: .long local_data-(
; TEXTREL-NOT: local_data(GOT)
; TEXTREL-NOT: local_data(GOT_PREL)

; GOT-LABEL: local_data_addr:
; GOT: {{.*}}r9
; GOT: .long local_data(GOT)
; GOT-NOT: local_data(GOT_PREL)

; TEXTREL-LABEL: local_const_addr:
; TEXTREL: .long local_const-(
; TEXTREL-NOT: local_const(GOT)
; TEXTREL-NOT: local_const(GOT_PREL)

; GOT-LABEL: local_const_addr:
; GOT: {{.*}}r9
; GOT: .long local_const(GOT)
; GOT-NOT: local_const(GOT_PREL)

; COMMON-LABEL: external_data_addr:
; TEXTREL: .long external_data(GOT_PREL)-(
; GOT: {{.*}}r9
; GOT: .long external_data(GOT)

; TEXTREL-LABEL: hidden_data_addr:
; TEXTREL: .long hidden_data-(
; TEXTREL-NOT: hidden_data(GOT)
; TEXTREL-NOT: hidden_data(GOT_PREL)

; GOT-LABEL: hidden_data_addr:
; GOT: {{.*}}r9
; GOT: .long hidden_data(GOT)
; GOT-NOT: hidden_data(GOT_PREL)

; COMMON-LABEL: weak_data_addr:
; TEXTREL: .long weak_data(GOT_PREL)-(
; GOT: {{.*}}r9
; GOT: .long weak_data(GOT)

; GOT-LABEL: local_function_addr:
; GOT: .long local_function-(
; GOT-NOT: local_function(GOT_PREL)

; COMMON-LABEL: external_function_addr:
; TEXTREL: .long external_function(GOT_PREL)-(
; GOT: {{.*}}r9
; GOT: .long external_function(GOT)

; LONG-LABEL: call_external_function:
; LONG: {{.*}}r9
; LONG: .long external_function(GOT)
; LONG-NOT: external_function(GOT_PREL)
