; Clang accepts Intel IGCA targets as -target-cpu values and passes them to the
; backend as the CPU name. While these are not real processors, the SPIRV
; backend should not warn that they are unrecognized. -mcpu is used here only to
; give the backend the CPU names that clang would have via -target-cpu.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -mcpu=igca_20c %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --allow-empty --check-prefix=IGCA

;; IGCA targets that do not exist should not be accepted:
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -mcpu=igca_10c %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=INVALID -DCPU=igca_10c
; RUN: llc -O0 -mtriple=spirv64-unknown-unknown -mcpu=igca_42 %s -o /dev/null 2>&1 \
; RUN:   | FileCheck %s --check-prefix=INVALID -DCPU=igca_42

; IGCA-NOT: not a recognized processor
; INVALID: '[[CPU]]' is not a recognized processor for this target

define spir_kernel void @k() {
  ret void
}
