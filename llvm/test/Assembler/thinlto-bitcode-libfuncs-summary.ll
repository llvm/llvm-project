;; Test that bitcodeLibFuncs entries of a combined summary round trip through
;; the assembler and disassembler.
; RUN: llvm-as %s -o %t.bc
; RUN: llvm-dis %t.bc -o - | FileCheck %s
; RUN: llvm-bcanalyzer -dump %t.bc | FileCheck %s --check-prefix=BC
;; Check that the entry is also accepted (and skipped) when the summary is
;; not parsed into an index.
; RUN: opt %s -disable-output

; CHECK: ^0 = module: (path: "main.o", hash: (0, 0, 0, 0, 0))
; CHECK: ^1 = gv: (guid: 14740650423002898831, summaries: (function: (module: ^0, {{.*}}
; CHECK: ^2 = bitcodeLibFuncs: ("bcmp", "puts")
; CHECK: ^3 = blockcount: 0

; BC: <BITCODE_LIBFUNCS

^0 = module: (path: "main.o", hash: (0, 0, 0, 0, 0))
^1 = gv: (guid: 14740650423002898831, summaries: (function: (module: ^0, flags: (linkage: external, visibility: default, notEligibleToImport: 0, live: 1, dsoLocal: 1, canAutoHide: 0, importType: definition), insts: 1)))
^2 = bitcodeLibFuncs: ("puts", "bcmp")
^3 = blockcount: 0
