# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown -o %t.o %t/weak-data.s
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %p/Inputs/ret32.s -o %t.ret32.o
# RUN: not wasm-ld -o %t.wasm %t.o %t.ret32.o 2>&1 | FileCheck %s

# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown -o %t/use-global.o %t/use-global.s
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown -o %t/define-global.o %t/define-global.s
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown -o %t/define-data.o %t/define-data.s
# RUN: wasm-ld --no-entry --export=read_global %t/use-global.o %t/define-global.o -o %t/matching.wasm
# RUN: not wasm-ld --no-entry --export=read_global %t/use-global.o %t/define-data.o -o %t/mismatch.wasm 2>&1 | FileCheck %s --check-prefix=GLOBAL-FIRST
# RUN: not wasm-ld --no-entry --export=read_global %t/define-data.o %t/use-global.o -o %t/mismatch.wasm 2>&1 | FileCheck %s --check-prefix=DATA-FIRST

# CHECK: error: symbol type mismatch: ret32
# CHECK: >>> defined as WASM_SYMBOL_TYPE_DATA in {{.*}}symbol-type-mismatch.s.tmp.o
# CHECK: >>> defined as WASM_SYMBOL_TYPE_FUNCTION in {{.*}}.ret32.o

# A native-global reference must resolve to a global symbol, not linear-memory
# data, regardless of object-file order.
# GLOBAL-FIRST: error: symbol type mismatch: storage_global
# GLOBAL-FIRST-NEXT: >>> defined as WASM_SYMBOL_TYPE_GLOBAL in {{.*}}use-global.o
# GLOBAL-FIRST-NEXT: >>> defined as WASM_SYMBOL_TYPE_DATA in {{.*}}define-data.o
# DATA-FIRST: error: symbol type mismatch: storage_global
# DATA-FIRST-NEXT: >>> defined as WASM_SYMBOL_TYPE_DATA in {{.*}}define-data.o
# DATA-FIRST-NEXT: >>> defined as WASM_SYMBOL_TYPE_GLOBAL in {{.*}}use-global.o

#--- weak-data.s
.weak ret32

#--- use-global.s
.globl read_global
.globl storage_global
.globaltype storage_global, i32
read_global:
  .functype read_global () -> (i32)
  global.get storage_global
  end_function

#--- define-global.s
.globl storage_global
.globaltype storage_global, i32
storage_global:

#--- define-data.s
.globl storage_global
.section .data.storage_global,"",@
.p2align 2
storage_global:
  .int32 0
.size storage_global, 4
