# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/weak.s -o %t/weak.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/def.s -o %t/def.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/call1.s -o %t/call1.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/call2.s -o %t/call2.o

## Stub functions must only be added to the symbol table once.

# RUN: wasm-ld --emit-relocs %t/weak.o -o %t/weak.wasm
# RUN: obj2yaml %t/weak.wasm | FileCheck %s --check-prefix=WEAK

# RUN: wasm-ld -r %t/def.o %t/call1.o %t/call2.o -o %t/mismatch.o
# RUN: obj2yaml %t/mismatch.o | FileCheck %s --check-prefix=MISMATCH

#--- weak.s
.functype weak_func () -> ()
.weak weak_func

.globl _start
_start:
  .functype _start () -> ()
  call weak_func
  end_function

#--- def.s
.globl foo
foo:
  .functype foo () -> ()
  end_function

#--- call1.s
.functype foo (i32) -> ()

.globl call1
call1:
  .functype call1 () -> ()
  i32.const 0
  call foo
  end_function

#--- call2.s
.functype foo (i32) -> ()

.globl call2
call2:
  .functype call2 () -> ()
  i32.const 0
  call foo
  end_function

# WEAK:          SymbolTable:
# WEAK-NEXT:       - Index:           0
# WEAK-NEXT:         Kind:            FUNCTION
# WEAK-NEXT:         Name:            'undefined_weak:weak_func'
# WEAK-NEXT:         Flags:           [ BINDING_LOCAL, VISIBILITY_HIDDEN ]
# WEAK-NEXT:         Function:        0
# WEAK-NEXT:       - Index:           1
# WEAK-NEXT:         Kind:            FUNCTION
# WEAK-NEXT:         Name:            _start
# WEAK-NEXT:         Flags:           [  ]
# WEAK-NEXT:         Function:        1
# WEAK-NEXT:   - Type:            CUSTOM

# MISMATCH:      SymbolTable:
# MISMATCH-NEXT:   - Index:           0
# MISMATCH-NEXT:     Kind:            FUNCTION
# MISMATCH-NEXT:     Name:            foo
# MISMATCH-NEXT:     Flags:           [  ]
# MISMATCH-NEXT:     Function:        1
# MISMATCH-NEXT:   - Index:           1
# MISMATCH-NEXT:     Kind:            FUNCTION
# MISMATCH-NEXT:     Name:            call1
# MISMATCH-NEXT:     Flags:           [  ]
# MISMATCH-NEXT:     Function:        2
# MISMATCH-NEXT:   - Index:           2
# MISMATCH-NEXT:     Kind:            FUNCTION
# MISMATCH-NEXT:     Name:            call2
# MISMATCH-NEXT:     Flags:           [  ]
# MISMATCH-NEXT:     Function:        3
# MISMATCH-NEXT:   - Index:           3
# MISMATCH-NEXT:     Kind:            FUNCTION
# MISMATCH-NEXT:     Name:            'signature_mismatch:foo'
# MISMATCH-NEXT:     Flags:           [ BINDING_LOCAL ]
# MISMATCH-NEXT:     Function:        0
# MISMATCH-NEXT: - Type:            CUSTOM
