# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %s -o %t.o
# RUN: wasm-ld -shared --unresolved-symbols=import-dynamic --emit-relocs -o %t.so %t.o
# RUN: obj2yaml %t.so | FileCheck %s
# RUN: wasm-ld -pie --no-entry --no-gc-sections --unresolved-symbols=import-dynamic --emit-relocs -o %t.wasm %t.o
# RUN: obj2yaml %t.wasm | FileCheck %s

## Undefined functions that are only address-taken must still be imported with
## --emit-relocs, since the symbol table refers to them by function index.

.functype func_addr_code () -> ()
.functype func_addr_data () -> ()
.functype func_addr_weak () -> ()
.weak func_addr_weak

.globl get_addr
get_addr:
  .functype get_addr () -> (i32)
  global.get func_addr_code@GOT
  drop
  global.get func_addr_weak@GOT
  end_function

.section .data.func_ptr,"",@
.globl func_ptr
func_ptr:
  .int32 func_addr_data
  .size func_ptr, 4

# CHECK:        - Type:            IMPORT
# CHECK:              Field:           func_addr_weak
# CHECK-NEXT:         Kind:            FUNCTION
# CHECK:              Field:           func_addr_code
# CHECK-NEXT:         Kind:            FUNCTION
# CHECK:              Field:           func_addr_data
# CHECK-NEXT:         Kind:            FUNCTION
# CHECK:            - Module:          GOT.func
# CHECK-NEXT:         Field:           func_addr_code
# CHECK:            - Module:          GOT.func
# CHECK-NEXT:         Field:           func_addr_weak
# CHECK:            - Module:          GOT.func
# CHECK-NEXT:         Field:           func_addr_data

# CHECK:        - Type:            CODE
# CHECK-NEXT:     Relocations:
# CHECK-NEXT:       - Type:            R_WASM_GLOBAL_INDEX_LEB
# CHECK:            - Type:            R_WASM_GLOBAL_INDEX_LEB
# CHECK:        - Type:            DATA
# CHECK-NEXT:     Relocations:
# CHECK-NEXT:       - Type:            R_WASM_TABLE_INDEX_I32

# CHECK:          SymbolTable:
# CHECK:              Name:            func_addr_weak
# CHECK-NEXT:         Flags:           [ BINDING_WEAK, UNDEFINED ]
# CHECK-NEXT:         Function:        0
# CHECK:              Name:            func_addr_code
# CHECK-NEXT:         Flags:           [ UNDEFINED ]
# CHECK-NEXT:         Function:        1
# CHECK:              Name:            func_addr_data
# CHECK-NEXT:         Flags:           [ UNDEFINED ]
# CHECK-NEXT:         Function:        2
