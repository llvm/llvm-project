# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %s -o %t.o
# RUN: wasm-ld --emit-relocs -o %t.wasm %t.o
# RUN: obj2yaml %t.wasm | FileCheck %s

## The stub for a weak undefined function that is never called is dead, so
## relocations against it are dropped and must not be counted.

.functype weak_func () -> ()
.weak weak_func

.globl _start
_start:
  .functype _start () -> (i32)
  i32.const weak_func
  i32.const func_ptr
  i32.add
  end_function

.section .data.func_ptr,"",@
func_ptr:
  .int32 weak_func
  .int32 _start
  .size func_ptr, 8

# CHECK:        - Type:            CODE
# CHECK-NEXT:     Relocations:
# CHECK-NEXT:       - Type:            R_WASM_MEMORY_ADDR_SLEB
# CHECK-NEXT:         Index:           2
# CHECK-NEXT:         Offset:          0xA
# CHECK-NEXT:     Functions:

# CHECK:        - Type:            DATA
# CHECK-NEXT:     Relocations:
# CHECK-NEXT:       - Type:            R_WASM_TABLE_INDEX_I32
# CHECK-NEXT:         Index:           0
# CHECK-NEXT:         Offset:          0xC
# CHECK-NEXT:     Segments:
