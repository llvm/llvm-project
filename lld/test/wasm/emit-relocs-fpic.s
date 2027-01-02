# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %s -o %t.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %p/Inputs/ret32.s -o %t.ret32.o
# RUN: wasm-ld -pie --export-all --no-check-features --no-gc-sections --no-entry --emit-relocs \
# RUN:   --unresolved-symbols=import-dynamic -o %t.wasm %t.o %t.ret32.o
# RUN: obj2yaml %t.wasm | FileCheck %s

.functype   func_addr_code () -> ()
.functype   func_addr_data () -> ()
.functype   func_addr_weak () -> ()
.weak       func_addr_weak

load_hidden_data:
    .functype   load_hidden_data () -> (i32)
    i32.const   .L.hidden_data@MBREL
    end_function

get_func_addrs:
    .functype   get_func_addrs () -> (i32)
    global.get  func_addr_code@GOT
    drop
    global.get  func_addr_weak@GOT
    end_function

.section .rodata.hidden_data,"",@
.L.hidden_data:
    .int8 100
    .size .L.hidden_data, 1

.section .data.func_ptr,"",@
func_ptr:
    .int32 func_addr_data
    .size func_ptr, 4

# Undefined functions that are only address-taken must still be imported,
# since the symbol table refers to them by function index.
# CHECK:        - Type:            IMPORT
# CHECK:              Field:           func_addr_weak
# CHECK-NEXT:         Kind:            FUNCTION
# CHECK:              Field:           func_addr_code
# CHECK-NEXT:         Kind:            FUNCTION
# CHECK:              Field:           func_addr_data
# CHECK-NEXT:         Kind:            FUNCTION

# We just want to make sure that processing this relocation doesn't
# cause corrupt output. We get most of the way there, by just checking
# that obj2yaml doesn't fail. Here we just make sure that the relocation
# survived the trip.
# CHECK: R_WASM_MEMORY_ADDR_REL_SLEB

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
