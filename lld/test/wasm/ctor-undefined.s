## Check that undefined constructors are handled like undefined functions that
## are called.

# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/strong.s -o %t/strong.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/weak.s -o %t/weak.o

# RUN: not wasm-ld --no-entry %t/strong.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not wasm-ld --no-entry --no-gc-sections %t/strong.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not wasm-ld --experimental-pic -shared %t/strong.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: not wasm-ld --experimental-pic -pie --no-entry %t/strong.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# ERR: error: {{.*}}strong.o: undefined symbol: ctor

# RUN: wasm-ld --no-entry --warn-unresolved-symbols %t/strong.o -o %t/warn.wasm 2>&1 | FileCheck %s --check-prefix=WARN
# RUN: obj2yaml %t/warn.wasm | FileCheck %s --check-prefixes=STUB,STRONG
# RUN: wasm-ld --no-entry --unresolved-symbols=ignore-all %t/strong.o -o %t/ignore.wasm
# RUN: obj2yaml %t/ignore.wasm | FileCheck %s --check-prefixes=STUB,STRONG
# RUN: wasm-ld --no-entry %t/weak.o -o %t/weak.wasm
# RUN: obj2yaml %t/weak.wasm | FileCheck %s --check-prefixes=STUB,WEAK
# WARN: warning: {{.*}}strong.o: undefined symbol: ctor

# STUB-NOT:    - Type:            IMPORT
# STUB:        - Type:            CODE
# STUB-NEXT:     Functions:
# STUB-NEXT:       - Index:           0
# STUB-NEXT:         Locals:          []
# STUB-NEXT:         Body:            10010B
# STUB-NEXT:       - Index:           1
# STUB-NEXT:         Locals:          []
# STUB-NEXT:         Body:            000B
# STUB:          FunctionNames:
# STUB-NEXT:       - Index:           0
# STUB-NEXT:         Name:            __wasm_call_ctors
# STUB-NEXT:       - Index:           1
# STRONG-NEXT:       Name:            undefined_stub
# WEAK-NEXT:         Name:            'undefined_weak:ctor'

# RUN: wasm-ld --experimental-pic -shared --unresolved-symbols=ignore-all %t/strong.o -o %t/shared-ignore.wasm
# RUN: obj2yaml %t/shared-ignore.wasm | FileCheck %s --check-prefix=PIC-STUB

# PIC-STUB-NOT:  Field:           ctor
# PIC-STUB:      FunctionNames:
# PIC-STUB-NEXT:   - Index:           0
# PIC-STUB-NEXT:     Name:            __wasm_call_ctors
# PIC-STUB-NEXT:   - Index:           1
# PIC-STUB-NEXT:     Name:            undefined_stub

# RUN: wasm-ld --no-entry --import-undefined %t/strong.o -o %t/import.wasm
# RUN: obj2yaml %t/import.wasm | FileCheck %s --check-prefix=IMPORT
# RUN: wasm-ld --experimental-pic -pie --no-entry --unresolved-symbols=import-dynamic %t/strong.o -o %t/pie.wasm
# RUN: obj2yaml %t/pie.wasm | FileCheck %s --check-prefix=IMPORT
# RUN: wasm-ld --experimental-pic -shared %t/weak.o -o %t/shared.wasm
# RUN: obj2yaml %t/shared.wasm | FileCheck %s --check-prefix=IMPORT

# IMPORT:      - Type:            IMPORT
# IMPORT:            Field:           ctor
# IMPORT-NEXT:       Kind:            FUNCTION
# IMPORT:      - Type:            CODE
# IMPORT-NEXT:   Functions:
# IMPORT-NEXT:     - Index:           1
# IMPORT-NEXT:       Locals:          []
# IMPORT-NEXT:       Body:            10000B

#--- strong.s
.functype ctor () -> ()

.section .init_array,"",@
.p2align 2
.int32 ctor

#--- weak.s
.functype ctor () -> ()
.weak ctor

.section .init_array,"",@
.p2align 2
.int32 ctor
