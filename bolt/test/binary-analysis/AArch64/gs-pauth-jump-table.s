// -Wl,--no-relax prevents converting ADRP+ADD pairs into NOP+ADR.
//
// Note: for simplicity, matching well-known jump table sequences is not
// supported without relocations (i.e. without passing `-Wl,--emit-relocs`
// option to clang).

// RUN: %clang %cflags -march=armv8.3-a -Wl,--no-relax -Wl,--emit-relocs %s -o %t.exe
// RUN: llvm-bolt-binary-analysis --scanners=ptrauth-all                         %t.exe 2>&1 | FileCheck --implicit-check-not=GS-PAUTH %s
// RUN: llvm-bolt-binary-analysis --scanners=ptrauth-all --auth-traps-on-failure %t.exe 2>&1 | FileCheck --implicit-check-not=GS-PAUTH %s

// FIXME: BOLT does not reconstruct CFG correctly for jump tables yet, thus
//        register state is pessimistically reset to unsafe at the beginning of
//        each basic block without any predecessors known to BOLT.
//        Until CFG reconstruction is fixed, add paciasp+autiasp instructions to
//        silence "non-protected ret" false-positives and explicitly check that
//        "imprecise CFG" warning is produced.

        .text
        .p2align 2
        .globl  good_anonymous_jump_table
        .type   good_anonymous_jump_table,@function
good_anonymous_jump_table:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function good_anonymous_jump_table
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size good_anonymous_jump_table, .-good_anonymous_jump_table
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  good_local_jump_table
        .type   good_local_jump_table,@function
good_local_jump_table:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function good_local_jump_table
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, .LJTIlocal
        add     x17, x17, :lo12:.LJTIlocal
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size good_local_jump_table, .-good_local_jump_table
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
        .local .LJTIlocal
        .type  .LJTIlocal,@object
.LJTIlocal:
        .word   2b-1b
        .word   3b-1b
        .size .LJTIlocal, .-.LJTIlocal

        .text
        .p2align 2
        .globl  good_global_jump_table
        .type   good_global_jump_table,@function
good_global_jump_table:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function good_global_jump_table
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, LJTIglobal
        add     x17, x17, :lo12:LJTIglobal
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size good_global_jump_table, .-good_global_jump_table
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
        .globl LJTIglobal
        .type  LJTIglobal,@object
LJTIglobal:
        .word   2b-1b
        .word   3b-1b
        .size LJTIglobal, .-LJTIglobal

        .text
        .p2align 2
        .globl  mismatched_adrp_add_syms
        .type   mismatched_adrp_add_syms,@function
mismatched_adrp_add_syms:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function mismatched_adrp_add_syms
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function mismatched_adrp_add_syms, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function mismatched_adrp_add_syms, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_mismatched_adrp_add_syms@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:5f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size mismatched_adrp_add_syms, .-mismatched_adrp_add_syms
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
5:
        .word   3b-1b

        .text
        .p2align 2
        .globl  writable_jump_table
        .type   writable_jump_table,@function
writable_jump_table:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function writable_jump_table
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function writable_jump_table, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function writable_jump_table, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_writable_jump_table@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size writable_jump_table, .-writable_jump_table
        .section .data,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b


// NOP (HINT #0) before ADR is correct (it can be produced by linker due to
// relaxing ADRP+ADD sequence), but other HINT instructions are not.

        .text
        .p2align 2
        .globl  jump_table_relaxed_adrp_add
        .type   jump_table_relaxed_adrp_add,@function
jump_table_relaxed_adrp_add:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_relaxed_adrp_add
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        hint    #0                 // nop
        adr     x17, 4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_relaxed_adrp_add, .-jump_table_relaxed_adrp_add
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_hint
        .type   jump_table_wrong_hint,@function
jump_table_wrong_hint:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_hint
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_hint, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_hint, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_hint@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        hint    #20                // unknown hint
        adr     x17, 4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_hint, .-jump_table_wrong_hint
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

// For now, all registers are permitted as temporary ones, not only x16 and x17.

        .text
        .p2align 2
        .globl  jump_table_unsafe_reg_1
        .type   jump_table_unsafe_reg_1,@function
jump_table_unsafe_reg_1:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_unsafe_reg_1
        paciasp
        cmp     x1,  #0x1
        csel    x1,  x1, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x1, [x17, x1, lsl #2]
1:
        adr     x17, 1b
        add     x1, x17, x1
        br      x1
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_unsafe_reg_1, .-jump_table_unsafe_reg_1
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_unsafe_reg_2
        .type   jump_table_unsafe_reg_2,@function
jump_table_unsafe_reg_2:
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_unsafe_reg_2
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x1, 4f
        add     x1, x1, :lo12:4f
        ldrsw   x16, [x1, x16, lsl #2]
1:
        adr     x1, 1b
        add     x16, x1, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_unsafe_reg_2, .-jump_table_unsafe_reg_2
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

// Basic checks are performed by the gadget scanner to make sure the entire jump
// table fits in a read-only section. As the limit is technically specified via
// two immediate operands of CMP instruction (aliased to SUBS), test both.

        .text
        .p2align 2
        .globl  jump_table_overflow_unscaled
        .type   jump_table_overflow_unscaled,@function
jump_table_overflow_unscaled:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_overflow_unscaled
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_overflow_unscaled, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_overflow_unscaled, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_overflow_unscaled@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x100
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_overflow_unscaled, .-jump_table_overflow_unscaled
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_overflow_scaled
        .type   jump_table_overflow_scaled,@function
jump_table_overflow_scaled:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_overflow_scaled
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_overflow_scaled, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_overflow_scaled, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_overflow_scaled@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1000
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_overflow_scaled, .-jump_table_overflow_scaled
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_unrelated_inst_1
        .type   jump_table_unrelated_inst_1,@function
jump_table_unrelated_inst_1:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_unrelated_inst_1
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_unrelated_inst_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_unrelated_inst_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_unrelated_inst_1@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   nop
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        nop
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_unrelated_inst_1, .-jump_table_unrelated_inst_1
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_unrelated_inst_2
        .type   jump_table_unrelated_inst_2,@function
jump_table_unrelated_inst_2:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_unrelated_inst_2
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_unrelated_inst_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_unrelated_inst_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_unrelated_inst_2@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        nop
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_unrelated_inst_2, .-jump_table_unrelated_inst_2
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_multiple_predecessors_1
        .type   jump_table_multiple_predecessors_1,@function
jump_table_multiple_predecessors_1:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_multiple_predecessors_1
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_multiple_predecessors_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_multiple_predecessors_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_multiple_predecessors_1@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cbz     x1, 1f          // this instruction can jump to the middle of the sequence
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b         // multiple predecessors are possible
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_multiple_predecessors_1, .-jump_table_multiple_predecessors_1
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_multiple_predecessors_2
        .type   jump_table_multiple_predecessors_2,@function
jump_table_multiple_predecessors_2:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_multiple_predecessors_2
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_multiple_predecessors_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_multiple_predecessors_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_multiple_predecessors_2@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cbz     x1, 5f              // this instruction can jump to the middle of the sequence
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
5:
        adrp    x17, 4f             // multiple predecessors are possible
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_multiple_predecessors_2, .-jump_table_multiple_predecessors_2
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

// Test a few pattern violations...

        .text
        .p2align 2
        .globl  jump_table_wrong_reg_1
        .type   jump_table_wrong_reg_1,@function
jump_table_wrong_reg_1:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_reg_1
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_reg_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x1 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_reg_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x1 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 0 instructions that write to the affected registers after any authentication are:
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x1             // wrong reg
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_reg_1, .-jump_table_wrong_reg_1
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_reg_2
        .type   jump_table_wrong_reg_2,@function
jump_table_wrong_reg_2:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_reg_2
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_reg_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_reg_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x1
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_reg_2@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x1
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x1  // wrong reg
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_reg_2, .-jump_table_wrong_reg_2
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_reg_3
        .type   jump_table_wrong_reg_3,@function
jump_table_wrong_reg_3:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_reg_3
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_reg_3, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_reg_3, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_reg_3@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x1, :lo12:4f        // wrong reg
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_reg_3, .-jump_table_wrong_reg_3
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_reg_4
        .type   jump_table_wrong_reg_4,@function
jump_table_wrong_reg_4:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_reg_4
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_reg_4, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_reg_4, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_reg_4@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, x1, ls  // wrong reg
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_reg_4, .-jump_table_wrong_reg_4
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_imm_1
        .type   jump_table_wrong_imm_1,@function
jump_table_wrong_imm_1:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_imm_1
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_imm_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_imm_1, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_imm_1@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, sxtx #2]  // wrong: sxtx instead of lsl
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_imm_1, .-jump_table_wrong_imm_1
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_imm_2
        .type   jump_table_wrong_imm_2,@function
jump_table_wrong_imm_2:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_imm_2
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_imm_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_imm_2, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_imm_2@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #0]  // wrong shift amount
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_imm_2, .-jump_table_wrong_imm_2
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_imm_3
        .type   jump_table_wrong_imm_3,@function
jump_table_wrong_imm_3:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_imm_3
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_imm_3, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_imm_3, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_imm_3@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, lt  // wrong: lt instead of ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_imm_3, .-jump_table_wrong_imm_3
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_wrong_imm_4
        .type   jump_table_wrong_imm_4,@function
jump_table_wrong_imm_4:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_wrong_imm_4
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_wrong_imm_4, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_wrong_imm_4, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_wrong_imm_4@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16, lsl #2  // wrong: lsl #2
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_wrong_imm_4, .-jump_table_wrong_imm_4
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

// CFI instructions should be skipped and should not prevent matching
// the instruction sequence.

        .text
        .p2align 2
        .globl  skip_cfi_instructions
        .type   skip_cfi_instructions,@function
skip_cfi_instructions:
        .cfi_startproc
// CHECK:     GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function skip_cfi_instructions
        paciasp
        cmp     x16, #0x1
        csel    x16, x16, xzr, ls
        adrp    x17, 4f
        .cfi_def_cfa_offset 16      // should be skipped over when matching the sequence
        add     x17, x17, :lo12:4f
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size skip_cfi_instructions, .-skip_cfi_instructions
        .cfi_endproc
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  incomplete_jump_table
        .type   incomplete_jump_table,@function
incomplete_jump_table:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function incomplete_jump_table
// CHECK-LABEL: GS-PAUTH: non-protected call found in function incomplete_jump_table, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_incomplete_jump_table@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        // Do not try to step past the start of the function.
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size incomplete_jump_table, .-incomplete_jump_table
        .section .rodata,"a",@progbits
        .p2align 2, 0x0
4:
        .word   2b-1b
        .word   3b-1b

        .text
        .p2align 2
        .globl  jump_table_size_off_by_one
        .type   jump_table_size_off_by_one,@function
jump_table_size_off_by_one:
// CHECK-LABEL: GS-PAUTH: Warning: possibly imprecise CFG, the analysis quality may be degraded in this function. According to BOLT, unreachable code is found in function jump_table_size_off_by_one
// CHECK-LABEL: GS-PAUTH: untrusted link register found before tail call in function jump_table_size_off_by_one, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      paciasp
// CHECK-LABEL: GS-PAUTH: non-protected call found in function jump_table_size_off_by_one, basic block {{[^,]+}}, at address
// CHECK-NEXT:  The instruction is     {{[0-9a-f]+}}:      br      x16 # UNKNOWN CONTROL FLOW
// CHECK-NEXT:  The 1 instructions that write to the affected registers after any authentication are:
// CHECK-NEXT:  1.     {{[0-9a-f]+}}:      add     x16, x17, x16
// CHECK-NEXT:  This happens in the following basic block:
// CHECK-NEXT:  {{[0-9a-f]+}}:   adr     x17, __ENTRY_jump_table_size_off_by_one@0x{{[0-9a-f]+}}
// CHECK-NEXT:  {{[0-9a-f]+}}:   add     x16, x17, x16
// CHECK-NEXT:  {{[0-9a-f]+}}:   br      x16 # UNKNOWN CONTROL FLOW
        paciasp
        // Three-element jump table requested
        cmp     x16, #0x2
        csel    x16, x16, xzr, ls
        adrp    x17, JT_at_the_end_of_text_section
        add     x17, x17, :lo12:JT_at_the_end_of_text_section
        ldrsw   x16, [x17, x16, lsl #2]
1:
        adr     x17, 1b
        add     x16, x17, x16
        br      x16
2:
        autiasp
        ret
3:
        autiasp
        ret
        .size jump_table_size_off_by_one, .-jump_table_size_off_by_one

        .text
        .globl  main
        .type   main,@function
main:
        mov x0, 0
        ret
        .size   main, .-main

        // Assuming that the .text section is the only one placed into the
        // R+X segment, put a jump table at its end. As currently the gadget
        // scanner only tests for non-writability, this trick can be used to
        // test handling of the jump tables that overflow their segments.
        //
        // First, align at 16k, then skip (16k-8) bytes, then emit a table
        // containing two 4-byte entries.
        .p2align 14
        .zero (16*1024 - 8)
JT_at_the_end_of_text_section:
        .word 12 // 12 bytes == three 4-byte instructions past the "anchor" label
        .word 12
