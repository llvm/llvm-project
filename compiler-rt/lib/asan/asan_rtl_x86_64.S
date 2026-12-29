#include "asan_mapping.h"
#include "sanitizer_common/sanitizer_asm.h"

#if defined(__x86_64__) && defined(ASAN_SHADOW_OFFSET_CONST)
#include "sanitizer_common/sanitizer_platform.h"

.file "asan_rtl_x86_64.S"
.att_syntax

#define NAME(n, reg, op, s, i) n##_##op##_##i##_##s##_##reg

#define FNAME(reg, op, s, i) NAME(__asan_check, reg, op, s, i)
#define CLABEL(reg, op, s, i) NAME(.check, reg, op, s, i)
#define FLABEL(reg, op, s, i) NAME(.fail, reg, op, s, i)

#define BEGINF(reg, op, s, i, align) \
.section .text.FNAME(reg, op, s, i),"ax",@progbits ;\
.p2align align ;\
.globl  FNAME(reg, op, s, i) ;\
.hidden  FNAME(reg, op, s, i) ;\
ASM_TYPE_FUNCTION(FNAME(reg, op, s, i)) ;\
.cfi_startproc ;\
FNAME(reg, op, s, i): ;\

#define ENDF(reg, op, s, i) \
.cfi_endproc ;\
ASM_SIZE(FNAME(reg, op, s, i)) ;\

// Access check functions for 1,2 and 4 byte types, which require extra checks.
#define ASAN_MEMORY_ACCESS_INITIAL_CHECK_ADD(reg, op, s) \
        mov    %##reg,%r10 ;\
        shr    $0x3,%r10 ;\
        .if ASAN_SHADOW_OFFSET_CONST < 0x80000000   ;\
        movsbl ASAN_SHADOW_OFFSET_CONST(%r10),%r10d ;\
        .else                                       ;\
        movabsq $ASAN_SHADOW_OFFSET_CONST,%r11      ;\
        movsbl (%r10,%r11),%r10d                    ;\
        .endif                                      ;\
        test   %r10d,%r10d ;\
        jne    CLABEL(reg, op, s, add) ;\
        retq  ;\

#define ASAN_MEMORY_ACCESS_EXTRA_CHECK_1(reg, op, i) \
CLABEL(reg, op, 1, i): ;\
        mov    %##reg,%r11 ;\
        and    $0x7,%r11d ;\
        cmp    %r10d,%r11d ;\
        jge    FLABEL(reg, op, 1, i) ;\
        retq  ;\
FLABEL(reg, op, 1, i): ;\
        mov    %##reg,%rdi ;\
        jmp    __asan_report_##op##1_asm ;\

#define ASAN_MEMORY_ACCESS_EXTRA_CHECK_2(reg, op, i) \
CLABEL(reg, op, 2, i): ;\
        mov    %##reg,%r11 ;\
        and    $0x7,%r11d ;\
        add    $0x1,%r11d ;\
        cmp    %r10d,%r11d ;\
        jge    FLABEL(reg, op, 2, i) ;\
        retq  ;\
FLABEL(reg, op, 2, i): ;\
        mov    %##reg,%rdi ;\
        jmp    __asan_report_##op##2_asm ;\

#define ASAN_MEMORY_ACCESS_EXTRA_CHECK_4(reg, op, i) \
CLABEL(reg, op, 4, i): ;\
        mov    %##reg,%r11 ;\
        and    $0x7,%r11d ;\
        add    $0x3,%r11d ;\
        cmp    %r10d,%r11d ;\
        jge    FLABEL(reg, op, 4, i) ;\
        retq  ;\
FLABEL(reg, op, 4, i): ;\
        mov    %##reg,%rdi ;\
        jmp    __asan_report_##op##4_asm ;\

// Align 1/2/4-byte thunks to 64 bytes (2^6): they are >32 bytes due to the
// partial-granule check, so 64-byte alignment keeps each thunk in one cache
// line without increasing stride.
#define ASAN_MEMORY_ACCESS_CALLBACK_ADD_1(reg, op) \
BEGINF(reg, op, 1, add, 6) ;\
        ASAN_MEMORY_ACCESS_INITIAL_CHECK_ADD(reg, op, 1) ;\
        ASAN_MEMORY_ACCESS_EXTRA_CHECK_1(reg, op, add) ;\
ENDF(reg, op, 1, add)

#define ASAN_MEMORY_ACCESS_CALLBACK_ADD_2(reg, op) \
BEGINF(reg, op, 2, add, 6) ;\
        ASAN_MEMORY_ACCESS_INITIAL_CHECK_ADD(reg, op, 2) ;\
        ASAN_MEMORY_ACCESS_EXTRA_CHECK_2(reg, op, add) ;\
ENDF(reg, op, 2, add)

#define ASAN_MEMORY_ACCESS_CALLBACK_ADD_4(reg, op) \
BEGINF(reg, op, 4, add, 6) ;\
        ASAN_MEMORY_ACCESS_INITIAL_CHECK_ADD(reg, op, 4) ;\
        ASAN_MEMORY_ACCESS_EXTRA_CHECK_4(reg, op, add) ;\
ENDF(reg, op, 4, add)

// Access check functions for 8 and 16 byte types: no extra checks required.
#define ASAN_MEMORY_ACCESS_CHECK_ADD(reg, op, s, c) \
        mov    %##reg,%r10 ;\
        shr    $0x3,%r10 ;\
        .if ASAN_SHADOW_OFFSET_CONST < 0x80000000  ;\
        ##c    $0x0,ASAN_SHADOW_OFFSET_CONST(%r10) ;\
        .else                                      ;\
        movabsq $ASAN_SHADOW_OFFSET_CONST,%r11     ;\
        ##c    $0x0,(%r10,%r11)                    ;\
        .endif                                     ;\
        jne    FLABEL(reg, op, s, add) ;\
        retq  ;\

#define ASAN_MEMORY_ACCESS_FAIL(reg, op, s, i) \
FLABEL(reg, op, s, i): ;\
        mov    %##reg,%rdi ;\
        jmp    __asan_report_##op##s##_asm;\

// Align 8/16-byte thunks to 32 bytes (2^5): their fast path fits in 32 bytes
// (and the full thunk for 32-bit shadow offsets), packing two per cache line.
#define ASAN_MEMORY_ACCESS_CALLBACK_ADD_8(reg, op) \
BEGINF(reg, op, 8, add, 5) ;\
        ASAN_MEMORY_ACCESS_CHECK_ADD(reg, op, 8, cmpb) ;\
        ASAN_MEMORY_ACCESS_FAIL(reg, op, 8, add) ;\
ENDF(reg, op, 8, add)

#define ASAN_MEMORY_ACCESS_CALLBACK_ADD_16(reg, op) \
BEGINF(reg, op, 16, add, 5) ;\
        ASAN_MEMORY_ACCESS_CHECK_ADD(reg, op, 16, cmpw) ;\
        ASAN_MEMORY_ACCESS_FAIL(reg, op, 16, add) ;\
ENDF(reg, op, 16, add)

// Instantiate all but R10 and R11 callbacks. We are using PLTSafe class with
// the intrinsic, which guarantees that the code generation will never emit
// R10 or R11 callback.
#define ASAN_MEMORY_ACCESS_CALLBACKS_ADD(s, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RAX, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RBX, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RCX, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RDX, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RSI, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RDI, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(RBP, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R8, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R9, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R12, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R13, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R14, op) \
ASAN_MEMORY_ACCESS_CALLBACK_ADD_##s(R15, op)

ASAN_MEMORY_ACCESS_CALLBACKS_ADD(8, load)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(8, store)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(4, load)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(4, store)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(1, load)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(1, store)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(2, load)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(2, store)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(16, load)
ASAN_MEMORY_ACCESS_CALLBACKS_ADD(16, store)

#endif

NO_EXEC_STACK_DIRECTIVE
