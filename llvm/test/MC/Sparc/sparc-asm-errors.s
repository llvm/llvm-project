! RUN: not llvm-mc %s -triple=sparc   -show-encoding 2>&1 | FileCheck %s --check-prefix=CHECK --check-prefix=V8 \
! RUN:   --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparcv9 -show-encoding 2>&1 | FileCheck %s --check-prefix=CHECK --check-prefix=V9 \
! RUN:   --implicit-check-not=error:
! RUN: not llvm-mc %s -triple=sparc -mcpu=leon5 -show-encoding 2>&1 | FileCheck %s --check-prefix=LEON5

! Test the lower and upper bounds of 'set'
        ! CHECK: :[[#@LINE+1]]:9: error: set: argument must be between
        set -2147483649, %o1
        ! CHECK: :[[#@LINE+1]]:9: error: set: argument must be between
        set 4294967296, %o1

        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:16: error: unknown membar tag
        membar #BadTag

        ! The LEON5 STBAR write-combining hint is not a MEMBAR tag.
        ! V8: :[[#@LINE+3]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+2]]:16: error: unknown membar tag
        ! LEON5: :[[#@LINE+1]]:9: error: instruction requires a CPU feature not currently enabled
        membar #WriteCombine

        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:16: error: invalid membar mask number
        membar -127

        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:17: error: invalid register name
        membar %foo

        ! CHECK: :[[#@LINE+1]]:9: error: instruction requires a CPU feature not currently enabled
        stbar #StoreLoad

        ! CHECK: :[[#@LINE+2]]:15: error: unknown stbar tag
        ! LEON5: :[[#@LINE+1]]:15: error: unknown stbar tag
        stbar #Foo

        ! CHECK: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! LEON5: :[[#@LINE+1]]:15: error: invalid stbar mask number
        stbar 0x80

        ! CHECK: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! LEON5: :[[#@LINE+1]]:15: error: invalid stbar mask number
        stbar 0x200

! Test the boundary checks on the shift amount
        ! CHECK: :[[#@LINE+1]]:18: error: immediate shift value out of range
        sll %g1, 32, %g2
        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:19: error: immediate shift value out of range
        sllx %g1, 64, %g2

! %r0 - %r31 only; don't truncate the register number to two digits.
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %r32, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %r100, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %r145, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %r310, %g1

! An unknown name after '%' is reported as a register name, or as a
! relocation specifier when it is followed by '('.
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %foo, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %1, %g1
        ! CHECK: :[[#@LINE+1]]:21: error: invalid register name
        ldd [%g1], %f33
        ! CHECK: :[[#@LINE+1]]:20: error: invalid register name
        ld [%g1 + %foo], %g1
        ! CHECK: :[[#@LINE+1]]:16: error: invalid relocation specifier
        sethi %foo(sym), %g1
        ! CHECK: :[[#@LINE+1]]:16: error: unexpected relocation specifier
        sethi %tgd_add(sym), %g1

! Register names are case-sensitive, as in GNU as.
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %G1, %g2
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %SP, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %R14, %g1
        ! CHECK: :[[#@LINE+1]]:16: error: invalid register name
        fmovs %F0, %f1
        ! CHECK: :[[#@LINE+1]]:13: error: invalid register name
        rd %Y, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %O6, %g1
        ! CHECK: :[[#@LINE+1]]:14: error: invalid register name
        mov %I6, %g1

        ! CHECK: :[[#@LINE+1]]:20: error: expected ']'
        ld [%g1 + 4, %g2

        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:14: error: expected register name
        cas [4], %g2, %g3
        ! V8: :[[#@LINE+2]]:9: error: instruction requires a CPU feature not currently enabled
        ! V9: :[[#@LINE+1]]:15: error: expected register name
        cas [%foo], %g2, %g3

        ! CHECK: :[[#@LINE+1]]:12: error: expected branch modifier
        ba,1 label
        ! CHECK: :[[#@LINE+1]]:15: error: expected branch modifier
        bne,a,1 label
        ! Only branches take modifiers after the mnemonic.
        ! CHECK: :[[#@LINE+1]]:13: error: unexpected token
        mov , %g1

        ! CHECK: :[[#@LINE+1]]:13: error: expected register or immediate
        ld [], %g2
        ! CHECK: :[[#@LINE+1]]:19: error: expected register or immediate
        ld [%g1 + ], %g2
        ! V8: :[[#@LINE+2]]:18: error: malformed ASI tag, must be a constant integer expression
        ! V9: :[[#@LINE+1]]:18: error: malformed ASI tag, must be %asi, a constant integer expression, or a named tag
        ld [%g1] ), %g2

        !! The immediate goes before the register in a trap number only without
        !! a condition code register, and with only one register.
        ! CHECK: :[[#@LINE+1]]:21: error: unknown token in expression
        tne %icc, 3+%g1
        ! CHECK: :[[#@LINE+1]]:14: error: unknown token in expression
        ta 3+%g1+4
        ! CHECK: :[[#@LINE+1]]:14: error: unknown token in expression
        ta 3+%f1
        ! CHECK: :[[#@LINE+1]]:16: error: unknown token in expression
        jmpl 8+%i7+4, %g0
        ! CHECK: :[[#@LINE+1]]:16: error: unknown token in expression
        call 8+%o7+4
        ! CHECK: :[[#@LINE+1]]:15: error: unknown token in expression
        ld [4+%f0], %o1
        !! The register must be given by its number, so %fp and %sp are not
        !! accepted there.
        ! CHECK: :[[#@LINE+1]]:18: error: unknown token in expression
        ld [-4 + %fp], %o2
        ! CHECK: :[[#@LINE+1]]:16: error: unknown token in expression
        jmpl 8+%fp, %g0
        ! CHECK: :[[#@LINE+1]]:14: error: unknown token in expression
        ta 3+%sp
        !! A call to an absolute address from -16384 to -8193 or from 8192 to
        !! 16383 is out of range.
        ! CHECK: :[[#@LINE+1]]:14: error: call target out of range
        call 8192
        ! CHECK: :[[#@LINE+1]]:14: error: call target out of range
        call 16383
        ! CHECK: :[[#@LINE+1]]:14: error: call target out of range
        call -8193
        ! CHECK: :[[#@LINE+1]]:14: error: call target out of range
        call -16384
