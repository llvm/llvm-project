# REQUIRES: lld, x86

# Check that integer variables smaller than int are sign- or zero-extended when
# they live in a wider register, like variables in memory are. DWARF has no
# number for CX or CL, so all of these are described as RCX, which holds
# 0xfffffffe in the minidump.

# RUN: llvm-mc -triple=x86_64-windows-msvc --filetype=obj %s > %t.obj
# RUN: lld-link /debug:dwarf /nodefaultlib /entry:main %t.obj /out:%t.exe /base:0x140000000
# RUN: yaml2obj %S/../../NativePDB/Inputs/register-variable-size.yaml -o %t.dmp
# RUN: %lldb -c %t.dmp -o "image add %t.exe" \
# RUN:   -o "image load --file %t.exe --slide 0" \
# RUN:   -o "frame variable -L s c us uc p" \
# RUN:   -o "frame variable 's * 2'" -o "frame variable 's < 0'" \
# RUN:   -o "frame variable 'c * 2'" -o "frame variable 'us + 1'" \
# RUN:   -o "frame variable 'uc + 1'" -o "frame variable 'p + s'" \
# RUN:   -o exit | FileCheck %s

# CHECK-LABEL: (lldb) frame variable -L s c us uc p
# CHECK:       rcx: (short) s = -2
# CHECK:       rcx: (signed char) c = '\xfe'
# CHECK:       rcx: (unsigned short) us = 65534
# CHECK:       rcx: (unsigned char) uc = '\xfe'
# CHECK:       rdx: (char *) p = 0x0000000000008000
# CHECK-LABEL: (lldb) frame variable 's * 2'
# CHECK:       (int) result = -4
# CHECK-LABEL: (lldb) frame variable 's < 0'
# CHECK:       (bool) result = true
# CHECK-LABEL: (lldb) frame variable 'c * 2'
# CHECK:       (int) result = -4
# CHECK-LABEL: (lldb) frame variable 'us + 1'
# CHECK:       (int) result = 65535
# CHECK-LABEL: (lldb) frame variable 'uc + 1'
# CHECK:       (int) result = 255
# CHECK-LABEL: (lldb) frame variable 'p + s'
# CHECK:       (char *) result = 0x0000000000007ffe

        .text
        .globl  main
main:
        # The minidump's pc is 0x17 bytes into the function.
        .fill   32, 1, 0x90
        retq
.Lmain_end:

        .section .debug_abbrev,"dr"
        .byte   1                       # Abbreviation Code
        .byte   17                      # DW_TAG_compile_unit
        .byte   1                       # DW_CHILDREN_yes
        .byte   19                      # DW_AT_language
        .byte   5                       # DW_FORM_data2
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   17                      # DW_AT_low_pc
        .byte   1                       # DW_FORM_addr
        .byte   18                      # DW_AT_high_pc
        .byte   6                       # DW_FORM_data4
        .byte   0
        .byte   0
        .byte   2                       # Abbreviation Code
        .byte   46                      # DW_TAG_subprogram
        .byte   1                       # DW_CHILDREN_yes
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   17                      # DW_AT_low_pc
        .byte   1                       # DW_FORM_addr
        .byte   18                      # DW_AT_high_pc
        .byte   6                       # DW_FORM_data4
        .byte   0
        .byte   0
        .byte   3                       # Abbreviation Code
        .byte   52                      # DW_TAG_variable
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   73                      # DW_AT_type
        .byte   19                      # DW_FORM_ref4
        .byte   2                       # DW_AT_location
        .byte   24                      # DW_FORM_exprloc
        .byte   0
        .byte   0
        .byte   4                       # Abbreviation Code
        .byte   36                      # DW_TAG_base_type
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   62                      # DW_AT_encoding
        .byte   11                      # DW_FORM_data1
        .byte   11                      # DW_AT_byte_size
        .byte   11                      # DW_FORM_data1
        .byte   0
        .byte   0
        .byte   5                       # Abbreviation Code
        .byte   15                      # DW_TAG_pointer_type
        .byte   0                       # DW_CHILDREN_no
        .byte   73                      # DW_AT_type
        .byte   19                      # DW_FORM_ref4
        .byte   0
        .byte   0
        .byte   0

        .macro  variable name, type, reg
        .byte   3                       # DW_TAG_variable
        .asciz  "\name"                 # DW_AT_name
        .long   \type-.Lcu_begin        # DW_AT_type
        .byte   1                       # DW_AT_location
        .byte   0x50+\reg               # DW_OP_reg0+reg
        .endm

        .macro  base_type name, encoding, size
        .byte   4                       # DW_TAG_base_type
        .asciz  "\name"                 # DW_AT_name
        .byte   \encoding               # DW_AT_encoding
        .byte   \size                   # DW_AT_byte_size
        .endm

        .section .debug_info,"dr"
.Lcu_begin:
        .long   .Lcu_end-.Lcu_start     # Length of Unit
.Lcu_start:
        .short  4                       # DWARF version number
        .secrel32 .debug_abbrev         # Offset Into Abbrev. Section
        .byte   8                       # Address Size
        .byte   1                       # DW_TAG_compile_unit
        .short  12                      # DW_AT_language (DW_LANG_C99)
        .asciz  "a.c"                   # DW_AT_name
        .quad   main                    # DW_AT_low_pc
        .long   .Lmain_end-main         # DW_AT_high_pc
        .byte   2                       # DW_TAG_subprogram
        .asciz  "main"                  # DW_AT_name
        .quad   main                    # DW_AT_low_pc
        .long   .Lmain_end-main         # DW_AT_high_pc
        variable s, .Lshort, 2          # RCX
        variable c, .Lschar, 2          # RCX
        variable us, .Lushort, 2        # RCX
        variable uc, .Luchar, 2         # RCX
        variable p, .Lptr, 1            # RDX
        .byte   0                       # End Of Children Mark
.Lshort:
        base_type "short", 5, 2         # DW_ATE_signed
.Lschar:
        base_type "signed char", 6, 1   # DW_ATE_signed_char
.Lushort:
        base_type "unsigned short", 7, 2 # DW_ATE_unsigned
.Luchar:
        base_type "unsigned char", 8, 1 # DW_ATE_unsigned_char
.Lchar:
        base_type "char", 6, 1          # DW_ATE_signed_char
.Lptr:
        .byte   5                       # DW_TAG_pointer_type
        .long   .Lchar-.Lcu_begin       # DW_AT_type
        .byte   0                       # End Of Children Mark
.Lcu_end:
