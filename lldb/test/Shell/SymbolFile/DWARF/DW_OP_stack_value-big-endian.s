# REQUIRES: powerpc-registered-target

# Test that the members of a struct are found if its value in a big-endian file
# is the result of a DWARF expression.

# RUN: llvm-mc -filetype=obj -triple powerpc64-unknown-linux %s -o %t
# RUN: %lldb %t -o "target variable --format x number pair" -b | FileCheck %s

# CHECK-LABEL: target variable
# CHECK: (unsigned int) number = 0x11223344
# CHECK: (pair_t) pair = (first = 0x1122, second = 0x3344)

        .section        .debug_abbrev,"",@progbits
        .byte   1                       # Abbreviation Code
        .byte   17                      # DW_TAG_compile_unit
        .byte   1                       # DW_CHILDREN_yes
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   2                       # Abbreviation Code
        .byte   36                      # DW_TAG_base_type
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   11                      # DW_AT_byte_size
        .byte   11                      # DW_FORM_data1
        .byte   62                      # DW_AT_encoding
        .byte   11                      # DW_FORM_data1
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   3                       # Abbreviation Code
        .byte   19                      # DW_TAG_structure_type
        .byte   1                       # DW_CHILDREN_yes
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   11                      # DW_AT_byte_size
        .byte   11                      # DW_FORM_data1
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   4                       # Abbreviation Code
        .byte   13                      # DW_TAG_member
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   73                      # DW_AT_type
        .byte   19                      # DW_FORM_ref4
        .byte   56                      # DW_AT_data_member_location
        .byte   11                      # DW_FORM_data1
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   5                       # Abbreviation Code
        .byte   52                      # DW_TAG_variable
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   73                      # DW_AT_type
        .byte   19                      # DW_FORM_ref4
        .byte   2                       # DW_AT_location
        .byte   24                      # DW_FORM_exprloc
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   0                       # EOM(3)

        .section        .debug_info,"",@progbits
.Lcu_begin0:
        .long   .Ldebug_info_end0-.Ldebug_info_start0 # Length of Unit
.Ldebug_info_start0:
        .short  4                       # DWARF version number
        .long   .debug_abbrev           # Offset Into Abbrev. Section
        .byte   8                       # Address Size (in bytes)
        .byte   1                       # Abbrev DW_TAG_compile_unit
        .asciz  "pair.c"                # DW_AT_name
.Lushort:
        .byte   2                       # Abbrev DW_TAG_base_type
        .asciz  "unsigned short"        # DW_AT_name
        .byte   2                       # DW_AT_byte_size
        .byte   7                       # DW_AT_encoding
.Luint:
        .byte   2                       # Abbrev DW_TAG_base_type
        .asciz  "unsigned int"          # DW_AT_name
        .byte   4                       # DW_AT_byte_size
        .byte   7                       # DW_AT_encoding
.Lpair:
        .byte   3                       # Abbrev DW_TAG_structure_type
        .asciz  "pair_t"                # DW_AT_name
        .byte   4                       # DW_AT_byte_size
        .byte   4                       # Abbrev DW_TAG_member
        .asciz  "first"                 # DW_AT_name
        .long   .Lushort-.Lcu_begin0    # DW_AT_type
        .byte   0                       # DW_AT_data_member_location
        .byte   4                       # Abbrev DW_TAG_member
        .asciz  "second"                # DW_AT_name
        .long   .Lushort-.Lcu_begin0    # DW_AT_type
        .byte   2                       # DW_AT_data_member_location
        .byte   0                       # End Of Children Mark

        .byte   5                       # Abbrev DW_TAG_variable
        .asciz  "number"                # DW_AT_name
        .long   .Luint-.Lcu_begin0      # DW_AT_type
        .byte   6                       # DW_AT_location
        .byte   0xc                     # DW_OP_const4u
        .long   0x11223344
        .byte   0x9f                    # DW_OP_stack_value

        .byte   5                       # Abbrev DW_TAG_variable
        .asciz  "pair"                  # DW_AT_name
        .long   .Lpair-.Lcu_begin0      # DW_AT_type
        .byte   6                       # DW_AT_location
        .byte   0xc                     # DW_OP_const4u
        .long   0x11223344
        .byte   0x9f                    # DW_OP_stack_value

        .byte   0                       # End Of Children Mark
.Ldebug_info_end0:
