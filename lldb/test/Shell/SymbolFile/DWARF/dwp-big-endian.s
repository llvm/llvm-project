# REQUIRES: powerpc-registered-target

# Test that the index of a big-endian .dwp file is read correctly.

# RUN: llvm-mc -filetype=obj -triple powerpc64-unknown-linux %s -o %t --defsym MAIN=0
# RUN: llvm-mc -filetype=obj -triple powerpc64-unknown-linux %s -o %t.dwp
# RUN: %lldb %t -o "image lookup -t INT0" -o "image lookup -t INT1" -b \
# RUN:   | FileCheck %s

# CHECK-LABEL: image lookup -t INT0
# CHECK: 1 match found
# CHECK: name = "INT0"
# CHECK-LABEL: image lookup -t INT1
# CHECK: 1 match found
# CHECK: name = "INT1"

.set DWO_ID, 0x1122334455667700

.ifdef MAIN
        .section        .debug_abbrev,"",@progbits
        .byte   1                       # Abbreviation Code
        .byte   17                      # DW_TAG_compile_unit
        .byte   0                       # DW_CHILDREN_no
        .ascii  "\260B"                 # DW_AT_GNU_dwo_name
        .byte   8                       # DW_FORM_string
        .ascii  "\261B"                 # DW_AT_GNU_dwo_id
        .byte   7                       # DW_FORM_data8
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   0                       # EOM(3)

.irpc I,01
        .section        .debug_info,"",@progbits
.Lcu_begin\I:
        .long   .Ldebug_info_end\I-.Ldebug_info_start\I # Length of Unit
.Ldebug_info_start\I:
        .short  4                       # DWARF version number
        .long   0                       # Offset Into Abbrev. Section
        .byte   8                       # Address Size (in bytes)
        .byte   1                       # Abbrev DW_TAG_compile_unit
        .asciz  "A.dwo"                 # DW_AT_GNU_dwo_name
        .quad   DWO_ID+\I               # DW_AT_GNU_dwo_id
.Ldebug_info_end\I:
.endr
.else
.irpc I,01
        .section        .debug_abbrev.dwo,"e",@progbits
.Labbrev\I:
        .byte   \I*10+1                 # Abbreviation Code
        .byte   17                      # DW_TAG_compile_unit
        .byte   1                       # DW_CHILDREN_yes
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   \I*10+2                 # Abbreviation Code
        .byte   36                      # DW_TAG_base_type
        .byte   0                       # DW_CHILDREN_no
        .byte   3                       # DW_AT_name
        .byte   8                       # DW_FORM_string
        .byte   62                      # DW_AT_encoding
        .byte   11                      # DW_FORM_data1
        .byte   11                      # DW_AT_byte_size
        .byte   11                      # DW_FORM_data1
        .byte   0                       # EOM(1)
        .byte   0                       # EOM(2)
        .byte   0                       # EOM(3)
.Labbrev_end\I:

        .section        .debug_info.dwo,"e",@progbits
.Lcu_begin\I:
        .long   .Ldebug_info_end\I-.Ldebug_info_start\I # Length of Unit
.Ldebug_info_start\I:
        .short  4                       # DWARF version number
        .long   0                       # Offset Into Abbrev. Section
        .byte   8                       # Address Size (in bytes)
        .byte   \I*10+1                 # Abbrev DW_TAG_compile_unit
        .byte   '0'+\I, '.', 'c', 0     # DW_AT_name
        .byte   \I*10+2                 # Abbrev DW_TAG_base_type
        .byte   'I', 'N', 'T', '0'+\I, 0 # DW_AT_name
        .byte   5                       # DW_AT_encoding
        .byte   4                       # DW_AT_byte_size
        .byte   0                       # End Of Children Mark
.Ldebug_info_end\I:
.endr

        .section        .debug_cu_index,"",@progbits
        .long   2                       # Index version number
        .long   2                       # Section count
        .long   2                       # Unit count
        .long   4                       # Slot count

        .quad   DWO_ID, DWO_ID+1, 0, 0  # Hash table
        .long   1, 2, 0, 0              # Index table

        .long   1                       # DW_SECT_INFO
        .long   3                       # DW_SECT_ABBREV

.irpc I,01
        .long   .Lcu_begin\I-.Lcu_begin0
        .long   .Labbrev\I-.Labbrev0
.endr
.irpc I,01
        .long   .Ldebug_info_end\I-.Lcu_begin\I
        .long   .Labbrev_end\I-.Labbrev\I
.endr
.endif
