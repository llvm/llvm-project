## Check that llvm-bolt --update-debug-sections rejects a .gdb_index section
## whose header offsets or constant pool entries point outside the section,
## instead of reading or writing out of bounds while rewriting it.

# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux %s -o %t.o
# RUN: ld.lld %t.o -o %t.exe
# RUN: llvm-bolt %t.exe -o %t.bolt --update-debug-sections
# RUN: llvm-dwarfdump --gdb-index %t.bolt | FileCheck %s --check-prefix=VALID

## The section is too small to hold the header.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym TRUNCATED=1 %s -o %t1.o
# RUN: ld.lld %t1.o -o %t1.exe
# RUN: not llvm-bolt %t1.exe -o %t1.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADHDR

## The symbol table offset is past the end of the section.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym SYMTAB_SHIFT=44 %s -o %t2.o
# RUN: ld.lld %t2.o -o %t2.exe
# RUN: not llvm-bolt %t2.exe -o %t2.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADHDR

## The address area starts before the types CU list.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym ADDR_SHIFT=-16 %s -o %t3.o
# RUN: ld.lld %t3.o -o %t3.exe
# RUN: not llvm-bolt %t3.exe -o %t3.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADHDR

## The constant pool offset is past the end of the section.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym POOL_SHIFT=0x10000 %s -o %t4.o
# RUN: ld.lld %t4.o -o %t4.exe
# RUN: not llvm-bolt %t4.exe -o %t4.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADHDR

## The types CU list does not match the type units in .debug_info.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym TU_PAD=8 %s -o %t7.o
# RUN: ld.lld %t7.o -o %t7.exe
# RUN: not llvm-bolt %t7.exe -o %t7.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADSIZE

## A CU vector runs past the end of the constant pool.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym CUVEC_NUM=8 %s -o %t5.o
# RUN: ld.lld %t5.o -o %t5.exe
# RUN: not llvm-bolt %t5.exe -o %t5.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADCUVEC

## A symbol points to a CU vector past the end of the constant pool.
# RUN: llvm-mc -dwarf-version=4 -filetype=obj -triple x86_64-unknown-linux --defsym CUVEC_SHIFT=0x1000 %s -o %t6.o
# RUN: ld.lld %t6.o -o %t6.exe
# RUN: not llvm-bolt %t6.exe -o %t6.bolt --update-debug-sections 2>&1 | FileCheck %s --check-prefix=BADCUVEC

# VALID:      Version = 7
# VALID:      CU list offset = 0x18, has 1 entries:
# VALID-NEXT:   0: Offset = 0x0, Length = 0x
# VALID:      Address area offset = 0x28, has 1 entries:
# VALID:      Symbol table offset = 0x3c, size = 1, filled slots:
# VALID-NEXT:   0: Name offset = 0x0, CU vector offset = 0x8
# VALID:      Constant pool offset = 0x44, has 1 CU vectors:
# VALID-NEXT:   0(0x8): 0x30000000

# BADHDR:   BOLT-ERROR: .gdb_index: malformed header
# BADSIZE:  BOLT-ERROR: .gdb_index: section size mismatch
# BADCUVEC: BOLT-ERROR: .gdb_index: CU vector out of bounds

.ifndef SYMTAB_SHIFT
  .set SYMTAB_SHIFT, 0
.endif
.ifndef ADDR_SHIFT
  .set ADDR_SHIFT, 0
.endif
.ifndef POOL_SHIFT
  .set POOL_SHIFT, 0
.endif
.ifndef CUVEC_NUM
  .set CUVEC_NUM, 1
.endif
.ifndef CUVEC_SHIFT
  .set CUVEC_SHIFT, 0
.endif

  .text
  .file 1 "main.c"
  .globl _start
  .type _start, @function
_start:
.Lfunc_begin0:
  .loc 1 1 0
  xorl %eax, %eax
  retq
.Lfunc_end0:
  .size _start, .Lfunc_end0-_start

  .section .debug_abbrev,"",@progbits
  .byte 1                  # Abbreviation Code
  .byte 0x11               # DW_TAG_compile_unit
  .byte 1                  # DW_CHILDREN_yes
  .byte 0x03, 0x08         # DW_AT_name, DW_FORM_string
  .byte 0x10, 0x17         # DW_AT_stmt_list, DW_FORM_sec_offset
  .byte 0x11, 0x01         # DW_AT_low_pc, DW_FORM_addr
  .byte 0x12, 0x06         # DW_AT_high_pc, DW_FORM_data4
  .byte 0, 0
  .byte 2                  # Abbreviation Code
  .byte 0x2e               # DW_TAG_subprogram
  .byte 0                  # DW_CHILDREN_no
  .byte 0x03, 0x08         # DW_AT_name, DW_FORM_string
  .byte 0x11, 0x01         # DW_AT_low_pc, DW_FORM_addr
  .byte 0x12, 0x06         # DW_AT_high_pc, DW_FORM_data4
  .byte 0x3f, 0x19         # DW_AT_external, DW_FORM_flag_present
  .byte 0, 0
  .byte 0

  .section .debug_info,"",@progbits
.Lcu_begin0:
  .long .Lcu_end0-.Lcu_start0  # Length of Unit
.Lcu_start0:
  .short 4                 # DWARF version number
  .long .debug_abbrev      # Offset Into Abbrev. Section
  .byte 8                  # Address Size
  .byte 1                  # DW_TAG_compile_unit
  .asciz "main.c"          # DW_AT_name
  .long .Lline_table_start0 # DW_AT_stmt_list
  .quad .Lfunc_begin0      # DW_AT_low_pc
  .long .Lfunc_end0-.Lfunc_begin0 # DW_AT_high_pc
  .byte 2                  # DW_TAG_subprogram
  .asciz "_start"          # DW_AT_name
  .quad .Lfunc_begin0      # DW_AT_low_pc
  .long .Lfunc_end0-.Lfunc_begin0 # DW_AT_high_pc
  .byte 0                  # End Of Children Mark
.Lcu_end0:

  .section .gdb_index,"",@progbits
.Lindex:
  .long 7                  # Version
.ifndef TRUNCATED
  .long .Lcu_list-.Lindex  # CU list offset
  .long .Ltu_list-.Lindex  # Types CU list offset
  .long .Laddr-.Lindex+ADDR_SHIFT     # Address area offset
  .long .Lsymtab-.Lindex+SYMTAB_SHIFT # Symbol table offset
  .long .Lpool-.Lindex+POOL_SHIFT     # Constant pool offset
.Lcu_list:
  .quad .Lcu_begin0-.debug_info # CU offset
  .quad .Lcu_end0-.Lcu_begin0   # CU length
.Ltu_list:
.ifdef TU_PAD
  .zero TU_PAD             # Types CU list without type units
.endif
.Laddr:
  .quad .Lfunc_begin0
  .quad .Lfunc_end0
  .long 0                  # CU index
.Lsymtab:
  .long .Lname0-.Lpool                 # Name offset
  .long .Lcuvec0-.Lpool+CUVEC_SHIFT    # CU vector offset
.Lpool:
.Lname0:
  .asciz "_start"
  .byte 0
## The CU vector is the last thing in the section.
.Lcuvec0:
  .long CUVEC_NUM          # Number of CU indices
  .long 0x30000000         # CU 0, global function
.endif

  .section .debug_line,"",@progbits
.Lline_table_start0:
