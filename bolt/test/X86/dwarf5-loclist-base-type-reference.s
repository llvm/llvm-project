# REQUIRES: system-linux

# RUN: llvm-mc -dwarf-version=5 -filetype=obj -triple x86_64-unknown-linux \
# RUN:   %s -o %t.o
# RUN: %clang %cflags -dwarf-5 %t.o -o %t.exe -Wl,-q
# RUN: llvm-bolt %t.exe -o %t.bolt --update-debug-sections
# RUN: llvm-dwarfdump --verify %t.bolt
# RUN: llvm-dwarfdump --debug-info %t.bolt | FileCheck %s

## Verify BOLT updates the reference to a base type DIE in a location list
## expression. The base type DIE moves because BOLT adds attributes to the CU.

# CHECK: DW_OP_lit0, DW_OP_convert (0x{{[0-9a-f]+}}) "int", DW_OP_stack_value

	.text
	.globl	main
main:
	retq
	.size	main, .-main

	.section	.debug_abbrev,"",@progbits
	.byte	1, 17, 1                # CU, has children
	.byte	0, 0
	.byte	2, 52, 0                # variable, no children
	.byte	2, 23                   # DW_AT_location, DW_FORM_sec_offset
	.byte	0, 0
	.byte	3, 36, 0                # base_type, no children
	.byte	3, 8                    # DW_AT_name, DW_FORM_string
	.byte	0, 0
	.byte	0

	.section	.debug_info,"",@progbits
.Lcu:
	.long	.Lcu_end-.Lcu_start     # Length
.Lcu_start:
	.short	5                       # DWARF version
	.byte	1                       # DW_UT_compile
	.byte	8                       # Address size
	.long	.debug_abbrev           # Abbrev offset
	.byte	1                       # CU
	.byte	2                       # variable
	.long	.Lloclist               # DW_AT_location
.Lint:
	.byte	3                       # base_type
	.asciz	"int"                   # DW_AT_name
	.byte	0                       # End children of CU
.Lcu_end:

	.section	.debug_loclists,"",@progbits
	.long	.Lloclists_end-.Lloclists_start  # Length
.Lloclists_start:
	.short	5                       # DWARF version
	.byte	8                       # Address size
	.byte	0                       # Segment selector size
	.long	0                       # Offset entry count
.Lloclist:
	.byte	8                       # DW_LLE_start_length
	.quad	main
	.byte	1                       # Length
	.byte	4                       # Expression length
	.byte	0x30                    # DW_OP_lit0
	.byte	0xa8, .Lint-.Lcu        # DW_OP_convert int
	.byte	0x9f                    # DW_OP_stack_value
	.byte	0                       # DW_LLE_end_of_list
.Lloclists_end:
