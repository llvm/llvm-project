## Check that the relocations of .debug_aranges are applied.

# RUN: llvm-mc -triple x86_64-unknown-linux %s -filetype=obj -o %t.o
# RUN: llvm-dwarfdump --debug-aranges %t.o | FileCheck %s

#      CHECK: Address Range Header: {{.*}} cu_offset = 0x00000010,
# CHECK-NEXT: [0x0000000000000008, 0x000000000000000c)
#  CHECK-NOT: {{.}}

	.text
	.zero	0x8
.Lbegin:
	.zero	0x4
.Lend:

	.section	.debug_info,"",@progbits
	.zero	0x10
.Lcu:

	.section	.debug_aranges,"",@progbits
	.long	.Lset_end-.Lversion     # Length of set
.Lversion:
	.short	2                       # Version
	.long	.Lcu                    # Offset into .debug_info
	.byte	8                       # Address size
	.byte	0                       # Segment selector size
	.zero	4                       # Padding
	.quad	.Lbegin                 # Address
	.quad	.Lend-.Lbegin           # Length
	.quad	0                       # Terminator
	.quad	0
.Lset_end:
