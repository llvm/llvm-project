/// Check that empty location lists are emitted as a single DW_LLE_end_of_list entry,
/// and that BOLT reuses the same entry for multiple empty loclists.
// REQUIRES: system-linux

// RUN: llvm-mc --filetype=obj --triple aarch64-unknown-linux-gnu %s -o %t.o
// RUN: ld.lld %t.o -o %t.exe -q
// RUN: llvm-bolt %t.exe -o %t.bolt --update-debug-sections
// RUN: llvm-dwarfdump --show-form --debug-info %t.exe | FileCheck %s --check-prefix=CHECK-PRE
// RUN: llvm-dwarfdump --show-form --debug-info %t.bolt | FileCheck %s --check-prefix=CHECK-BOLT

// CHECK-PRE:      DW_TAG_inlined_subroutine
// CHECK-PRE-NEXT:   DW_AT_abstract_origin [DW_FORM_ref4] (0x00000040 "inlined_helper")

// CHECK-PRE:        DW_TAG_formal_parameter
// CHECK-PRE-NEXT:     DW_AT_location [DW_FORM_loclistx] (indexed (0x2) loclist = 0x00000038:
// CHECK-PRE-NEXT:        [0x[[#%x,]], 0x[[#%x,]]): DW_OP_reg0 W0)
// CHECK-PRE-NEXT:     DW_AT_abstract_origin [DW_FORM_ref4] (0x00000048 "a")
// CHECK-PRE-EMPTY:
// CHECK-PRE-NEXT:   DW_TAG_variable
// CHECK-PRE-NEXT:     DW_AT_location [DW_FORM_loclistx] (indexed (0x3) loclist = 0x0000003e:
// CHECK-PRE-NEXT:        [0x[[#%x,]], 0x[[#%x,]]): DW_OP_reg19 W19)
// CHECK-PRE-NEXT:     DW_AT_abstract_origin [DW_FORM_ref4] (0x00000050 "b")
// CHECK-PRE-EMPTY:

// CHECK-BOLT:      DW_TAG_inlined_subroutine
// CHECK-BOLT-NEXT:   DW_AT_abstract_origin [DW_FORM_ref4] (0x00000041 "inlined_helper")

// CHECK-BOLT:        DW_TAG_formal_parameter
// CHECK-BOLT-NEXT:     DW_AT_location [DW_FORM_loclistx] (indexed (0x2) loclist = 0x0000002e: )
// CHECK-BOLT-NEXT:     DW_AT_abstract_origin [DW_FORM_ref4] (0x00000049 "a")
// CHECK-BOLT-EMPTY:
// CHECK-BOLT-NEXT:   DW_TAG_variable
// CHECK-BOLT-NEXT:     DW_AT_location [DW_FORM_loclistx] (indexed (0x2) loclist = 0x0000002e: )
// CHECK-BOLT-NEXT:     DW_AT_abstract_origin [DW_FORM_ref4] (0x00000051 "b")
// CHECK-BOLT-EMPTY:

// clang -S -O3 -gdwarf-5 test.c
//
// [[gnu::noinline]] int opaque(int v) { return v * 3 + 1; }
//
// static int inlined_helper(int a) {
//   int b = opaque(a);
//   return b + opaque(b);
// }
//
// void test(int x) {
//   asm goto("nop" :::: dead);
//   volatile int tmp1 = x + 1;
//   return;
//
// dead:
//   volatile int tmp2 = inlined_helper(x);
// }

	.file	"test.c"
	.text
	.globl	opaque                          // -- Begin function opaque
	.p2align	2
	.type	opaque,@function
opaque:                                 // @opaque
.Lfunc_begin0:
	.file	0 "." "test.c" md5 0xf3989ea711553b8da00e41b887e52b2d
	.cfi_startproc
// %bb.0:                               // %entry
	//DEBUG_VALUE: opaque:v <- $w0
	.loc	0 1 48 prologue_end             // test.c:1:48
	add	w8, w0, w0, lsl #1
	.loc	0 1 52 is_stmt 0                // test.c:1:52
	add	w0, w8, #1
.Ltmp0:
	//DEBUG_VALUE: opaque:v <- [DW_OP_LLVM_entry_value 1] $w0
	.loc	0 1 39                          // test.c:1:39
	ret
.Ltmp1:
.Lfunc_end0:
	.size	opaque, .Lfunc_end0-opaque
	.cfi_endproc
                                        // -- End function
	.globl	test                            // -- Begin function test
	.p2align	2
	.type	test,@function
test:                                   // @test
.Lfunc_begin1:
	.loc	0 8 0 is_stmt 1                 // test.c:8:0
	.cfi_startproc
// %bb.0:                               // %entry
	//DEBUG_VALUE: test:x <- $w0
	stp	x29, x30, [sp, #-32]!           // 16-byte Folded Spill
	.cfi_def_cfa_offset 32
	str	x19, [sp, #16]                  // 8-byte Spill
	mov	x29, sp
	.cfi_def_cfa w29, 32
	.cfi_offset w19, -16
	.cfi_offset w30, -24
	.cfi_offset w29, -32
	.cfi_remember_state
.Ltmp2:
	.loc	0 9 3 prologue_end              // test.c:9:3
	//APP
	nop
	//NO_APP
.Ltmp3:
// %bb.1:                               // %asm.fallthrough
	//DEBUG_VALUE: test:x <- $w0
	.loc	0 10 25                         // test.c:10:25
	add	w8, w0, #1
	.loc	0 10 16 is_stmt 0               // test.c:10:16
	str	w8, [x29, #28]
	.cfi_def_cfa wsp, 32
	.loc	0 15 1 epilogue_begin is_stmt 1 // test.c:15:1
	ldr	x19, [sp, #16]                  // 8-byte Reload
	ldp	x29, x30, [sp], #32             // 16-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w30
	.cfi_restore w29
	ret
.Ltmp4:
.LBB1_2:                                // Inline asm indirect target
                                        // %dead
                                        // Label of block must be emitted
	.cfi_restore_state
	//DEBUG_VALUE: test:x <- $w0
	//DEBUG_VALUE: inlined_helper:a <- $w0
	//DEBUG_LABEL: test:dead
	.loc	0 4 11                          // test.c:4:11 @[ test.c:14:23 ]
	bl	opaque
.Ltmp5:
	//DEBUG_VALUE: test:x <- [DW_OP_LLVM_entry_value 1] $w0
	.loc	0 4 11                          // test.c:4:11 @[ test.c:14:23 ]
	mov	w19, w0
.Ltmp6:
	//DEBUG_VALUE: inlined_helper:b <- $w19
	.loc	0 5 14                          // test.c:5:14 @[ test.c:14:23 ]
	bl	opaque
.Ltmp7:
	.loc	0 5 12                          // test.c:5:12 @[ test.c:14:23 ]
	add	w8, w0, w19
.Ltmp8:
	.loc	0 14 16                         // test.c:14:16
	str	w8, [x29, #24]
	.cfi_def_cfa wsp, 32
	.loc	0 15 1 epilogue_begin           // test.c:15:1
	ldr	x19, [sp, #16]                  // 8-byte Reload
.Ltmp9:
	ldp	x29, x30, [sp], #32             // 16-byte Folded Reload
	.cfi_def_cfa_offset 0
	.cfi_restore w19
	.cfi_restore w30
	.cfi_restore w29
	ret
.Ltmp10:
.Lfunc_end1:
	.size	test, .Lfunc_end1-test
	.cfi_endproc
                                        // -- End function
	.section	.debug_loclists,"",@progbits
	.word	.Ldebug_list_header_end0-.Ldebug_list_header_start0 // Length
.Ldebug_list_header_start0:
	.hword	5                               // Version
	.byte	8                               // Address size
	.byte	0                               // Segment selector size
	.word	4                               // Offset entry count
.Lloclists_table_base0:
	.word	.Ldebug_loc0-.Lloclists_table_base0
	.word	.Ldebug_loc1-.Lloclists_table_base0
	.word	.Ldebug_loc2-.Lloclists_table_base0
	.word	.Ldebug_loc3-.Lloclists_table_base0
.Ldebug_loc0:
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Lfunc_begin0-.Lfunc_begin0    //   starting offset
	.uleb128 .Ltmp0-.Lfunc_begin0           //   ending offset
	.byte	1                               // Loc expr size
	.byte	80                              // DW_OP_reg0
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Ltmp0-.Lfunc_begin0           //   starting offset
	.uleb128 .Lfunc_end0-.Lfunc_begin0      //   ending offset
	.byte	4                               // Loc expr size
	.byte	163                             // DW_OP_entry_value
	.byte	1                               // 1
	.byte	80                              // DW_OP_reg0
	.byte	159                             // DW_OP_stack_value
	.byte	0                               // DW_LLE_end_of_list
.Ldebug_loc1:
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Lfunc_begin1-.Lfunc_begin0    //   starting offset
	.uleb128 .Ltmp5-.Lfunc_begin0           //   ending offset
	.byte	1                               // Loc expr size
	.byte	80                              // DW_OP_reg0
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Ltmp5-.Lfunc_begin0           //   starting offset
	.uleb128 .Lfunc_end1-.Lfunc_begin0      //   ending offset
	.byte	4                               // Loc expr size
	.byte	163                             // DW_OP_entry_value
	.byte	1                               // 1
	.byte	80                              // DW_OP_reg0
	.byte	159                             // DW_OP_stack_value
	.byte	0                               // DW_LLE_end_of_list
.Ldebug_loc2:
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Ltmp4-.Lfunc_begin0           //   starting offset
	.uleb128 .Ltmp5-.Lfunc_begin0           //   ending offset
	.byte	1                               // Loc expr size
	.byte	80                              // DW_OP_reg0
	.byte	0                               // DW_LLE_end_of_list
.Ldebug_loc3:
	.byte	4                               // DW_LLE_offset_pair
	.uleb128 .Ltmp6-.Lfunc_begin0           //   starting offset
	.uleb128 .Ltmp9-.Lfunc_begin0           //   ending offset
	.byte	1                               // Loc expr size
	.byte	99                              // DW_OP_reg19
	.byte	0                               // DW_LLE_end_of_list
.Ldebug_list_header_end0:
	.section	.debug_abbrev,"",@progbits
	.byte	1                               // Abbreviation Code
	.byte	17                              // DW_TAG_compile_unit
	.byte	1                               // DW_CHILDREN_yes
	.byte	37                              // DW_AT_producer
	.byte	37                              // DW_FORM_strx1
	.byte	19                              // DW_AT_language
	.byte	5                               // DW_FORM_data2
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	114                             // DW_AT_str_offsets_base
	.byte	23                              // DW_FORM_sec_offset
	.byte	16                              // DW_AT_stmt_list
	.byte	23                              // DW_FORM_sec_offset
	.byte	27                              // DW_AT_comp_dir
	.byte	37                              // DW_FORM_strx1
	.ascii	"\341\177"                      // DW_AT_APPLE_optimized
	.byte	25                              // DW_FORM_flag_present
	.byte	17                              // DW_AT_low_pc
	.byte	27                              // DW_FORM_addrx
	.byte	18                              // DW_AT_high_pc
	.byte	6                               // DW_FORM_data4
	.byte	115                             // DW_AT_addr_base
	.byte	23                              // DW_FORM_sec_offset
	.ascii	"\214\001"                      // DW_AT_loclists_base
	.byte	23                              // DW_FORM_sec_offset
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	2                               // Abbreviation Code
	.byte	46                              // DW_TAG_subprogram
	.byte	1                               // DW_CHILDREN_yes
	.byte	17                              // DW_AT_low_pc
	.byte	27                              // DW_FORM_addrx
	.byte	18                              // DW_AT_high_pc
	.byte	6                               // DW_FORM_data4
	.byte	64                              // DW_AT_frame_base
	.byte	24                              // DW_FORM_exprloc
	.byte	122                             // DW_AT_call_all_calls
	.byte	25                              // DW_FORM_flag_present
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	39                              // DW_AT_prototyped
	.byte	25                              // DW_FORM_flag_present
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	63                              // DW_AT_external
	.byte	25                              // DW_FORM_flag_present
	.ascii	"\341\177"                      // DW_AT_APPLE_optimized
	.byte	25                              // DW_FORM_flag_present
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	3                               // Abbreviation Code
	.byte	5                               // DW_TAG_formal_parameter
	.byte	0                               // DW_CHILDREN_no
	.byte	2                               // DW_AT_location
	.byte	34                              // DW_FORM_loclistx
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	4                               // Abbreviation Code
	.byte	46                              // DW_TAG_subprogram
	.byte	1                               // DW_CHILDREN_yes
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	39                              // DW_AT_prototyped
	.byte	25                              // DW_FORM_flag_present
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.ascii	"\341\177"                      // DW_AT_APPLE_optimized
	.byte	25                              // DW_FORM_flag_present
	.byte	32                              // DW_AT_inline
	.byte	33                              // DW_FORM_implicit_const
	.byte	1
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	5                               // Abbreviation Code
	.byte	5                               // DW_TAG_formal_parameter
	.byte	0                               // DW_CHILDREN_no
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	6                               // Abbreviation Code
	.byte	52                              // DW_TAG_variable
	.byte	0                               // DW_CHILDREN_no
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	7                               // Abbreviation Code
	.byte	36                              // DW_TAG_base_type
	.byte	0                               // DW_CHILDREN_no
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	62                              // DW_AT_encoding
	.byte	11                              // DW_FORM_data1
	.byte	11                              // DW_AT_byte_size
	.byte	11                              // DW_FORM_data1
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	8                               // Abbreviation Code
	.byte	46                              // DW_TAG_subprogram
	.byte	1                               // DW_CHILDREN_yes
	.byte	17                              // DW_AT_low_pc
	.byte	27                              // DW_FORM_addrx
	.byte	18                              // DW_AT_high_pc
	.byte	6                               // DW_FORM_data4
	.byte	64                              // DW_AT_frame_base
	.byte	24                              // DW_FORM_exprloc
	.byte	122                             // DW_AT_call_all_calls
	.byte	25                              // DW_FORM_flag_present
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	39                              // DW_AT_prototyped
	.byte	25                              // DW_FORM_flag_present
	.byte	63                              // DW_AT_external
	.byte	25                              // DW_FORM_flag_present
	.ascii	"\341\177"                      // DW_AT_APPLE_optimized
	.byte	25                              // DW_FORM_flag_present
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	9                               // Abbreviation Code
	.byte	52                              // DW_TAG_variable
	.byte	0                               // DW_CHILDREN_no
	.byte	2                               // DW_AT_location
	.byte	24                              // DW_FORM_exprloc
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	10                              // Abbreviation Code
	.byte	10                              // DW_TAG_label
	.byte	0                               // DW_CHILDREN_no
	.byte	3                               // DW_AT_name
	.byte	37                              // DW_FORM_strx1
	.byte	58                              // DW_AT_decl_file
	.byte	11                              // DW_FORM_data1
	.byte	59                              // DW_AT_decl_line
	.byte	11                              // DW_FORM_data1
	.byte	57                              // DW_AT_decl_column
	.byte	11                              // DW_FORM_data1
	.byte	17                              // DW_AT_low_pc
	.byte	27                              // DW_FORM_addrx
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	11                              // Abbreviation Code
	.byte	29                              // DW_TAG_inlined_subroutine
	.byte	1                               // DW_CHILDREN_yes
	.byte	49                              // DW_AT_abstract_origin
	.byte	19                              // DW_FORM_ref4
	.byte	17                              // DW_AT_low_pc
	.byte	27                              // DW_FORM_addrx
	.byte	18                              // DW_AT_high_pc
	.byte	6                               // DW_FORM_data4
	.byte	88                              // DW_AT_call_file
	.byte	11                              // DW_FORM_data1
	.byte	89                              // DW_AT_call_line
	.byte	11                              // DW_FORM_data1
	.byte	87                              // DW_AT_call_column
	.byte	11                              // DW_FORM_data1
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	12                              // Abbreviation Code
	.byte	5                               // DW_TAG_formal_parameter
	.byte	0                               // DW_CHILDREN_no
	.byte	2                               // DW_AT_location
	.byte	34                              // DW_FORM_loclistx
	.byte	49                              // DW_AT_abstract_origin
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	13                              // Abbreviation Code
	.byte	52                              // DW_TAG_variable
	.byte	0                               // DW_CHILDREN_no
	.byte	2                               // DW_AT_location
	.byte	34                              // DW_FORM_loclistx
	.byte	49                              // DW_AT_abstract_origin
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	14                              // Abbreviation Code
	.byte	72                              // DW_TAG_call_site
	.byte	0                               // DW_CHILDREN_no
	.byte	127                             // DW_AT_call_origin
	.byte	19                              // DW_FORM_ref4
	.byte	125                             // DW_AT_call_return_pc
	.byte	27                              // DW_FORM_addrx
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	15                              // Abbreviation Code
	.byte	72                              // DW_TAG_call_site
	.byte	1                               // DW_CHILDREN_yes
	.byte	127                             // DW_AT_call_origin
	.byte	19                              // DW_FORM_ref4
	.byte	125                             // DW_AT_call_return_pc
	.byte	27                              // DW_FORM_addrx
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	16                              // Abbreviation Code
	.byte	73                              // DW_TAG_call_site_parameter
	.byte	0                               // DW_CHILDREN_no
	.byte	2                               // DW_AT_location
	.byte	24                              // DW_FORM_exprloc
	.byte	126                             // DW_AT_call_value
	.byte	24                              // DW_FORM_exprloc
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	17                              // Abbreviation Code
	.byte	53                              // DW_TAG_volatile_type
	.byte	0                               // DW_CHILDREN_no
	.byte	73                              // DW_AT_type
	.byte	19                              // DW_FORM_ref4
	.byte	0                               // EOM(1)
	.byte	0                               // EOM(2)
	.byte	0                               // EOM(3)
	.section	.debug_info,"",@progbits
.Lcu_begin0:
	.word	.Ldebug_info_end0-.Ldebug_info_start0 // Length of Unit
.Ldebug_info_start0:
	.hword	5                               // DWARF version number
	.byte	1                               // DWARF Unit Type
	.byte	8                               // Address Size (in bytes)
	.word	.debug_abbrev                   // Offset Into Abbrev. Section
	.byte	1                               // Abbrev [1] 0xc:0xb5 DW_TAG_compile_unit
	.byte	0                               // DW_AT_producer
	.hword	29                              // DW_AT_language
	.byte	1                               // DW_AT_name
	.word	.Lstr_offsets_base0             // DW_AT_str_offsets_base
	.word	.Lline_table_start0             // DW_AT_stmt_list
	.byte	2                               // DW_AT_comp_dir
                                        // DW_AT_APPLE_optimized
	.byte	0                               // DW_AT_low_pc
	.word	.Lfunc_end1-.Lfunc_begin0       // DW_AT_high_pc
	.word	.Laddr_table_base0              // DW_AT_addr_base
	.word	.Lloclists_table_base0          // DW_AT_loclists_base
	.byte	2                               // Abbrev [2] 0x27:0x19 DW_TAG_subprogram
	.byte	0                               // DW_AT_low_pc
	.word	.Lfunc_end0-.Lfunc_begin0       // DW_AT_high_pc
	.byte	1                               // DW_AT_frame_base
	.byte	111
                                        // DW_AT_call_all_calls
	.byte	7                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	1                               // DW_AT_decl_line
                                        // DW_AT_prototyped
	.word	89                              // DW_AT_type
                                        // DW_AT_external
                                        // DW_AT_APPLE_optimized
	.byte	3                               // Abbrev [3] 0x36:0x9 DW_TAG_formal_parameter
	.byte	0                               // DW_AT_location
	.byte	9                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	1                               // DW_AT_decl_line
	.word	89                              // DW_AT_type
	.byte	0                               // End Of Children Mark
	.byte	4                               // Abbrev [4] 0x40:0x19 DW_TAG_subprogram
	.byte	3                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	3                               // DW_AT_decl_line
                                        // DW_AT_prototyped
	.word	89                              // DW_AT_type
                                        // DW_AT_APPLE_optimized
                                        // DW_AT_inline
	.byte	5                               // Abbrev [5] 0x48:0x8 DW_TAG_formal_parameter
	.byte	5                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	3                               // DW_AT_decl_line
	.word	89                              // DW_AT_type
	.byte	6                               // Abbrev [6] 0x50:0x8 DW_TAG_variable
	.byte	6                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	4                               // DW_AT_decl_line
	.word	89                              // DW_AT_type
	.byte	0                               // End Of Children Mark
	.byte	7                               // Abbrev [7] 0x59:0x4 DW_TAG_base_type
	.byte	4                               // DW_AT_name
	.byte	5                               // DW_AT_encoding
	.byte	4                               // DW_AT_byte_size
	.byte	8                               // Abbrev [8] 0x5d:0x5e DW_TAG_subprogram
	.byte	1                               // DW_AT_low_pc
	.word	.Lfunc_end1-.Lfunc_begin1       // DW_AT_high_pc
	.byte	1                               // DW_AT_frame_base
	.byte	109
                                        // DW_AT_call_all_calls
	.byte	8                               // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	8                               // DW_AT_decl_line
                                        // DW_AT_prototyped
                                        // DW_AT_external
                                        // DW_AT_APPLE_optimized
	.byte	3                               // Abbrev [3] 0x68:0x9 DW_TAG_formal_parameter
	.byte	1                               // DW_AT_location
	.byte	12                              // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	8                               // DW_AT_decl_line
	.word	89                              // DW_AT_type
	.byte	9                               // Abbrev [9] 0x71:0xb DW_TAG_variable
	.byte	2                               // DW_AT_location
	.byte	145
	.byte	28
	.byte	10                              // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	10                              // DW_AT_decl_line
	.word	187                             // DW_AT_type
	.byte	9                               // Abbrev [9] 0x7c:0xb DW_TAG_variable
	.byte	2                               // DW_AT_location
	.byte	145
	.byte	24
	.byte	11                              // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	14                              // DW_AT_decl_line
	.word	187                             // DW_AT_type
	.byte	10                              // Abbrev [10] 0x87:0x6 DW_TAG_label
	.byte	13                              // DW_AT_name
	.byte	0                               // DW_AT_decl_file
	.byte	13                              // DW_AT_decl_line
	.byte	1                               // DW_AT_decl_column
	.byte	2                               // DW_AT_low_pc
	.byte	11                              // Abbrev [11] 0x8d:0x1a DW_TAG_inlined_subroutine
	.word	64                              // DW_AT_abstract_origin
	.byte	2                               // DW_AT_low_pc
	.word	.Ltmp8-.Ltmp4                   // DW_AT_high_pc
	.byte	0                               // DW_AT_call_file
	.byte	14                              // DW_AT_call_line
	.byte	23                              // DW_AT_call_column
	.byte	12                              // Abbrev [12] 0x9a:0x6 DW_TAG_formal_parameter
	.byte	2                               // DW_AT_location
	.word	72                              // DW_AT_abstract_origin
	.byte	13                              // Abbrev [13] 0xa0:0x6 DW_TAG_variable
	.byte	3                               // DW_AT_location
	.word	80                              // DW_AT_abstract_origin
	.byte	0                               // End Of Children Mark
	.byte	14                              // Abbrev [14] 0xa7:0x6 DW_TAG_call_site
	.word	39                              // DW_AT_call_origin
	.byte	3                               // DW_AT_call_return_pc
	.byte	15                              // Abbrev [15] 0xad:0xd DW_TAG_call_site
	.word	39                              // DW_AT_call_origin
	.byte	4                               // DW_AT_call_return_pc
	.byte	16                              // Abbrev [16] 0xb3:0x6 DW_TAG_call_site_parameter
	.byte	1                               // DW_AT_location
	.byte	80
	.byte	2                               // DW_AT_call_value
	.byte	131
	.byte	0
	.byte	0                               // End Of Children Mark
	.byte	0                               // End Of Children Mark
	.byte	17                              // Abbrev [17] 0xbb:0x5 DW_TAG_volatile_type
	.word	89                              // DW_AT_type
	.byte	0                               // End Of Children Mark
.Ldebug_info_end0:
	.section	.debug_str_offsets,"",@progbits
	.word	60                              // Length of String Offsets Set
	.hword	5
	.hword	0
.Lstr_offsets_base0:
	.section	.debug_str,"MS",@progbits,1
.Linfo_string0:
	.byte	0                               // string offset=0 ;
.Linfo_string1:
	.asciz	"test.c"                        // string offset=1 ; test.c
.Linfo_string2:
	.asciz	"."                             // string offset=8 ; .
.Linfo_string3:
	.asciz	"inlined_helper"                // string offset=10 ; inlined_helper
.Linfo_string4:
	.asciz	"int"                           // string offset=25 ; int
.Linfo_string5:
	.asciz	"a"                             // string offset=29 ; a
.Linfo_string6:
	.asciz	"b"                             // string offset=31 ; b
.Linfo_string7:
	.asciz	"opaque"                        // string offset=33 ; opaque
.Linfo_string8:
	.asciz	"test"                          // string offset=40 ; test
.Linfo_string9:
	.asciz	"v"                             // string offset=45 ; v
.Linfo_string10:
	.asciz	"tmp1"                          // string offset=47 ; tmp1
.Linfo_string11:
	.asciz	"tmp2"                          // string offset=52 ; tmp2
.Linfo_string12:
	.asciz	"x"                             // string offset=57 ; x
.Linfo_string13:
	.asciz	"dead"                          // string offset=59 ; dead
	.section	.debug_str_offsets,"",@progbits
	.word	.Linfo_string0
	.word	.Linfo_string1
	.word	.Linfo_string2
	.word	.Linfo_string3
	.word	.Linfo_string4
	.word	.Linfo_string5
	.word	.Linfo_string6
	.word	.Linfo_string7
	.word	.Linfo_string8
	.word	.Linfo_string9
	.word	.Linfo_string10
	.word	.Linfo_string11
	.word	.Linfo_string12
	.word	.Linfo_string13
	.section	.debug_addr,"",@progbits
	.word	.Ldebug_addr_end0-.Ldebug_addr_start0 // Length of contribution
.Ldebug_addr_start0:
	.hword	5                               // DWARF version number
	.byte	8                               // Address size
	.byte	0                               // Segment selector size
.Laddr_table_base0:
	.xword	.Lfunc_begin0
	.xword	.Lfunc_begin1
	.xword	.Ltmp4
	.xword	.Ltmp5
	.xword	.Ltmp7
.Ldebug_addr_end0:
	.section	".note.GNU-stack","",@progbits
	.addrsig
	.section	.debug_line,"",@progbits
.Lline_table_start0:
