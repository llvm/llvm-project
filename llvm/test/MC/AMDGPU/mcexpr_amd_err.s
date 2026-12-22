// RUN: not llvm-mc -triple=amdgpu7.00-amd-amdhsa %s -filetype=null 2>&1 | FileCheck --check-prefix=ASM %s

.set one, 1
.set two, 2
.set three, 3

.set max_empty, max()
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: empty max expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set min_empty, min()
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: empty min expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set or_empty, or()
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: empty or expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_post_aux_comma, max(one,)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: mismatch of commas in max expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_pre_aux_comma, max(,one)
// asm: :[[@line-1]]:{{[0-9]+}}: error: unknown token in expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_double_comma, max(one,, two)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unknown token in expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_no_comma, max(one two)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unexpected token in max expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_missing_paren, max(two
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unexpected token in max expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_expression_one, max(three, four,
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unknown token in expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set or_expression_one, or(four, five
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unexpected token in or expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set min_expression_one, min(four,five
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: unexpected token in min expression
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set max_no_lparen, max four, five)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected newline

.set max_no_paren, max one, two, three
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected newline

.set max_rparen_only, max)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected newline

.set min_no_lparen, min four, five)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected newline

.set occupancy_wrong_arity, occupancy(one, two, three)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: occupancy expression expects 9 operands
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set alignto_wrong_arity, alignto(one)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: alignto expression expects 2 operands
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set totalnumvgprs_wrong_arity, totalnumvgprs(one)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: totalnumvgprs expression expects 2 operands
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set extrasgprs_wrong_arity, extrasgprs(one, two, three, one)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: extrasgprs expression expects 3 operands
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set hwreg_no_comma, hwreg(1 2, 3)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected a comma or a closing parenthesis
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set hwreg_no_second_comma, hwreg(1, 2 3)
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected a comma or a closing parenthesis
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set hwreg_missing_paren, hwreg(1, 2, 3
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: expected a closing parenthesis
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set four, 4
.set five, 5

.set structured_no_colon, {id 1}
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: colon expected
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set structured_no_field_name, {1: 2}
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: field name expected
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set structured_no_comma, {id: 1 offset: 2}
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: comma or closing brace expected
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set structured_trailing_comma, {id: 1,}
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: field name expected
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set structured_no_rcurly, {id: 1
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: comma or closing brace expected
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression

.set structured_duplicate_field, {id: 1, id: 2}
// ASM: :[[@LINE-1]]:{{[0-9]+}}: error: duplicate field
// ASM: :[[@LINE-2]]:{{[0-9]+}}: error: missing expression
