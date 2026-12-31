// RUN: not llvm-tblgen -I %p/../../../include -gen-global-isel-combiner \
// RUN:     -combiners=MyCombiner %s 2>&1 | \
// RUN: FileCheck %s -implicit-check-not=error:

// Check that a named immediate whose name is already used by another operand
// is rejected, instead of losing its constant check.

include "llvm/Target/Target.td"
include "llvm/Target/GlobalISel/Combine.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

// CHECK: :[[@LINE+1]]:{{[0-9]+}}: error: immediate operand 'c' cannot share its name with another operand
def RegThenImm : GICombineRule<
  (defs root:$dst),
  (match (G_ADD $t, $x, $c),
         (G_SUB $dst, $t, 0:$c)),
  (apply (G_MUL $dst, $x, $x))>;

// CHECK: :[[@LINE+1]]:{{[0-9]+}}: error: immediate operand 'c' cannot share its name with another operand
def ImmThenImm : GICombineRule<
  (defs root:$dst),
  (match (G_AND $t, $x, 0:$c),
         (G_OR $dst, $t, 1:$c)),
  (apply (G_MUL $dst, $x, $x))>;

// CHECK: :[[@LINE+1]]:{{[0-9]+}}: error: Failed to parse one or more rules
def MyCombiner: GICombiner<"GenMyCombiner", [
  RegThenImm,
  ImmThenImm
]>;
