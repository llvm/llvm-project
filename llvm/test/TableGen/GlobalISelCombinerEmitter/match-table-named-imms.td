// RUN: llvm-tblgen -I %p/../../../include -gen-global-isel-combiner \
// RUN:     -combiners=MyCombiner %s | \
// RUN: FileCheck %s

// Check that a named immediate keeps its constant check when its name is
// already used by another operand.

include "llvm/Target/Target.td"
include "llvm/Target/GlobalISel/Combine.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

def RegThenImm : GICombineRule<
  (defs root:$dst),
  (match (G_ADD $t, $x, $c),
         (G_SUB $dst, $t, 0:$c)),
  (apply (G_MUL $dst, $x, $x))>;

def ImmThenImm : GICombineRule<
  (defs root:$dst),
  (match (G_AND $t, $x, 0:$c),
         (G_OR $dst, $t, 1:$c)),
  (apply (G_MUL $dst, $x, $x))>;

def MyCombiner: GICombiner<"GenMyCombiner", [
  RegThenImm,
  ImmThenImm
]>;

// CHECK:       GIM_Try, /*On fail goto*//*Label 3*/ GIMT_Encode4({{[0-9]+}}), // Rule ID 0 //
// CHECK-NEXT:  GIM_CheckSimplePredicate, GIMT_Encode2(GICXXPred_Simple_IsRule0Enabled),
// CHECK-NEXT:  // MIs[0] dst
// CHECK-NEXT:  // No operand predicates
// CHECK-NEXT:  // MIs[0] t
// CHECK-NEXT:  GIM_RecordInsnIgnoreCopies, /*DefineMI*/1, /*MI*/0, /*OpIdx*/1, // MIs[1]
// CHECK-NEXT:  GIM_CheckOpcode, /*MI*/1, GIMT_Encode2(TargetOpcode::G_ADD),
// CHECK-NEXT:  // MIs[1] x
// CHECK-NEXT:  // No operand predicates
// CHECK-NEXT:  // MIs[1] c
// CHECK-NEXT:  // No operand predicates
// CHECK-NEXT:  // MIs[0] c
// CHECK-NEXT:  GIM_CheckIsSameOperandIgnoreCopies, /*MI*/0, /*OpIdx*/2, /*OtherMI*/1, /*OtherOpIdx*/2,
// CHECK-NEXT:  GIM_CheckIsSafeToFold, /*NumInsns*/1,
// CHECK-NEXT:  // Combiner Rule #0: RegThenImm
// CHECK:       GIM_Try, /*On fail goto*//*Label 4*/ GIMT_Encode4({{[0-9]+}}), // Rule ID 1 //
// CHECK-NEXT:  GIM_CheckSimplePredicate, GIMT_Encode2(GICXXPred_Simple_IsRule1Enabled),
// CHECK-NEXT:  // MIs[0] dst
// CHECK-NEXT:  // No operand predicates
// CHECK-NEXT:  // MIs[0] t
// CHECK-NEXT:  GIM_RecordInsnIgnoreCopies, /*DefineMI*/1, /*MI*/0, /*OpIdx*/1, // MIs[1]
// CHECK-NEXT:  GIM_CheckOpcode, /*MI*/1, GIMT_Encode2(TargetOpcode::G_AND),
// CHECK-NEXT:  // MIs[1] x
// CHECK-NEXT:  // No operand predicates
// CHECK-NEXT:  // MIs[1] c
// CHECK-NEXT:  GIM_CheckConstantInt8, /*MI*/1, /*Op*/2, 0,
// CHECK-NEXT:  // MIs[0] c
// CHECK-NEXT:  GIM_CheckIsSameOperandIgnoreCopies, /*MI*/0, /*OpIdx*/2, /*OtherMI*/1, /*OtherOpIdx*/2,
// CHECK-NEXT:  GIM_CheckIsSafeToFold, /*NumInsns*/1,
// CHECK-NEXT:  // Combiner Rule #1: ImmThenImm
