// RUN: llvm-tblgen -gen-dag-isel -I %p/../../include %s | FileCheck %s

include "llvm/Target/Target.td"

def TestTargetInstrInfo : InstrInfo;

def TestTarget : Target {
  let InstructionSet = TestTargetInstrInfo;
}

def REG : Register<"REG">;
def GPR : RegisterClass<"TestTarget", [i32], 32, (add REG)>;

// A node with an output glue, used as a non-root operand of the pattern below.
def myglue : SDNode<"MYISD::MYGLUE", SDTIntBinOp, [SDNPOutGlue]>;
def myop : SDNode<"MYISD::MYOP", SDTIntBinOp, []>;

// The non-root out-glue node used to be recorded, which shifted every later
// recorded operand slot by one even though nothing consumed that record.
// CHECK-LABEL: OPC_CheckOpcode, TARGET_VAL(MYISD::MYOP)
// CHECK: OPC_CheckOpcode, TARGET_VAL(MYISD::MYGLUE)
// CHECK-NEXT: OPC_RecordChild0, // #0 = $a
// CHECK-NEXT: OPC_RecordChild1, // #1 = $b
// CHECK-NEXT: OPC_MoveParent,
// CHECK-NEXT: OPC_RecordChild1, // #2 = $c
// CHECK-NEXT: OPC_MorphNodeTo1GlueOutput, TARGET_VAL(::INSTR),
// CHECK-NEXT: MVT::i32, 3/*#Ops*/, /*OperandList*/0, // Ops = #0 #1 #2
// CHECK-NOT: glue output node
def INSTR : Instruction {
  let OutOperandList = (outs GPR:$r);
  let InOperandList = (ins GPR:$a, GPR:$b, GPR:$c);
  let Pattern = [(set i32:$r, (myop (myglue GPR:$a, GPR:$b), GPR:$c))];
}
