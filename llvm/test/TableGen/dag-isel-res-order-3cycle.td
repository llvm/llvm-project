// RUN: llvm-tblgen -gen-dag-isel -I %p/../../include %s | FileCheck %s

// The (outs) order of an instruction does not have to match the order of the
// set destinations in its Pattern. The emitted node's results follow the
// (outs) order, so the matcher has to map each result of the source pattern to
// the def that holds it. Here the (outs) order is a 3-cycle of the Pattern
// order, so that mapping is not the same as the inverse-free identity or a
// swap: $c holds result #0 of mynode3, $a holds result #1 and $b holds #2.

include "llvm/Target/Target.td"

def TestTargetInstrInfo : InstrInfo;

def TestTarget : Target {
  let InstructionSet = TestTargetInstrInfo;
}

def REG : Register<"REG">;
def GPR : RegisterClass<"TestTarget", [i32], 32, (add REG)>;

def SDTMyNode3 : SDTypeProfile<3, 2,
  [SDTCisInt<0>, SDTCisInt<1>, SDTCisInt<2>,
   SDTCisSameAs<0, 3>, SDTCisSameAs<1, 4>]>;
def mynode3 : SDNode<"TestTarget", SDTMyNode3, []>;

// CHECK-LABEL: OPC_CheckOpcode, TARGET_VAL(TestTarget)
// CHECK: OPC_EmitNode, TARGET_VAL(::INSTR3)
// CHECK: Results = #2 #3 #4
// CHECK: OPC_CompleteMatch, 3, 4, 2, 3
def INSTR3 : Instruction {
  let OutOperandList = (outs GPR:$a, GPR:$b, GPR:$c);
  let InOperandList = (ins GPR:$t0, GPR:$t1);
  let Pattern = [(set i32:$c, i32:$a, i32:$b, (mynode3 i32:$t0, i32:$t1))];
}
