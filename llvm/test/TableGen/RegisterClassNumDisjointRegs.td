// RUN: llvm-tblgen --gen-register-info -I %p/../../include %s | FileCheck %s

// Check that NumDisjointRegs counts registers that share no register units,
// so overlapping tuples are not double counted.

include "llvm/Target/Target.td"

// CHECK: inline constexpr MCRegisterClassStorage<{{[0-9, ]+}}> MyTargetMCRegisterClassStorage = {
// CHECK: MyTarget::GPRRegClassID,
// CHECK: 4, /* NumDisjointRegs */
// CHECK: MyTarget::PairsRegClassID,
// CHECK: 2, /* NumDisjointRegs */
// CHECK: MyTarget::AlignedPairsRegClassID,
// CHECK: 2, /* NumDisjointRegs */

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

let Namespace = "MyTarget" in {
def sub0 : SubRegIndex<32>;
def sub1 : SubRegIndex<32, 32>;
}

class MyReg<string n, list<Register> subregs = []> : Register<n> {
  let Namespace = "MyTarget";
  let SubRegs = subregs;
  let SubRegIndices = !if(!empty(subregs), [], [sub0, sub1]);
  let CoveredBySubRegs = !not(!empty(subregs));
}

def R0 : MyReg<"r0">;
def R1 : MyReg<"r1">;
def R2 : MyReg<"r2">;
def R3 : MyReg<"r3">;

def R0_R1 : MyReg<"r0_r1", [R0, R1]>;
def R1_R2 : MyReg<"r1_r2", [R1, R2]>;
def R2_R3 : MyReg<"r2_r3", [R2, R3]>;

def GPR : RegisterClass<"MyTarget", [i32], 32, (add R0, R1, R2, R3)>;

// Three pairs, but R1_R2 overlaps both neighbors.
def Pairs : RegisterClass<"MyTarget", [i64], 64, (add R0_R1, R1_R2, R2_R3)>;

def AlignedPairs : RegisterClass<"MyTarget", [i64], 64, (add R0_R1, R2_R3)>;
