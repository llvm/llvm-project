// RUN: llvm-tblgen --gen-fast-isel -I %p/../../include %s | \
// RUN:   FileCheck --implicit-check-not='MyTarget::{{MUL|AND|SRL}}' %s

include "llvm/Target/Target.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

def R0 : Register<"r0"> { let Namespace = "MyTarget"; }
def R1 : Register<"r1"> { let Namespace = "MyTarget"; }
def GPR32 : RegisterClass<"MyTarget", [i32], 32, (add R0, R1)>;
def GPR32Low : RegisterClass<"MyTarget", [i32], 32, (add R0)>;

def HasA : Predicate<"Subtarget->hasA()">;
def ModeA : HwMode<[HasA]>;
def HasB : Predicate<"Subtarget->hasB()">;
def ModeB : HwMode<[HasB]>;

def GPR32ByMode : RegClassByHwMode<[DefaultMode, ModeA], [GPR32, GPR32Low]>;
def GPR32Default : RegClassByHwMode<[DefaultMode], [GPR32]>;
def GPR32OnlyA : RegClassByHwMode<[ModeA], [GPR32]>;
def GPR32NoDefault : RegClassByHwMode<[ModeA, ModeB], [GPR32, GPR32Low]>;
def GPR32ByModeOp : RegisterOperand<GPR32ByMode>;

def VTSameByMode : ValueTypeByHwMode<[DefaultMode, ModeA], [i32, i32]>;
def simm8SameByMode : ImmLeaf<VTSameByMode, [{ return isInt<8>(Imm); }]>;
def VTByMode : ValueTypeByHwMode<[DefaultMode, ModeA], [i32, i64]>;
def simm8ByMode : ImmLeaf<VTByMode, [{ return isInt<8>(Imm); }]>;

class I<dag OOps, dag IOps, list<dag> Pat> : Instruction {
  let Namespace = "MyTarget";
  let OutOperandList = OOps;
  let InOperandList = IOps;
  let Pattern = Pat;
}

// The result class is only known for a subtarget, so it is taken from the
// instruction description.
def ADD : I<(outs GPR32ByMode:$rd), (ins GPR32:$rs, GPR32:$rt),
            [(set GPR32ByMode:$rd, (add GPR32:$rs, GPR32:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_ADD_MVT_i32_rr(
// CHECK: return fastEmitInst_rr(MyTarget::ADD, TII.getRegClass(TII.get(MyTarget::ADD), 0), Op0, Op1);

// The RegClassByHwMode may be wrapped in a RegisterOperand.
def SHL : I<(outs GPR32ByModeOp:$rd), (ins GPR32ByModeOp:$rs, GPR32ByModeOp:$rt),
            [(set GPR32ByModeOp:$rd,
                  (shl GPR32ByModeOp:$rs, GPR32ByModeOp:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_SHL_MVT_i32_rr(
// CHECK: return fastEmitInst_rr(MyTarget::SHL, TII.getRegClass(TII.get(MyTarget::SHL), 0), Op0, Op1);

// The operands may also use the RegClassByHwMode.
def SUB : I<(outs GPR32ByMode:$rd), (ins GPR32ByMode:$rs, GPR32ByMode:$rt),
            [(set GPR32ByMode:$rd, (sub GPR32ByMode:$rs, GPR32ByMode:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_SUB_MVT_i32_rr(
// CHECK: return fastEmitInst_rr(MyTarget::SUB, TII.getRegClass(TII.get(MyTarget::SUB), 0), Op0, Op1);

// GPR32OnlyA only has a class and type in ModeA.
def UDIV : I<(outs GPR32OnlyA:$rd), (ins GPR32OnlyA:$rs, GPR32OnlyA:$rt),
             [(set GPR32OnlyA:$rd, (udiv GPR32OnlyA:$rs, GPR32OnlyA:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_UDIV_MVT_i32_rr(
// CHECK: if (((Subtarget->hasA()))) {
// CHECK-NEXT: return fastEmitInst_rr(MyTarget::UDIV, TII.getRegClass(TII.get(MyTarget::UDIV), 0), Op0, Op1);

// GPR32Default has the same class in every mode.
def UMIN : I<(outs GPR32Default:$rd), (ins GPR32Default:$rs, GPR32Default:$rt),
             [(set GPR32Default:$rd,
                   (umin GPR32Default:$rs, GPR32Default:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_UMIN_MVT_i32_rr(
// CHECK: return fastEmitInst_rr(MyTarget::UMIN, &MyTarget::GPR32RegClass, Op0, Op1);

// GPR32NoDefault has a class and type in every mode except the default.
def UREM : I<(outs GPR32NoDefault:$rd),
             (ins GPR32NoDefault:$rs, GPR32NoDefault:$rt),
             [(set GPR32NoDefault:$rd,
                   (urem GPR32NoDefault:$rs, GPR32NoDefault:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_UREM_MVT_i32_rr(
// CHECK: if (((Subtarget->hasA())) || ((Subtarget->hasB()))) {
// CHECK-NEXT: return fastEmitInst_rr(MyTarget::UREM, TII.getRegClass(TII.get(MyTarget::UREM), 0), Op0, Op1);

// The class of GPR32ByMode is GPR32 or a subclass of it in every mode.
def XOR : I<(outs GPR32:$rd), (ins GPR32:$rs, GPR32ByMode:$rt),
            [(set GPR32:$rd, (xor GPR32:$rs, GPR32ByMode:$rt))]>;

// CHECK-LABEL: Register fastEmit_ISD_XOR_MVT_i32_rr(
// CHECK: return fastEmitInst_rr(MyTarget::XOR, &MyTarget::GPR32RegClass, Op0, Op1);

// GPR32 is not a subclass of the class of GPR32ByMode in ModeA.
def MUL : I<(outs GPR32:$rd), (ins GPR32ByMode:$rs, GPR32:$rt),
            [(set GPR32:$rd, (mul GPR32ByMode:$rs, GPR32:$rt))]>;

// GPR32Default uses its default class in ModeA.
def AND : I<(outs GPR32:$rd), (ins GPR32ByMode:$rs, GPR32Default:$rt),
            [(set GPR32:$rd, (and GPR32ByMode:$rs, GPR32Default:$rt))]>;

// The type of the immediate predicate is the same in every mode.
def SRA : I<(outs GPR32ByMode:$rd), (ins GPR32ByMode:$rs, i32imm:$i),
            [(set GPR32ByMode:$rd,
                  (sra GPR32ByMode:$rs, simm8SameByMode:$i))]>;

// CHECK-LABEL: Register fastEmit_ISD_SRA_MVT_i32_ri_Predicate_simm8SameByMode(
// CHECK: return fastEmitInst_ri(MyTarget::SRA, TII.getRegClass(TII.get(MyTarget::SRA), 0), Op0, imm1);

// The type of the immediate predicate depends on a HwMode.
def SRL : I<(outs GPR32ByMode:$rd), (ins GPR32ByMode:$rs, i32imm:$i),
            [(set GPR32ByMode:$rd, (srl GPR32ByMode:$rs, simm8ByMode:$i))]>;
