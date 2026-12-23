// RUN: llvm-tblgen -gen-dag-isel -I %p/../../include %s | FileCheck %s

include "llvm/Target/Target.td"

def MyTargetISA : InstrInfo;
def MyTarget : Target { let InstructionSet = MyTargetISA; }

def R0 : Register<"r0"> { let Namespace = "MyTarget"; }
def R1 : Register<"r1"> { let Namespace = "MyTarget"; }
def X0 : Register<"x0"> { let Namespace = "MyTarget"; }
def GPR32 : RegisterClass<"MyTarget", [i32], 32, (add R0, R1)>;
def GPR32Low : RegisterClass<"MyTarget", [i32], 32, (add R0)>;
def GPR64 : RegisterClass<"MyTarget", [i64], 64, (add X0)>;
def GPR3264 : RegisterClass<"MyTarget", [i32, i64], 64, (add X0)>;

def HasA : Predicate<"Subtarget->hasA()">;
def ModeA : HwMode<[HasA]>;
def HasB : Predicate<"Subtarget->hasB()">;
def ModeB : HwMode<[HasB]>;

def SameTypes : RegClassByHwMode<[DefaultMode, ModeA], [GPR32, GPR32Low]>;
def SameTypesNoDefault : RegClassByHwMode<[ModeA, ModeB], [GPR32, GPR32Low]>;
def DiffTypes : RegClassByHwMode<[DefaultMode, ModeA], [GPR32, GPR64]>;
def DiffTypeLists : RegClassByHwMode<[DefaultMode, ModeA], [GPR32, GPR3264]>;

class I<dag OOps, dag IOps, list<dag> Pat> : Instruction {
  let Namespace = "MyTarget";
  let OutOperandList = OOps;
  let InOperandList = IOps;
  let Pattern = Pat;
}

// The classes have the same type in every mode.
def ADD : I<(outs SameTypes:$rd), (ins SameTypes:$rs, SameTypes:$rt),
            [(set SameTypes:$rd, (add SameTypes:$rs, SameTypes:$rt))]>;

// CHECK:      TARGET_VAL(ISD::ADD),
// CHECK-NEXT: OPC_RecordChild0, // #0 = $rs
// CHECK-NEXT: OPC_RecordChild1, // #1 = $rt
// CHECK-NEXT: OPC_CheckTypeI32,
// CHECK-NEXT: OPC_MorphNodeTo1None, TARGET_VAL(MyTarget::ADD),
// CHECK-NEXT:     MVT::i32, 2/*#Ops*/, /*OperandList*/0, // Ops = #0 #1

// The classes have the same type, but there is no DefaultMode entry.
def SUB : I<(outs SameTypesNoDefault:$rd),
            (ins SameTypesNoDefault:$rs, SameTypesNoDefault:$rt),
            [(set SameTypesNoDefault:$rd,
                  (sub SameTypesNoDefault:$rs, SameTypesNoDefault:$rt))]>;

// CHECK:      TARGET_VAL(ISD::SUB),
// CHECK-NEXT: OPC_RecordChild0, // #0 = $rs
// CHECK-NEXT: OPC_CheckChild0TypeByHwMode0/*{(m1:i32),(m2:i32)}*/,
// CHECK-NEXT: OPC_RecordChild1, // #1 = $rt
// CHECK-NEXT: OPC_CheckChild1TypeByHwMode0/*{(m1:i32),(m2:i32)}*/,
// CHECK-NEXT: OPC_CheckTypeByHwMode0/*{(m1:i32),(m2:i32)}*/,
// CHECK-NEXT: OPC_MorphNodeToByHwMode, TARGET_VAL(MyTarget::SUB), 0,
// CHECK-NEXT:     1/*#VTs*/, /*{(m1:i32),(m2:i32)}*/0, 2/*#Ops*/, /*OperandList*/0, // Ops = #0 #1

// The type of the class depends on the mode.
def MUL : I<(outs DiffTypes:$rd), (ins DiffTypes:$rs, DiffTypes:$rt),
            [(set DiffTypes:$rd, (mul DiffTypes:$rs, DiffTypes:$rt))]>;

// CHECK:      TARGET_VAL(ISD::MUL),
// CHECK-NEXT: OPC_RecordChild0, // #0 = $rs
// CHECK-NEXT: OPC_RecordChild1, // #1 = $rt
// CHECK-NEXT: OPC_CheckTypeByHwMode, /*{(*:i32),(m1:i64)}*/1,
// CHECK-NEXT: OPC_MorphNodeToByHwMode, TARGET_VAL(MyTarget::MUL), 0,
// CHECK-NEXT:     1/*#VTs*/, /*{(*:i32),(m1:i64)}*/1, 2/*#Ops*/, /*OperandList*/0, // Ops = #0 #1

// The classes have different type lists, but the inferred type is the same in
// every mode.
def XOR : I<(outs DiffTypeLists:$rd), (ins GPR32:$rs, GPR32:$rt),
            [(set DiffTypeLists:$rd, (xor GPR32:$rs, GPR32:$rt))]>;

// CHECK:      TARGET_VAL(ISD::XOR),
// CHECK-NEXT: OPC_RecordChild0, // #0 = $rs
// CHECK-NEXT: OPC_RecordChild1, // #1 = $rt
// CHECK-NEXT: OPC_CheckTypeI32,
// CHECK-NEXT: OPC_MorphNodeTo1None, TARGET_VAL(MyTarget::XOR),
// CHECK-NEXT:     MVT::i32, 2/*#Ops*/, /*OperandList*/0, // Ops = #0 #1
