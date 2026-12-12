// RUN: not llvm-tblgen -gen-subtarget -I %p/../../include %s -o /dev/null 2>&1 | FileCheck %s

include "llvm/Target/Target.td"

def MyTarget : Target;

def WriteA : SchedWrite;

let OutOperandList = (outs), InOperandList = (ins) in {
  def Inst_Error : Instruction {
    let SchedRW = [WriteA];
  }
}

def ModelError : SchedMachineModel {
  let CompleteModel = 0;
  let WarnRedundantInstRW = 0;
  let ErrorOnRedundantInstRW = 1;
}

def UnitError : ProcResource<1> {
  let SchedModel = ModelError;
}

let SchedModel = ModelError in {
  def : WriteRes<WriteA, [UnitError]>;

  def : InstRW<[WriteA], (instrs Inst_Error)>;
// CHECK: error: InstRW on ModelError matches the base SchedRW of all its instructions
}

def ProcError : ProcessorModel<"proc-error", ModelError, []>;
