// RUN: llvm-tblgen -gen-subtarget -I %p/../../include %s | FileCheck %s

// instregex finds instructions by the strings that a match can start with.

include "llvm/Target/Target.td"

def TestTarget : Target;
def R0 : Register<"r0">;
def GPR : RegisterClass<"Test", [i32], 32, (add R0)>;

class Inst : Instruction {
  let Namespace = "Test";
  let OutOperandList = (outs);
  let InOperandList = (ins);
}
foreach n = ["ADDr", "ADDrr", "BDDr", "CDDr", "SUBm", "SUBr", "TSUBr", "XSUBr",
             "MUL", "MUL88", "MULH", "NA", "NAND", "NOR", "ORR", "PORR",
             "SHL", "STB", "STPB", "VPSHL", "VSHL", "XSHL", "QA1", "QB1", "QB2", "QC1"] in
  def n : Inst;

def Model : SchedMachineModel { let CompleteModel = 0; }
let SchedModel = Model in {
  def W : SchedWriteRes<[]>;
  // CHECK: {DBGFIELD(/*ADDr_BDDr*/
  def : InstRW<[W], (instregex "^[AB]DDr$")>;
  // CHECK: {DBGFIELD(/*SUBr_XSUBr*/
  def : InstRW<[W], (instregex "X?SUBr")>;
  // CHECK: {DBGFIELD(/*MUL_MUL88*/
  def : InstRW<[W], (instregex "MUL8*$")>;
  // CHECK: {DBGFIELD(/*NA_NAND*/
  def : InstRW<[W], (instregex "N(AND|A)")>;
  // CHECK: {DBGFIELD(/*ORR_PORR*/
  def : InstRW<[W], (instregex "ORR|P.RR")>;
  // CHECK: {DBGFIELD(/*SHL_VPSHL_VSHL*/
  def : InstRW<[W], (instregex "^(V?|VP?)SHL$")>;
  // CHECK: {DBGFIELD(/*STB_STPB*/
  def : InstRW<[W], (instregex "ST(.B|B)$")>;
  // CHECK: {DBGFIELD(/*QA1_QB1_QC1*/
  def : InstRW<[W], (instregex "Q[A-C]1")>;
}
def : ProcessorModel<"cpu", Model, []>;
