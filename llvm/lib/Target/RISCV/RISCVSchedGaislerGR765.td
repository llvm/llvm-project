//===-- RISCVSchedGaislerGR765.td - GR765 Scheduling -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Scheduling model for the Gaisler GR765.
//
// Timing is taken from the GRLIB IP Core User's Manual, Version 2026,
// October 2026, and from measurements on the GR765 FPGA prototype.
// https://download.gaisler.com/products/GRLIB/doc/grip.pdf
//
//===----------------------------------------------------------------------===//

def GaislerGR765Model : SchedMachineModel {
  let MicroOpBufferSize = 0; // In-order.
  let IssueWidth = 2;        // Dual issue.
  let LoadLatency = 2;
  let MispredictPenalty = 5;
  let CompleteModel = false;
  let UnsupportedFeatures = [HasStdExtZcmt, HasStdExtZksed, HasStdExtZksh,
                             HasVInstructions, HasVInstructionsI64,
                             HasStdExtZkr];
}

//===----------------------------------------------------------------------===//
// Processor resources
//===----------------------------------------------------------------------===//

let BufferSize = 0 in {
def GR765UnitALU        : ProcResource<2>; // Integer ALUs
def GR765UnitIMul       : ProcResource<1>; // Integer multiply
def GR765UnitMem        : ProcResource<1>; // Load/Store
def GR765UnitB          : ProcResource<1>; // Branch unit
def GR765UnitIssue0     : ProcResource<1>; // Lane 0 issue slot
def GR765UnitIssue1     : ProcResource<1>; // Lane 1 issue slot
def GR765UnitCrypto     : ProcResource<1>; // AES / SHA unit
def GR765UnitFPALU      : ProcResource<1>; // FP FPR-result path
def GR765UnitFPToInt    : ProcResource<1>; // FP result to integer pipeline
def GR765UnitIDiv       : ProcResource<1>; // Integer divider
def GR765UnitFPDivSqrt  : ProcResource<1>; // FP divide / square root
}

//===----------------------------------------------------------------------===//

let SchedModel = GaislerGR765Model in {

// Instructions may use either issue lane unless their class restricts it.
def GR765UnitIssue : ProcResGroup<[GR765UnitIssue0, GR765UnitIssue1]>;

// Map scheduling writes with identical resource requirements.
multiclass GR765WriteRes<list<SchedWrite> Writes,
                         list<ProcResourceKind> Resources> {
  foreach W = Writes in
    def : WriteRes<W, Resources>;
}

//===----------------------------------------------------------------------===//
// Integer
//===----------------------------------------------------------------------===//

// Branches and jumps issue in lane 1.
def : WriteRes<WriteJmp, [GR765UnitIssue1, GR765UnitB]>;
def : WriteRes<WriteJal, [GR765UnitIssue1, GR765UnitB]>;
def : WriteRes<WriteJalr, [GR765UnitIssue1, GR765UnitB]>;

// Integer ALU results are available to the next pair.
defvar GR765ALUWrites = [WriteIALU32, WriteIALU, WriteShiftImm32,
                         WriteShiftImm, WriteShiftReg32, WriteShiftReg,
                         WriteSHXADD, WriteSHXADD32, WriteRotateImm,
                         WriteRotateImm32, WriteRotateReg, WriteRotateReg32,
                         WriteCLZ, WriteCLZ32, WriteCTZ, WriteCTZ32,
                         WriteCPOP, WriteCPOP32, WriteREV8, WriteORCB,
                         WriteIMinMax, WriteSingleBit, WriteSingleBitImm,
                         WriteBEXT, WriteBEXTI, WriteBREV8, WritePACK,
                         WritePACK32, WriteZIP, WriteXPERM];
let Latency = 1 in
defm : GR765WriteRes<GR765ALUWrites, [GR765UnitIssue, GR765UnitALU]>;

// Carry-less multiply is restricted to lane 0.
let Latency = 1, SingleIssue = true in
def : WriteRes<WriteCLMUL, [GR765UnitIssue0, GR765UnitALU]>;

// AES/SHA use one shared unit.
def GR765WriteCrypto : SchedWriteRes<[GR765UnitIssue, GR765UnitCrypto]> {
  let Latency = 1;
}
def : InstRW<[GR765WriteCrypto], (instregex "^AES(32|64)", "^SHA(256|512)")>;

// Integer multiply uses one shared unit and has two-cycle result latency.
let Latency = 2 in
defm : GR765WriteRes<[WriteIMul, WriteIMul32], [GR765UnitIssue, GR765UnitIMul]>;

// Integer divide/remainder take up to 35 cycles, 32-bit forms up to 19.
let SingleIssue = true in {
let Latency = 35, ReleaseAtCycles = [1, 35] in
defm : GR765WriteRes<[WriteIDiv, WriteIRem], [GR765UnitIssue, GR765UnitIDiv]>;
let Latency = 19, ReleaseAtCycles = [1, 19] in
defm : GR765WriteRes<[WriteIDiv32, WriteIRem32],
                     [GR765UnitIssue, GR765UnitIDiv]>;
}

// Memory operations issue in lane 0.
let Latency = 1 in
defm : GR765WriteRes<[WriteSTB, WriteSTH, WriteSTW, WriteSTD],
                     [GR765UnitIssue0, GR765UnitMem]>;

// Integer loads have two-cycle result latency.
let Latency = 2 in
defm : GR765WriteRes<[WriteLDB, WriteLDH, WriteLDW, WriteLDD],
                     [GR765UnitIssue0, GR765UnitMem]>;

// Atomics are modeled like loads.
let Latency = 2 in
defm : GR765WriteRes<[WriteAtomicW, WriteAtomicD, WriteAtomicLDW,
                      WriteAtomicLDD, WriteAtomicSTW, WriteAtomicSTD],
                     [GR765UnitIssue0, GR765UnitMem]>;

// CSR accesses issue in lane 0.
let Latency = 2 in
def : WriteRes<WriteCSR, [GR765UnitIssue0]>;
def : WriteRes<WriteNop, [GR765UnitIssue]>;

def : InstRW<[WriteIALU], (instrs COPY)>;

//===----------------------------------------------------------------------===//
// Floating point
//===----------------------------------------------------------------------===//

// FP instructions, including FP loads and stores, issue in lane 0 and do not
// pair.
let SingleIssue = true in {
let Latency = 2 in
defm : GR765WriteRes<[WriteFLD16, WriteFLD32, WriteFLD64],
                     [GR765UnitIssue0, GR765UnitMem]>;
let Latency = 2 in {
defm : GR765WriteRes<[WriteFMovI16ToF16, WriteFMovI32ToF32,
                      WriteFMovI64ToF64, WriteFLI16, WriteFLI32, WriteFLI64],
                     [GR765UnitIssue0, GR765UnitFPALU]>;
}

let Latency = 3 in
defm : GR765WriteRes<[WriteFSGNJ16, WriteFSGNJ32, WriteFSGNJ64,
                      WriteFMinMax16, WriteFMinMax32, WriteFMinMax64],
                     [GR765UnitIssue0, GR765UnitFPALU]>;

let Latency = 4 in
defm : GR765WriteRes<[WriteFMul16, WriteFMul32, WriteFMul64,
                      WriteFCvtI32ToF16, WriteFCvtI32ToF32,
                      WriteFCvtI32ToF64, WriteFCvtI64ToF16,
                      WriteFCvtI64ToF32, WriteFCvtI64ToF64,
                      WriteFCvtF32ToF64, WriteFCvtF64ToF32,
                      WriteFCvtF16ToF32, WriteFCvtF32ToF16,
                      WriteFCvtF16ToF64, WriteFCvtF64ToF16],
                     [GR765UnitIssue0, GR765UnitFPALU]>;

let Latency = 5 in
defm : GR765WriteRes<[WriteFAdd16, WriteFAdd32, WriteFAdd64,
                      WriteFMA16, WriteFMA32, WriteFMA64,
                      WriteFRoundF16, WriteFRoundF32, WriteFRoundF64],
                     [GR765UnitIssue0, GR765UnitFPALU]>;

// FP divide and square root share one iterative unit.
let Latency = 17, ReleaseAtCycles = [1, 15] in
defm : GR765WriteRes<[WriteFDiv16, WriteFDiv32],
                     [GR765UnitIssue0, GR765UnitFPDivSqrt]>;
let Latency = 20, ReleaseAtCycles = [1, 18] in
def : WriteRes<WriteFDiv64, [GR765UnitIssue0, GR765UnitFPDivSqrt]>;
let Latency = 25, ReleaseAtCycles = [1, 23] in
defm : GR765WriteRes<[WriteFSqrt16, WriteFSqrt32],
                     [GR765UnitIssue0, GR765UnitFPDivSqrt]>;
let Latency = 28, ReleaseAtCycles = [1, 26] in
def : WriteRes<WriteFSqrt64, [GR765UnitIssue0, GR765UnitFPDivSqrt]>;

// Transfers from the FPU to the integer unit hold both issue lanes.
let ReleaseAtCycles = [2, 2, 1] in
defm : GR765WriteRes<[WriteFST16, WriteFST32, WriteFST64],
                     [GR765UnitIssue0, GR765UnitIssue1, GR765UnitMem]>;
let Latency = 2, ReleaseAtCycles = [2, 2] in
defm : GR765WriteRes<[WriteFMovF16ToI16, WriteFMovF32ToI32,
                      WriteFMovF64ToI64],
                     [GR765UnitIssue0, GR765UnitIssue1]>;
let Latency = 4, ReleaseAtCycles = [4, 4, 4] in
defm : GR765WriteRes<[WriteFCvtF16ToI32, WriteFCvtF16ToI64,
                      WriteFCvtF32ToI32, WriteFCvtF32ToI64,
                      WriteFCvtF64ToI32, WriteFCvtF64ToI64, WriteFClass16,
                      WriteFClass32, WriteFClass64, WriteFCmp16, WriteFCmp32,
                      WriteFCmp64],
                     [GR765UnitIssue0, GR765UnitIssue1, GR765UnitFPToInt]>;
}

//===----------------------------------------------------------------------===//
// Bypass and advance
//===----------------------------------------------------------------------===//

// Load, multiply and CSR results reach store data one cycle early. A branch
// can pair with the load it reads, so load results reach it two cycles early
// and CSR results one.
defvar GR765LoadWrites = [WriteLDB, WriteLDH, WriteLDW, WriteLDD];
def : ReadAdvance<ReadStoreData, 1, !listconcat(GR765LoadWrites,
                                         [WriteIMul, WriteIMul32, WriteCSR])>;
def : ReadAdvance<ReadJmp, 1, !listconcat(GR765LoadWrites, [WriteCSR]),
                  [1, 1, 1, 1]>;

// FP instructions that read an integer register wait for the producer to
// leave the pipeline.
foreach Read = [ReadFMemBase, ReadFCvtI32ToF16, ReadFCvtI32ToF32,
                ReadFCvtI32ToF64, ReadFCvtI64ToF16, ReadFCvtI64ToF32,
                ReadFCvtI64ToF64, ReadFMovI16ToF16, ReadFMovI32ToF32,
                ReadFMovI64ToF64] in
  def : ReadAdvance<Read, -4>;

// FP values passed to the integer unit take one cycle more.
foreach Read = [ReadFStoreData, ReadFCmp16, ReadFCmp32, ReadFCmp64,
                ReadFClass16, ReadFClass32, ReadFClass64,
                ReadFCvtF16ToI32, ReadFCvtF16ToI64, ReadFCvtF32ToI32,
                ReadFCvtF32ToI64, ReadFCvtF64ToI32, ReadFCvtF64ToI64,
                ReadFMovF16ToI16, ReadFMovF32ToI32, ReadFMovF64ToI64] in
  def : ReadAdvance<Read, -1>;

// These operand classes have no modeled bypass or load advance.
foreach Read = [ReadIALU, ReadIALU32, ReadShiftImm, ReadShiftImm32,
                ReadShiftReg, ReadShiftReg32, ReadSHXADD, ReadSHXADD32,
                ReadRotateImm, ReadRotateImm32, ReadRotateReg,
                ReadRotateReg32, ReadCLZ, ReadCLZ32, ReadCTZ, ReadCTZ32,
                ReadCPOP, ReadCPOP32, ReadREV8, ReadORCB, ReadIMinMax,
                ReadSingleBit, ReadSingleBitImm, ReadBREV8, ReadPACK,
                ReadPACK32, ReadZIP, ReadXPERM,
                ReadJalr, ReadCSR, ReadMemBase,
                ReadIDiv, ReadIDiv32, ReadIRem, ReadIRem32, ReadIMul,
                ReadIMul32, ReadAtomicWA, ReadAtomicWD, ReadAtomicDA,
                ReadAtomicDD, ReadAtomicLDW, ReadAtomicLDD, ReadAtomicSTW,
                ReadAtomicSTD, ReadCLMUL,
                ReadFAdd16, ReadFAdd32, ReadFAdd64,
                ReadFMul16, ReadFMul32, ReadFMul64,
                ReadFMA16, ReadFMA16Addend, ReadFMA32, ReadFMA32Addend,
                ReadFMA64, ReadFMA64Addend,
                ReadFDiv16, ReadFDiv32, ReadFDiv64,
                ReadFSqrt16, ReadFSqrt32, ReadFSqrt64,
                ReadFSGNJ16, ReadFSGNJ32, ReadFSGNJ64,
                ReadFMinMax16, ReadFMinMax32, ReadFMinMax64,
                ReadFRoundF16, ReadFRoundF32, ReadFRoundF64,
                ReadFCvtF32ToF64, ReadFCvtF64ToF32,
                ReadFCvtF16ToF32, ReadFCvtF32ToF16,
                ReadFCvtF16ToF64, ReadFCvtF64ToF16] in
  def : ReadAdvance<Read, 0>;

//===----------------------------------------------------------------------===//
// Unsupported extensions
defm : UnsupportedSchedQ;
defm : UnsupportedSchedV;
defm : UnsupportedSchedZabha;
defm : UnsupportedSchedZfaWithQ;
defm : UnsupportedSchedSFB;
defm : UnsupportedSchedZvk;
defm : UnsupportedSchedXsf;
}
