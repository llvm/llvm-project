//=- X86ScheduleZnver5.td - X86 Znver5 Scheduling ------------*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the machine model for Znver5 to support instruction
// scheduling and other instruction cost heuristics.
//
// "SOG" refers to the Software Optimization Guide for the AMD Zen5
// Microarchitecture, publication 58455, revision 1.00:
// https://docs.amd.com/v/u/en-US/58455_1.00
//
// Latencies, throughputs and pipes were measured with llvm-exegesis on a CPU
// with a 512-bit datapath, and compared with the latency table that comes with
// the SOG, Agner Fog's instruction tables and uops.info. Zen 5 CPUs with a
// 256-bit datapath split 512-bit operations; this model does not cover them.
//
//===----------------------------------------------------------------------===//

def Znver5Model : SchedMachineModel {
  let IssueWidth = 8;              // SOG 2.9.7, macro ops dispatched per cycle.
  let MicroOpBufferSize = 448;     // SOG 2.10.3, retire queue entries.
  let LoadLatency = 4;             // SOG 2.12, simple addressing modes.
  int VecLoadLatency = 7;          // SOG 2.12, simple addressing modes.
  int StoreLatency = 1;
  let HighLatency = 14;            // Mean of FP divisions and square roots.
  let MispredictPenalty = 15;      // SOG 2.8, common case.
  let LoopMicroOpBufferSize = 120; // What dispatches in a mispredict penalty.
  let PostRAScheduler = 1;
  let CompleteModel = 1;
}

let SchedModel = Znver5Model in {

//===----------------------------------------------------------------------===//
// Processor resources.
//===----------------------------------------------------------------------===//

def Zn5RCU : RetireControlUnit<Znver5Model.MicroOpBufferSize, 8>;

// Microcode sequencer, used by instructions of more than two macro ops (SOG
// 2.3). Measured: it runs one at a time, integer or vector, while the pipes
// stay free for other instructions. Each takes at least two cycles, unless they
// follow each other directly.
def Zn5Microcode : ProcResource<1>;

// Integer execution unit (SOG 2.10). The scheduler sizes, 88 entries for the
// ALUs and 56 for the AGUs, are from AMD's presentation of Zen 5.

def Zn5ALU0 : ProcResource<1>;
def Zn5ALU1 : ProcResource<1>;
def Zn5ALU2 : ProcResource<1>;
def Zn5ALU3 : ProcResource<1>; // Also starts divisions.
def Zn5ALU4 : ProcResource<1>;
def Zn5ALU5 : ProcResource<1>;

// Multiply.
def Zn5ALU012 : ProcResGroup<[Zn5ALU0, Zn5ALU1, Zn5ALU2]>;

// Shift, bit manipulation, CRC32 and branch.
def Zn5ALU345 : ProcResGroup<[Zn5ALU3, Zn5ALU4, Zn5ALU5]>;

def Zn5ALU : ProcResGroup<[Zn5ALU0, Zn5ALU1, Zn5ALU2,
                           Zn5ALU3, Zn5ALU4, Zn5ALU5]> {
  let BufferSize = 88;
}

def Zn5Divider : ProcResource<1>;

// Load-store unit (SOG 2.12). Every memory operation needs an address, so the
// AGUs also limit loads and stores to four per cycle in total.

def Zn5AGU : ProcResource<4> {
  let BufferSize = 56;
}

// There is no limit on completed loads that wait for retirement. llvm-mca would
// keep them in a LoadQueue, so the model does not define one.
def Zn5Load : ProcResource<4>;

// Loads to vector and mask registers.
def Zn5VecLoad : ProcResource<2> {
  let Super = Zn5Load;
}

def Zn5Store : ProcResource<2> {
  let BufferSize = 104;
}
def Zn5StoreQueue : StoreQueue<Zn5Store>;

// Floating-point unit (SOG 2.11). Which pipes an instruction uses is from AMD's
// latency table and from measurements.

def Zn5FP0 : ProcResource<1>;
def Zn5FP1 : ProcResource<1>;
def Zn5FP2 : ProcResource<1>;
def Zn5FP3 : ProcResource<1>;

// Store data, and results for integer registers or the flags, which take an ALU
// slot as well (left out for string comparisons). Variable blends, two-source
// permutes and ternary logic read their third operand over the source buses of
// these two pipes. FMA does too, but the model leaves that out, because the
// addend is usually forwarded.
def Zn5FP45 : ProcResource<2>;

def Zn5FP01 : ProcResGroup<[Zn5FP0, Zn5FP1]>; // Multiply, FMA, AES.
def Zn5FP12 : ProcResGroup<[Zn5FP1, Zn5FP2]>; // Shuffle, mask producers.
def Zn5FP23 : ProcResGroup<[Zn5FP2, Zn5FP3]>; // FP add, convert, shift.
def Zn5FP03 : ProcResGroup<[Zn5FP0, Zn5FP3]>; // Mask, saturating integer add.

// Two 38-entry schedulers and the 96-entry non-scheduling queue in front of
// them. The third scheduler serves the other two pipes.
def Zn5FP0123 : ProcResGroup<[Zn5FP0, Zn5FP1, Zn5FP2, Zn5FP3]> {
  let BufferSize = 172;
}

// Divisions and square roots start on pipe 1. Two can be in flight.
def Zn5FPDivider : ProcResource<2>;

// Register files. The sizes are from SOG 2.10.3 and, for vector registers, from
// Agner Fog. SOG 2.9.5 describes move elimination; the limit of six per cycle
// is measured.

def Zn5IntegerPRF : RegisterFile<240, [GR64], [1], [1], 6, 0>;
def Zn5FlagPRF : RegisterFile<192, [CCR]>;
def Zn5VectorPRF : RegisterFile<384, [VR64, VR128X, VR256X, VR512],
                                [1, 1, 1, 1], [0, 1, 1, 1], 6, 0>;

//===----------------------------------------------------------------------===//
// Operand latencies.
//===----------------------------------------------------------------------===//

// Register operands of an instruction with a folded load are not needed until
// the load is done.
def : ReadAdvance<ReadAfterLd, Znver5Model.LoadLatency>;
def : ReadAdvance<ReadAfterVecLd, Znver5Model.VecLoadLatency>;
def : ReadAdvance<ReadAfterVecXLd, Znver5Model.VecLoadLatency>;
def : ReadAdvance<ReadAfterVecYLd, Znver5Model.VecLoadLatency>;

// Moving an operand from the integer to the floating-point unit.
def : ReadAdvance<ReadInt2Fpu, -5>;

//===----------------------------------------------------------------------===//
// Helpers.
//===----------------------------------------------------------------------===//

// A scheduler class with its folded load form. A load is part of the macro op
// that uses it, so it only takes an AGU and a load pipe.
multiclass Zn5WriteResPair<X86FoldableSchedWrite SchedRW,
                           list<ProcResourceKind> ExePorts, int Lat,
                           list<int> Res, int UOps, int LoadUOps,
                           ProcResourceKind LoadPort, int LoadLat> {
  defm : X86WriteRes<SchedRW, ExePorts, Lat, Res, UOps>;
  defm : X86WriteRes<SchedRW.Folded, !listconcat([Zn5AGU, LoadPort], ExePorts),
                     !add(LoadLat, Lat),
                     !if(!empty(Res), [], !listconcat([1, 1], Res)), LoadUOps>;
}

multiclass Zn5WriteResIntPair<X86FoldableSchedWrite SchedRW,
                              list<ProcResourceKind> ExePorts, int Lat,
                              list<int> Res = [], int UOps = 1,
                              int LoadUOps = UOps>
    : Zn5WriteResPair<SchedRW, ExePorts, Lat, Res, UOps, LoadUOps, Zn5Load,
                      Znver5Model.LoadLatency>;

multiclass Zn5WriteResVecPair<X86FoldableSchedWrite SchedRW,
                              list<ProcResourceKind> ExePorts, int Lat,
                              list<int> Res = [], int UOps = 1,
                              int LoadUOps = UOps>
    : Zn5WriteResPair<SchedRW, ExePorts, Lat, Res, UOps, LoadUOps, Zn5VecLoad,
                      Znver5Model.VecLoadLatency>;

// A write for instructions that differ from the others in their class.
class Zn5Write<list<ProcResourceKind> ExePorts, int Lat, list<int> Res = [],
               int UOps = 1> : SchedWriteRes<ExePorts> {
  let Latency = Lat;
  let ReleaseAtCycles = Res;
  let NumMicroOps = UOps;
}

// The same with its folded load form.
multiclass Zn5FoldableVecWrite<list<ProcResourceKind> ExePorts, int Lat,
                               list<int> Res = [], int UOps = 1,
                               int LoadUOps = UOps> {
  def NAME : Zn5Write<ExePorts, Lat, Res, UOps>;
  def Ld : Zn5Write<!listconcat([Zn5AGU, Zn5VecLoad], ExePorts),
                    !add(Znver5Model.VecLoadLatency, Lat),
                    !if(!empty(Res), [], !listconcat([1, 1], Res)), LoadUOps>;
}

//===----------------------------------------------------------------------===//
// Integer loads, stores and moves.
//===----------------------------------------------------------------------===//

defm : X86WriteRes<WriteLoad, [Zn5AGU, Zn5Load], Znver5Model.LoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteStore, [Zn5ALU, Zn5AGU, Zn5Store], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteStoreNT, [Zn5ALU, Zn5AGU, Zn5Store], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteMove, [Zn5ALU], 1, [1], 1>;
def : InstRW<[WriteMove], (instrs COPY)>;

// Loads that sign-extend, or that merge with the old value of the destination.
def : InstRW<[WriteALULd], (instregex "^MOVSX(16|32|64)rm",
                                      "^MOV(8|16)rm", "^MOVZX16rm")>;

// The store of a read-modify-write instruction shares the address with the load
// and the ALU with the operation.
defm : X86WriteRes<WriteRMW, [Zn5Store], 0, [1], 0>;

//===----------------------------------------------------------------------===//
// Integer arithmetic.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResIntPair<WriteALU, [Zn5ALU], 1>;
defm : Zn5WriteResIntPair<WriteADC, [Zn5ALU], 1>;
defm : X86WriteRes<WriteLEA, [Zn5ALU], 1, [1], 1>;
defm : X86WriteRes<WriteBSWAP32, [Zn5ALU], 1, [1], 1>;
defm : X86WriteRes<WriteBSWAP64, [Zn5ALU], 1, [1], 1>;
defm : X86WriteRes<WriteXCHG, [Zn5ALU], 1, [2], 2>;
defm : X86WriteRes<WriteZero, [], 0, [], 1>;

// An LEA with three operands is split, like any 16-bit LEA. One that adds to
// the instruction pointer needs a shift pipe.
def Zn5WriteSlowLEA : Zn5Write<[Zn5ALU], 2, [3], 2>;
def Zn5WriteLEA : SchedWriteVariant<[
  SchedVar<MCSchedPredicate<IsThreeOperandsLEAFn>, [Zn5WriteSlowLEA]>,
  SchedVar<MCSchedPredicate<CheckRegOperand<1, RIP>>, [WriteShift]>,
  SchedVar<NoSchedPred, [WriteLEA]>
]>;
def : InstRW<[Zn5WriteLEA], (instrs LEA32r, LEA64r, LEA64_32r)>;
def : InstRW<[Zn5WriteSlowLEA], (instrs LEA16r)>;

// 64-bit immediates and sign extension to (R|E)DX also need a shift pipe.
def : InstRW<[WriteShift], (instrs MOV64ri, CDQ, CQO)>;

// Register renaming exchanges full registers. For XADD, only the addition needs
// an ALU.
def Zn5WriteXCHGRename : Zn5Write<[], 0, [], 2>;
def : InstRW<[Zn5WriteXCHGRename], (instrs XCHG32rr, XCHG32ar,
                                           XCHG64rr, XCHG64ar)>;
def Zn5WriteXADDRename : Zn5Write<[Zn5ALU], 1, [1], 2>;
def : InstRW<[Zn5WriteXADDRename], (instrs XADD32rr, XADD64rr)>;

def Zn5WriteXADDLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU, Zn5Microcode], 5,
                              [1, 1, 3, 2], 4>;
def : InstRW<[Zn5WriteXADDLd, WriteRMW], (instregex "^XADD(8|16|32|64)rm")>;

// Measured: a multiplication also takes a slot of a second ALU.
defm : Zn5WriteResIntPair<WriteIMul8, [Zn5ALU012, Zn5ALU], 3>;
defm : Zn5WriteResIntPair<WriteIMul16, [Zn5ALU012, Zn5ALU, Zn5Microcode], 3, [1, 3, 2], 3>;
// With an immediate, a second operation merges the result with the old value of
// the destination.
defm : Zn5WriteResIntPair<WriteIMul16Imm, [Zn5ALU012, Zn5ALU], 4, [1, 2], 2>;
defm : Zn5WriteResIntPair<WriteIMul16Reg, [Zn5ALU012, Zn5ALU], 3>;
defm : Zn5WriteResIntPair<WriteIMul32, [Zn5ALU012, Zn5ALU], 3, [2, 1], 2>;
defm : Zn5WriteResIntPair<WriteIMul32Imm, [Zn5ALU012, Zn5ALU], 3, [1, 1], 1, 2>;
defm : Zn5WriteResIntPair<WriteIMul32Reg, [Zn5ALU012, Zn5ALU], 3>;
defm : Zn5WriteResIntPair<WriteIMul64, [Zn5ALU012, Zn5ALU], 3, [2, 1], 2>;
defm : Zn5WriteResIntPair<WriteIMul64Imm, [Zn5ALU012, Zn5ALU], 3, [1, 1], 1, 2>;
defm : Zn5WriteResIntPair<WriteIMul64Reg, [Zn5ALU012, Zn5ALU], 3>;
defm : Zn5WriteResIntPair<WriteMULX32, [Zn5ALU012, Zn5ALU], 3, [2, 1], 2>;
defm : Zn5WriteResIntPair<WriteMULX64, [Zn5ALU012, Zn5ALU], 3, [2, 1], 2>;
defm : X86WriteRes<WriteIMulH, [], 4, [], 0>;
defm : X86WriteRes<WriteIMulHLd, [], !add(Znver5Model.LoadLatency, 4), [], 0>;

// The high half of the result comes a cycle later.
def : InstRW<[WriteIMul32, WriteIMulH], (instrs MUL32r, IMUL32r)>;
def : InstRW<[WriteIMul64, WriteIMulH], (instrs MUL64r, IMUL64r)>;
def : InstRW<[WriteIMul32Ld, WriteIMulHLd,
              ReadDefault, ReadDefault, ReadDefault, ReadDefault, ReadDefault,
              ReadAfterLd, ReadAfterLd], (instrs MUL32m, IMUL32m)>;
def : InstRW<[WriteIMul64Ld, WriteIMulHLd,
              ReadDefault, ReadDefault, ReadDefault, ReadDefault, ReadDefault,
              ReadAfterLd, ReadAfterLd], (instrs MUL64m, IMUL64m)>;
def : InstRW<[WriteIMulH, WriteMULX32], (instrs MULX32Hrr)>;
def : InstRW<[WriteIMulH, WriteMULX64], (instrs MULX64Hrr)>;
def : InstRW<[WriteIMulHLd, WriteMULX32Ld], (instrs MULX32Hrm)>;
def : InstRW<[WriteIMulHLd, WriteMULX64Ld], (instrs MULX64Hrm)>;

defm : Zn5WriteResIntPair<WriteDiv8, [Zn5ALU3, Zn5Divider], 10, [1, 4], 1>;
defm : Zn5WriteResIntPair<WriteDiv16, [Zn5ALU3, Zn5Divider], 11, [2, 4], 2>;
defm : Zn5WriteResIntPair<WriteDiv32, [Zn5ALU3, Zn5Divider], 13, [2, 6], 2>;
defm : Zn5WriteResIntPair<WriteDiv64, [Zn5ALU3, Zn5Divider], 16, [2, 7], 2>;
defm : Zn5WriteResIntPair<WriteIDiv8, [Zn5ALU3, Zn5Divider], 10, [1, 4], 1>;
defm : Zn5WriteResIntPair<WriteIDiv16, [Zn5ALU3, Zn5Divider], 11, [2, 4], 2>;
defm : Zn5WriteResIntPair<WriteIDiv32, [Zn5ALU3, Zn5Divider], 13, [2, 6], 2>;
defm : Zn5WriteResIntPair<WriteIDiv64, [Zn5ALU3, Zn5Divider], 16, [2, 7], 2>;

// Measured on ALU3-5, together with PDEP, although SOG 2.10.2 says ALU0-2.
defm : Zn5WriteResIntPair<WriteCRC32, [Zn5ALU345], 3>;

defm : Zn5WriteResIntPair<WriteCMPXCHG, [Zn5ALU, Zn5Microcode], 3, [5, 3], 5>;
defm : X86WriteRes<WriteCMPXCHGRMW, [Zn5AGU, Zn5Load, Zn5Store, Zn5ALU, Zn5Microcode], !add(Znver5Model.LoadLatency, 3), [1, 1, 1, 5, 3], 6>;

def Zn5WriteCMPXCHG8rr : Zn5Write<[Zn5ALU, Zn5Microcode], 3, [3, 2], 3>;
def : InstRW<[Zn5WriteCMPXCHG8rr], (instrs CMPXCHG8rr)>;
def Zn5WriteCMPXCHG8B : Zn5Write<[Zn5AGU, Zn5Load, Zn5Store, Zn5ALU,
                                  Zn5Microcode], 9, [1, 1, 1, 14, 5], 15>;
def : InstRW<[Zn5WriteCMPXCHG8B], (instrs CMPXCHG8B)>;
def Zn5WriteCMPXCHG16B : Zn5Write<[Zn5AGU, Zn5Load, Zn5Store, Zn5ALU,
                                   Zn5FP0123, Zn5FP45, Zn5Microcode],
                                  19, [2, 2, 2, 4, 8, 4, 10], 26>;
def : InstRW<[Zn5WriteCMPXCHG16B], (instrs CMPXCHG16B)>;

// Locked instructions keep both store pipes busy for 20 cycles: 39 here and one
// for the store itself. XCHG with a memory operand is always locked.
def Zn5WriteLock : Zn5Write<[Zn5Store], 0, [39], 0>;
def Zn5WriteXCHGLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU], 16, [], 2>;
def : InstRW<[Zn5WriteXCHGLd, WriteRMW, Zn5WriteLock],
             (instregex "^XCHG(8|16|32|64)rm$")>;
def : InstRW<[WriteALULd, WriteRMW, Zn5WriteLock],
             (instregex "^LOCK_(ADD|AND|DEC|INC|OR|SUB|XOR)(8|16|32|64)m",
                        "^OR32mi8Locked$")>;
def : InstRW<[WriteBitTestSetImmLd, WriteRMW, Zn5WriteLock],
             (instregex "^LOCK_BT[CRS](16|32|64)m$")>;
def : InstRW<[WriteBitTestSetRegLd, WriteRMW, Zn5WriteLock],
             (instregex "^LOCK_BT[CRS]_RM(16|32|64)rm$")>;
def : InstRW<[Zn5WriteXADDLd, WriteRMW, Zn5WriteLock],
             (instregex "^LXADD(8|16|32|64)$")>;
def : InstRW<[WriteCMPXCHGRMW, Zn5WriteLock],
             (instregex "^LCMPXCHG(8|16|32|64)$")>;
def : InstRW<[Zn5WriteCMPXCHG8B, Zn5WriteLock], (instrs LCMPXCHG8B)>;
def : InstRW<[Zn5WriteCMPXCHG16B, Zn5WriteLock], (instregex "^LCMPXCHG16B")>;

//===----------------------------------------------------------------------===//
// Integer shifts and bit manipulation.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResIntPair<WriteShift, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteShiftCL, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteRotate, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteRotateCL, [Zn5ALU345], 1>;

// Rotates through the carry flag by more than one bit.
def Zn5WriteRCL : Zn5Write<[Zn5ALU, Zn5Microcode], 4, [9, 4], 9>;
def Zn5WriteRCLLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU, Zn5Microcode], 8,
                             [1, 1, 9, 4], 11>;
def : InstRW<[Zn5WriteRCL], (instregex "^RCL(8|16|32|64)r(i|CL)$")>;
def : InstRW<[Zn5WriteRCLLd, WriteRMW],
             (instregex "^RCL(8|16|32|64)m(i|CL)$")>;
def Zn5WriteRCR : Zn5Write<[Zn5ALU, Zn5Microcode], 3, [7, 3], 7>;
def Zn5WriteRCRLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU, Zn5Microcode], 7,
                             [1, 1, 7, 4], 9>;
def : InstRW<[Zn5WriteRCR], (instregex "^RCR(8|16|32|64)r(i|CL)$")>;
def : InstRW<[Zn5WriteRCRLd, WriteRMW],
             (instregex "^RCR(8|16|32|64)m(i|CL)$")>;

// The register forms manage one per cycle back to back, but only one per two
// cycles next to anything else.
defm : X86WriteRes<WriteSHDrri, [Zn5ALU345, Zn5Microcode], 2, [3, 2], 4>;
defm : X86WriteRes<WriteSHDrrcl, [Zn5ALU345, Zn5Microcode], 2, [3, 2], 5>;
defm : X86WriteRes<WriteSHDmri, [Zn5AGU, Zn5Load, Zn5Store, Zn5ALU345, Zn5Microcode], !add(Znver5Model.LoadLatency, 2), [1, 1, 1, 4, 2], 6>;
defm : X86WriteRes<WriteSHDmrcl, [Zn5AGU, Zn5Load, Zn5Store, Zn5ALU345, Zn5Microcode], !add(Znver5Model.LoadLatency, 2), [1, 1, 1, 4, 2], 6>;

defm : Zn5WriteResIntPair<WriteBSF, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteBSR, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteTZCNT, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteLZCNT, [Zn5ALU], 1>;
defm : Zn5WriteResIntPair<WritePOPCNT, [Zn5ALU], 1>;
defm : Zn5WriteResIntPair<WriteBEXTR, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteBLS, [Zn5ALU345], 1>;
defm : Zn5WriteResIntPair<WriteBZHI, [Zn5ALU345], 1>;

def Zn5WritePDEP : Zn5Write<[Zn5ALU345], 3>;
def Zn5WritePDEPLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU345], 7>;
def : InstRW<[Zn5WritePDEP], (instregex "^P(DEP|EXT)(32|64)rr$")>;
def : InstRW<[Zn5WritePDEPLd, ReadAfterLd],
             (instregex "^P(DEP|EXT)(32|64)rm$")>;

defm : X86WriteRes<WriteBitTest, [Zn5ALU345], 1, [1], 1>;
defm : X86WriteRes<WriteBitTestImmLd, [Zn5AGU, Zn5Load, Zn5ALU345], !add(Znver5Model.LoadLatency, 1), [1, 1, 1], 1>;
defm : X86WriteRes<WriteBitTestRegLd, [Zn5AGU, Zn5Load, Zn5ALU345, Zn5Microcode], !add(Znver5Model.LoadLatency, 2), [1, 1, 4, 3], 6>;
defm : X86WriteRes<WriteBitTestSet, [Zn5ALU345], 2, [3], 2>;
defm : X86WriteRes<WriteBitTestSetImmLd, [Zn5AGU, Zn5Load, Zn5ALU345, Zn5Microcode], !add(Znver5Model.LoadLatency, 2), [1, 1, 3, 2], 4>;
defm : X86WriteRes<WriteBitTestSetRegLd, [Zn5AGU, Zn5Load, Zn5ALU345, Zn5Microcode], !add(Znver5Model.LoadLatency, 2), [1, 1, 6, 3], 9>;

//===----------------------------------------------------------------------===//
// Flags and control flow.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResIntPair<WriteCMOV, [Zn5ALU], 1>;

// The carry and overflow flags are renamed separately from the other ones. A
// CMOV that needs flags from two groups is split.
class Zn5CMOVSplitPred<int CondOp> : MCSchedPredicate<
    CheckAny<!foreach(Cond, ["A", "BE", "L", "GE", "LE", "G"],
                      CheckImmOperand_s<CondOp, "X86::COND_"#Cond>)>>;
def Zn5WriteCMOVSplit : Zn5Write<[Zn5ALU], 2, [2], 2>;
def Zn5WriteCMOVSplitLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU], 6, [1, 1, 2], 2>;
def Zn5WriteCMOV : SchedWriteVariant<[
  SchedVar<Zn5CMOVSplitPred<3>, [Zn5WriteCMOVSplit]>,
  SchedVar<NoSchedPred, [WriteCMOV]>
]>;
def Zn5WriteCMOVLd : SchedWriteVariant<[
  SchedVar<Zn5CMOVSplitPred<7>, [Zn5WriteCMOVSplitLd]>,
  SchedVar<NoSchedPred, [WriteCMOVLd]>
]>;
def : InstRW<[Zn5WriteCMOV], (instrs CMOV16rr, CMOV32rr, CMOV64rr)>;
def : InstRW<[Zn5WriteCMOVLd, ReadAfterLd,
              // Memory operand and condition.
              ReadDefault, ReadDefault, ReadDefault, ReadDefault, ReadDefault,
              ReadDefault,
              // EFLAGS.
              ReadAfterLd], (instrs CMOV16rm, CMOV32rm, CMOV64rm)>;
defm : X86WriteRes<WriteSETCC, [Zn5ALU], 1, [1], 1>;
defm : X86WriteRes<WriteSETCCStore, [Zn5ALU, Zn5AGU, Zn5Store], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteLAHFSAHF, [Zn5ALU], 1, [1], 1>;
// Unlike STC and CMC, CLC does not need an ALU.
def : InstRW<[WriteZero], (instrs CLC)>;
defm : Zn5WriteResIntPair<WriteJump, [Zn5ALU345], 1>;

//===----------------------------------------------------------------------===//
// Floating-point and vector loads, stores and moves.
//===----------------------------------------------------------------------===//

defm : X86WriteRes<WriteFLoad, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteFLoadX, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteFLoadY, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteVecLoad, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteVecLoadX, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteVecLoadY, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteVecLoadNT, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;
defm : X86WriteRes<WriteVecLoadNTY, [Zn5AGU, Zn5VecLoad], Znver5Model.VecLoadLatency, [1, 1], 1>;

defm : X86WriteRes<WriteFMaskedLoad, [Zn5AGU, Zn5VecLoad, Zn5FP01], !add(Znver5Model.VecLoadLatency, 2), [1, 1, 1], 1>;
defm : X86WriteRes<WriteFMaskedLoadY, [Zn5AGU, Zn5VecLoad, Zn5FP01], !add(Znver5Model.VecLoadLatency, 2), [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecMaskedLoad, [Zn5AGU, Zn5VecLoad, Zn5FP01], !add(Znver5Model.VecLoadLatency, 2), [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecMaskedLoadY, [Zn5AGU, Zn5VecLoad, Zn5FP01], !add(Znver5Model.VecLoadLatency, 2), [1, 1, 1], 1>;

defm : X86WriteRes<WriteFStore, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteFStoreX, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteFStoreY, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteFStoreNT, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteFStoreNTX, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteFStoreNTY, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecStore, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecStoreX, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecStoreY, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecStoreNT, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;
defm : X86WriteRes<WriteVecStoreNTY, [Zn5AGU, Zn5Store, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1], 1>;

defm : X86WriteRes<WriteFMaskedStore32, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteFMaskedStore32Y, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteFMaskedStore64, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteFMaskedStore64Y, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteVecMaskedStore32, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteVecMaskedStore32Y, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteVecMaskedStore64, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteVecMaskedStore64Y, [Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;

// These loads duplicate elements without a shuffle.
def : InstRW<[WriteFLoadX],
             (instregex "^V?MOV(D|S[HL])DUPY?rm$",
                        "^VBROADCAST(SS|SD|F128|I128)(Y|Z|Z128|Z256)?rm$",
                        "^VPBROADCAST[BWDQ](Y|Z|Z128|Z256)?rm$")>;

// A 512-bit store uses both store pipes.
def Zn5WriteStoreZ : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP45],
                              Znver5Model.StoreLatency, [1, 2, 2], 2>;
def : InstRW<[Zn5WriteStoreZ],
             (instregex "^VMOV([AU]P[SD]|DQ[AU][0-9]+|NT(P[SD]|DQ))Zmr")>;

// Stores of a shuffled register.
def Zn5WriteShuffleSt : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45],
                                 Znver5Model.StoreLatency, [], 2>;
def : InstRW<[Zn5WriteShuffleSt],
             (instregex "^VEXTRACT[FI][0-9X]+(Z|Z256)?mri", "^V?PEXTRBZ?mri$",
                        "^VPMOV(US|S)?(WB|DB|DW|QB|QW|QD)Z(128|256)?mr")>;
def : InstRW<[WriteVecExtractSt], (instregex "^V?MOVHP[SD](Z128)?mr$")>;

// MASKMOVQ and MASKMOVDQU store each byte separately.
def Zn5WriteMASKMOVQ : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP0123, Zn5FP45,
                                 Zn5Microcode],
                                9, [9, 9, 6, 2, 9], 32>;
def : InstRW<[Zn5WriteMASKMOVQ], (instregex "^MMX_MASKMOVQ")>;
def Zn5WriteMASKMOVDQU : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP0123, Zn5FP45,
                                   Zn5Microcode],
                                  17, [18, 18, 8, 4, 17], 59>;
def : InstRW<[Zn5WriteMASKMOVDQU], (instregex "^V?MASKMOVDQU")>;

// Register moves are eliminated, except for MMX registers.
defm : X86WriteRes<WriteFMove, [], 0, [], 1>;
defm : X86WriteRes<WriteFMoveX, [], 0, [], 1>;
defm : X86WriteRes<WriteFMoveY, [], 0, [], 1>;
defm : X86WriteRes<WriteFMoveZ, [], 0, [], 1>;
defm : X86WriteRes<WriteVecMove, [Zn5FP0123], 2, [1], 1>;
defm : X86WriteRes<WriteVecMoveX, [], 0, [], 1>;
defm : X86WriteRes<WriteVecMoveY, [], 0, [], 1>;
defm : X86WriteRes<WriteVecMoveZ, [], 0, [], 1>;

def : InstRW<[WriteVecMove], (instrs MMX_MOVDQ2Qrr, MMX_MOVFR642Qrr)>;
def Zn5WriteMOVQ2DQ : Zn5Write<[Zn5FP0123], 4, [2], 2>;
def : InstRW<[Zn5WriteMOVQ2DQ], (instrs MMX_MOVQ2DQrr, MMX_MOVQ2FR64rr)>;

// Masked moves are blends. With a load, neither the mask nor the old value of
// the destination is needed at the start.
def : InstRW<[WriteFBlend],
             (instregex "^VMOV([AU]P[SD]|DQ[AU][0-9]+)Z(128|256)?rrk")>;
def : InstRW<[WriteFBlendLd, ReadAfterVecLd],
             (instregex "^VMOV([AU]P[SD]|DQ[AU][0-9]+)Z(128|256)?rmkz$",
                        "^VMOVS[DS]Zrmkz$")>;
def : InstRW<[WriteFBlendLd, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VMOV([AU]P[SD]|DQ[AU][0-9]+)Z(128|256)?rmk$",
                        "^VMOVS[DS]Zrmk$")>;

// A move from an integer register keeps all multiplier ALUs busy for a cycle,
// but no vector pipe. The legacy instructions add a vector operation.
defm : X86WriteRes<WriteVecMoveFromGpr, [Zn5ALU012], 5, [3], 1>;
def Zn5WriteLegacyMoveFromGpr : Zn5Write<[Zn5ALU012, Zn5FP0123], 7, [3, 1], 2>;
def : InstRW<[Zn5WriteLegacyMoveFromGpr],
             (instrs MOVDI2PDIrr, MOVDI2SSrr, MOV64toPQIrr, MOV64toSDrr,
                     MMX_MOVD64rr, MMX_MOVD64to64rr)>;
defm : X86WriteRes<WriteVecMoveToGpr, [Zn5FP45, Zn5ALU], 2, [1, 1], 1>;
defm : X86WriteRes<WriteFMOVMSK, [Zn5FP45, Zn5ALU], 2, [1, 1], 1>;
defm : X86WriteRes<WriteVecMOVMSK, [Zn5FP45, Zn5ALU], 2, [1, 1], 1>;
defm : X86WriteRes<WriteVecMOVMSKY, [Zn5FP45, Zn5ALU], 4, [1, 1], 1>;
defm : X86WriteRes<WriteMMXMOVMSK, [Zn5FP45, Zn5ALU], 2, [1, 1], 1>;
def : InstRW<[WriteVecMOVMSKY], (instrs VMOVMSKPSYrr, VMOVMSKPDYrr)>;

// Moves from an integer register that end in a shuffle.
def Zn5WriteShuffleFromGpr : Zn5Write<[Zn5ALU012, Zn5FP12], 7, [3, 1], 2>;
def : InstRW<[Zn5WriteShuffleFromGpr],
             (instregex "^VPBROADCAST[BWDQ]rZ(128|256)?rr", "^KMOV[BWDQ]kr$")>;

defm : X86WriteRes<WriteLDMXCSR, [Zn5AGU, Zn5VecLoad, Zn5FP1], !add(Znver5Model.VecLoadLatency, 1), [1, 1, 1], 1>;
defm : X86WriteRes<WriteSTMXCSR, [Zn5AGU, Zn5Store, Zn5FP1, Zn5FP45], 14, [1, 1, 14, 1], 2>;

def : InstRW<[WriteZero], (instrs VZEROUPPER)>;
def Zn5WriteVZEROALL : Zn5Write<[Zn5Microcode], 6, [6], 18>;
def : InstRW<[Zn5WriteVZEROALL], (instrs VZEROALL)>;

//===----------------------------------------------------------------------===//
// Floating-point arithmetic.
//===----------------------------------------------------------------------===//

// 2 cycles into another addition, 3 into anything else. Use 2, for reductions.
defm : Zn5WriteResVecPair<WriteFAdd, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFAddX, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFAddY, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFAddZ, [Zn5FP23], 2>;

defm : Zn5WriteResVecPair<WriteFCmp, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFCmpX, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFCmpY, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteFCmpZ, [Zn5FP23], 2>;

defm : Zn5WriteResVecPair<WriteFCom, [Zn5FP1], 1>;
defm : Zn5WriteResVecPair<WriteFComX, [Zn5FP23, Zn5FP45, Zn5ALU], 4, [1, 1, 1], 2>;

defm : Zn5WriteResVecPair<WriteFMul, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteFMulX, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteFMulY, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteFMulZ, [Zn5FP01], 3>;

defm : Zn5WriteResVecPair<WriteFMA, [Zn5FP01], 4>;
defm : Zn5WriteResVecPair<WriteFMAX, [Zn5FP01], 4>;
defm : Zn5WriteResVecPair<WriteFMAY, [Zn5FP01], 4>;
defm : Zn5WriteResVecPair<WriteFMAZ, [Zn5FP01], 4>;

defm Zn5WriteDPBF16 : Zn5FoldableVecWrite<[Zn5FP01], 6>;
def : InstRW<[Zn5WriteDPBF16], (instregex "^VDPBF16PSZ(128|256)?r")>;
def : InstRW<[Zn5WriteDPBF16Ld, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VDPBF16PSZ(128|256)?m")>;

defm : Zn5WriteResVecPair<WriteFDiv, [Zn5FP1, Zn5FPDivider], 10, [2, 5]>;
defm : Zn5WriteResVecPair<WriteFDivX, [Zn5FP1, Zn5FPDivider], 10, [2, 5]>;
defm : Zn5WriteResVecPair<WriteFDivY, [Zn5FP1, Zn5FPDivider], 10, [2, 5]>;
defm : Zn5WriteResVecPair<WriteFDivZ, [Zn5FP1, Zn5FPDivider], 10, [2, 5]>;
defm : Zn5WriteResVecPair<WriteFDiv64, [Zn5FP1, Zn5FPDivider], 13, [2, 8]>;
defm : Zn5WriteResVecPair<WriteFDiv64X, [Zn5FP1, Zn5FPDivider], 13, [2, 8]>;
defm : Zn5WriteResVecPair<WriteFDiv64Y, [Zn5FP1, Zn5FPDivider], 13, [2, 8]>;
defm : Zn5WriteResVecPair<WriteFDiv64Z, [Zn5FP1, Zn5FPDivider], 13, [2, 8]>;

defm : Zn5WriteResVecPair<WriteFSqrt, [Zn5FP1, Zn5FPDivider], 14, [2, 9]>;
defm : Zn5WriteResVecPair<WriteFSqrtX, [Zn5FP1, Zn5FPDivider], 14, [2, 9]>;
defm : Zn5WriteResVecPair<WriteFSqrtY, [Zn5FP1, Zn5FPDivider], 14, [2, 9]>;
defm : Zn5WriteResVecPair<WriteFSqrtZ, [Zn5FP1, Zn5FPDivider], 14, [2, 9]>;
defm : Zn5WriteResVecPair<WriteFSqrt64, [Zn5FP1, Zn5FPDivider], 20, [2, 15]>;
defm : Zn5WriteResVecPair<WriteFSqrt64X, [Zn5FP1, Zn5FPDivider], 20, [2, 15]>;
defm : Zn5WriteResVecPair<WriteFSqrt64Y, [Zn5FP1, Zn5FPDivider], 20, [2, 15]>;
defm : Zn5WriteResVecPair<WriteFSqrt64Z, [Zn5FP1, Zn5FPDivider], 20, [2, 15]>;
defm : Zn5WriteResVecPair<WriteFSqrt80, [Zn5FP1, Zn5FPDivider], 22, [2, 17]>;

defm : Zn5WriteResVecPair<WriteFRcp, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRcpX, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRcpY, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRcpZ, [Zn5FP12], 5>;
defm : Zn5WriteResVecPair<WriteFRsqrt, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRsqrtX, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRsqrtY, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteFRsqrtZ, [Zn5FP12], 5>;

// The more precise EVEX forms take the same time for all sizes.
def : InstRW<[WriteFRcpZ],
             (instregex "^V(RCP|RSQRT)14(P[SD]Z(128|256)?r|S[SD]Zrr)")>;
def : InstRW<[WriteFRcpZLd],
             (instregex "^V(RCP|RSQRT)14P[SD]Z(128|256)?mb?$")>;
def : InstRW<[WriteFRcpZLd, ReadAfterVecLd],
             (instregex "^V(RCP|RSQRT)14P[SD]Z(128|256)?mb?k",
                        "^V(RCP|RSQRT)14S[SD]Zrm")>;

defm : Zn5WriteResVecPair<WriteFRnd, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteFRndY, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteFRndZ, [Zn5FP23], 3>;

defm Zn5WriteScale : Zn5FoldableVecWrite<[Zn5FP23], 6, [2], 2>;
def : InstRW<[Zn5WriteScale], (instregex "^VSCALEF[PS][SD]Z(128|256)?rr",
                                         "^VREDUCE[PS][SD]Z(128|256)?rr")>;
def : InstRW<[Zn5WriteScaleLd, ReadAfterVecLd],
             (instregex "^VSCALEF[PS][SD]Z(128|256)?rm")>;
def Zn5WriteReduceLd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP03, Zn5FP23,
                                 Zn5Microcode], 13, [1, 1, 1, 2, 4], 4>;
def : InstRW<[Zn5WriteReduceLd],
             (instregex "^VREDUCEP[SD]Z(128|256)?rmb?i$")>;
def : InstRW<[Zn5WriteReduceLd, ReadAfterVecLd],
             (instregex "^VREDUCEP[SD]Z(128|256)?rmb?ik", "^VREDUCES[SD]Zrm")>;

defm : Zn5WriteResVecPair<WriteFHAdd, [Zn5FP12, Zn5FP23, Zn5Microcode], 5, [2, 1, 2], 4>;
defm : Zn5WriteResVecPair<WriteFHAddY, [Zn5FP12, Zn5FP23, Zn5Microcode], 5, [2, 1, 2], 3, 4>;
defm : X86WriteResPairUnsupported<WriteFHAddZ>;

defm : X86WriteRes<WriteDPPD, [Zn5FP0123, Zn5Microcode], 8, [3, 3], 3>;
defm : X86WriteRes<WriteDPPDLd, [Zn5AGU, Zn5VecLoad, Zn5FP0123, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 8), [1, 1, 3, 7], 5>;
defm : X86WriteRes<WriteDPPS, [Zn5FP0123, Zn5Microcode], 13, [5, 4], 8>;
defm : X86WriteRes<WriteDPPSLd, [Zn5AGU, Zn5VecLoad, Zn5FP0123, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 13), [1, 1, 5, 8], 10>;
defm : Zn5WriteResVecPair<WriteDPPSY, [Zn5FP0123, Zn5Microcode], 13, [5, 4], 7, 8>;

//===----------------------------------------------------------------------===//
// Floating-point logic and shuffles.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResVecPair<WriteFLogic, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFLogicY, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFLogicZ, [Zn5FP0123], 2>;

defm : Zn5WriteResVecPair<WriteFTest, [Zn5FP12, Zn5FP45, Zn5ALU], 4, [1, 1, 1], 2>;
defm : Zn5WriteResVecPair<WriteFTestY, [Zn5FP12, Zn5FP45, Zn5ALU], 6, [1, 1, 1], 2>;
defm : X86WriteResPairUnsupported<WriteFTestZ>;

defm : Zn5WriteResVecPair<WriteFShuffle, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFShuffleY, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFShuffleZ, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFVarShuffle, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteFVarShuffleY, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteFVarShuffleZ, [Zn5FP12], 2>;

// Shuffles that cross 128-bit lanes.
defm : Zn5WriteResVecPair<WriteFShuffle256, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteFVarShuffle256, [Zn5FP12], 4>;

defm : Zn5WriteResVecPair<WriteFBlend, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteFBlendY, [Zn5FP0123], 2>;
defm : X86WriteResPairUnsupported<WriteFBlendZ>;
defm : Zn5WriteResVecPair<WriteFVarBlend, [Zn5FP01, Zn5FP45], 2>;
defm : Zn5WriteResVecPair<WriteFVarBlendY, [Zn5FP01, Zn5FP45], 2>;
defm : Zn5WriteResVecPair<WriteFVarBlendZ, [Zn5FP0123], 2>;

// Unlike the other blends, BLENDPD only runs on the multiply pipes.
defm Zn5WriteBLENDPD : Zn5FoldableVecWrite<[Zn5FP01], 2>;
def : InstRW<[Zn5WriteBLENDPD], (instregex "^V?BLENDPDY?rri$")>;
def : InstRW<[Zn5WriteBLENDPDLd, ReadAfterVecLd],
             (instregex "^V?BLENDPDY?rmi$")>;

// Blends with a mask register do not read a third vector.
def : InstRW<[WriteFVarBlendZ],
             (instregex "^VP?BLENDM(P[SD]|[BWDQ])Z(128|256)rr")>;
def : InstRW<[WriteFVarBlendZLd, ReadAfterVecLd],
             (instregex "^VP?BLENDM(P[SD]|[BWDQ])Z(128|256)rm")>;

// VFIXUPIMM costs the same as a variable blend.
def : InstRW<[WriteFVarBlend], (instregex "^VFIXUPIMM[PS][SD]Z(128|256)?rr")>;
def : InstRW<[WriteFVarBlendLd, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VFIXUPIMM[PS][SD]Z(128|256)?rm")>;

//===----------------------------------------------------------------------===//
// Vector integer arithmetic.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResVecPair<WriteVecALU, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecALUX, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecALUY, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecALUZ, [Zn5FP0123], 2>;

defm : Zn5WriteResVecPair<WriteVecLogic, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecLogicX, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecLogicY, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVecLogicZ, [Zn5FP0123], 2>;

defm Zn5WriteTernaryLogic : Zn5FoldableVecWrite<[Zn5FP0123, Zn5FP45], 2>;
def : InstRW<[Zn5WriteTernaryLogic], (instregex "^VPTERNLOG[DQ]Z(128|256)?rr")>;
def : InstRW<[Zn5WriteTernaryLogicLd, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VPTERNLOG[DQ]Z(128|256)?rm")>;

// Saturating and 64-bit operations, absolute values and bit counts.
defm Zn5WriteVecALU03 : Zn5FoldableVecWrite<[Zn5FP03], 2>;
def : InstRW<[Zn5WriteVecALU03],
             (instregex "^(MMX_|V)?P(ADD|SUB)U?S[BW](Y|Z|Z128|Z256)?rr",
                        "^(MMX_|V)?PABS[BWD](Y|Z|Z128|Z256)?rr",
                        "^(MMX_|V)?PSIGN[BWD]Y?rr",
                        "^VP(ABSQ|(MAX|MIN)[SU]Q|LZCNT[DQ])Z(128|256)?rr",
                        "^VPOPCNT[BWDQ]Z(128|256)?rr",
                        "^V?PCMPEQQY?rr$")>;
def : InstRW<[Zn5WriteVecALU03Ld],
             (instregex "^(MMX_|V)?PABS[BWD](Y|Z|Z128|Z256)?rm",
                        "^VP(ABSQ|LZCNT[DQ])Z(128|256)?rm",
                        "^VPOPCNT[BWDQ]Z(128|256)?rm")>;
def : InstRW<[Zn5WriteVecALU03Ld, ReadAfterVecLd],
             (instregex "^(MMX_|V)?P(ADD|SUB)U?S[BW](Y|Z|Z128|Z256)?rm",
                        "^(MMX_|V)?PSIGN[BWD]Y?rm",
                        "^VP(MAX|MIN)[SU]QZ(128|256)?rm",
                        "^V?PCMP(EQ|GT)QY?rm$")>;

defm : Zn5WriteResVecPair<WriteVecTest, [Zn5FP12, Zn5FP45, Zn5ALU], 4, [1, 1, 1], 2>;
defm : Zn5WriteResVecPair<WriteVecTestY, [Zn5FP12, Zn5FP45, Zn5ALU], 6, [1, 1, 1], 2>;
defm : X86WriteResPairUnsupported<WriteVecTestZ>;

defm : Zn5WriteResVecPair<WriteVecShift, [Zn5FP01], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftX, [Zn5FP01], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftY, [Zn5FP01], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftZ, [Zn5FP01], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftImm, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftImmX, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftImmY, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVecShiftImmZ, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVarVecShift, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVarVecShiftY, [Zn5FP23], 2>;
defm : Zn5WriteResVecPair<WriteVarVecShiftZ, [Zn5FP23], 2>;

// Rotates and funnel shifts use other pipes than the shifts by the same kind of
// operand.
def : InstRW<[WriteVecShiftX],
             (instregex "^VPRO[LR]V?[DQ]Z(128|256)?r[ir]",
                        "^VPSH[LR]D[WDQ]Z(128|256)?rr")>;
def : InstRW<[WriteVecShiftXLd], (instregex "^VPRO[LR][DQ]Z(128|256)?m")>;
def : InstRW<[WriteVecShiftXLd, ReadAfterVecLd],
             (instregex "^VPRO[LR]V[DQ]Z(128|256)?rm",
                        "^VPSH[LR]D[WDQ]Z(128|256)?rm")>;

// Funnel shifts by a vector cost the same as a variable blend.
def : InstRW<[WriteFVarBlend], (instregex "^VPSH[LR]DV[WDQ]Z(128|256)?r")>;
def : InstRW<[WriteFVarBlendLd, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VPSH[LR]DV[WDQ]Z(128|256)?m")>;

defm : Zn5WriteResVecPair<WriteVecIMul, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteVecIMulX, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteVecIMulY, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WriteVecIMulZ, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePMULLD, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePMULLDY, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePMULLDZ, [Zn5FP01], 3>;

def : InstRW<[WriteVecIMulX], (instregex "^VPMULTISHIFTQBZ(128|256)?rr")>;
def : InstRW<[WriteVecIMulXLd, ReadAfterVecLd],
             (instregex "^VPMULTISHIFTQBZ(128|256)?rm")>;

// Integer multiply-accumulate instructions use the FMA pipes.
def : InstRW<[WriteFMAX],
             (instregex "^VPDP(BUSD|WSSD)S?(Y|Z|Z128|Z256)?rr",
                        "^VPMADD52[LH]UQZ(128|256)?r")>;
def : InstRW<[WriteFMAXLd, ReadAfterVecLd, ReadAfterVecLd],
             (instregex "^VPDP(BUSD|WSSD)S?(Y|Z|Z128|Z256)?rm",
                        "^VPMADD52[LH]UQZ(128|256)?m")>;

defm : Zn5WriteResVecPair<WritePSADBW, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePSADBWX, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePSADBWY, [Zn5FP01], 3>;
defm : Zn5WriteResVecPair<WritePSADBWZ, [Zn5FP01], 3>;
defm : X86WriteRes<WriteMPSAD, [Zn5FP01, Zn5FP12, Zn5Microcode], 5, [1, 2, 2], 4>;
defm : X86WriteRes<WriteMPSADLd, [Zn5AGU, Zn5VecLoad, Zn5FP01, Zn5FP12, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 5), [1, 1, 1, 2, 3], 6>;
defm : Zn5WriteResVecPair<WriteMPSADY, [Zn5FP01, Zn5FP12, Zn5Microcode], 5, [1, 2, 2], 3, 4>;
defm : X86WriteResPairUnsupported<WriteMPSADZ>;
defm : Zn5WriteResVecPair<WritePHMINPOS, [Zn5FP12], 3>;

defm Zn5WriteDBPSADBW : Zn5FoldableVecWrite<[Zn5FP01, Zn5FP0123], 5, [], 2>;
def : InstRW<[Zn5WriteDBPSADBW], (instregex "^VDBPSADBWZ(128|256)?rr")>;
def : InstRW<[Zn5WriteDBPSADBWLd, ReadAfterVecLd],
             (instregex "^VDBPSADBWZ(128|256)?rm")>;

defm Zn5WriteVecALU12 : Zn5FoldableVecWrite<[Zn5FP12], 3>;
def : InstRW<[Zn5WriteVecALU12],
             (instregex "^V?GF2P8(AFFINE(INV)?Q|MUL)B(Y|Z|Z128|Z256)?rr",
                        "^VPCONFLICT[DQ]Z128rr", "^(EXTR|INSERT)Q$")>;
def : InstRW<[Zn5WriteVecALU12Ld], (instregex "^VPCONFLICT[DQ]Z128rm")>;
def : InstRW<[Zn5WriteVecALU12Ld, ReadAfterVecLd],
             (instregex "^V?GF2P8(AFFINE(INV)?Q|MUL)B(Y|Z|Z128|Z256)?rm")>;

defm Zn5WriteConflictY : Zn5FoldableVecWrite<[Zn5FP12], 7, [2], 2>;
def : InstRW<[Zn5WriteConflictY], (instregex "^VPCONFLICT[DQ]Z(256)?rr")>;
def : InstRW<[Zn5WriteConflictYLd], (instregex "^VPCONFLICT[DQ]Z(256)?rmb")>;
// A full vector from memory takes two more ops than a broadcast.
def Zn5WriteConflictYFullLd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP03, Zn5FP12,
                                        Zn5Microcode], 14, [1, 1, 1, 2, 2], 4>;
def : InstRW<[Zn5WriteConflictYFullLd],
             (instregex "^VPCONFLICT[DQ]Z(256)?rm(k|kz)?$")>;

def Zn5WriteEXTRQI : Zn5Write<[Zn5FP0123], 3, [2], 2>;
def : InstRW<[Zn5WriteEXTRQI], (instrs EXTRQI, INSERTQI)>;

defm : Zn5WriteResVecPair<WritePHAdd, [Zn5FP0123, Zn5Microcode], 2, [3, 2], 3, 4>;
defm : Zn5WriteResVecPair<WritePHAddX, [Zn5FP0123, Zn5Microcode], 4, [3, 2], 4>;
defm : Zn5WriteResVecPair<WritePHAddY, [Zn5FP0123, Zn5Microcode], 4, [3, 2], 3, 4>;
defm : X86WriteResPairUnsupported<WritePHAddZ>;

//===----------------------------------------------------------------------===//
// Vector integer shuffles.
//===----------------------------------------------------------------------===//

defm : Zn5WriteResVecPair<WriteShuffle, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteShuffleX, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteShuffleY, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteShuffleZ, [Zn5FP0123], 2>;
defm : Zn5WriteResVecPair<WriteVarShuffle, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteVarShuffleX, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteVarShuffleY, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteVarShuffleZ, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WritePack, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WritePackX, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WritePackY, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WritePackZ, [Zn5FP12], 2>;

// Shuffles that cross 128-bit lanes.
defm : Zn5WriteResVecPair<WriteShuffle256, [Zn5FP12], 2>;
defm : Zn5WriteResVecPair<WriteVarShuffle256, [Zn5FP12], 4>;
defm : Zn5WriteResVecPair<WriteVPMOV256, [Zn5FP12], 4>;

// More shuffles that only run on pipes 1 and 2. The latency depends on how far
// they can move an element.
def : InstRW<[WriteVarShuffleX],
             (instregex "^(MMX_|V)?PALIGNR(Y|Z|Z128|Z256)?rri",
                        "^V?PS[LR]LDQ(Y|Z|Z128|Z256)?ri",
                        "^VALIGN[DQ]Z128rri",
                        "^V?PMOV[SZ]X(BW|BD|BQ|WD|WQ|DQ)(Y|Z128|Z256)?rr",
                        "^VPMOV(US|S)?(WB|DB|DW|QB|QW|QD)Z128rr",
                        "^VPERM[BW]Z128rr",
                        "^VPBROADCAST[BWDQ]Z128rr",
                        "^VPBROADCASTM(B2Q|W2D)Z(128|256)?rr",
                        "^VBROADCASTI32X2Z128rr",
                        "^VMOVDDUPZ(128|256)?rr")>;
def : InstRW<[WriteVarShuffleXLd],
             (instregex "^V?PMOV[SZ]X(BW|BD|BQ|WD|WQ|DQ)(Y|Z128|Z256)?rm",
                        "^VPS[LR]LDQZ(128|256)?mi",
                        "^VPBROADCAST[BWDQ]Z128rmk",
                        "^VBROADCAST[FI](32X[248]|64X[24])Z(128|256)?rm",
                        "^VMOVDDUPZ(128|256)?rm")>;
def : InstRW<[WriteVarShuffleXLd, ReadAfterVecLd],
             (instregex "^(MMX_|V)?PALIGNR(Y|Z|Z128|Z256)?rmi",
                        "^VALIGN[DQ]Z128rm",
                        "^VPERM[BW]Z128rm")>;

defm Zn5WriteShuffleLanes : Zn5FoldableVecWrite<[Zn5FP12], 3>;
def : InstRW<[Zn5WriteShuffleLanes],
             (instregex "^VPERM2[FI]128rri", "^VEXTRACT[FI]128rri",
                        "^VEXTRACT[FI](32X4|64X2)Z256rri",
                        "^VSHUF[FI](32X4|64X2)Z256rri", "^VALIGNQZ256rri")>;
def : InstRW<[Zn5WriteShuffleLanesLd, ReadAfterVecLd],
             (instregex "^VPERM2[FI]128rmi",
                        "^VSHUF[FI](32X4|64X2)Z256rm", "^VALIGNQZ256rm")>;

def : InstRW<[WriteVarShuffle256],
             (instregex "^VPERM(Q|PD)(Y|Z|Z256)ri", "^VALIGNDZ256rri",
                        "^VEXTRACT[FI](32X8|64X4)Zrri")>;
def : InstRW<[WriteVarShuffle256Ld],
             (instregex "^VPERM(Q|PD)(Y|Z|Z256)m")>;
def : InstRW<[WriteVarShuffle256Ld, ReadAfterVecLd],
             (instregex "^VALIGNDZ256rm")>;

defm Zn5WriteShuffleZ : Zn5FoldableVecWrite<[Zn5FP12], 5>;
def : InstRW<[Zn5WriteShuffleZ],
             (instregex "^VPERM([BWDQ]|P[SD])Zrr", "^VALIGN[DQ]Zrri",
                        "^VEXTRACT[FI](32X4|64X2)Zrri",
                        "^VSHUF[FI](32X4|64X2)Zrri",
                        "^VPMOV(US|S)?(DB|QB|QW)Zrr")>;
def : InstRW<[Zn5WriteShuffleZLd, ReadAfterVecLd],
             (instregex "^VPERM([BWDQ]|P[SD])Zrm", "^VALIGN[DQ]Zrm",
                        "^VSHUF[FI](32X4|64X2)Zrm")>;

// Two-source permutes have a third operand.
multiclass Zn5WritePermute2<string VL, int Lat> {
  defm NAME : Zn5FoldableVecWrite<[Zn5FP12, Zn5FP45], Lat>;
  def : InstRW<[!cast<SchedWrite>(NAME)],
               (instregex "^VPERM[IT]2([BWDQ]|P[SD])"#VL#"rr")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld"), ReadAfterVecLd, ReadAfterVecLd],
               (instregex "^VPERM[IT]2([BWDQ]|P[SD])"#VL#"rm")>;
}
defm Zn5WritePermute2X : Zn5WritePermute2<"Z128", 3>;
defm Zn5WritePermute2Y : Zn5WritePermute2<"Z256", 4>;
defm Zn5WritePermute2Z : Zn5WritePermute2<"Z", 5>;

// The mask is needed four cycles before the data, even if that is loaded.
def Zn5ReadCompressMask : SchedReadAdvance<-4>;
def Zn5ReadExpandLdMask
    : SchedReadAdvance<!sub(Znver5Model.VecLoadLatency, 4)>;
multiclass Zn5WriteCompress<string VL, int Lat> {
  defm NAME : Zn5FoldableVecWrite<[Zn5FP12], Lat, [2], 2>;
  def : InstRW<[!cast<SchedWrite>(NAME), ReadDefault, Zn5ReadCompressMask],
               (instregex "^VP?(COMPRESS|EXPAND)(P[SD]|[BWDQ])"#VL#"rrk?$")>;
  def : InstRW<[!cast<SchedWrite>(NAME), Zn5ReadCompressMask],
               (instregex "^VP?(COMPRESS|EXPAND)(P[SD]|[BWDQ])"#VL#"rrkz$")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld")],
               (instregex "^VP?EXPAND(P[SD]|[BWDQ])"#VL#"rm$")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld"), ReadAfterVecLd,
                Zn5ReadExpandLdMask],
               (instregex "^VP?EXPAND(P[SD]|[BWDQ])"#VL#"rmk$")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld"), Zn5ReadExpandLdMask],
               (instregex "^VP?EXPAND(P[SD]|[BWDQ])"#VL#"rmkz$")>;
}
defm Zn5WriteCompressX : Zn5WriteCompress<"Z128", 2>;
defm Zn5WriteCompressY : Zn5WriteCompress<"Z256", 4>;
defm Zn5WriteCompressZ : Zn5WriteCompress<"Z", 5>;
def Zn5WriteCompressSt : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP0123, Zn5FP45,
                                   Zn5Microcode],
                                  Znver5Model.StoreLatency, [1, 1, 4, 1, 3], 7>;
def : InstRW<[Zn5WriteCompressSt],
             (instregex "^VP?COMPRESS(P[SD]|[BWDQ])Z(128|256)?mr")>;

defm : Zn5WriteResVecPair<WriteVarBlend, [Zn5FP12, Zn5FP45], 2>;
defm : Zn5WriteResVecPair<WriteVarBlendY, [Zn5FP12, Zn5FP45], 2>;
defm : Zn5WriteResVecPair<WriteVarBlendZ, [Zn5FP0123], 2>;

defm : X86WriteRes<WriteVecInsert, [Zn5FP0123, Zn5ALU012], 2, [1, 3], 2>;
defm : X86WriteRes<WriteVecInsertLd, [Zn5AGU, Zn5VecLoad, Zn5FP0123], !add(Znver5Model.VecLoadLatency, 2), [1, 1, 1], 1>;
// Bytes are inserted and extracted on the shuffle pipes.
def Zn5WriteInsertB : Zn5Write<[Zn5FP12, Zn5ALU012], 2, [1, 3], 2>;
def : InstRW<[Zn5WriteInsertB, ReadDefault, ReadInt2Fpu],
             (instregex "^V?PINSRBZ?rri$")>;
def : InstRW<[WriteVarShuffleXLd, ReadAfterVecLd],
             (instregex "^V?PINSRBZ?rmi$")>;

defm : X86WriteRes<WriteVecExtract, [Zn5FP0123, Zn5FP45, Zn5ALU], 4, [1, 1, 1], 2>;
defm : X86WriteRes<WriteVecExtractSt, [Zn5AGU, Zn5Store, Zn5FP0123, Zn5FP45], Znver5Model.StoreLatency, [1, 1, 1, 1], 2>;
def Zn5WriteExtractB : Zn5Write<[Zn5FP12, Zn5FP45, Zn5ALU], 4, [], 2>;
def : InstRW<[Zn5WriteExtractB], (instregex "^V?PEXTRBZ?rri$")>;

//===----------------------------------------------------------------------===//
// Mask registers.
//===----------------------------------------------------------------------===//

def Zn5WriteMaskLogic : Zn5Write<[Zn5FP03], 1>;
def : InstRW<[Zn5WriteMaskLogic],
             (instregex "^K(ADD|AND|MOV|NOT|OR|XNOR)[BWDQ]kk$",
                        "^KSHIFT[LR][BWDQ]ki$",
                        "^KUNPCK(BW|WD|DQ)kk$")>;
def Zn5WriteMaskTest : Zn5Write<[Zn5FP03, Zn5FP45, Zn5ALU], 4, [], 2>;
def : InstRW<[Zn5WriteMaskTest], (instregex "^K(OR)?TEST[BWDQ]kk$")>;

def Zn5WriteMaskLoad : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP12], 9, [], 2>;
def : InstRW<[Zn5WriteMaskLoad], (instregex "^KMOV[BWDQ]km$")>;
def : InstRW<[WriteFStore], (instregex "^KMOV[BWDQ]mk$")>;
def : InstRW<[WriteVecMoveToGpr], (instregex "^KMOV[BWDQ]rk$")>;
def : InstRW<[WriteVecLogicX], (instregex "^VPMOVM2[BWDQ]Z(128|256)?rk$")>;

// Vector instructions that write a mask register.
multiclass Zn5WriteToMask<string VL, int Lat> {
  defm NAME : Zn5FoldableVecWrite<[Zn5FP12], Lat, [1], 1, 2>;
  def : InstRW<[!cast<SchedWrite>(NAME)],
               (instregex "^VCMPP[SD]"#VL#"rr",
                          "^VPCMP(EQ|U)?[BWDQ]"#VL#"rr",
                          "^VPCMPGT[BWDQ]"#VL#"rrk",
                          "^VPTESTN?M[BWDQ]"#VL#"rr",
                          "^VPSHUFBITQMB"#VL#"rr",
                          "^VFPCLASSP[SD]"#VL#"r",
                          "^VPMOV[BWDQ]2M"#VL#"kr")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld"), ReadAfterVecLd],
               (instregex "^VCMPP[SD]"#VL#"rm",
                          "^VPCMP(EQ|GT|U)?[BWDQ]"#VL#"rm",
                          "^VPTESTN?M[BWDQ]"#VL#"rm",
                          "^VPSHUFBITQMB"#VL#"rm",
                          "^VFPCLASSP[SD]"#VL#"mb?ik$")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"Ld")],
               (instregex "^VFPCLASSP[SD]"#VL#"mb?i$")>;

  // VP2INTERSECT writes two of them.
  def NAME#2 : Zn5Write<[Zn5FP12], Lat, [2], 2>;
  def NAME#2Ld : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP12, Zn5Microcode],
                          !add(Znver5Model.VecLoadLatency, Lat), [1, 1, 2, 2],
                          3>;
  def : InstRW<[!cast<SchedWrite>(NAME#"2")],
               (instregex "^VP2INTERSECT[DQ]"#VL#"rr")>;
  def : InstRW<[!cast<SchedWrite>(NAME#"2Ld"), ReadAfterVecLd],
               (instregex "^VP2INTERSECT[DQ]"#VL#"rm")>;
}
defm Zn5WriteToMaskX : Zn5WriteToMask<"Z128", 3>;
defm Zn5WriteToMaskY : Zn5WriteToMask<"Z256", 4>;
defm Zn5WriteToMaskZ : Zn5WriteToMask<"Z", 6>;
def : InstRW<[Zn5WriteToMaskX], (instregex "^VCMPS[SD]Zrr",
                                           "^VFPCLASSS[SD]Zr")>;
def : InstRW<[Zn5WriteToMaskXLd, ReadAfterVecLd],
             (instregex "^VCMPS[SD]Zrm", "^VFPCLASSS[SD]Zmik$")>;
def : InstRW<[Zn5WriteToMaskXLd], (instregex "^VFPCLASSS[SD]Zmi$")>;

//===----------------------------------------------------------------------===//
// Conversions.
//===----------------------------------------------------------------------===//

// 256-bit and 512-bit conversions that change the element size add a shuffle.
// Only a widening load to a YMM register does without it.

defm : Zn5WriteResVecPair<WriteCvtSS2I, [Zn5FP23, Zn5FP45, Zn5ALU], 5, [1, 1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtPS2I, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPS2IY, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPS2IZ, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtSD2I, [Zn5FP23, Zn5FP45, Zn5ALU], 5, [1, 1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtPD2I, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPD2IY, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtPD2IZ, [Zn5FP23, Zn5FP12], 7, [1, 1], 2>;

// The register form also needs a move from an integer register, whose latency
// is part of ReadInt2Fpu.
defm : X86WriteRes<WriteCvtI2SS, [Zn5FP23, Zn5ALU012], 3, [1, 3], 2>;
defm : X86WriteRes<WriteCvtI2SSLd, [Zn5AGU, Zn5VecLoad, Zn5FP23], !add(Znver5Model.VecLoadLatency, 3), [1, 1, 1], 1>;
defm : Zn5WriteResVecPair<WriteCvtI2PS, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtI2PSY, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtI2PSZ, [Zn5FP23], 3>;
defm : X86WriteRes<WriteCvtI2SD, [Zn5FP23, Zn5ALU012], 3, [1, 3], 2>;
defm : X86WriteRes<WriteCvtI2SDLd, [Zn5AGU, Zn5VecLoad, Zn5FP23], !add(Znver5Model.VecLoadLatency, 3), [1, 1, 1], 1>;
defm : Zn5WriteResVecPair<WriteCvtI2PD, [Zn5FP23], 3>;
defm : X86WriteRes<WriteCvtI2PDY, [Zn5FP23, Zn5FP12], 5, [1, 1], 2>;
defm : X86WriteRes<WriteCvtI2PDYLd, [Zn5AGU, Zn5VecLoad, Zn5FP23], !add(Znver5Model.VecLoadLatency, 3), [1, 1, 1], 1>;
defm : Zn5WriteResVecPair<WriteCvtI2PDZ, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;

defm : Zn5WriteResVecPair<WriteCvtSS2SD, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPS2PD, [Zn5FP23], 3>;
defm : X86WriteRes<WriteCvtPS2PDY, [Zn5FP23, Zn5FP12], 5, [1, 1], 2>;
defm : X86WriteRes<WriteCvtPS2PDYLd, [Zn5AGU, Zn5VecLoad, Zn5FP23], !add(Znver5Model.VecLoadLatency, 3), [1, 1, 1], 1>;
defm : Zn5WriteResVecPair<WriteCvtPS2PDZ, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtSD2SS, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPD2PS, [Zn5FP23], 3>;
defm : Zn5WriteResVecPair<WriteCvtPD2PSY, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtPD2PSZ, [Zn5FP23, Zn5FP12], 7, [1, 1], 2>;
defm : Zn5WriteResVecPair<WriteCvtPH2PS, [Zn5FP23], 3>;
defm : X86WriteRes<WriteCvtPH2PSY, [Zn5FP23, Zn5FP12], 5, [1, 1], 2>;
defm : X86WriteRes<WriteCvtPH2PSYLd, [Zn5AGU, Zn5VecLoad, Zn5FP23], !add(Znver5Model.VecLoadLatency, 3), [1, 1, 1], 1>;
defm : Zn5WriteResVecPair<WriteCvtPH2PSZ, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;
defm : X86WriteRes<WriteCvtPS2PH, [Zn5FP23], 3, [1], 1>;
defm : X86WriteRes<WriteCvtPS2PHY, [Zn5FP23, Zn5FP12], 6, [1, 1], 2>;
defm : X86WriteRes<WriteCvtPS2PHZ, [Zn5FP23, Zn5FP12], 7, [1, 1], 2>;
defm : X86WriteRes<WriteCvtPS2PHSt, [Zn5AGU, Zn5Store, Zn5FP23, Zn5FP45], !add(Znver5Model.StoreLatency, 3), [1, 1, 1, 1], 2>;
defm : X86WriteRes<WriteCvtPS2PHYSt, [Zn5AGU, Zn5Store, Zn5FP23, Zn5FP12, Zn5FP45, Zn5Microcode], !add(Znver5Model.StoreLatency, 6), [1, 1, 1, 1, 1, 2], 3>;
defm : X86WriteRes<WriteCvtPS2PHZSt, [Zn5AGU, Zn5Store, Zn5FP23, Zn5FP12, Zn5FP45, Zn5Microcode], !add(Znver5Model.StoreLatency, 7), [1, 1, 1, 1, 1, 2], 3>;

// The classes of conversions from and to 64-bit integers do not tell whether
// the element size changes.
def : InstRW<[WriteCvtPS2IZ],
             (instregex "^VCVT(U?QQ2PD|T?PD2U?QQ)Z(256)?rr")>;
def : InstRW<[WriteCvtPS2IZLd],
             (instregex "^VCVT(U?QQ2PD|T?PD2U?QQ)Z(256)?rm")>;
def : InstRW<[WriteCvtPS2PDY], (instregex "^VCVTT?PS2U?QQZ256rr")>;
def : InstRW<[WriteCvtPS2PDZ], (instregex "^VCVTT?PS2U?QQZrr")>;
def : InstRW<[WriteCvtPS2PDZLd], (instregex "^VCVTT?PS2U?QQZrm")>;
def : InstRW<[WriteCvtPD2PSY], (instregex "^VCVTU?QQ2PSZ256rr")>;
def : InstRW<[WriteCvtPD2PSYLd], (instregex "^VCVTU?QQ2PSZ256rm")>;
def : InstRW<[WriteCvtPD2PSZ], (instregex "^VCVTU?QQ2PSZrr")>;
def : InstRW<[WriteCvtPD2PSZLd], (instregex "^VCVTU?QQ2PSZrm")>;

//===----------------------------------------------------------------------===//
// Strings, AES, SHA, carry-less multiplication.
//===----------------------------------------------------------------------===//

// String instructions without a repeat prefix.
def Zn5WriteStringLd : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU, Zn5Microcode], 3,
                                [1, 1, 2, 3], 3>;
def : InstRW<[Zn5WriteStringLd], (instregex "^(LOD|SCA)S[BLQW]$")>;
def Zn5WriteStringSt : Zn5Write<[Zn5AGU, Zn5Store, Zn5ALU, Zn5Microcode], 3,
                                [1, 1, 2, 3], 3>;
def : InstRW<[Zn5WriteStringSt], (instregex "^STOS[BLQW]$")>;
def Zn5WriteStringMove : Zn5Write<[Zn5AGU, Zn5Load, Zn5Store, Zn5ALU,
                                   Zn5Microcode], 3, [2, 1, 1, 3, 3], 5>;
def : InstRW<[Zn5WriteStringMove], (instregex "^MOVS[BLQW]$")>;
def Zn5WriteStringCompare : Zn5Write<[Zn5AGU, Zn5Load, Zn5ALU, Zn5Microcode], 3,
                                     [2, 2, 4, 3], 6>;
def : InstRW<[Zn5WriteStringCompare], (instregex "^CMPS[BLQW]$")>;

defm : X86WriteRes<WritePCmpIStrM, [Zn5FP12, Zn5FP45, Zn5Microcode], 7, [2, 1, 2], 3>;
defm : X86WriteRes<WritePCmpIStrMLd, [Zn5AGU, Zn5VecLoad, Zn5FP12, Zn5FP45, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 7), [1, 1, 2, 1, 2], 4>;
defm : X86WriteRes<WritePCmpIStrI, [Zn5FP12, Zn5FP45, Zn5Microcode], 6, [1, 2, 2], 4>;
defm : X86WriteRes<WritePCmpIStrILd, [Zn5AGU, Zn5VecLoad, Zn5FP12, Zn5FP45, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 6), [1, 1, 1, 2, 3], 4>;
defm : X86WriteRes<WritePCmpEStrM, [Zn5FP0123, Zn5FP45, Zn5Microcode], 7, [4, 1, 3], 7>;
defm : X86WriteRes<WritePCmpEStrMLd, [Zn5AGU, Zn5VecLoad, Zn5FP0123, Zn5FP45, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 7), [1, 1, 4, 1, 4], 12>;
defm : X86WriteRes<WritePCmpEStrI, [Zn5FP0123, Zn5FP45, Zn5Microcode], 6, [3, 2, 3], 8>;
defm : X86WriteRes<WritePCmpEStrILd, [Zn5AGU, Zn5VecLoad, Zn5FP0123, Zn5FP45, Zn5Microcode], !add(Znver5Model.VecLoadLatency, 6), [1, 1, 3, 2, 4], 12>;

defm : Zn5WriteResVecPair<WriteAESDecEnc, [Zn5FP01], 4>;
defm : Zn5WriteResVecPair<WriteAESIMC, [Zn5FP01], 4>;
defm : Zn5WriteResVecPair<WriteAESKeyGen, [Zn5FP01], 4>;

defm Zn5WriteSHA1RNDS4 : Zn5FoldableVecWrite<[Zn5FP12], 6, [4]>;
def : InstRW<[Zn5WriteSHA1RNDS4], (instrs SHA1RNDS4rri)>;
def : InstRW<[Zn5WriteSHA1RNDS4Ld, ReadAfterVecLd], (instrs SHA1RNDS4rmi)>;
def : InstRW<[Zn5WriteVecALU03], (instrs SHA1NEXTErr)>;
def : InstRW<[Zn5WriteVecALU03Ld, ReadAfterVecLd], (instrs SHA1NEXTErm)>;
def : InstRW<[WriteVarShuffleX], (instrs SHA1MSG2rr)>;
def : InstRW<[WriteVarShuffleXLd, ReadAfterVecLd], (instrs SHA1MSG2rm)>;
defm Zn5WriteSHAMSG1 : Zn5FoldableVecWrite<[Zn5FP0123], 4, [2], 2>;
def : InstRW<[Zn5WriteSHAMSG1], (instrs SHA1MSG1rr, SHA256MSG1rr)>;
def : InstRW<[Zn5WriteSHAMSG1Ld, ReadAfterVecLd],
             (instrs SHA1MSG1rm, SHA256MSG1rm)>;
defm Zn5WriteSHA256RNDS2 : Zn5FoldableVecWrite<[Zn5FP12], 4, [4]>;
def : InstRW<[Zn5WriteSHA256RNDS2], (instrs SHA256RNDS2rr)>;
def : InstRW<[Zn5WriteSHA256RNDS2Ld, ReadAfterVecLd], (instrs SHA256RNDS2rm)>;
def Zn5WriteSHA256MSG2 : Zn5Write<[Zn5FP0123, Zn5Microcode], 6, [4, 2], 4>;
def Zn5WriteSHA256MSG2Ld : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP0123,
                                     Zn5Microcode], 13, [1, 1, 4, 3], 5>;
def : InstRW<[Zn5WriteSHA256MSG2], (instrs SHA256MSG2rr)>;
def : InstRW<[Zn5WriteSHA256MSG2Ld, ReadAfterVecLd], (instrs SHA256MSG2rm)>;

defm : Zn5WriteResVecPair<WriteCLMul, [Zn5FP0123, Zn5Microcode], 5, [3, 2], 4>;

//===----------------------------------------------------------------------===//
// x87.
//===----------------------------------------------------------------------===//

defm : X86WriteRes<WriteFLD0, [Zn5FP1], 1, [1], 1>;
defm : X86WriteRes<WriteFLD1, [Zn5FP1], 1, [1], 1>;
defm : X86WriteRes<WriteFLDC, [Zn5FP1], 1, [1], 1>;
defm : X86WriteRes<WriteFCMOV, [Zn5FP12, Zn5Microcode], 3, [1, 3], 7>;
defm : Zn5WriteResVecPair<WriteFSign, [Zn5FP12], 2>;
defm : X86WriteRes<WriteEMMS, [], 1, [], 1>;

// Additions and multiplications use pipe 2; divisions, comparisons, conversions
// and rounding use pipe 1. An integer in memory is first converted.
defm Zn5WriteX87Arith : Zn5FoldableVecWrite<[Zn5FP2], 6>;
def : InstRW<[Zn5WriteX87Arith],
             (instregex "^(ADD|SUBR?|MUL)_F(P?rST0|ST0r|p[0-9]+$)")>;
def : InstRW<[Zn5WriteX87ArithLd],
             (instregex "^(ADD|SUBR?|MUL)_F(32m|64m|p[0-9]+m)")>;
def Zn5WriteX87ArithILd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP1, Zn5FP2], 16, [],
                                   2>;
def : InstRW<[Zn5WriteX87ArithILd], (instregex "^(ADD|SUBR?|MUL)_F(I|pI)")>;
defm Zn5WriteX87Div : Zn5FoldableVecWrite<[Zn5FP1, Zn5FPDivider], 15, [2, 10]>;
def : InstRW<[Zn5WriteX87Div],
             (instregex "^DIVR?_F(P?rST0|ST0r|p[0-9]+$)")>;
def : InstRW<[Zn5WriteX87DivLd], (instregex "^DIVR?_F(32m|64m|p[0-9]+m)")>;
def Zn5WriteX87DivILd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP1, Zn5FPDivider], 25,
                                 [1, 1, 3, 10], 2>;
def : InstRW<[Zn5WriteX87DivILd], (instregex "^DIVR?_F(I|pI)")>;
def Zn5WriteX87IComLd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP1], 11, [1, 1, 2],
                                 2>;
def : InstRW<[Zn5WriteX87IComLd], (instregex "^FICOMP?(16|32)m$")>;

def Zn5WriteX87Rnd : Zn5Write<[Zn5FP1], 4>;
def : InstRW<[Zn5WriteX87Rnd], (instrs FRNDINT)>;
def : InstRW<[WriteFCom], (instrs FCOMPP)>;
def Zn5WriteX87ComI : Zn5Write<[Zn5FP1, Zn5FP45, Zn5ALU], 5, [], 2>;
def : InstRW<[Zn5WriteX87ComI], (instregex "^U?COM_F(IP?|pI)r")>;

// Loads, stores and moves. The names with "Fp" are the forms before register
// allocation.
def : InstRW<[WriteFLoad], (instregex "^LD_Fp?(32|64)m")>;
def Zn5WriteX87Ld80 : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP12, Zn5FP45,
                                Zn5Microcode], 13, [2, 2, 2, 1, 4], 10>;
def : InstRW<[Zn5WriteX87Ld80], (instrs LD_F80m, LD_Fp80m)>;
def Zn5WriteX87ILd : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP1], 10>;
def : InstRW<[Zn5WriteX87ILd], (instregex "^ILD_Fp?(16|32|64)m")>;
def Zn5WriteX87St : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP1, Zn5FP45],
                             Znver5Model.StoreLatency, [], 2>;
def : InstRW<[Zn5WriteX87St], (instregex "^ST_F(P|p|pP)?(32m|64m|80m32|80m64)",
                                         "^IST_F[Pp]?(16|32|64)m",
                                         "^ISTT_F[Pp](16|32|64)m")>;
def Zn5WriteX87St80 : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP12, Zn5FP45,
                                Zn5Microcode],
                               Znver5Model.StoreLatency, [2, 2, 3, 4, 5], 16>;
def : InstRW<[Zn5WriteX87St80], (instrs ST_FP80m, ST_FpP80m)>;
def : InstRW<[WriteFSign], (instregex "^(LD_Frr|ST_FP?rr|XAM_F)")>;
def Zn5WriteX87Xch : Zn5Write<[Zn5FP0123], 0, [2]>;
def : InstRW<[Zn5WriteX87Xch], (instrs XCH_F)>;

// Control and status words.
def Zn5WriteX87LdCW : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP1], 8, [1, 1, 2]>;
def : InstRW<[Zn5WriteX87LdCW], (instrs FLDCW16m)>;
def Zn5WriteX87StCW : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP1, Zn5FP45],
                               Znver5Model.StoreLatency, [1, 1, 2, 1], 2>;
def : InstRW<[Zn5WriteX87StCW], (instrs FNSTCW16m)>;
def : InstRW<[WriteSTMXCSR], (instrs FNSTSWm)>;
def Zn5WriteX87StSW : Zn5Write<[Zn5ALU, Zn5FP1, Zn5FP45], 18, [1, 18, 1], 3>;
def : InstRW<[Zn5WriteX87StSW], (instrs FNSTSW16r)>;
def : InstRW<[WriteNop], (instrs FDECSTP, FFREE, FFREEP, FINCSTP, WAIT)>;

//===----------------------------------------------------------------------===//
// Gathers and scatters, system instructions, no-ops.
//===----------------------------------------------------------------------===//

// Gathers clear the mask register when all elements are loaded.
defm : X86WriteRes<WriteVecMaskedGatherWriteback, [], 15, [], 0>;

// A gather needs a load for each element, a scatter needs a store for each
// element and two more.
class Zn5WriteGather<int Elts, int Cycles, int Lat, int UOps>
    : Zn5Write<[Zn5AGU, Zn5VecLoad, Zn5FP45, Zn5Microcode], Lat,
               [Elts, Elts, !add(Elts, 1), Cycles], UOps>;
def Zn5WriteGather2 : Zn5WriteGather<2, 3, 16, 14>;
def : InstRW<[Zn5WriteGather2, WriteVecMaskedGatherWriteback],
             (instregex "^VP?GATHER(DPD|DQ|QPD|QQ|QPS|QD)(Z128)?rm$")>;
def Zn5WriteGather4 : Zn5WriteGather<4, 4, 17, 19>;
def : InstRW<[Zn5WriteGather4, WriteVecMaskedGatherWriteback],
             (instregex "^VP?GATHER(DPD|DQ|QPD|QQ|QPS|QD)(Y|Z256)rm$",
                        "^VP?GATHER(DPS|DD)(Z128)?rm$")>;
def Zn5WriteGather8 : Zn5WriteGather<8, 7, 23, 36>;
def : InstRW<[Zn5WriteGather8, WriteVecMaskedGatherWriteback],
             (instregex "^VP?GATHER(DPD|DQ|QPD|QQ|QPS|QD)Zrm$",
                        "^VP?GATHER(DPS|DD)(Y|Z256)rm$")>;
def Zn5WriteGather16 : Zn5WriteGather<16, 13, 30, 64>;
def : InstRW<[Zn5WriteGather16, WriteVecMaskedGatherWriteback],
             (instregex "^VP?GATHER(DPS|DD)Zrm$")>;

class Zn5WriteScatter<int Elts, int UOps>
    : Zn5Write<[Zn5AGU, Zn5Store, Zn5FP45, Zn5Microcode],
               Znver5Model.StoreLatency,
               [!add(Elts, 2), !add(Elts, 2), !mul(2, !add(Elts, 1)),
                !add(Elts, 1)], UOps>;
def Zn5WriteScatter2 : Zn5WriteScatter<2, 16>;
def : InstRW<[Zn5WriteScatter2],
             (instregex "^VP?SCATTER(DPD|DQ|QPD|QQ|QPS|QD)Z128mr$")>;
def Zn5WriteScatter4 : Zn5WriteScatter<4, 27>;
def : InstRW<[Zn5WriteScatter4],
             (instregex "^VP?SCATTER(DPD|DQ|QPD|QQ|QPS|QD)Z256mr$",
                        "^VP?SCATTER(DPS|DD)Z128mr$")>;
def Zn5WriteScatter8 : Zn5WriteScatter<8, 48>;
def : InstRW<[Zn5WriteScatter8],
             (instregex "^VP?SCATTER(DPD|DQ|QPD|QQ|QPS|QD)Zmr$",
                        "^VP?SCATTER(DPS|DD)Z256mr$")>;
def Zn5WriteScatter16 : Zn5WriteScatter<16, 88>;
def : InstRW<[Zn5WriteScatter16], (instregex "^VP?SCATTER(DPS|DD)Zmr$")>;

defm : X86WriteRes<WriteFence, [Zn5AGU, Zn5Store], 1, [1, 1], 1>;
defm : X86WriteRes<WriteMicrocoded, [Zn5Microcode], 100, [100], 1>;
defm : X86WriteRes<WriteSystem, [Zn5Microcode], 100, [100], 1>;
defm : X86WriteRes<WriteNop, [], 1, [], 1>;

def Zn5WritePAUSE : Zn5Write<[Zn5Microcode], 65, [65], 8>;
def : InstRW<[Zn5WritePAUSE], (instrs PAUSE)>;

//===----------------------------------------------------------------------===//
// Dependency-breaking instructions and eliminated moves.
//===----------------------------------------------------------------------===//

// Zero idioms do not use a pipe.
class Zn5WriteZeroIdiom<SchedWrite Write> : SchedWriteVariant<[
  SchedVar<MCSchedPredicate<ZeroIdiomPredicate>, [WriteZero]>,
  SchedVar<NoSchedPred, [Write]>
]>;

defvar Zn5IntZeroIdioms = [
  XOR32rr, XOR32rr_REV, XOR64rr, XOR64rr_REV,
  SUB32rr, SUB32rr_REV, SUB64rr, SUB64rr_REV
];
def Zn5WriteIntZeroIdiom : Zn5WriteZeroIdiom<WriteALU>;
def : InstRW<[Zn5WriteIntZeroIdiom], !dag(instrs, Zn5IntZeroIdioms, ?)>;

defvar Zn5VecZeroIdioms = [
  // SSE.
  XORPSrr, XORPDrr, ANDNPSrr, ANDNPDrr, PXORrr, PANDNrr,
  PSUBBrr, PSUBWrr, PSUBDrr, PSUBQrr, PCMPGTBrr, PCMPGTWrr, PCMPGTDrr,
  // AVX, AVX2.
  VXORPSrr, VXORPDrr, VANDNPSrr, VANDNPDrr, VPXORrr, VPANDNrr,
  VPSUBBrr, VPSUBWrr, VPSUBDrr, VPSUBQrr, VPCMPGTBrr, VPCMPGTWrr, VPCMPGTDrr,
  VXORPSYrr, VXORPDYrr, VANDNPSYrr, VANDNPDYrr, VPXORYrr, VPANDNYrr,
  VPSUBBYrr, VPSUBWYrr, VPSUBDYrr, VPSUBQYrr,
  VPCMPGTBYrr, VPCMPGTWYrr, VPCMPGTDYrr,
  // AVX-512.
  VXORPSZ128rr, VXORPDZ128rr, VANDNPSZ128rr, VANDNPDZ128rr,
  VPXORDZ128rr, VPXORQZ128rr, VPANDNDZ128rr, VPANDNQZ128rr,
  VPSUBBZ128rr, VPSUBWZ128rr, VPSUBDZ128rr, VPSUBQZ128rr,
  VXORPSZ256rr, VXORPDZ256rr, VANDNPSZ256rr, VANDNPDZ256rr,
  VPXORDZ256rr, VPXORQZ256rr, VPANDNDZ256rr, VPANDNQZ256rr,
  VPSUBBZ256rr, VPSUBWZ256rr, VPSUBDZ256rr, VPSUBQZ256rr,
  VXORPSZrr, VXORPDZrr, VANDNPSZrr, VANDNPDZrr,
  VPXORDZrr, VPXORQZrr, VPANDNDZrr, VPANDNQZrr,
  VPSUBBZrr, VPSUBWZrr, VPSUBDZrr, VPSUBQZrr
];
def Zn5WriteVecZeroIdiom : Zn5WriteZeroIdiom<WriteVecLogicX>;
def : InstRW<[Zn5WriteVecZeroIdiom], !dag(instrs, Zn5VecZeroIdioms, ?)>;

defvar Zn5CmpGTQZeroIdioms = [PCMPGTQrr, VPCMPGTQrr, VPCMPGTQYrr];
def Zn5WriteCmpGTQZeroIdiom : Zn5WriteZeroIdiom<Zn5WriteVecALU03>;
def : InstRW<[Zn5WriteCmpGTQZeroIdiom], !dag(instrs, Zn5CmpGTQZeroIdioms, ?)>;

defvar Zn5MaskZeroIdioms = [
  KXORBkk, KXORWkk, KXORDkk, KXORQkk, KANDNBkk, KANDNWkk, KANDNDkk, KANDNQkk
];
def Zn5WriteMaskZeroIdiom : Zn5WriteZeroIdiom<Zn5WriteMaskLogic>;
def : InstRW<[Zn5WriteMaskZeroIdiom], !dag(instrs, Zn5MaskZeroIdioms, ?)>;

defvar Zn5CmpGTMaskXZeroIdioms = [
  VPCMPGTBZ128rr, VPCMPGTWZ128rr, VPCMPGTDZ128rr, VPCMPGTQZ128rr
];
def Zn5WriteCmpGTMaskXZeroIdiom : Zn5WriteZeroIdiom<Zn5WriteToMaskX>;
def : InstRW<[Zn5WriteCmpGTMaskXZeroIdiom],
             !dag(instrs, Zn5CmpGTMaskXZeroIdioms, ?)>;
defvar Zn5CmpGTMaskYZeroIdioms = [
  VPCMPGTBZ256rr, VPCMPGTWZ256rr, VPCMPGTDZ256rr, VPCMPGTQZ256rr
];
def Zn5WriteCmpGTMaskYZeroIdiom : Zn5WriteZeroIdiom<Zn5WriteToMaskY>;
def : InstRW<[Zn5WriteCmpGTMaskYZeroIdiom],
             !dag(instrs, Zn5CmpGTMaskYZeroIdioms, ?)>;
defvar Zn5CmpGTMaskZZeroIdioms = [
  VPCMPGTBZrr, VPCMPGTWZrr, VPCMPGTDZrr, VPCMPGTQZrr
];
def Zn5WriteCmpGTMaskZZeroIdiom : Zn5WriteZeroIdiom<Zn5WriteToMaskZ>;
def : InstRW<[Zn5WriteCmpGTMaskZZeroIdiom],
             !dag(instrs, Zn5CmpGTMaskZZeroIdioms, ?)>;

def : IsZeroIdiomFunction<[
  DepBreakingClass<
      !listconcat(Zn5IntZeroIdioms, Zn5VecZeroIdioms, Zn5CmpGTQZeroIdioms,
                  Zn5MaskZeroIdioms, Zn5CmpGTMaskXZeroIdioms,
                  Zn5CmpGTMaskYZeroIdioms, Zn5CmpGTMaskZZeroIdioms),
      ZeroIdiomPredicate>
]>;

// These break the dependency on their operands, but still use a pipe. That is
// measured; SOG 2.9.2 also lists CMP as an instruction without a latency.
def : IsDepBreakingFunction<[
  DepBreakingClass<[
    CMP8rr, CMP8rr_REV, CMP16rr, CMP16rr_REV,
    CMP32rr, CMP32rr_REV, CMP64rr, CMP64rr_REV
  ], CheckSameRegOperand<0, 1>>,
  DepBreakingClass<[
    SBB32rr, SBB32rr_REV, SBB64rr, SBB64rr_REV,

    // MMX.
    MMX_PXORrr, MMX_PANDNrr, MMX_PSUBBrr, MMX_PSUBWrr, MMX_PSUBDrr, MMX_PSUBQrr,
    MMX_PSUBSBrr, MMX_PSUBSWrr, MMX_PSUBUSBrr, MMX_PSUBUSWrr,
    MMX_PCMPEQBrr, MMX_PCMPEQWrr, MMX_PCMPEQDrr,
    MMX_PCMPGTBrr, MMX_PCMPGTWrr, MMX_PCMPGTDrr,

    // SSE.
    PSUBSBrr, PSUBSWrr, PSUBUSBrr, PSUBUSWrr,
    PCMPEQBrr, PCMPEQWrr, PCMPEQDrr, PCMPEQQrr,

    // AVX, AVX2.
    VPSUBSBrr, VPSUBSWrr, VPSUBUSBrr, VPSUBUSWrr,
    VPCMPEQBrr, VPCMPEQWrr, VPCMPEQDrr, VPCMPEQQrr,
    VPSUBSBYrr, VPSUBSWYrr, VPSUBUSBYrr, VPSUBUSWYrr,
    VPCMPEQBYrr, VPCMPEQWYrr, VPCMPEQDYrr, VPCMPEQQYrr,

    // AVX-512.
    VPSUBSBZ128rr, VPSUBSWZ128rr, VPSUBUSBZ128rr, VPSUBUSWZ128rr,
    VPSUBSBZ256rr, VPSUBSWZ256rr, VPSUBUSBZ256rr, VPSUBUSWZ256rr,
    VPSUBSBZrr, VPSUBSWZrr, VPSUBUSBZrr, VPSUBUSWZrr
  ], ZeroIdiomPredicate>
]>;

def : InstRW<[WriteZero],
             (instrs MOV32rr, MOV32rr_REV, MOV64rr, MOV64rr_REV, MOVSX32rr32)>;

def : IsOptimizableRegisterMove<[
  InstructionEquivalenceClass<[
    MOV32rr, MOV32rr_REV, MOV64rr, MOV64rr_REV, MOVSX32rr32,
    XCHG32rr, XCHG32ar, XCHG64rr, XCHG64ar,

    // SSE.
    MOVAPSrr, MOVAPSrr_REV, MOVAPDrr, MOVAPDrr_REV,
    MOVUPSrr, MOVUPSrr_REV, MOVUPDrr, MOVUPDrr_REV,
    MOVDQArr, MOVDQArr_REV, MOVDQUrr, MOVDQUrr_REV,

    // AVX.
    VMOVAPSrr, VMOVAPSrr_REV, VMOVAPDrr, VMOVAPDrr_REV,
    VMOVUPSrr, VMOVUPSrr_REV, VMOVUPDrr, VMOVUPDrr_REV,
    VMOVDQArr, VMOVDQArr_REV, VMOVDQUrr, VMOVDQUrr_REV,
    VMOVAPSYrr, VMOVAPSYrr_REV, VMOVAPDYrr, VMOVAPDYrr_REV,
    VMOVUPSYrr, VMOVUPSYrr_REV, VMOVUPDYrr, VMOVUPDYrr_REV,
    VMOVDQAYrr, VMOVDQAYrr_REV, VMOVDQUYrr, VMOVDQUYrr_REV,

    // AVX-512.
    VMOVAPSZ128rr, VMOVAPSZ128rr_REV, VMOVAPDZ128rr, VMOVAPDZ128rr_REV,
    VMOVUPSZ128rr, VMOVUPSZ128rr_REV, VMOVUPDZ128rr, VMOVUPDZ128rr_REV,
    VMOVDQA32Z128rr, VMOVDQA32Z128rr_REV, VMOVDQA64Z128rr, VMOVDQA64Z128rr_REV,
    VMOVDQU8Z128rr, VMOVDQU8Z128rr_REV, VMOVDQU16Z128rr, VMOVDQU16Z128rr_REV,
    VMOVDQU32Z128rr, VMOVDQU32Z128rr_REV, VMOVDQU64Z128rr, VMOVDQU64Z128rr_REV,
    VMOVAPSZ256rr, VMOVAPSZ256rr_REV, VMOVAPDZ256rr, VMOVAPDZ256rr_REV,
    VMOVUPSZ256rr, VMOVUPSZ256rr_REV, VMOVUPDZ256rr, VMOVUPDZ256rr_REV,
    VMOVDQA32Z256rr, VMOVDQA32Z256rr_REV, VMOVDQA64Z256rr, VMOVDQA64Z256rr_REV,
    VMOVDQU8Z256rr, VMOVDQU8Z256rr_REV, VMOVDQU16Z256rr, VMOVDQU16Z256rr_REV,
    VMOVDQU32Z256rr, VMOVDQU32Z256rr_REV, VMOVDQU64Z256rr, VMOVDQU64Z256rr_REV,
    VMOVAPSZrr, VMOVAPSZrr_REV, VMOVAPDZrr, VMOVAPDZrr_REV,
    VMOVUPSZrr, VMOVUPSZrr_REV, VMOVUPDZrr, VMOVUPDZrr_REV,
    VMOVDQA32Zrr, VMOVDQA32Zrr_REV, VMOVDQA64Zrr, VMOVDQA64Zrr_REV,
    VMOVDQU8Zrr, VMOVDQU8Zrr_REV, VMOVDQU16Zrr, VMOVDQU16Zrr_REV,
    VMOVDQU32Zrr, VMOVDQU32Zrr_REV, VMOVDQU64Zrr, VMOVDQU64Zrr_REV
  ], TruePred>
]>;

} // SchedModel
