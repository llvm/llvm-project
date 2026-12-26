//==- AArch64SchedA53.td - Cortex-A53 Scheduling Definitions -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the itinerary class data for the ARM Cortex A53 processors.
//
//===----------------------------------------------------------------------===//

// ===---------------------------------------------------------------------===//
// The following definitions describe the simpler per-operand machine model.
// This works with MachineScheduler. See MCSchedule.h for details.

// Cortex-A53 machine model for scheduling and other instruction cost heuristics.
def CortexA53Model : SchedMachineModel {
  let MicroOpBufferSize = 0; // Explicitly set to zero since A53 is in-order.
  let IssueWidth = 2;        // 2 micro-ops are dispatched per cycle.
  let LoadLatency = 3;       // Optimistic load latency assuming bypass.
                             // This is overridden by OperandCycles if the
                             // Itineraries are queried instead.
  let MispredictPenalty = 9; // Based on "Cortex-A53 Software Optimisation
                             // Specification - Instruction Timings"
                             // v 1.0 Spreadsheet
  let CompleteModel = 1;

  list<Predicate> UnsupportedFeatures = !listconcat(SVEUnsupported.F,
                                                    PAUnsupported.F,
                                                    SMEUnsupported.F,
                                                    [HasMTE, HasCSSC, HasMOPS, HasMOPS_GO,
                                                     HasFPv2]);
  // FIXME: Remove when all errors have been fixed.
  let WarnRedundantInstRW = 0;
}


//===----------------------------------------------------------------------===//
// Define each kind of processor resource and number available.

// Modeling each pipeline as a ProcResource using the BufferSize = 0 since
// Cortex-A53 is in-order.

def A53UnitALU    : ProcResource<2> { let BufferSize = 0; } // Int ALU
def A53UnitMAC    : ProcResource<1> { let BufferSize = 0; } // Int MAC
def A53UnitDiv    : ProcResource<1> { let BufferSize = 0; } // Int Division
def A53UnitLdSt   : ProcResource<1> { let BufferSize = 0; } // Load/Store
def A53UnitB      : ProcResource<1> { let BufferSize = 0; } // Branch
// The FP/ASIMD datapath moves 128 bits per cycle, which it can spend either on
// one 128-bit (Q-form) operation or on two 64-bit ones. Model this as two
// single-lane units shared by the arithmetic and multiply operations: 64-bit
// and scalar operations take either lane (A53UnitFPALU), Q-form operations
// take both lanes in the same cycle, so a Q-form FMUL does not issue next to a
// scalar FADD.
// The lanes and their group are not unbuffered (BufferSize = 0) like the other
// units: with BufferSize = 0, the MachineScheduler books the group's cycles on
// top of the lanes' ones and sees most FP/ASIMD operations as hazards, then
// falls back to source order. BufferSize = 1 still models in-order issue, and
// llvm-mca gives the same results.
def A53UnitFP0    : ProcResource<1> { let BufferSize = 1; } // FP ALU/Mult lane 0
def A53UnitFP1    : ProcResource<1> { let BufferSize = 1; } // FP ALU/Mult lane 1
def A53UnitFPALU  : ProcResGroup<[A53UnitFP0, A53UnitFP1]> {
  let BufferSize = 1;
  let SchedModel = CortexA53Model;
}
// Divide and square root run in their own unit, without holding back the
// arithmetic and multiply operations that follow them.
def A53UnitFPDS   : ProcResource<2> { let BufferSize = 0; } // FP Div/Sqrt
// Some scalar and 64-bit operations issue at most one per cycle, even though
// they take a single lane, and only as the older instruction of a dual-issue
// pair (BeginGroup): they share A53UnitFPRestricted, which the accumulating
// operations hold for two cycles (see A53WriteAccD).
def A53UnitFPRestricted : ProcResource<1> { let BufferSize = 0; }


//===----------------------------------------------------------------------===//
// Subtarget-specific SchedWrite types which both map the ProcResources and
// set the latency.

let SchedModel = CortexA53Model in {

// ALU - Despite having a full latency of 4, most of the ALU instructions can
//       forward a cycle earlier and then two cycles earlier in the case of a
//       shift-only instruction. These latencies will be incorrect when the
//       result cannot be forwarded, but modeling isn't rocket surgery.
def : WriteRes<WriteImm, [A53UnitALU]> { let Latency = 3; }
def : WriteRes<WriteI, [A53UnitALU]> { let Latency = 3; }
// An ALU operation with a register operand that is not shifted behaves like
// one with an immediate; with a shift, its result reaches an address one cycle
// later (see A53ReadAdr).
def A53WriteISRegSh : SchedWriteRes<[A53UnitALU]> { let Latency = 3; }
def A53WriteISReg : SchedWriteVariant<[
  SchedVar<RegShiftedPred, [A53WriteISRegSh]>,
  SchedVar<NoSchedPred, [WriteI]>]>;
def : SchedAlias<WriteISReg, A53WriteISReg>;
def : WriteRes<WriteIEReg, [A53UnitALU]> { let Latency = 3; }
// Bitfield moves and shifts by an immediate (UBFM/SBFM/BFM), EXTR and the
// bit reversals produce their result like the other ALU operations, but read
// their sources one cycle earlier, like a shifted operand (see the InstRWs
// that give them A53ReadShifted).
def : WriteRes<WriteIS, [A53UnitALU]> { let Latency = 3; }
def : WriteRes<WriteExtr, [A53UnitALU]> { let Latency = 3; }
// Shifts by a register (LSLV/LSRV/ASRV/RORV) take one cycle, but only one of
// them issues per cycle.
def A53UnitShV : ProcResource<1> { let BufferSize = 0; }
def A53WriteIShV : SchedWriteRes<[A53UnitALU, A53UnitShV]> { let Latency = 3; }

// MAC
// The multiplies are RetireOOO: a younger load or ALU operation does not wait
// for the multiply to write back.
def : WriteRes<WriteIM32, [A53UnitMAC]> { let Latency = 4; let RetireOOO = 1; }
// A MUL/MNEG W (MADD/MSUB W with WZR as the accumulator) times like a
// multiply-accumulate, except that its result reaches the accumulator of the
// next multiply-accumulate a cycle earlier (see ReadIMA).
def A53WriteMul32 : SchedWriteRes<[A53UnitMAC]> { let Latency = 4; let RetireOOO = 1; }
def A53MulWPred : MCSchedPredicate<CheckRegOperand<3, WZR>>;
def A53WriteIM32V : SchedWriteVariant<[SchedVar<A53MulWPred, [A53WriteMul32]>,
                                       SchedVar<NoSchedPred, [WriteIM32]>]>;
def : WriteRes<WriteIM64, [A53UnitMAC]> { let Latency = 4; let RetireOOO = 1; }

// 64-bit multiply (MUL/MADD/MSUB X) issues every other cycle and takes five
// cycles to an ALU reader; the multiply-high (UMULH/SMULH) issues every four
// cycles and takes seven. The 32-bit and the widening 32x32->64 forms stay at
// one per cycle. Measured on Cortex-A53; a second operand wider than 32 bits
// costs one more cycle, which is not known statically.
def A53WriteIMulX : SchedWriteRes<[A53UnitMAC]> {
  let Latency = 5;
  let ReleaseAtCycles = [2];
  let RetireOOO = 1;
}
def A53WriteIMulH : SchedWriteRes<[A53UnitMAC]> {
  let Latency = 7;
  let ReleaseAtCycles = [4];
  let RetireOOO = 1;
}

// Div. The divider is not pipelined and shares the MAC pipeline: a multiply
// waits for it. Its time depends on the size of the quotient, about three
// cycles plus one per four quotient bits (3 to 19 cycles measured on
// Cortex-A53). The model assumes a 20-bit quotient for SDIV/UDIV W and a
// 36-bit one for SDIV/UDIV X.
def : WriteRes<WriteID32, [A53UnitDiv, A53UnitMAC]> {
  let Latency = 9;
  let ReleaseAtCycles = [8, 8];
}
def : WriteRes<WriteID64, [A53UnitDiv, A53UnitMAC]> {
  let Latency = 13;
  let ReleaseAtCycles = [12, 12];
}

// Load. An integer load reaches an ALU operation or the address of another
// load in three cycles, the second register of an LDP X in four. A 32-bit,
// halfword or byte load (A53WriteLDN), and both registers of an LDP W/SW,
// reach an address one cycle later (see A53ReadAdr).
def : WriteRes<WriteLD, [A53UnitLdSt]> { let Latency = 3; }
def : WriteRes<WriteLDIdx, [A53UnitLdSt]> { let Latency = 3; }
// LDP X moves its 128 bits in two cycles of the load/store unit; LDP W/SW
// in one. A paired load starts an issue group and nothing else issues until
// its last cycle (see the FP/ASIMD loads and stores below); an LDP W/SW
// issues alone.
def : WriteRes<WriteLDHi, [A53UnitLdSt]> { let Latency = 4;
                                           let NumMicroOps = 2;
                                           let BeginGroup = 1; }
// LDP X and LDNP X also hold one FP/ASIMD datapath lane for both cycles: a
// 64-bit FP/ASIMD operation can pair with them, a Q-form cannot.
def A53WriteLDHiX : SchedWriteRes<[A53UnitLdSt, A53UnitFPALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [1, 2];
  let NumMicroOps = 2;
  let BeginGroup = 1;
}
def A53WriteLDHiW : SchedWriteRes<[]> { let Latency = 3;
                                        let NumMicroOps = 0;
                                        let BeginGroup = 1;
                                        let EndGroup = 1; }
def A53WriteLDN : SchedWriteRes<[A53UnitLdSt]> { let Latency = 3; }

// Vector Load
def : WriteRes<WriteVLD, [A53UnitLdSt]> { let Latency = 6;
                                          let ReleaseAtCycles = [3]; }

// Pre/Post Indexing. The base updated by a post-indexed integer load or store
// is available like an ALU result (one cycle to an ALU reader, two to the
// address of the next access, see the ReadAdvances below); the one updated by
// a pre-indexed access reaches the next address in one cycle. The base updated
// by an LDP or STP is one cycle later (A53WriteAdr3 below), but the next
// address still gets the pre-indexed one in one cycle, except from an LDP X.
// Writing the base takes no issue slot.
def : WriteRes<WriteAdr, []> { let Latency = 3; let NumMicroOps = 0; }
def A53WriteAdrPre : SchedWriteRes<[]> {
  let Latency = 1;
  let NumMicroOps = 0;
  let RetireOOO = 1;
}
// The base updated by a pre/post-indexed FP/ASIMD access reaches the address of
// the next access N cycles after the access issues (see the FP/ASIMD loads and
// stores) and an ALU reader one cycle earlier, as WriteAdr does: the latency is
// N + 1 and the integer ReadAdvances apply.
class A53WriteAdrN<int n> : SchedWriteRes<[]> {
  let Latency = !add(n, 1);
  let NumMicroOps = 0;
  let RetireOOO = 1;
}
foreach n = 2...11 in
def A53WriteAdr#n : A53WriteAdrN<n>;
// Pre-indexed LDP W, LDPSW and STP: one cycle to an address, two to an ALU.
def A53WriteAdrPreP : SchedWriteRes<[]> {
  let Latency = 2;
  let NumMicroOps = 0;
  let RetireOOO = 1;
}

// Store
// Stores write no register: they are RetireOOO, so that llvm-mca does not hold
// a younger instruction back for their latency.
let RetireOOO = 1 in {
def : WriteRes<WriteST, [A53UnitLdSt]> { let Latency = 4; }
def : WriteRes<WriteSTP, [A53UnitLdSt]> { let Latency = 4; }
def : WriteRes<WriteSTIdx, [A53UnitLdSt]> { let Latency = 4; }
}
def : WriteRes<WriteSTX, [A53UnitLdSt]> { let Latency = 4; }

// Vector Store
def : WriteRes<WriteVST, [A53UnitLdSt]> { let Latency = 5;
                                          let ReleaseAtCycles = [2];}

def : WriteRes<WriteAtomic, []> { let Unsupported = 1; }

// Branch. A branch writes no register: it does not wait for the write-back of
// older instructions (RetireOOO), so it can issue next to the compare that
// sets its flags.
def : WriteRes<WriteBr, [A53UnitB]> { let RetireOOO = 1; }
def : WriteRes<WriteBrReg, [A53UnitB]> { let RetireOOO = 1; }
def : WriteRes<WriteSys, [A53UnitB]>;
def : WriteRes<WriteBarrier, [A53UnitB]>;
def : WriteRes<WriteHint, [A53UnitB]>;

// The FP/ASIMD pipeline does not write its results back in program order: a
// later, shorter operation is not held back by an earlier, longer one (an
// independent ADD issues right behind an FMLA on hardware). Every FP/ASIMD
// write is therefore RetireOOO, so that llvm-mca's in-order write-back check
// does not delay the instructions that follow a long-latency operation.

// FP ALU. Scalar floating-point arithmetic and conversion have a 4-cycle
// latency on Cortex-A53.
def : WriteRes<WriteF, [A53UnitFPALU]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// A compare only issues as the younger instruction of a pair, or alone: no
// instruction issues after it in the same cycle, another compare or a reader
// of its NZCV result included.
def : WriteRes<WriteFCmp, [A53UnitFPALU]> {
  let Latency = 1;
  let EndGroup = 1;
  let RetireOOO = 1;
}
def : WriteRes<WriteFCvt, [A53UnitFPALU]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// Register transfers between a GPR and an FP/SIMD register (FMOV). The
// generic class only covers what the A53WriteF2R/A53WriteR2F overrides below
// do not; see those for the measured behaviour.
def : WriteRes<WriteFCopy, [A53UnitFPALU]> {
  let Latency = 2;
  let RetireOOO = 1;
}
def : WriteRes<WriteFImm, [A53UnitFPALU]> {
  let Latency = 2;
  let RetireOOO = 1;
}
def : WriteRes<WriteVd, [A53UnitFPALU]> {
  let Latency = 6;
  let RetireOOO = 1;
}
// A 128-bit (Q-form) operation fills the whole 128-bit datapath, so it takes
// both lanes.
def : WriteRes<WriteVq, [A53UnitFP0, A53UnitFP1]> {
  let Latency = 6;
  let RetireOOO = 1;
}

// FP Mul, Div, Sqrt. Divide and square root are not pipelined and block their
// whole unit, so they hold it for their full occupancy.
def : WriteRes<WriteFMul, [A53UnitFPALU]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// The scalar and 64-bit by-element multiplies issue at most one per cycle, as
// the older instruction of a pair, and their Q-forms take both lanes like any
// other Q-form operation.
def A53WriteFMulIdx : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 4;
  let RetireOOO = 1;  let BeginGroup = 1;
}
def A53WriteFMulIdxQ : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// The other 4-cycle floating-point operations that issue at most one per
// cycle, as the older instruction of a pair.
def A53WriteVecRst_4 : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 4;
  let RetireOOO = 1;  let BeginGroup = 1;
}
def : WriteRes<WriteFDiv, [A53UnitFPDS, A53UnitFPDS]> {
  let Latency = 33;
  let ReleaseAtCycles = [29, 29];
  let RetireOOO = 1;
}
// FP multiply-accumulate has an 8-cycle result latency, but the MAC pipe reads
// the addend late (see A53ReadFPMA), so a dependent MAC chain recurs every 4
// cycles. The multiplicands are read early.
def A53WriteFMAC : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 8;
  let RetireOOO = 1;
}
def A53WriteFMACIdx : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 8;
  let RetireOOO = 1;  let BeginGroup = 1;
}
// Q-form multiply-accumulate fills the datapath and takes both lanes.
def A53WriteFMACQ : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 8;
  let RetireOOO = 1;
}
def A53ReadFPM   : SchedReadAdvance<0>;
// Divide and square root, measured on Cortex-A53: single precision 13 and 12
// cycles, double precision 22, with the unit busy for all but the last 3. The
// ASIMD forms take as long as the scalar ones.
// Single-precision divide and square root also hold both FP/ASIMD lanes for
// three cycles: a following Q-form operation or Q-register load waits for
// them (measured on Cortex-A53). A following FMLA waits about three cycles
// more, which is not modelled. Double precision is long enough to hide it.
def A53WriteFDivSP
    : SchedWriteRes<[A53UnitFPDS, A53UnitFPDS, A53UnitFP0, A53UnitFP1]> {
  let Latency = 13;
  let ReleaseAtCycles = [10, 10, 3, 3];
  let RetireOOO = 1;
}
def A53WriteFDivDP : SchedWriteRes<[A53UnitFPDS, A53UnitFPDS]> {
  let Latency = 22;
  let ReleaseAtCycles = [19, 19];
  let RetireOOO = 1;
}
def A53WriteFSqrtSP
    : SchedWriteRes<[A53UnitFPDS, A53UnitFPDS, A53UnitFP0, A53UnitFP1]> {
  let Latency = 12;
  let ReleaseAtCycles = [9, 9, 3, 3];
  let RetireOOO = 1;
}
def A53WriteFSqrtDP : SchedWriteRes<[A53UnitFPDS, A53UnitFPDS]> {
  let Latency = 22;
  let ReleaseAtCycles = [19, 19];
  let RetireOOO = 1;
}
// FRECPS/FRSQRTS/FRECPE/FRSQRTE. Measured on Cortex-A53: the step is 8 cycles
// and the estimate 4, not the flat 6 of WriteVd. These run on the FP/ASIMD ALU
// pipe, so the Q-form variants take both lanes.
def A53WriteFRecpStep  : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 8;
  let RetireOOO = 1;
}
def A53WriteFRecpStepQ : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 8;
  let RetireOOO = 1;
}
def A53WriteFRecpEst   : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 4;
  let RetireOOO = 1;
}
def A53WriteFRecpEstQ  : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// Integer Advanced SIMD multiply-accumulate. The result latency is 4, but the
// multiplier can forward a result into the accumulator of the next
// multiply-accumulate in one cycle. Only the accumulator (the tied operand)
// forwards; the multiplicands do not. The producer must be of the same family:
// - an MLA, MLS or MUL, by element or not, to an MLA or MLS with the same
//   element size; a 64-bit producer only to a 64-bit consumer;
// - a non-saturating widening multiply-accumulate or SMULL/UMULL, any element
//   size, signedness or half, to a non-saturating widening multiply-accumulate.
// The saturating doubling forms (SQDML[AS]L, SQDMULL) neither forward nor take
// a forwarded result.
// FIXME: the forwarding only works when the consumer issues in the cycle after
// the producer: an instruction that dual issues with either of them does not
// break it, two more issue cycles do, and then the dependency takes 4 cycles.
// Between 64-bit operations it also needs both to use the same FP/ASIMD lane.
// A SchedReadAdvance cannot express this, so the model always gives 1 cycle to
// a compatible producer.
class A53WriteIMul<list<ProcResourceKind> Res> : SchedWriteRes<Res> {
  let Latency = 4;
  let RetireOOO = 1;
}
// The by-element 64-bit forms use A53UnitFPRestricted: older instruction of a
// pair only, as A53WriteVecRst_4.
class A53WriteIMulRst : A53WriteIMul<[A53UnitFPALU, A53UnitFPRestricted]> {
  let BeginGroup = 1;
}
def A53WriteIMACD8   : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMACD16  : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMACD32  : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMACIdx16 : A53WriteIMulRst;
def A53WriteIMACIdx32 : A53WriteIMulRst;
def A53WriteIMulD8   : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMulD16  : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMulD32  : A53WriteIMul<[A53UnitFPALU]>;
def A53WriteIMulIdx16 : A53WriteIMulRst;
def A53WriteIMulIdx32 : A53WriteIMulRst;
def A53WriteIMACQ8   : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMACQ16  : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMACQ32  : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMACL    : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMulQ8   : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMulQ16  : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMulQ32  : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53WriteIMulL    : A53WriteIMul<[A53UnitFP0, A53UnitFP1]>;
def A53ReadIMACM  : SchedReadAdvance<0>;
def A53ReadIMACA8  : SchedReadAdvance<3, [A53WriteIMACQ8, A53WriteIMulQ8]>;
def A53ReadIMACA16 : SchedReadAdvance<3, [A53WriteIMACQ16, A53WriteIMulQ16]>;
def A53ReadIMACA32 : SchedReadAdvance<3, [A53WriteIMACQ32, A53WriteIMulQ32]>;
def A53ReadIMACA8D : SchedReadAdvance<3, [A53WriteIMACQ8, A53WriteIMulQ8,
                                          A53WriteIMACD8, A53WriteIMulD8]>;
def A53ReadIMACA16D
    : SchedReadAdvance<3, [A53WriteIMACQ16, A53WriteIMulQ16, A53WriteIMACD16,
                           A53WriteIMACIdx16, A53WriteIMulD16,
                           A53WriteIMulIdx16]>;
def A53ReadIMACA32D
    : SchedReadAdvance<3, [A53WriteIMACQ32, A53WriteIMulQ32, A53WriteIMACD32,
                           A53WriteIMACIdx32, A53WriteIMulD32,
                           A53WriteIMulIdx32]>;
def A53ReadIMACAL  : SchedReadAdvance<3, [A53WriteIMACL, A53WriteIMulL]>;

// Bitwise Advanced SIMD logic: 2 cycles to an early reader, 1 to a late one
// such as another logic operation (see A53ReadLate).
def A53WriteLogicD : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 2;
  let RetireOOO = 1;
}
def A53WriteLogicQ : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 2;
  let RetireOOO = 1;
}
// Scalar floating-point select, and the float-to-float register move. The
// move reads its source late: FMOV -> FMOV is 1 cycle, FMOV -> FADD 2. The
// select issues at most one per cycle, as the older instruction of a pair.
def A53WriteFSel : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 2;
  let RetireOOO = 1;  let BeginGroup = 1;
}
def A53WriteFMov : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 2;
  let RetireOOO = 1;
}
// Advanced SIMD arithmetic that runs at the same 4-cycle latency as its scalar
// counterpart: floating-point arithmetic and conversion, and the integer vector
// multiply. Q-form takes both datapath lanes.
def A53WriteVecD_4 : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 4;
  let RetireOOO = 1;
}
def A53WriteVecQ_4 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let RetireOOO = 1;
}
// The integer operations that issue at most one per cycle, as the older
// instruction of a pair:
// the by-element multiplies, the across-vector reductions and a few more,
// listed with the InstRWs.
def A53WriteVecRst_2 : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 2;
  let RetireOOO = 1;  let BeginGroup = 1;
}
def A53WriteVecRst_3 : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 3;
  let RetireOOO = 1;  let BeginGroup = 1;
}
// The accumulating operations (absolute-difference and pairwise accumulate, the
// rounding shift-accumulates) and the rounding add/subtract-narrow issue one
// every two cycles. Nothing but one more instruction issues in those two cycles
// (three micro-ops), and the 64-bit forms hold their lane for both, so that a
// Q-form waits for the third cycle.
def A53WriteAccD : SchedWriteRes<[A53UnitFPALU, A53UnitFPRestricted]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
  let NumMicroOps = 3;
  let BeginGroup = 1;
  let RetireOOO = 1;
}
def A53WriteAccQ : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
  let NumMicroOps = 3;
  let BeginGroup = 1;
  let RetireOOO = 1;
}
// Integer Advanced SIMD ALU, not the flat 6 of WriteVd. Q-form takes both
// datapath lanes. Which ops use which latency is listed with the InstRWs.
def A53WriteIVecD_2 : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 2;
  let RetireOOO = 1;
}
def A53WriteIVecQ_2 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 2;
  let RetireOOO = 1;
}
def A53WriteIVecD_3 : SchedWriteRes<[A53UnitFPALU]> {
  let Latency = 3;
  let RetireOOO = 1;
}
def A53WriteIVecQ_3 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 3;
  let RetireOOO = 1;
}

// Operand reads. The FP/ASIMD pipeline reads its source operands at one of two
// stages. FP arithmetic, multiplies, compares, shifts, permutes and most of the
// wider integer operations read them early. Plain integer add/subtract (and
// their halving and saturating forms), bitwise logic, CMTST, CLZ, PMUL and the
// register moves (FMOV, and the FP-to-GPR transfer) read them one cycle later,
// so every result reaches them one cycle sooner. The write latencies in this
// model are the latencies to an early reader; a late reader takes a cycle off
// with A53ReadLate. So a chain of a late reader runs one cycle faster than its
// write latency: ADD -> ADD is 2 cycles, ADD -> FADD is 3.
def A53ReadLate  : SchedReadAdvance<1>;
def A53ReadEarly : SchedReadAdvance<0>;
// The accumulator of the 4-cycle accumulating ops (absolute-difference and
// pairwise accumulate, rounding shift-accumulate) is added in at the end: a
// chain through the accumulator alone recurs every 2 cycles.
def A53ReadAcc2  : SchedReadAdvance<2>;

// Cryptography and polynomial multiply long. AES, SHA, PMULL and PMULL2 each
// take both FP/ASIMD datapath lanes for one cycle: they issue one per cycle
// and never alongside another FP/ASIMD op. The 64-bit PMULL/PMULL2 need
// FEAT_PMULL; the byte forms need only Advanced SIMD. They read their operands
// late (see A53ReadLate), except the two non-tied sources of SHA1C/M/P,
// SHA256H/H2 and SHA256SU1 and both sources of the byte PMULL/PMULL2, which
// are read early. Latencies to an early reader: AES, SHA1H, SHA1SU0/1 and all
// PMULL/PMULL2 3; SHA256SU0 4; SHA1C/M/P, SHA256H/H2 and SHA256SU1 6.
// AESMC/AESIMC fuse with the AESE/AESD that feeds them (FeatureFuseAES keeps
// the pair together): a chain of fused pairs recurs every 2 cycles, no more
// than AESE alone, so AESMC/AESIMC read an AESE/AESD result with no delay.
// (Any other producer reaches an AESMC/AESIMC one cycle sooner on hardware,
// which a single ReadAdvance cannot also express.)
// A fused pair also issues in a single cycle, so AESMC/AESIMC take no datapath
// lane: independent fused pairs issue one per cycle.
def A53WriteAES : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 3;
  let RetireOOO = 1;
}
def A53WriteVecQ_6 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 6;
  let RetireOOO = 1;
}
def A53WriteAESMC : SchedWriteRes<[]> {
  let Latency = 3;
  let RetireOOO = 1;
}
def A53ReadAESMC : SchedReadAdvance<3, [A53WriteAES]>;

// GPR <-> FP/SIMD transfers. FP-to-GPR (FMOV, UMOV, SMOV) reaches an integer ALU
// in 2 cycles (3 for a MAC or shifted operand), so it is modelled like the ALU
// writes: a nominal latency of 4 that the integer ReadAdvances reduce. FMOV
// reads its FP/ASIMD source late (A53ReadLate), UMOV and SMOV read it early, so
// they take one cycle more. GPR-to-FP (FMOV, INS, DUP) reaches an FP consumer in
// 2 cycles. FMOV reads the GPR late: an integer ALU result reaches it with no
// delay (A53ReadR2F). INS and DUP read it two cycles earlier (A53ReadIns). The
// transfers are RetireOOO, so that the in-order write-back check does not undo
// this forwarding.
let RetireOOO = 1 in {
def A53WriteF2R : SchedWriteRes<[A53UnitFPALU]> { let Latency = 4; }
def A53WriteR2F : SchedWriteRes<[A53UnitFPALU]> { let Latency = 2; }
}
// The addend of an FP multiply-accumulate only enters at the add stage. A
// result of the FP/ASIMD pipeline reaches it one cycle after its producer
// issues, whether the latency to an early reader is 2, 3 or 4 cycles. The
// producers that finish later take longer: 2 cycles for the accumulating
// integer operations, 4 for another multiply-accumulate or FRECPS/FRSQRTS, and
// 3 less than the latency for a divide or square root.
def A53ReadFPMA
    : SchedReadAdvance<3, [A53WriteFMAC, A53WriteFMACIdx, A53WriteFMACQ,
                           A53WriteFRecpStep, A53WriteFRecpStepQ,
                           A53WriteAccD, A53WriteAccQ,
                           A53WriteIVecD_3, A53WriteIVecQ_3, A53WriteVecRst_3,
                           A53WriteIVecD_2, A53WriteIVecQ_2, A53WriteVecRst_2,
                           A53WriteLogicD, A53WriteLogicQ, A53WriteFSel,
                           A53WriteFMov, A53WriteR2F,
                           WriteF, WriteFMul, WriteFCvt, A53WriteFMulIdx,
                           A53WriteFMulIdxQ, A53WriteVecRst_4, A53WriteVecD_4,
                           A53WriteVecQ_4, A53WriteFRecpEst, A53WriteFRecpEstQ,
                           A53WriteIMACD8, A53WriteIMACD16, A53WriteIMACD32,
                           A53WriteIMACIdx16, A53WriteIMACIdx32,
                           A53WriteIMulD8, A53WriteIMulD16, A53WriteIMulD32,
                           A53WriteIMulIdx16, A53WriteIMulIdx32, A53WriteIMACQ8,
                           A53WriteIMACQ16, A53WriteIMACQ32, A53WriteIMACL,
                           A53WriteIMulQ8, A53WriteIMulQ16, A53WriteIMulQ32,
                           A53WriteIMulL,
                           A53WriteFDivSP, A53WriteFDivDP, A53WriteFSqrtSP,
                           A53WriteFSqrtDP],
                       [1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
                        -2, -2, -2, -2, -2, -2, -2, -2]>;

// A load result reaches FMOV in one cycle, INS and DUP in three.
defvar A53R2FWrites = [WriteLD, WriteLDIdx, A53WriteLDN, A53WriteLDHiX,
                       A53WriteLDHiW, WriteImm, WriteI, WriteAdr,
                       A53WriteAdr2, A53WriteAdr3, A53WriteAdr4,
                       A53WriteAdr5, A53WriteAdr6, A53WriteAdr7,
                       A53WriteAdr8, A53WriteAdr9, A53WriteAdr10,
                       A53WriteAdr11, A53WriteISRegSh, WriteIEReg, WriteID32,
                       WriteID64, WriteIM32, A53WriteMul32, WriteIM64,
                       A53WriteF2R, WriteExtr, A53WriteIShV, A53WriteIMulX,
                       A53WriteIMulH, WriteIS];
def A53ReadR2F  : SchedReadAdvance<3, A53R2FWrites, [-1, -1, -1, -1, -1]>;
def A53ReadIns  : SchedReadAdvance<1, A53R2FWrites, [-1, -1, -1, -1, -1]>;

//===----------------------------------------------------------------------===//
// Subtarget-specific SchedRead types.

// No forwarding for these reads.
def : ReadAdvance<ReadVLD, 0>;
def : ReadAdvance<ReadExtrHi, 0>;

// Address operands are read one cycle before the ALU operands: an ALU result
// reaches an address in two cycles, a load result in three as it reaches an ALU
// operation. The result of an ALU operation with a shifted or extended
// register operand, of a narrow load, and of an FP-to-GPR transfer, takes one
// cycle more.
def A53ReadAdr : SchedReadAdvance<1, [WriteImm, WriteI, WriteAdr, A53WriteF2R,
                                      A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                                      A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                                      A53WriteAdr10, A53WriteAdr11, A53WriteAdrPreP,
                                      WriteIS, WriteExtr, A53WriteIShV,
                                      A53WriteISRegSh, WriteIEReg, A53WriteLDN,
                                      A53WriteLDHiW],
                                     [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, -1, -1, -2, -2]>;
def : SchedAlias<ReadAdrBase, A53ReadAdr>;

// Stored data is read late: no integer result delays the store that writes it
// to memory, except a multiply, by one cycle less than its latency to an ALU.
defvar A53IntWrites = [WriteImm, WriteI, WriteAdr, A53WriteISRegSh, WriteIEReg,
                       A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                       A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                       A53WriteAdr10, A53WriteAdr11, A53WriteLDHiX,
                       WriteIS, WriteExtr, WriteLD, WriteLDIdx, WriteLDHi, A53WriteLDHiW,
                       A53WriteLDN, WriteIM32, A53WriteMul32, WriteIM64, A53WriteIMulX,
                       A53WriteIMulH, WriteID32, WriteID64, A53WriteF2R,
                       A53WriteIShV];
def A53ReadSTData : SchedReadAdvance<3, A53IntWrites>;
def : SchedAlias<ReadST, A53ReadSTData>;

// ALU - Most operands in the ALU pipes are not needed for two cycles. Shiftable
//       operands are needed one cycle later if and only if they are to be
//       shifted. Otherwise, they too are needed two cycles later. This same
//       ReadAdvance applies to Extended registers as well, even though there is
//       a separate SchedPredicate for them.
def : ReadAdvance<ReadI, 2, [WriteImm,WriteI,WriteAdr,
                             A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                             A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                             A53WriteAdr10, A53WriteAdr11,
                             A53WriteISRegSh, WriteIEReg,WriteIS,
                             WriteID32,WriteID64,
                             WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                             WriteExtr, A53WriteIShV,
                             A53WriteIMulX, A53WriteIMulH]>;
def A53ReadShifted : SchedReadAdvance<1, [WriteImm,WriteI,WriteAdr,
                                          A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                                          A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                                          A53WriteAdr10, A53WriteAdr11,
                                          A53WriteISRegSh, WriteIEReg,WriteIS,
                                          WriteID32,WriteID64,
                                          WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                                          WriteExtr, A53WriteIShV,
                                          A53WriteIMulX, A53WriteIMulH,
                                          WriteLD, WriteLDIdx, A53WriteLDN,
                                          A53WriteLDHiW],
                                         [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,-1,-1,-1,-1]>;
def A53ReadNotShifted : SchedReadAdvance<2, [WriteImm,WriteI,WriteAdr,
                                             A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                                             A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                                             A53WriteAdr10, A53WriteAdr11,
                                             A53WriteISRegSh, WriteIEReg,WriteIS,
                                             WriteID32,WriteID64,
                                             WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                                             WriteExtr, A53WriteIShV,
                                             A53WriteIMulX, A53WriteIMulH]>;
def A53ReadISReg : SchedReadVariant<[
	SchedVar<RegShiftedPred, [A53ReadShifted]>,
	SchedVar<NoSchedPred, [A53ReadNotShifted]>]>;
def : SchedAlias<ReadISReg, A53ReadISReg>;

def A53ReadIEReg : SchedReadVariant<[
	SchedVar<RegExtendedPred, [A53ReadShifted]>,
	SchedVar<NoSchedPred, [A53ReadNotShifted]>]>;
def : SchedAlias<ReadIEReg, A53ReadIEReg>;

// MAC - Operands are generally needed one cycle later in the MAC pipe, and so
//       is the accumulator, except that the result of a multiply-accumulate
//       or of a MUL W reaches the accumulator of the next multiply-accumulate
//       one cycle after it issues. That forwarding only works if fewer than
//       two issue slots lie between the two (see
//       AArch64_MC::getA53MACForwardingSlots) and the producer did not get its
//       own accumulator that way; otherwise the accumulator is read three
//       cycles after the producer issued. The model has the forwarded case;
//       llvm-mca adds the other one (AArch64CustomBehaviour).
def : ReadAdvance<ReadIM, 1, [WriteImm,WriteI,WriteAdr,
                              A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                              A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                              A53WriteAdr10, A53WriteAdr11,
                              A53WriteISRegSh, WriteIEReg,WriteIS,
                              WriteID32,WriteID64,
                              WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                              WriteExtr, A53WriteIShV,
                              A53WriteIMulX, A53WriteIMulH]>;
def : ReadAdvance<ReadIMA, 1, [WriteImm,WriteI,WriteAdr,
                               A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                               A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                               A53WriteAdr10, A53WriteAdr11,
                               A53WriteISRegSh, WriteIEReg,WriteIS,
                               WriteID32,WriteID64,
                               WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                               WriteExtr, A53WriteIShV,
                               A53WriteIMulX, A53WriteIMulH],
                              [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,2]>;

// Div
def : ReadAdvance<ReadID, 1, [WriteImm,WriteI,WriteAdr,
                              A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                              A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                              A53WriteAdr10, A53WriteAdr11,
                              A53WriteISRegSh, WriteIEReg,WriteIS,
                              WriteID32,WriteID64,
                              WriteIM32,A53WriteMul32,WriteIM64,A53WriteF2R,
                              WriteExtr, A53WriteIShV,
                              A53WriteIMulX, A53WriteIMulH]>;

//===----------------------------------------------------------------------===//
// Subtarget-specific InstRWs.

//---
// Miscellaneous
//---
def : InstRW<[WriteI], (instrs COPY)>;

// Shifts by a register read their sources like an ALU operation; bitfield
// moves, EXTR and the bit reversals read theirs one cycle earlier (BFM's
// first source is the destination it inserts into).
def : InstRW<[A53WriteIShV, ReadI, ReadI], (instregex "^(LSLV|LSRV|ASRV|RORV)(W|X)r$")>;
def : InstRW<[WriteIS, A53ReadShifted], (instregex "^(UBFM|SBFM)(W|X)ri$")>;
def : InstRW<[WriteIS, A53ReadShifted, A53ReadShifted], (instregex "^BFM(W|X)ri$")>;
def : InstRW<[WriteExtr, A53ReadShifted, A53ReadShifted], (instregex "^EXTR(W|X)rri$")>;
def : InstRW<[WriteIS, A53ReadShifted], (instregex "^(REV|REV16|REV32|RBIT)(W|X)r$")>;

// The accumulator of MADD/MSUB X is read one cycle early, not two.
def A53ReadIMAX : SchedReadAdvance<1, [WriteImm, WriteI, WriteAdr, A53WriteISRegSh, WriteIEReg,
                                       A53WriteAdr2, A53WriteAdr3, A53WriteAdr4, A53WriteAdr5,
                                       A53WriteAdr6, A53WriteAdr7, A53WriteAdr8, A53WriteAdr9,
                                       A53WriteAdr10, A53WriteAdr11,
                                       WriteIS, WriteID32, WriteID64,
                                       WriteIM32, A53WriteMul32, WriteIM64, A53WriteF2R,
                                       WriteExtr, A53WriteIShV,
                                       A53WriteIMulX, A53WriteIMulH,
                                       WriteLD, WriteLDIdx, A53WriteLDN, A53WriteLDHiW],
                                      [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,-2,-2,-2,-2]>;
def : InstRW<[A53WriteIMulX, ReadIM, ReadIM, A53ReadIMAX],
      (instregex "^M(ADD|SUB)Xrrr$")>;
def : InstRW<[A53WriteIM32V, ReadIM, ReadIM, ReadIMA], (instrs MADDWrrr, MSUBWrrr)>;
def : InstRW<[A53WriteIMulH, ReadIM, ReadIM], (instregex "^[SU]MULHrr$")>;

// Integer flag setting. A dependent B.cond, CCMP/CCMN, CSEL/CSET or ADC/SBC
// reads the NZCV result in the same cycle: it can dual issue with the
// producer, and a chain of CCMPs issues two per cycle. The NZCV result is a
// second, resource-free def with no latency; the register result keeps the ALU
// latency. CCMP/CCMN only write NZCV and use an ALU.
def A53WriteNZCV : SchedWriteRes<[]> {
  let Latency = 0;
  let NumMicroOps = 0;
  let RetireOOO = 1;
}
def A53WriteCCMP : SchedWriteRes<[A53UnitALU]> {
  let Latency = 0;
  let RetireOOO = 1;
}
def : InstRW<[WriteI, A53WriteNZCV, ReadI],
      (instregex "^(ADDS|SUBS|ANDS)[WX]ri$")>;
def : InstRW<[WriteI, A53WriteNZCV, ReadI, ReadI],
      (instregex "^(ADDS|SUBS|ANDS|BICS)[WX]rr$", "^(ADCS|SBCS)[WX]r$")>;
def : InstRW<[WriteISReg, A53WriteNZCV, ReadI, ReadISReg],
      (instregex "^(ADDS|SUBS|ANDS|BICS)[WX]rs$")>;
def : InstRW<[WriteIEReg, A53WriteNZCV, ReadI, ReadIEReg],
      (instregex "^(ADDS|SUBS)[WX]rx(64)?$")>;
def : InstRW<[A53WriteCCMP, ReadI, ReadI], (instregex "^CCM[NP][WX]r$")>;
def : InstRW<[A53WriteCCMP, ReadI], (instregex "^CCM[NP][WX]i$")>;
// CSEL and its aliases (CSET, CINC, ...) read the integer NZCV result one cycle
// later. The implicit NZCV use is the third use for the MachineScheduler, which
// counts register uses, and the fourth for llvm-mca, which also counts the
// condition operand: A53ReadCSelFlags is listed at both positions.
def A53ReadCSelFlags : SchedReadAdvance<-1, [A53WriteNZCV, A53WriteCCMP]>;
// FCSEL and FCCMP read it later still, as it crosses to the FP pipeline.
def A53ReadI2FFlags : SchedReadAdvance<-2, [A53WriteNZCV, A53WriteCCMP]>;
def : InstRW<[WriteI, ReadI, ReadI, A53ReadCSelFlags, A53ReadCSelFlags],
      (instregex "^CS(EL|INC|INV|NEG)[WX]r$")>;

//---
// Integer loads and stores
//---
// Give every form its address and stored-data reads (A53ReadAdr,
// A53ReadSTData); narrow loads write A53WriteLDN.
defvar A53LdX = "(X)";
defvar A53LdN = "(W|BB|HH|SBW|SBX|SHW|SHX|SW)";
defvar A53St  = "(X|W|BB|HH)";
def : InstRW<[WriteLD, A53ReadAdr], (instregex "^LDR"#A53LdX#"ui$", "^LDUR"#A53LdX#"i$")>;
def : InstRW<[A53WriteLDN, A53ReadAdr], (instregex "^LDR"#A53LdN#"ui$", "^LDUR"#A53LdN#"i$")>;
def : InstRW<[WriteLDIdx, A53ReadAdr, A53ReadAdr], (instregex "^LDR"#A53LdX#"ro(W|X)$")>;
def : InstRW<[A53WriteLDN, A53ReadAdr, A53ReadAdr], (instregex "^LDR"#A53LdN#"ro(W|X)$")>;
def : InstRW<[A53WriteAdrPre, WriteLD, A53ReadAdr], (instregex "^LDR"#A53LdX#"pre$")>;
def : InstRW<[A53WriteAdrPre, A53WriteLDN, A53ReadAdr], (instregex "^LDR"#A53LdN#"pre$")>;
def : InstRW<[WriteAdr, WriteLD, A53ReadAdr], (instregex "^LDR"#A53LdX#"post$")>;
def : InstRW<[WriteAdr, A53WriteLDN, A53ReadAdr], (instregex "^LDR"#A53LdN#"post$")>;
def : InstRW<[WriteLD, A53WriteLDHiX, A53ReadAdr], (instregex "^LDPXi$", "^LDNPXi$")>;
def : InstRW<[A53WriteLDN, A53WriteLDHiW, A53ReadAdr], (instregex "^LDP(W|SW)i$", "^LDNPWi$")>;
def : InstRW<[A53WriteAdr3, WriteLD, A53WriteLDHiX, A53ReadAdr], (instregex "^LDPXpre$")>;
def : InstRW<[A53WriteAdrPreP, A53WriteLDN, A53WriteLDHiW, A53ReadAdr], (instregex "^LDP(W|SW)pre$")>;
def : InstRW<[A53WriteAdr3, WriteLD, A53WriteLDHiX, A53ReadAdr], (instregex "^LDPXpost$")>;
def : InstRW<[A53WriteAdr3, A53WriteLDN, A53WriteLDHiW, A53ReadAdr], (instregex "^LDP(W|SW)post$")>;
def : InstRW<[WriteST, A53ReadSTData, A53ReadAdr], (instregex "^STR"#A53St#"ui$", "^STUR"#A53St#"i$")>;
def : InstRW<[WriteSTIdx, A53ReadSTData, A53ReadAdr, A53ReadAdr], (instregex "^STR"#A53St#"ro(W|X)$")>;
def : InstRW<[A53WriteAdrPre, WriteST, A53ReadSTData, A53ReadAdr], (instregex "^STR"#A53St#"pre$")>;
def : InstRW<[WriteAdr, WriteST, A53ReadSTData, A53ReadAdr], (instregex "^STR"#A53St#"post$")>;
def : InstRW<[WriteSTP, A53ReadSTData, A53ReadSTData, A53ReadAdr], (instregex "^STP(X|W)i$", "^STNP(X|W)i$")>;
def : InstRW<[A53WriteAdrPreP, WriteSTP, A53ReadSTData, A53ReadSTData, A53ReadAdr], (instregex "^STP(X|W)pre$")>;
def : InstRW<[A53WriteAdr3, WriteSTP, A53ReadSTData, A53ReadSTData, A53ReadAdr], (instregex "^STP(X|W)post$")>;

//---
// FP/ASIMD loads and stores
//---
// Measured on a Cortex-A53 (Raspberry Pi 3):
// - A load moves 64 bits per cycle through the load/store unit, a store 128
//   bits; ST3/ST4 take one more cycle. A misaligned access can take one more
//   cycle, which is not known statically.
// - For the same cycles the operation holds one FP/ASIMD datapath lane, so it
//   pairs with a 64-bit operation but not with a Q-form. Loads that write
//   several registers at once, replicate an element or insert into a lane
//   hold both lanes.
// - A loaded register is ready to an early reader two cycles after the last
//   64-bit beat that carries it (D-form 3, Q-form 4, the second register of
//   LDP D 4 and of LDP Q 6). A register list is one operand, so it gets the
//   latency of its last register. Stores read their data late.
// - The low 64 bits of a Q register arrive with the first beat: a reader of
//   the low half only (the non-"2" widening forms) gets them one cycle
//   earlier than the whole register, see A53ReadVLo. Measured for LDR/LDUR Q,
//   LD1 of one Q register, the second register of LDP Q and LD1/LD2 of two Q
//   registers. The first register of LDP Q gets no earlier low half.
// - A pre/post-indexed base register is ready to the address of the next
//   access (A53WriteAdrN): for LDR, LDP, STR and STP one cycle after the last
//   access cycle, at most four; for the structure loads (LD1-LD4, also of one
//   lane or replicated) that take more than one cycle, two cycles after the
//   last one; for the structure stores of more than 16 bytes two cycles after
//   the last 128 bits (the extra ST3/ST4 cycle does not count), and for ST3/ST4
//   of one lane in 4 cycles. Otherwise in 2 cycles. An ALU reader gets it one
//   cycle earlier, as with the integer accesses.
// - The address is read one cycle before the data, as for the integer
//   accesses (A53ReadAdr): an ALU result reaches it in two cycles.
// - An access that takes more than one cycle, and a load that writes two
//   registers, a lane or a replicated element, starts an issue group and
//   nothing else issues until its last cycle, where one more instruction can
//   pair with it: two micro-ops per cycle but the last.
// None of these writes waits for older, longer operations (RetireOOO).
class A53VLd<int cycles, int lanes, int lat>
    : SchedWriteRes<!if(!eq(lanes, 1), [A53UnitLdSt, A53UnitFPALU],
                        [A53UnitLdSt, A53UnitFP0, A53UnitFP1])> {
  let Latency = lat;
  let ReleaseAtCycles = !listsplat(cycles, !add(lanes, 1));
  defvar alone = !not(!and(!eq(cycles, 1), !eq(lanes, 1)));
  let NumMicroOps = !if(alone, !sub(!mul(2, cycles), 1), 1);
  let BeginGroup = alone;
  let RetireOOO = 1;
}
class A53VLdHi<int lat> : SchedWriteRes<[]> {
  let Latency = lat;
  let NumMicroOps = 0;
  let RetireOOO = 1;
}
class A53VSt<int cycles> : SchedWriteRes<[A53UnitLdSt, A53UnitFPALU]> {
  let Latency = 1;
  let ReleaseAtCycles = [cycles, cycles];
  let NumMicroOps = !sub(!mul(2, cycles), 1);
  let BeginGroup = !gt(cycles, 1);
  let RetireOOO = 1;
}
def A53WriteVLd1x1L3 : A53VLd<1, 1, 3>;
def A53WriteVLd1x2L3 : A53VLd<1, 2, 3>;
def A53WriteVLd2x1L3 : A53VLd<2, 1, 3>;
def A53WriteVLd2x1L4 : A53VLd<2, 1, 4>;
def A53WriteVLd2x2L4 : A53VLd<2, 2, 4>;
def A53WriteVLd3x2L5 : A53VLd<3, 2, 5>;
def A53WriteVLd4x1L4 : A53VLd<4, 1, 4>;
def A53WriteVLd4x2L6 : A53VLd<4, 2, 6>;
def A53WriteVLd4x2L6Q : A53VLd<4, 2, 6>;
def A53WriteVLd6x2L8 : A53VLd<6, 2, 8>;
def A53WriteVLd8x2L10 : A53VLd<8, 2, 10>;
def A53WriteVLdHiL3 : A53VLdHi<3>;
def A53WriteVLdHiL4 : A53VLdHi<4>;
def A53WriteVLdHiL6 : A53VLdHi<6>;
// The reader of the low 64 bits of a Q register gets them one cycle early
// from the loads that deliver them first (see above). Only early readers have
// it: a read cannot take a different advance for different writes.
def A53ReadVLo : SchedReadAdvance<1, [A53WriteVLd2x1L4, A53WriteVLdHiL6,
                                      A53WriteVLd4x2L6Q]>;
def A53WriteVSt1 : A53VSt<1>;
def A53WriteVSt2 : A53VSt<2>;
def A53WriteVSt3 : A53VSt<3>;
def A53WriteVSt4 : A53VSt<4>;
def A53WriteVSt5 : A53VSt<5>;

def : InstRW<[A53WriteVLd1x1L3, A53ReadAdr, A53ReadAdr],
      (instregex "^LDR[BHSD](ui|roW|roX|l)$", "^LDUR[BHSD]i$",
                 "^LD1Onev(8b|4h|2s|1d)$")>;
def : InstRW<[A53WriteAdr2, A53WriteVLd1x1L3, A53ReadAdr, A53ReadAdr],
      (instregex "^LDR[BHSD](pre|post)$", "^LD1Onev(8b|4h|2s|1d)_POST$")>;
def : InstRW<[A53WriteVLd2x1L4, A53ReadAdr, A53ReadAdr],
      (instregex "^LDRQ(ui|roW|roX|l)$", "^LDURQi$",
                 "^LD1Onev(16b|8h|4s|2d)$")>;
def : InstRW<[A53WriteAdr3, A53WriteVLd2x1L4, A53ReadAdr, A53ReadAdr],
      (instregex "^LDRQ(pre|post)$")>;
def : InstRW<[A53WriteAdr4, A53WriteVLd2x1L4, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Onev(16b|8h|4s|2d)_POST$")>;
def : InstRW<[A53WriteVLd1x2L3, A53WriteVLdHiL3, A53ReadAdr, A53ReadAdr],
      (instregex "^LDN?PSi$")>;
def : InstRW<[A53WriteAdr2, A53WriteVLd1x2L3, A53WriteVLdHiL3, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LDPS(pre|post)$")>;
def : InstRW<[A53WriteVLd2x1L3, A53WriteVLdHiL4, A53ReadAdr, A53ReadAdr],
      (instregex "^LDN?PDi$")>;
def : InstRW<[A53WriteAdr3, A53WriteVLd2x1L3, A53WriteVLdHiL4, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LDPD(pre|post)$")>;
def : InstRW<[A53WriteVLd4x1L4, A53WriteVLdHiL6, A53ReadAdr, A53ReadAdr],
      (instregex "^LDN?PQi$")>;
def : InstRW<[A53WriteAdr4, A53WriteVLd4x1L4, A53WriteVLdHiL6, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LDPQ(pre|post)$")>;
def : InstRW<[A53WriteVLd2x2L4, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Twov(8b|4h|2s|1d)$", "^LD2Twov(8b|4h|2s)$", "^LD2Rv1d$",
                 "^LD2Rv2d$", "^LD3Rv2s$", "^LD3Rv4s$",
                 "^LD4Rv2s$", "^LD4Rv4s$")>;
def : InstRW<[A53WriteAdr4, A53WriteVLd2x2L4, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Twov(8b|4h|2s|1d)_POST$", "^LD2Twov(8b|4h|2s)_POST$",
                 "^LD2Rv1d_POST$", "^LD2Rv2d_POST$",
                 "^LD3Rv2s_POST$", "^LD3Rv4s_POST$",
                 "^LD4Rv2s_POST$", "^LD4Rv4s_POST$")>;
def : InstRW<[A53WriteVLd4x2L6Q, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Twov(16b|8h|4s|2d)$", "^LD2Twov(16b|8h|4s|2d)$")>;
def : InstRW<[A53WriteAdr6, A53WriteVLd4x2L6Q, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Twov(16b|8h|4s|2d)_POST$",
                 "^LD2Twov(16b|8h|4s|2d)_POST$")>;
def : InstRW<[A53WriteVLd4x2L6, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Fourv(8b|4h|2s|1d)$", "^LD4Fourv2s$",
                 "^LD4Rv1d$", "^LD4Rv2d$")>;
def : InstRW<[A53WriteAdr6, A53WriteVLd4x2L6, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Fourv(8b|4h|2s|1d)_POST$", "^LD4Fourv2s_POST$",
                 "^LD4Rv1d_POST$", "^LD4Rv2d_POST$")>;
def : InstRW<[A53WriteVLd3x2L5, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Threev(8b|4h|2s|1d)$", "^LD3Threev2s$",
                 "^LD3Rv1d$", "^LD3Rv2d$")>;
def : InstRW<[A53WriteAdr5, A53WriteVLd3x2L5, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Threev(8b|4h|2s|1d)_POST$", "^LD3Threev2s_POST$",
                 "^LD3Rv1d_POST$", "^LD3Rv2d_POST$")>;
def : InstRW<[A53WriteVLd6x2L8, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Threev(16b|8h|4s|2d)$", "^LD3Threev(4s|2d)$")>;
def : InstRW<[A53WriteAdr8, A53WriteVLd6x2L8, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Threev(16b|8h|4s|2d)_POST$",
                 "^LD3Threev(4s|2d)_POST$")>;
def : InstRW<[A53WriteVLd8x2L10, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Fourv(16b|8h|4s|2d)$", "^LD4Fourv(4s|2d)$")>;
def : InstRW<[A53WriteAdr10, A53WriteVLd8x2L10, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Fourv(16b|8h|4s|2d)_POST$",
                 "^LD4Fourv(4s|2d)_POST$")>;
def : InstRW<[A53WriteVLd1x2L3, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Rv8b$", "^LD1Rv16b$", "^LD1Rv4h$", "^LD1Rv8h$",
                 "^LD1Rv2s$", "^LD1Rv4s$", "^LD1Rv1d$", "^LD1Rv2d$",
                 "^LD2Rv8b$", "^LD2Rv16b$",
                 "^LD2Rv4h$", "^LD2Rv8h$", "^LD2Rv2s$", "^LD2Rv4s$",
                 "^LD3Rv8b$", "^LD3Rv16b$",
                 "^LD3Rv4h$", "^LD3Rv8h$", "^LD4Rv8b$",
                 "^LD4Rv16b$", "^LD4Rv4h$", "^LD4Rv8h$")>;
def : InstRW<[A53WriteAdr2, A53WriteVLd1x2L3, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1Rv8b_POST$", "^LD1Rv16b_POST$", "^LD1Rv4h_POST$",
                 "^LD1Rv8h_POST$", "^LD1Rv2s_POST$", "^LD1Rv4s_POST$",
                 "^LD1Rv1d_POST$", "^LD1Rv2d_POST$",
                 "^LD2Rv8b_POST$", "^LD2Rv16b_POST$", "^LD2Rv4h_POST$",
                 "^LD2Rv8h_POST$", "^LD2Rv2s_POST$", "^LD2Rv4s_POST$",
                 "^LD3Rv8b_POST$", "^LD3Rv16b_POST$", "^LD3Rv4h_POST$",
                 "^LD3Rv8h_POST$",
                 "^LD4Rv8b_POST$", "^LD4Rv16b_POST$", "^LD4Rv4h_POST$",
                 "^LD4Rv8h_POST$")>;
// LD3/LD4 that de-interleave byte or halfword elements take one more cycle.
def A53WriteVLd4x2L6B : A53VLd<4, 2, 6>;
def A53WriteVLd5x2L7B : A53VLd<5, 2, 7>;
def A53WriteVLd7x2L9B : A53VLd<7, 2, 9>;
def A53WriteVLd9x2L11B : A53VLd<9, 2, 11>;
def : InstRW<[A53WriteVLd4x2L6B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3Threev(8b|4h)$")>;
def : InstRW<[A53WriteAdr6, A53WriteVLd4x2L6B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3Threev(8b|4h)_POST$")>;
def : InstRW<[A53WriteVLd7x2L9B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3Threev(16b|8h)$")>;
def : InstRW<[A53WriteAdr9, A53WriteVLd7x2L9B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3Threev(16b|8h)_POST$")>;
def : InstRW<[A53WriteVLd5x2L7B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD4Fourv(8b|4h)$")>;
def : InstRW<[A53WriteAdr7, A53WriteVLd5x2L7B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD4Fourv(8b|4h)_POST$")>;
def : InstRW<[A53WriteVLd9x2L11B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD4Fourv(16b|8h)$")>;
def : InstRW<[A53WriteAdr11, A53WriteVLd9x2L11B, A53ReadAdr, A53ReadAdr],
      (instregex "^LD4Fourv(16b|8h)_POST$")>;
// Single-lane loads (LD1-LD4 to one lane). They hold both lanes for one
// cycle (LD2 of doublewords, LD3/LD4 of bytes, halfwords or words two, LD3
// and LD4 of doublewords three and four). The loaded lanes are ready three
// cycles later, four for bytes and halfwords, and for doublewords one more
// per extra register. The tied destination is read two cycles late, so a
// chain of lane loads into the same register only waits for the issue rate.
def A53ReadLaneTied : SchedReadAdvance<2>;
def A53WriteVLane1L3 : A53VLd<1, 2, 3>;
def : InstRW<[A53WriteVLane1L3, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1i32$", "^LD1i64$", "^LD2i32$")>;
def : InstRW<[A53WriteAdr2, A53WriteVLane1L3, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD1i32_POST$", "^LD1i64_POST$", "^LD2i32_POST$")>;
def A53WriteVLane1L4 : A53VLd<1, 2, 4>;
def : InstRW<[A53WriteVLane1L4, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD1i8$", "^LD1i16$", "^LD2i8$", "^LD2i16$")>;
def : InstRW<[A53WriteAdr2, A53WriteVLane1L4, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD1i8_POST$", "^LD1i16_POST$", "^LD2i8_POST$",
                 "^LD2i16_POST$")>;
def A53WriteVLane2L3 : A53VLd<2, 2, 3>;
def : InstRW<[A53WriteVLane2L3, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD2i64$", "^LD3i32$", "^LD4i32$")>;
def : InstRW<[A53WriteAdr4, A53WriteVLane2L3, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD2i64_POST$", "^LD3i32_POST$", "^LD4i32_POST$")>;
def A53WriteVLane2L4 : A53VLd<2, 2, 4>;
def : InstRW<[A53WriteVLane2L4, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3i8$", "^LD3i16$", "^LD4i8$", "^LD4i16$")>;
def : InstRW<[A53WriteAdr4, A53WriteVLane2L4, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD3i8_POST$", "^LD3i16_POST$", "^LD4i8_POST$",
                 "^LD4i16_POST$")>;
def A53WriteVLane3L4 : A53VLd<3, 2, 4>;
def : InstRW<[A53WriteVLane3L4, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD3i64$")>;
def : InstRW<[A53WriteAdr5, A53WriteVLane3L4, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD3i64_POST$")>;
def A53WriteVLane4L5 : A53VLd<4, 2, 5>;
def : InstRW<[A53WriteVLane4L5, A53ReadLaneTied, A53ReadAdr, A53ReadAdr],
      (instregex "^LD4i64$")>;
def : InstRW<[A53WriteAdr6, A53WriteVLane4L5, A53ReadLaneTied, A53ReadAdr,
              A53ReadAdr],
      (instregex "^LD4i64_POST$")>;
def : InstRW<[A53WriteVSt1, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^STR[BHSDQ](ui|roW|roX)$", "^STUR[BHSDQ]i$",
                 "^ST1Onev(8b|4h|2s|1d)$", "^ST1Onev(16b|8h|4s|2d)$",
                 "^ST1Twov(8b|4h|2s|1d)$", "^ST2Twov(8b|4h|2s)$", "^ST1i8$",
                 "^ST1i16$", "^ST1i32$", "^ST1i64$", "^ST2i8$", "^ST2i16$",
                 "^ST2i32$", "^ST2i64$")>;
def : InstRW<[A53WriteAdr2, A53WriteVSt1, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^STR[BHSDQ](pre|post)$", "^ST1Onev(8b|4h|2s|1d)_POST$",
                 "^ST1Onev(16b|8h|4s|2d)_POST$", "^ST1Twov(8b|4h|2s|1d)_POST$",
                 "^ST2Twov(8b|4h|2s)_POST$", "^ST1i8_POST$", "^ST1i16_POST$",
                 "^ST1i32_POST$", "^ST1i64_POST$", "^ST2i8_POST$",
                 "^ST2i16_POST$", "^ST2i32_POST$", "^ST2i64_POST$")>;
def : InstRW<[A53WriteVSt1, A53ReadLate, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^STN?P[SD]i$")>;
def : InstRW<[A53WriteAdr2, A53WriteVSt1, A53ReadLate, A53ReadLate, A53ReadAdr,
              A53ReadAdr],
      (instregex "^STP[SD](pre|post)$")>;
def : InstRW<[A53WriteVSt2, A53ReadLate, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^STN?PQi$")>;
def : InstRW<[A53WriteAdr3, A53WriteVSt2, A53ReadLate, A53ReadLate, A53ReadAdr,
              A53ReadAdr],
      (instregex "^STPQ(pre|post)$")>;
def : InstRW<[A53WriteVSt2, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Twov(16b|8h|4s|2d)$", "^ST1Threev(8b|4h|2s|1d)$",
                 "^ST1Fourv(8b|4h|2s|1d)$", "^ST2Twov(16b|8h|4s|2d)$",
                 "^ST3i8$", "^ST3i16$", "^ST3i32$", "^ST4i8$", "^ST4i16$",
                 "^ST4i32$")>;
def : InstRW<[A53WriteAdr4, A53WriteVSt2, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Twov(16b|8h|4s|2d)_POST$",
                 "^ST1Threev(8b|4h|2s|1d)_POST$",
                 "^ST1Fourv(8b|4h|2s|1d)_POST$",
                 "^ST2Twov(16b|8h|4s|2d)_POST$", "^ST3i8_POST$",
                 "^ST3i16_POST$", "^ST3i32_POST$", "^ST4i8_POST$",
                 "^ST4i16_POST$", "^ST4i32_POST$")>;
def : InstRW<[A53WriteVSt3, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Threev(16b|8h|4s|2d)$", "^ST3Threev(8b|4h|2s)$",
                 "^ST4Fourv(8b|4h|2s)$", "^ST3i64$", "^ST4i64$")>;
def : InstRW<[A53WriteAdr5, A53WriteVSt3, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Threev(16b|8h|4s|2d)_POST$")>;
def : InstRW<[A53WriteAdr4, A53WriteVSt3, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST3Threev(8b|4h|2s)_POST$", "^ST4Fourv(8b|4h|2s)_POST$",
                 "^ST3i64_POST$", "^ST4i64_POST$")>;
def : InstRW<[A53WriteVSt4, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Fourv(16b|8h|4s|2d)$", "^ST3Threev(16b|8h|4s|2d)$")>;
def : InstRW<[A53WriteAdr6, A53WriteVSt4, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST1Fourv(16b|8h|4s|2d)_POST$")>;
def : InstRW<[A53WriteAdr5, A53WriteVSt4, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST3Threev(16b|8h|4s|2d)_POST$")>;
def : InstRW<[A53WriteVSt5, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST4Fourv(16b|8h|4s|2d)$")>;
def : InstRW<[A53WriteAdr6, A53WriteVSt5, A53ReadLate, A53ReadAdr, A53ReadAdr],
      (instregex "^ST4Fourv(16b|8h|4s|2d)_POST$")>;

//---
// Floating Point MAC, DIV, SQRT
//---
// The scalar forms take the addend as their third source operand, so only the
// third read forwards; the ASIMD forms accumulate into the tied destination,
// which is their first source operand.
def : InstRW<[A53WriteFMAC, A53ReadFPM, A53ReadFPM, A53ReadFPMA],
      (instregex "^FN?M(ADD|SUB).*")>;
def : InstRW<[A53WriteFMAC, A53ReadFPMA], (instregex "^FML(A|S)L.*")>;
def : InstRW<[A53WriteFMAC, A53ReadFPMA],
      (instregex "^FML(A|S)(v2f32|v4f16)$")>;
def : InstRW<[A53WriteFMACIdx, A53ReadFPMA],
      (instregex "^FML(A|S)v1i(16|32|64)_indexed$",
                 "^FML(A|S)(v2i32|v4i16)_indexed$")>;
def : InstRW<[A53WriteFMulIdx],
      (instregex "^FMULX?v1i(16|32|64)_indexed$",
                 "^FMULX?(v2i32|v4i16)_indexed$")>;
def : InstRW<[A53WriteFMulIdxQ],
      (instregex "^FMULX?(v4i32|v2i64|v8i16)_indexed$")>;
def : InstRW<[A53WriteFMACQ, A53ReadFPMA],
      (instregex "^FML(A|S)(v4f32|v2f64|v8f16)$",
                 "^FML(A|S)(v4i32|v2i64|v8i16)_indexed$")>;
def : InstRW<[A53WriteFDivSP], (instrs FDIVSrr)>;
def : InstRW<[A53WriteFDivDP], (instrs FDIVDrr)>;
def : InstRW<[A53WriteFDivSP], (instregex "^FDIVv.*32$")>;
def : InstRW<[A53WriteFDivDP], (instregex "^FDIVv.*64$")>;
// Match only the genuine square root (FSQRT*), not the reciprocal-square-root
// step/estimate (FRSQRTS/FRSQRTE), which are handled below. Previously the
// ".*SQRT.*" globs charged those the full square-root latency.
def : InstRW<[A53WriteFSqrtSP], (instrs FSQRTSr)>;
def : InstRW<[A53WriteFSqrtDP], (instrs FSQRTDr)>;
def : InstRW<[A53WriteFSqrtSP], (instregex "^FSQRTv.*32$")>;
def : InstRW<[A53WriteFSqrtDP], (instregex "^FSQRTv.*64$")>;

// Reciprocal / rsqrt step and estimate.
def : InstRW<[A53WriteFRecpStep],
      (instregex "^FR(ECP|SQRT)S(32|64|v2f32)$")>;
def : InstRW<[A53WriteFRecpStepQ],
      (instregex "^FR(ECP|SQRT)S(v2f64|v4f32)$")>;
def : InstRW<[A53WriteFRecpEst],
      (instregex "^FR(ECP|SQRT)E(v1i32|v1i64|v2f32)$")>;
def : InstRW<[A53WriteFRecpEstQ],
      (instregex "^FR(ECP|SQRT)E(v2f64|v4f32)$")>;
// The reciprocal-exponent and the integer reciprocal estimates share the
// 4-cycle estimate latency.
def : InstRW<[A53WriteFRecpEst],
      (instregex "^FRECPXv1i(32|64)$", "^UR(ECP|SQRT)Ev2i32$")>;
def : InstRW<[A53WriteFRecpEstQ], (instregex "^UR(ECP|SQRT)Ev4i32$")>;

// GPR <-> FP/SIMD register transfers.
def : InstRW<[A53WriteF2R, A53ReadLate],
      (instrs FMOVSWr, FMOVDXr, FMOVDXHighr, FMOVHWr, FMOVHXr)>;
def : InstRW<[A53WriteR2F, A53ReadR2F],
      (instrs FMOVWSr, FMOVXDr, FMOVXDHighr, FMOVWHr, FMOVXHr)>;
// SMOV/UMOV of a lane in the low 64 bits read A53ReadVLo: after a load that
// delivers the low half first, that lane is ready one cycle sooner.
def A53LaneLT8 : MCSchedPredicate<CheckImmOperandLT<2, 8>>;
def A53LaneLT4 : MCSchedPredicate<CheckImmOperandLT<2, 4>>;
def A53LaneLT2 : MCSchedPredicate<CheckImmOperandLT<2, 2>>;
def A53LaneLT1 : MCSchedPredicate<CheckImmOperandLT<2, 1>>;
foreach N = [8, 4, 2, 1] in
def A53ReadMovLane#N : SchedReadVariant<[
  SchedVar<!cast<SchedPredicateBase>("A53LaneLT"#N), [A53ReadVLo]>,
  SchedVar<NoSchedPred, [A53ReadEarly]>]>;
def : InstRW<[A53WriteF2R, A53ReadVLo], (instregex "^[SU]MOVvi.*_idx0$")>;
def : InstRW<[A53WriteF2R, A53ReadMovLane8],
      (instrs UMOVvi8, SMOVvi8to32, SMOVvi8to64)>;
def : InstRW<[A53WriteF2R, A53ReadMovLane4],
      (instrs UMOVvi16, SMOVvi16to32, SMOVvi16to64)>;
def : InstRW<[A53WriteF2R, A53ReadMovLane2], (instrs UMOVvi32, SMOVvi32to64)>;
def : InstRW<[A53WriteF2R, A53ReadMovLane1], (instrs UMOVvi64)>;
def : InstRW<[A53WriteIVecD_2, A53ReadIns], (instregex "^DUPv.*gpr$")>;
// INS reads the tied vector, then the GPR. The GPR is listed twice: the
// scheduler counts the register operands only (index 1), llvm-mca also counts
// the lane number (index 2). INS of a doubleword reads the tied vector late; the
// narrower forms, which merge into a doubleword, read it early.
def : InstRW<[A53WriteIVecD_2, A53ReadLate, A53ReadIns, A53ReadIns],
      (instrs INSvi64gpr)>;
def : InstRW<[A53WriteIVecD_2, A53ReadEarly, A53ReadIns, A53ReadIns],
      (instregex "^INSvi(8|16|32)gpr$")>;

// Floating-point ASIMD arithmetic, and the integer vector multiply, run at the
// same 4-cycle latency as the scalar forms.
def : InstRW<[A53WriteVecD_4],
      (instregex "^F(ADD|SUB|ABD|MUL|MULX|MAX|MIN|MAXNM|MINNM)P?(v2f32|v4f16)$",
                 "^F(ABS|NEG)(v2f32|v4f16)$",
                 "^FRINT[AIMNPXZ](v2f32|v4f16)$",
                 "^([SU]CVTF|FCVT[AMNPZ][SU])(v1i16|v1i32|v1i64)$",
                 "^([SU]CVTF|FCVT[AMNPZ][SU])(v2f32|v4f16)$",
                 "^([SU]CVTF|FCVT[AMNPZ][SU])(v2i32|v4i16)_shift$",
                 "^FABD(16|32|64)$", "^FMULX(16|32|64)$",
                 "^(FCVTZ[SU]|[SU]CVTF)[hsd]$")>;
def : InstRW<[A53WriteIMulD8], (instrs MULv8i8)>;
def : InstRW<[A53WriteIMulD16], (instrs MULv4i16)>;
def : InstRW<[A53WriteIMulD32], (instrs MULv2i32)>;
def : InstRW<[A53WriteIMulIdx16], (instrs MULv4i16_indexed)>;
def : InstRW<[A53WriteIMulIdx32], (instrs MULv2i32_indexed)>;
def : InstRW<[A53WriteVecRst_4],
      (instregex "^F(MAX|MIN|MAXNM|MINNM)Vv(4i16|4i32|8i16)v$", "^FCVTXNv1i64$")>;
def : InstRW<[A53WriteVecQ_4],
      (instregex "^F(ADD|SUB|ABD|MUL|MULX|MAX|MIN|MAXNM|MINNM)P?(v4f32|v2f64|v8f16)$",
                 "^F(ABS|NEG)(v4f32|v2f64|v8f16)$",
                 "^FRINT[AIMNPXZ](v4f32|v2f64|v8f16)$",
                 "^([SU]CVTF|FCVT[AMNPZ][SU])(v2f64|v4f32|v8f16)$",
                 "^([SU]CVTF|FCVT[AMNPZ][SU])(v2i64|v4i32|v8i16)_shift$",
                 "^FCVT(L|N)2?v(2i32|4i16|4i32|8i16)$",
                 "^FCVTXN2?v(2f32|4f32)$")>;
def : InstRW<[A53WriteIMulQ8], (instrs MULv16i8)>;
def : InstRW<[A53WriteIMulQ16], (instrs MULv8i16, MULv8i16_indexed)>;
def : InstRW<[A53WriteIMulQ32], (instrs MULv4i32, MULv4i32_indexed)>;

// Bitwise ASIMD logic. It reads late, including the tied destination of the
// immediate ORR/BIC forms.
def : InstRW<[A53WriteLogicD, A53ReadLate, A53ReadLate],
      (instregex "^(AND|BIC|EOR|ORN|ORR|NOT)v8i8$", "^(ORR|BIC)v(2i32|4i16)$")>;
def : InstRW<[A53WriteLogicQ, A53ReadLate, A53ReadLate],
      (instregex "^(AND|BIC|EOR|ORN|ORR|NOT)v16i8$", "^(ORR|BIC)v(4i32|8i16)$")>;

// ASIMD compare, permute and insert/select: two cycles. The integer and
// floating-point compares, EXT/REV/DUP/INS and the bit-select family all
// measure 2 on the source-to-result path.
def : InstRW<[A53WriteIVecD_2],
      (instregex "^CM(EQ|GE|GT|HI|HS|LE|LT)v(1i64|2i32|4i16|8i8)(rz)?$",
                 "^(FCM(EQ|GE|GT)|FACG[ET])(v2f32|v4f16|v1i32|v1i64)(rz)?$",
                 "^FCM(EQ|GE|GT|LE|LT)(v2i32|v4i16)rz$",
                 "^FCM(LE|LT)v1i(16|32|64)rz$", "^FCM(EQ|GE|GT)v1i16rz$",
                 "^EXTv8i8$",
                 "^REV(16|32|64)v(2i32|4i16|8i8)$",
                 "^(FCM(EQ|GE|GT)|FACG[ET])(16|32|64)$",
                 "^DUPv(2i32|4i16|8i8)lane$", "^DUPi(8|16|32|64)$",
                 "^INSv.*(8|16|32|64)lane$",
                 "^(MOVI|MVNI)(D|v8b_ns|v2i32|v2s_msl|v4i16)$",
                 "^FMOVv(2f32|4f16)_ns$",
                 "^[SU](MAX|MIN)P?v(2i32|4i16|8i8)$",
                 "^(ZIP|TRN|UZP)[12]v(2i32|4i16|8i8)$")>;
def : InstRW<[A53WriteIVecQ_2],
      (instregex "^CM(EQ|GE|GT|HI|HS|LE|LT)v(2i64|4i32|8i16|16i8)(rz)?$",
                 "^(FCM(EQ|GE|GT)|FACG[ET])(v4f32|v2f64|v8f16)(rz)?$",
                 "^FCM(EQ|GE|GT|LE|LT)(v4i32|v2i64|v8i16)rz$",
                 "^EXTv16i8$",
                 "^(MOVI|MVNI)(v2d_ns|v16b_ns|v4i32|v4s_msl|v8i16)$",
                 "^FMOVv(4f32|2f64|8f16)_ns$",
                 "^[SU](MAX|MIN)P?v(4i32|8i16|16i8)$",
                 "^REV(16|32|64)v(4i32|8i16|16i8)$",
                 "^(ZIP|TRN|UZP)[12]v(2i64|4i32|8i16|16i8)$")>;
// Table lookup. TBL with N table registers holds the whole FP/ASIMD datapath
// (both lanes) for N cycles, for the 64-bit and the 128-bit form alike, and
// takes N+1 cycles from the index or a table register to the result. TBX holds
// it one cycle more and takes N+2, but reads its tied destination one cycle
// late. Measured on Cortex-A53: no FP/ASIMD instruction issues alongside.
def A53WriteTBL1 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 2;
  let ReleaseAtCycles = [1, 1];
  let RetireOOO = 1;
}
def A53WriteTBX1 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 3;
  let ReleaseAtCycles = [2, 2];
  let RetireOOO = 1;
}
def : InstRW<[A53WriteTBL1], (instregex "^TBLv(8|16)i8One$")>;
def : InstRW<[A53WriteTBX1, A53ReadLate], (instregex "^TBXv(8|16)i8One$")>;
def A53WriteTBL2 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 3;
  let ReleaseAtCycles = [2, 2];
  let RetireOOO = 1;
}
def A53WriteTBX2 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 3];
  let RetireOOO = 1;
}
def : InstRW<[A53WriteTBL2], (instregex "^TBLv(8|16)i8Two$")>;
def : InstRW<[A53WriteTBX2, A53ReadLate], (instregex "^TBXv(8|16)i8Two$")>;
def A53WriteTBL3 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 3];
  let RetireOOO = 1;
}
def A53WriteTBX3 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 5;
  let ReleaseAtCycles = [4, 4];
  let RetireOOO = 1;
}
def : InstRW<[A53WriteTBL3], (instregex "^TBLv(8|16)i8Three$")>;
def : InstRW<[A53WriteTBX3, A53ReadLate], (instregex "^TBXv(8|16)i8Three$")>;
def A53WriteTBL4 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 5;
  let ReleaseAtCycles = [4, 4];
  let RetireOOO = 1;
}
def A53WriteTBX4 : SchedWriteRes<[A53UnitFP0, A53UnitFP1]> {
  let Latency = 6;
  let ReleaseAtCycles = [5, 5];
  let RetireOOO = 1;
}
def : InstRW<[A53WriteTBL4], (instregex "^TBLv(8|16)i8Four$")>;
def : InstRW<[A53WriteTBX4, A53ReadLate], (instregex "^TBXv(8|16)i8Four$")>;
// DUP of an element into a whole Q register only takes one lane.
def : InstRW<[A53WriteVecRst_2],
      (instregex "^DUPv(16i8|8i16|4i32|2i64)lane$")>;
// Absolute-difference accumulate, pairwise accumulate and the rounding
// add/subtract-narrow take four cycles from their source operands. The
// accumulator (the tied destination, i.e. the first read) is read late, see
// A53ReadAcc2.
def : InstRW<[A53WriteAccD, A53ReadAcc2],
      (instregex "^[SU]ABAv(2i32|4i16|8i8)$",
                 "^[SU]ADALPv(2i32_v1i64|4i16_v2i32|8i8_v4i16)$")>;
def : InstRW<[A53WriteAccQ, A53ReadAcc2],
      (instregex "^[SU]ABAv(16i8|4i32|8i16)$",
                 "^[SU]ABALv(16i8_v8i16|8i16_v4i32|4i32_v2i64)$",
                 "^[SU]ADALPv(16i8_v8i16|4i32_v2i64|8i16_v4i32)$")>;
def : InstRW<[A53WriteAccQ, A53ReadAcc2, A53ReadVLo, A53ReadVLo],
      (instregex "^[SU]ABALv(8i8_v8i16|4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteAccQ], (instregex "^R(ADD|SUB)HNv")>;
def : InstRW<[A53WriteFSel, ReadDefault, ReadDefault, A53ReadI2FFlags,
              A53ReadI2FFlags], (instregex "^FCSEL[HSD]rrr$")>;
def : InstRW<[A53WriteFMov, A53ReadLate], (instregex "^FMOV[HSD]r$")>;
// Bit select reads the tied destination early and the two data operands late.
def : InstRW<[A53WriteIVecD_2, A53ReadEarly, A53ReadLate, A53ReadLate],
      (instregex "^(BIF|BIT|BSL)v8i8$")>;
def : InstRW<[A53WriteIVecQ_2, A53ReadEarly, A53ReadLate, A53ReadLate],
      (instregex "^(BIF|BIT|BSL)v16i8$")>;

// CLS takes a cycle more than the plain compares. CMTST reads its operands
// late: 4 cycles to an early reader, 3 to a late one such as another CMTST.
def : InstRW<[A53WriteIVecD_3], (instregex "^CLSv(2i32|4i16|8i8)$")>;
def : InstRW<[A53WriteIVecQ_3], (instregex "^CLSv(4i32|8i16|16i8)$")>;
def : InstRW<[A53WriteVecD_4, A53ReadLate, A53ReadLate],
      (instregex "^CMTSTv(1i64|2i32|4i16|8i8)$")>;
def : InstRW<[A53WriteVecQ_4, A53ReadLate, A53ReadLate],
      (instregex "^CMTSTv(2i64|4i32|8i16|16i8)$")>;

// ASIMD widening multiply and narrowing convert. The widening multiplies and
// multiply-accumulates, and the saturating narrows, are four cycles; the plain
// extract-narrow is two and the add/subtract-high-narrow three. The widening
// forms take both lanes. The narrows only take one, even when they read 128 bits
// or write the upper half of a Q register. The scalar SQDMULL/SQDML[AS]L,
// by-element or not, issue at most one per cycle, as the older instruction of
// a pair.
// The non-"2" forms read only the low half of their 64-bit sources, see
// A53ReadVLo; the by-element forms only for the vector source.
def : InstRW<[A53WriteIMulL, A53ReadVLo, A53ReadVLo],
      (instregex "^[SU]MULLv(8i8_v8i16|4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteVecQ_4, A53ReadVLo, A53ReadVLo],
      (instregex "^SQDMULLv(4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteIMulL, A53ReadVLo],
      (instregex "^[SU]MULLv(4i16|2i32)_indexed$")>;
def : InstRW<[A53WriteVecQ_4, A53ReadVLo],
      (instregex "^SQDMULLv(4i16|2i32)_indexed$")>;
def : InstRW<[A53WriteVecQ_4, ReadDefault, A53ReadVLo, A53ReadVLo],
      (instregex "^SQDML[AS]Lv(4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteVecQ_4, ReadDefault, A53ReadVLo],
      (instregex "^SQDML[AS]Lv(4i16|2i32)_indexed$")>;
def : InstRW<[A53WriteIMulL],
      (instregex "^[SU]MULLv(16i8_v8i16|8i16_v4i32|4i32_v2i64)$",
                 "^[SU]MULLv(8i16|4i32)_indexed$")>;
def : InstRW<[A53WriteVecQ_4],
      (instregex "^SQDMULLv(8i16_v4i32|4i32_v2i64)$",
                 "^SQDMULLv(8i16|4i32)_indexed$",
                 "^SQDML[AS]Lv(8i16_v4i32|4i32_v2i64|8i16_indexed|4i32_indexed)$")>;
def : InstRW<[A53WriteVecD_4], (instregex "^([SU]QXTN|SQXTUN)v.*$")>;
def : InstRW<[A53WriteVecRst_4],
      (instregex "^SQD(MULL|MLAL|MLSL)(i16|i32|v1i32_indexed|v1i64_indexed)$")>;
def : InstRW<[A53WriteIVecD_2], (instregex "^XTNv.*$")>;
// The widening add/subtract and absolute difference. The wide forms read their
// wide source late: a chain through it costs 2 cycles.
def : InstRW<[A53WriteIVecQ_3, A53ReadVLo, A53ReadVLo],
      (instregex "^[SU](ABDL|ADDL|SUBL)v(8i8_v8i16|4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteIVecQ_3], (instregex "^[SU](ABDL|ADDL|SUBL)v(16i8_v8i16|8i16_v4i32|4i32_v2i64)$")>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate, A53ReadVLo],
      (instregex "^[SU](ADD|SUB)Wv(8i8_v8i16|4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate, A53ReadEarly],
      (instregex "^[SU](ADD|SUB)Wv(16i8_v8i16|8i16_v4i32|4i32_v2i64)$")>;
// Integer multiply-accumulate: the accumulator is the tied destination, so it
// is the first read and the only one that forwards.
def : InstRW<[A53WriteIMACD8, A53ReadIMACA8D], (instrs MLAv8i8, MLSv8i8)>;
def : InstRW<[A53WriteIMACD16, A53ReadIMACA16D], (instrs MLAv4i16, MLSv4i16)>;
def : InstRW<[A53WriteIMACD32, A53ReadIMACA32D], (instrs MLAv2i32, MLSv2i32)>;
def : InstRW<[A53WriteIMACIdx16, A53ReadIMACA16D],
      (instrs MLAv4i16_indexed, MLSv4i16_indexed)>;
def : InstRW<[A53WriteIMACIdx32, A53ReadIMACA32D],
      (instrs MLAv2i32_indexed, MLSv2i32_indexed)>;
def : InstRW<[A53WriteIMACQ8, A53ReadIMACA8], (instrs MLAv16i8, MLSv16i8)>;
def : InstRW<[A53WriteIMACQ16, A53ReadIMACA16],
      (instrs MLAv8i16, MLSv8i16, MLAv8i16_indexed, MLSv8i16_indexed)>;
def : InstRW<[A53WriteIMACQ32, A53ReadIMACA32],
      (instrs MLAv4i32, MLSv4i32, MLAv4i32_indexed, MLSv4i32_indexed)>;
def : InstRW<[A53WriteIMACL, A53ReadIMACAL],
      (instregex "^[SU]ML[AS]Lv(16i8_v8i16|8i16_v4i32|4i32_v2i64)$",
                 "^[SU]ML[AS]Lv(8i16|4i32)_indexed$")>;
def : InstRW<[A53WriteIMACL, A53ReadIMACAL, A53ReadVLo, A53ReadVLo],
      (instregex "^[SU]ML[AS]Lv(8i8_v8i16|4i16_v4i32|2i32_v2i64)$")>;
def : InstRW<[A53WriteIMACL, A53ReadIMACAL, A53ReadVLo],
      (instregex "^[SU]ML[AS]Lv(4i16|2i32)_indexed$")>;
def : InstRW<[A53WriteIVecQ_3], (instregex "^(ADD|SUB)HNv.*$")>;

// ASIMD shifts. Plain shifts -- by immediate or by register, including the
// insert (SLI/SRI), narrowing (SHRN) and widening (SSHLL/USHLL) forms -- are
// two cycles. The rounding variants and the shift-accumulates are three, and
// the saturating shifts, the saturating narrows and the rounding
// shift-accumulates are four. The widening forms take both lanes, the narrowing
// forms only one. The insert and shift-accumulate forms
// read their tied destination late: one cycle late for SLI/SRI/[SU]SRA (a
// chain through it costs 1 and 2 cycles), two for [SU]RSRA (2 cycles).
def : InstRW<[A53WriteIVecD_2],
      (instregex "^SHL(d|v8i8_shift|v4i16_shift|v2i32_shift)$",
                 "^[SU]SHR(d|v8i8_shift|v4i16_shift|v2i32_shift)$",
                 "^[SU]SHLv(1i64|8i8|4i16|2i32)$")>;
def : InstRW<[A53WriteIVecQ_2],
      (instregex "^SHLv(16i8|8i16|4i32|2i64)_shift$",
                 "^[SU]SHRv(16i8|8i16|4i32|2i64)_shift$",
                 "^[SU]SHLv(16i8|8i16|4i32|2i64)$",
                 "^[SU]SHLLv(16i8|8i16|4i32)_shift$")>;
def : InstRW<[A53WriteIVecQ_2, A53ReadVLo],
      (instregex "^[SU]SHLLv(8i8|4i16|2i32)_shift$")>;
def : InstRW<[A53WriteIVecD_2], (instregex "^SHRNv.*_shift$")>;
def : InstRW<[A53WriteIVecD_3],
      (instregex "^[SU]RSHR(d|v8i8_shift|v4i16_shift|v2i32_shift)$",
                 "^[SU]RSHLv(1i64|8i8|4i16|2i32)$")>;
def : InstRW<[A53WriteIVecQ_3],
      (instregex "^[SU]RSHRv(16i8|8i16|4i32|2i64)_shift$",
                 "^[SU]RSHLv(16i8|8i16|4i32|2i64)$")>;
def : InstRW<[A53WriteIVecD_3], (instregex "^RSHRNv.*_shift$")>;
def : InstRW<[A53WriteVecD_4],
      (instregex "^[SU]QSHLU?(b|h|s|d)$",
                 "^[SU]QR?SHL(b|h|s|d|v1i8|v1i16|v1i32|v1i64)$",
                 "^[SU]QSHLU?(v8i8|v4i16|v2i32)_shift$",
                 "^[SU]QR?SHLv(8i8|4i16|2i32)$")>;
def : InstRW<[A53WriteVecQ_4],
      (instregex "^[SU]QSHLU?v(16i8|8i16|4i32|2i64)_shift$",
                 "^[SU]QR?SHLv(16i8|8i16|4i32|2i64)$")>;
def : InstRW<[A53WriteVecD_4],
      (instregex "^([SU]QR?SHRN|SQR?SHRUN)[bhsd]?v?.*_shift$",
                 "^([SU]QR?SHRN|SQR?SHRUN)[bhs]$")>;
def : InstRW<[A53WriteIVecD_2, A53ReadLate, A53ReadEarly],
      (instregex "^(SLI|SRI)(d|v8i8_shift|v4i16_shift|v2i32_shift)$")>;
def : InstRW<[A53WriteIVecQ_2, A53ReadLate, A53ReadEarly],
      (instregex "^(SLI|SRI)v(16i8|8i16|4i32|2i64)_shift$")>;
def : InstRW<[A53WriteIVecD_3, A53ReadLate, A53ReadEarly],
      (instregex "^[SU]SRA(d|v8i8_shift|v4i16_shift|v2i32_shift)$")>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate, A53ReadEarly],
      (instregex "^[SU]SRAv(16i8|8i16|4i32|2i64)_shift$")>;
def : InstRW<[A53WriteAccD, A53ReadAcc2, A53ReadEarly],
      (instregex "^[SU]RSRA(d|v8i8_shift|v4i16_shift|v2i32_shift)$")>;
def : InstRW<[A53WriteAccQ, A53ReadAcc2, A53ReadEarly],
      (instregex "^[SU]RSRAv(16i8|8i16|4i32|2i64)_shift$")>;

// Integer ASIMD arithmetic. Accumulate, widening
// and reduction-narrowing ops are intentionally left on the default here: their
// A53 measurements were less clear-cut than the sibling A55 model, so they are
// deferred rather than guessed. Plain add/subtract/negate, the halving forms
// and the saturating add/subtract/negate read their operands late: they are
// 3 (saturating: 4) cycles to an early reader and one cycle less to a late one.
def : InstRW<[A53WriteIVecD_3, A53ReadLate, A53ReadLate],
      (instregex "^(ADD|SUB|NEG)v(1i64|2i32|4i16|8i8)$",
                 "^[SU]R?HADDv(2i32|4i16|8i8)$", "^[SU]HSUBv(2i32|4i16|8i8)$")>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate, A53ReadLate],
      (instregex "^(ADD|SUB|NEG)v(2i64|4i32|8i16|16i8)$",
                 "^[SU]R?HADDv(8i16|4i32|16i8)$", "^[SU]HSUBv(8i16|4i32|16i8)$")>;
def : InstRW<[A53WriteIVecD_3],
      (instregex "^ABSv(1i64|2i32|4i16|8i8)$",
                 "^ADDPv(2i32|4i16|8i8)$",
                 "^[SU]ABDv(2i32|4i16|8i8)$",
                 "^[SU]ADDLPv(2i32_v1i64|4i16_v2i32|8i8_v4i16)$")>;
def : InstRW<[A53WriteVecRst_3],
      (instregex "^(ADDV|SADDLV|UADDLV)v", "^ADDPv2i64p$")>;
def : InstRW<[A53WriteVecD_4, A53ReadLate, A53ReadLate],
      (instregex "^([SU]QADD|[SU]QSUB|SQNEG)v(1i8|1i16|1i32|1i64|2i32|4i16|8i8)$",
                 "^SUQADDv(1i8|1i16|1i32|1i64|2i32|4i16|8i8)$",
                 "^USQADDv(1i16|1i32|1i64|2i32|4i16)$")>;
def : InstRW<[A53WriteVecRst_4, A53ReadLate, A53ReadLate],
      (instregex "^USQADDv(1i8|8i8)$")>;
def : InstRW<[A53WriteIVecQ_3],
      (instregex "^ABSv(2i64|4i32|8i16|16i8)$",
                 "^ADDPv(16i8|2i64|4i32|8i16)$",
                 "^[SU]ABDv(16i8|4i32|8i16)$",
                 "^[SU]ADDLPv(16i8_v8i16|4i32_v2i64|8i16_v4i32)$")>;
def : InstRW<[A53WriteVecQ_4, A53ReadLate, A53ReadLate],
      (instregex "^([SU]QADD|[SU]QSUB|SQNEG|SUQADD|USQADD)v(16i8|2i64|4i32|8i16)$")>;

// The operations that were still inheriting the flat 6-cycle WriteVd/WriteVq.
// CNT/RBIT and the widening shift are two cycles; CLZ (3) and the polynomial
// multiply (4) read their operands late. The saturating multiply-high, the
// saturating absolute, the integer min/max reductions and the scalar
// floating-point pairwise reductions are four.
def : InstRW<[A53WriteIVecD_2],
      (instregex "^(CNT|RBIT)v8i8$")>;
def : InstRW<[A53WriteIVecQ_2],
      (instregex "^(CNT|RBIT)v16i8$", "^SHLLv(16i8|8i16|4i32)$")>;
def : InstRW<[A53WriteIVecQ_2, A53ReadVLo],
      (instregex "^SHLLv(8i8|4i16|2i32)$")>;
def : InstRW<[A53WriteIVecD_3, A53ReadLate],
      (instregex "^CLZv(2i32|4i16|8i8)$")>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate],
      (instregex "^CLZv(4i32|8i16|16i8)$")>;
def : InstRW<[A53WriteVecD_4, A53ReadLate, A53ReadLate], (instrs PMULv8i8)>;
def : InstRW<[A53WriteVecQ_4, A53ReadLate, A53ReadLate], (instrs PMULv16i8)>;
def : InstRW<[A53WriteVecD_4],
      (instregex "^SQR?DMULH(v1i16|v1i32)$",
                 "^SQR?DMULHv(2i32|4i16)$",
                 "^SQABSv(1i8|1i16|1i32|1i64|2i32|4i16|8i8)$",
                 "^FADDPv2i(16|32|64)p$")>;
def : InstRW<[A53WriteVecRst_4],
      (instregex "^SQR?DMULHv(2i32|4i16|1i16|1i32)_indexed$",
                 "^[SU](MAX|MIN)Vv(4i16v|8i8v|16i8v|4i32v|8i16v)$",
                 "^F(MAX|MIN|MAXNM|MINNM)Pv2i(16|32|64)p$")>;
def : InstRW<[A53WriteVecQ_4],
      (instregex "^SQR?DMULHv(4i32|8i16)(_indexed)?$",
                 "^SQABSv(16i8|2i64|4i32|8i16)$")>;

// Cryptography and polynomial multiply long.
def : InstRW<[A53WriteAES, A53ReadLate, A53ReadLate], (instrs AESErr, AESDrr)>;
def : InstRW<[A53WriteAESMC, A53ReadAESMC],
      (instrs AESMCrr, AESIMCrr, AESMCrrTied, AESIMCrrTied)>;
def : InstRW<[A53WriteIVecQ_3, A53ReadLate, A53ReadLate, A53ReadLate],
      (instrs SHA1Hrr, SHA1SU0rrr, SHA1SU1rr, PMULLv1i64, PMULLv2i64)>;
def : InstRW<[A53WriteVecQ_4, A53ReadLate, A53ReadLate, A53ReadLate],
      (instrs SHA256SU0rr)>;
def : InstRW<[A53WriteIVecQ_3, A53ReadEarly, A53ReadEarly],
      (instrs PMULLv8i8, PMULLv16i8)>;
def : InstRW<[A53WriteVecQ_6, A53ReadLate, A53ReadEarly, A53ReadEarly],
      (instrs SHA1Crrr, SHA1Mrrr, SHA1Prrr, SHA256Hrrr, SHA256H2rrr,
              SHA256SU1rrr)>;

// FP compares and conditional compares (see WriteFCmp).
def : InstRW<[WriteFCmp],
      (instregex "^FCMPE?[HSD]rr$")>;
// FCCMP reads an integer NZCV result later (A53ReadI2FFlags). Its implicit
// NZCV use is the third use for the MachineScheduler and the fifth for
// llvm-mca (which also counts the nzcv and cond operands).
def : InstRW<[WriteFCmp, ReadDefault, ReadDefault, A53ReadI2FFlags,
              A53ReadI2FFlags, A53ReadI2FFlags],
      (instregex "^FCCMPE?[HSD]rr$")>;
def : InstRW<[WriteFCmp], (instregex "^FCMPE?[HSD]ri$")>;

}
