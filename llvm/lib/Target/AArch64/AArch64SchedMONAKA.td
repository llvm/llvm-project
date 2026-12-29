//=- AArch64SchedMONAKA.td - FUJITSU-MONAKA Scheduling Defs -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the scheduling model for the FUJITSU-MONAKA processors.
//
//===----------------------------------------------------------------------===//

def MONAKAModel : SchedMachineModel {
  let IssueWidth            =   5; // Peak issue rate from reservation stations.
  let MicroOpBufferSize     = 240; // Number of CSE entries.
  let LoadLatency           =   4; // Optimistic integer load latency.
  let MispredictPenalty     =  12; // Estimated branch misprediction penalty.
  let LoopMicroOpBufferSize =  32; // Heuristic for partial loop unrolling.
  let PostRAScheduler       =   1;
  let CompleteModel         =   1;

  list<Predicate> UnsupportedFeatures = !listconcat(SMEUnsupported.F, [
      // Scheduling information for MOPS is intentionally omitted.
      HasMOPS,

      // Extensions not enabled for MONAKA.
      HasBRBE, HasCMPBR, HasCPA, HasCSSC, HasD128, HasF16F32MM,
      HasF16MM, HasF8F16MM, HasF8F32MM, HasGCS, HasITE,
      HasLSCP, HasLSE128, HasLSFE, HasLSUI, HasMatMulFP32,
      HasMatMulFP64, HasMTE, HasPAuthLR, HasRCPC3,
      HasS1POE2, HasSME2p3, HasSME_LUTv2, HasSVE2p1, HasSVE2p1_or_SME,
      HasSVE2p2, HasSVE2p3, HasSVEB16B16, HasSVEBFSCALE, HasSVE_F16F32MM,
      HasTEV, HasTHE]);

  let FullInstRWOverlapCheck = 1;

  // Keep explicit instruction mappings even when they match default costs.
  let WarnRedundantInstRW = 0;
}

let SchedModel = MONAKAModel in {

// EAG: address generation. EX: integer execution.
// FL: floating-point and vector execution. PRX: SVE predicate operations.
// SE: integer division. STE and STF: integer and FP/vector store data.
def MONAKAUnitEAGA : ProcResource<1>;
def MONAKAUnitEAGB : ProcResource<1>;
def MONAKAUnitEAGC : ProcResource<1>;
def MONAKAUnitEXA : ProcResource<1>;
def MONAKAUnitEXB : ProcResource<1>;
def MONAKAUnitEXC : ProcResource<1>;
def MONAKAUnitEXD : ProcResource<1>;
def MONAKAUnitFLA : ProcResource<1>;
def MONAKAUnitFLB : ProcResource<1>;
def MONAKAUnitPRX : ProcResource<1>;
def MONAKAUnitSE : ProcResource<1>;
def MONAKAUnitSTEA : ProcResource<1>;
def MONAKAUnitSTEB : ProcResource<1>;
def MONAKAUnitSTF : ProcResource<1>;

def MONAKAUnitEXAB : ProcResGroup<[MONAKAUnitEXA, MONAKAUnitEXB]>;
def MONAKAUnitEXCD : ProcResGroup<[MONAKAUnitEXC, MONAKAUnitEXD]>;
def MONAKAUnitEX : ProcResGroup<[MONAKAUnitEXA, MONAKAUnitEXB,
                                 MONAKAUnitEXC, MONAKAUnitEXD]>;
def MONAKAUnitEAG : ProcResGroup<[MONAKAUnitEAGA, MONAKAUnitEAGB,
                                  MONAKAUnitEAGC]>;
def MONAKAUnitEAGAB : ProcResGroup<[MONAKAUnitEAGA, MONAKAUnitEAGB]>;
def MONAKAUnitFL : ProcResGroup<[MONAKAUnitFLA, MONAKAUnitFLB]>;
def MONAKAUnitSTE : ProcResGroup<[MONAKAUnitSTEA, MONAKAUnitSTEB]>;

// No default estimate for atomic memory operations.
def : WriteRes<WriteAtomic, []>  { let Unsupported = 1; }

def : WriteRes<WriteSys, []>     { let Latency = 1; }
def : WriteRes<WriteBarrier, []> { let Latency = 1; }
def : WriteRes<WriteHint, []>    { let Latency = 1; }

def : ReadAdvance<ReadI,       0>;
def : ReadAdvance<ReadISReg,   0>;
def : ReadAdvance<ReadIEReg,   0>;
def : ReadAdvance<ReadIM,      0>;
def : ReadAdvance<ReadIMA,     0>;
def : ReadAdvance<ReadID,      0>;
def : ReadAdvance<ReadExtrHi,  0>;
def : ReadAdvance<ReadAdrBase, 0>;
def : ReadAdvance<ReadST,      0>;
def : ReadAdvance<ReadVLD,     0>;

// Operation blocking resources
// A blocking operation reserves a separate resource for its blocking period.
// Other blocking operations on the same pipeline must wait, but ordinary
// operations can still use the pipeline.
def MONAKAUnitFLABlock : ProcResource<1>;
def MONAKAUnitFLBBlock : ProcResource<1>;
def MONAKAUnitSEBlock : ProcResource<1>;
def MONAKAUnitFLBlock : ProcResGroup<[MONAKAUnitFLABlock, MONAKAUnitFLBBlock]>;

// Write names encode latency (5c = five cycles, Xc = no result latency)
// and resource usage (FL2 = two uses of FL). The _uN suffix gives the
// micro-op count when it differs from the number of pipeline uses.
// _blk denotes blocking for the full latency; _blkN blocks for N cycles.
def MONAKAWrite_10c_EXAB_FL_FLA_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 10;
  let NumMicroOps = 2;
}

def MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2 : SchedWriteRes<[
    MONAKAUnitEXA, MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitPRX]> {
  let Latency = 10;
  let NumMicroOps = 2;
}

def MONAKAWrite_10c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 10;
  let NumMicroOps = 2;
}

def MONAKAWrite_10c_FL2_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 10;
  let NumMicroOps = 3;
}

def MONAKAWrite_10c_FL3 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 10;
  let NumMicroOps = 3;
}

def MONAKAWrite_10c_FLA2 : SchedWriteRes<[MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 10;
  let NumMicroOps = 2;
}

def MONAKAWrite_10c_FLA3 : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 10;
  let NumMicroOps = 3;
}

def MONAKAWrite_11c_EAGAB_EX_FL2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 11;
  let NumMicroOps = 4;
}

def MONAKAWrite_11c_EAGAB_FL2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 11;
  let NumMicroOps = 3;
}

def MONAKAWrite_11c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 11;
  let NumMicroOps = 2;
}

def MONAKAWrite_11c_FL2_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 11;
  let NumMicroOps = 3;
}

def MONAKAWrite_11c_FL3 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 11;
  let NumMicroOps = 3;
}

def MONAKAWrite_11c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 11;
  let ReleaseAtCycles = [1, 11];
}

def MONAKAWrite_12c_EXAB2_FL2_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 12;
  let NumMicroOps = 2;
}

def MONAKAWrite_12c_FL4 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 12;
  let NumMicroOps = 4;
}

def MONAKAWrite_13c_EXAB2_FL2_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 13;
  let NumMicroOps = 2;
}

def MONAKAWrite_13c_FL3_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 13;
  let NumMicroOps = 4;
}

def MONAKAWrite_13c_FLA_PRX_blk8_u1 : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitPRX, MONAKAUnitFLABlock]> {
  let Latency = 13;
  let ReleaseAtCycles = [1, 1, 8];
}

def MONAKAWrite_13c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 13;
  let ReleaseAtCycles = [1, 13];
}

def MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTF]> {
  let Latency = 14;
}

def MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 14;
}

def MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGC, MONAKAUnitSTEA,
    MONAKAUnitSTF]> {
  let Latency = 14;
}

def MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 14;
}

def MONAKAWrite_14c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 14;
  let NumMicroOps = 2;
}

def MONAKAWrite_14c_FL4 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 14;
  let NumMicroOps = 4;
}

def MONAKAWrite_15c_EAGAB2_EXA_FL2_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEXA, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 6;
}

def MONAKAWrite_15c_EAGAB2_EXA_FL2_FLA2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEXA, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 7;
}

def MONAKAWrite_15c_EAGAB2_FL2_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 5;
}

def MONAKAWrite_15c_EAGAB2_FL2_FLA2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 6;
}

def MONAKAWrite_15c_EAGAB_EXA_FL2_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXA, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 5;
}

def MONAKAWrite_15c_EAGAB_EXA_FL2_FLA2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXA, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA,
    MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 6;
}

def MONAKAWrite_15c_EAGAB_EX_FL_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 4;
}

def MONAKAWrite_15c_EAGAB_FL2_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 4;
}

def MONAKAWrite_15c_EAGAB_FL2_FLA2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA,
    MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 5;
}

def MONAKAWrite_15c_EAGAB_FL_FLA : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 3;
}

def MONAKAWrite_15c_FLA4 : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 15;
  let NumMicroOps = 4;
}

def MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTF]> {
  let Latency = 16;
}

def MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 16;
}

def MONAKAWrite_16c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 16;
  let ReleaseAtCycles = [1, 16];
}

def MONAKAWrite_16c_SE_blk : SchedWriteRes<[MONAKAUnitSE, MONAKAUnitSEBlock]> {
  let Latency = 16;
  let ReleaseAtCycles = [1, 16];
}

def MONAKAWrite_17c_FL4_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 17;
  let NumMicroOps = 5;
}

def MONAKAWrite_17c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 17;
  let ReleaseAtCycles = [1, 17];
}

def MONAKAWrite_18c_FL4_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 18;
  let NumMicroOps = 5;
}

def MONAKAWrite_18c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 18;
  let ReleaseAtCycles = [1, 18];
}

def MONAKAWrite_19c_FL3_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 19;
  let NumMicroOps = 4;
}

def MONAKAWrite_1c_EAG2_EX_STF2_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 1;
  let NumMicroOps = 3;
}

def MONAKAWrite_1c_EAG3_EX_STF3_u4 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTF,
    MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 1;
  let NumMicroOps = 4;
}

def MONAKAWrite_1c_EAG4_EX_STF4_u5 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEX,
    MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 1;
  let NumMicroOps = 5;
}

def MONAKAWrite_1c_EAGAB_EXCD : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXCD]> {
  let Latency = 1;
  let NumMicroOps = 2;
}

def MONAKAWrite_1c_EAG_EX_STEA_STEB_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTEA, MONAKAUnitSTEB]> {
  let Latency = 1;
  let NumMicroOps = 3;
}

def MONAKAWrite_1c_EAG_EX_STE_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTE]> {
  let Latency = 1;
  let NumMicroOps = 2;
}

def MONAKAWrite_1c_EAG_EX_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTF]> {
  let Latency = 1;
}

def MONAKAWrite_1c_EAG_EX_STF_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitSTF]> {
  let Latency = 1;
  let NumMicroOps = 2;
}

def MONAKAWrite_1c_EX : SchedWriteRes<[MONAKAUnitEX]> {
  let Latency = 1;
}

def MONAKAWrite_1c_EXCD : SchedWriteRes<[MONAKAUnitEXCD]> {
  let Latency = 1;
}

def MONAKAWrite_1c_PRX : SchedWriteRes<[MONAKAUnitPRX]> {
  let Latency = 1;
}

def MONAKAWrite_20c_FL5_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA]> {
  let Latency = 20;
  let NumMicroOps = 6;
}

def MONAKAWrite_20c_SE_blk : SchedWriteRes<[MONAKAUnitSE, MONAKAUnitSEBlock]> {
  let Latency = 20;
  let ReleaseAtCycles = [1, 20];
}

def MONAKAWrite_22c_FL4_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 22;
  let NumMicroOps = 5;
}

def MONAKAWrite_22c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 22;
  let ReleaseAtCycles = [1, 22];
}

def MONAKAWrite_23c_FL6_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 23;
  let NumMicroOps = 7;
}

def MONAKAWrite_24c_EAGAB2_FLA2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 24;
  let NumMicroOps = 4;
}

def MONAKAWrite_24c_FL5_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA]> {
  let Latency = 24;
  let NumMicroOps = 6;
}

def MONAKAWrite_24c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 24;
  let ReleaseAtCycles = [1, 24];
}

def MONAKAWrite_26c_EAGAB3_FL3_FLA3 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 26;
  let NumMicroOps = 9;
}

def MONAKAWrite_26c_EAGAB4_FL4_FLA4 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA,
    MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 26;
  let NumMicroOps = 12;
}

def MONAKAWrite_26c_FL4_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 26;
  let NumMicroOps = 5;
}

def MONAKAWrite_28c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 28;
  let ReleaseAtCycles = [1, 28];
}

def MONAKAWrite_29c_FL6_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 29;
  let NumMicroOps = 7;
}

def MONAKAWrite_2c_EAG_EX_FL_STF_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitSTF]> {
  let Latency = 2;
  let NumMicroOps = 3;
}

def MONAKAWrite_2c_EAG_FL_STF_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitSTF]> {
  let Latency = 2;
  let NumMicroOps = 2;
}

def MONAKAWrite_2c_EX : SchedWriteRes<[MONAKAUnitEX]> {
  let Latency = 2;
}

def MONAKAWrite_2c_EXAB : SchedWriteRes<[MONAKAUnitEXAB]> {
  let Latency = 2;
}

def MONAKAWrite_2c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 2;
}

def MONAKAWrite_32c_FL5_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA]> {
  let Latency = 32;
  let NumMicroOps = 6;
}

def MONAKAWrite_32c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 32;
  let ReleaseAtCycles = [1, 32];
}

def MONAKAWrite_36c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 36;
  let ReleaseAtCycles = [1, 36];
}

def MONAKAWrite_38c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 38;
  let ReleaseAtCycles = [1, 38];
}

def MONAKAWrite_3c_EXAB : SchedWriteRes<[MONAKAUnitEXAB]> {
  let Latency = 3;
}

def MONAKAWrite_3c_EXAB_FL_u1 : SchedWriteRes<[MONAKAUnitEXAB, MONAKAUnitFL]> {
  let Latency = 3;
}

def MONAKAWrite_3c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 3;
}

def MONAKAWrite_3c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 3;
}

def MONAKAWrite_3c_PRX : SchedWriteRes<[MONAKAUnitPRX]> {
  let Latency = 3;
}

def MONAKAWrite_40c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 40;
  let ReleaseAtCycles = [1, 40];
}

def MONAKAWrite_46c_FL8_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 46;
  let NumMicroOps = 9;
}

def MONAKAWrite_48c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 48;
  let ReleaseAtCycles = [1, 48];
}

def MONAKAWrite_4c_EAGAB : SchedWriteRes<[MONAKAUnitEAGAB]> {
  let Latency = 4;
}

def MONAKAWrite_4c_EAGAB_EX : SchedWriteRes<[MONAKAUnitEAGAB, MONAKAUnitEX]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_EAGAB_EXCD : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXCD]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_EAGAB_EXCD_u1 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXCD]> {
  let Latency = 4;
}

def MONAKAWrite_4c_EAGAB_EX_EXCD_u2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitEXCD]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_EX2 : SchedWriteRes<[MONAKAUnitEX, MONAKAUnitEX]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_EXAB_FL_u1 : SchedWriteRes<[MONAKAUnitEXAB, MONAKAUnitFL]> {
  let Latency = 4;
}

def MONAKAWrite_4c_EX_EXAB : SchedWriteRes<[MONAKAUnitEX, MONAKAUnitEXAB]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 4;
}

def MONAKAWrite_4c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 4;
  let NumMicroOps = 2;
}

def MONAKAWrite_4c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 4;
}

def MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF2_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STEA2_STF4_u2 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGA,
    MONAKAUnitEAGB, MONAKAUnitEAGB, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTEA,
    MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 5;
  let NumMicroOps = 2;
}

def MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STF4_u2 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGA,
    MONAKAUnitEAGB, MONAKAUnitEAGB, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitEAGC, MONAKAUnitSTF, MONAKAUnitSTF,
    MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 5;
  let NumMicroOps = 2;
}

def MONAKAWrite_5c_EAGAB_EXCD : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEXCD]> {
  let Latency = 5;
  let NumMicroOps = 2;
}

def MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF2_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGC, MONAKAUnitSTEA,
    MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGC, MONAKAUnitSTEA,
    MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EAGA_EAGB_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EXAB_FL2_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 5;
  let NumMicroOps = 2;
}

def MONAKAWrite_5c_EXA_PRX_u1 : SchedWriteRes<[MONAKAUnitEXA, MONAKAUnitPRX]> {
  let Latency = 5;
}

def MONAKAWrite_5c_EX_EXA_PRX_u2 : SchedWriteRes<[
    MONAKAUnitEX, MONAKAUnitEXA, MONAKAUnitPRX]> {
  let Latency = 5;
  let NumMicroOps = 2;
}

def MONAKAWrite_5c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 5;
}

def MONAKAWrite_5c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 5;
}

def MONAKAWrite_5c_FL_blk : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFLBlock]> {
  let Latency = 5;
  let ReleaseAtCycles = [1, 5];
}

def MONAKAWrite_68c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 68;
  let ReleaseAtCycles = [1, 68];
}

def MONAKAWrite_6c_EAG2_FLA2_STF2_u4 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF,
    MONAKAUnitSTF]> {
  let Latency = 6;
  let NumMicroOps = 4;
}

def MONAKAWrite_6c_EAGA : SchedWriteRes<[MONAKAUnitEAGA]> {
  let Latency = 6;
}

def MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STEA_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTEA, MONAKAUnitSTF]> {
  let Latency = 6;
}

def MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGA, MONAKAUnitEAGA, MONAKAUnitEAGB, MONAKAUnitEAGB,
    MONAKAUnitEAGC, MONAKAUnitSTF]> {
  let Latency = 6;
}

def MONAKAWrite_6c_EAGAB : SchedWriteRes<[MONAKAUnitEAGAB]> {
  let Latency = 6;
}

def MONAKAWrite_6c_EAGAB2 : SchedWriteRes<[MONAKAUnitEAGAB, MONAKAUnitEAGAB]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_EAGAB2_EX : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEX]> {
  let Latency = 6;
  let NumMicroOps = 3;
}

def MONAKAWrite_6c_EAGAB3 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB]> {
  let Latency = 6;
  let NumMicroOps = 3;
}

def MONAKAWrite_6c_EAGAB3_EX : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEX]> {
  let Latency = 6;
  let NumMicroOps = 4;
}

def MONAKAWrite_6c_EAGAB4 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB]> {
  let Latency = 6;
  let NumMicroOps = 4;
}

def MONAKAWrite_6c_EAGAB4_EX : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB,
    MONAKAUnitEX]> {
  let Latency = 6;
  let NumMicroOps = 5;
}

def MONAKAWrite_6c_EAGAB_EX : SchedWriteRes<[MONAKAUnitEAGAB, MONAKAUnitEX]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_EAGAB_EX_FL : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitFL]> {
  let Latency = 6;
  let NumMicroOps = 3;
}

def MONAKAWrite_6c_EAGAB_FL : SchedWriteRes<[MONAKAUnitEAGAB, MONAKAUnitFL]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_EAG_EX_FLA_STF_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFLA, MONAKAUnitSTF]> {
  let Latency = 6;
  let NumMicroOps = 3;
}

def MONAKAWrite_6c_EAG_FLA_STF_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitFLA, MONAKAUnitSTF]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_EXAB_FL2_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_EX_EXA_PRX_u2 : SchedWriteRes<[
    MONAKAUnitEX, MONAKAUnitEXA, MONAKAUnitPRX]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 6;
}

def MONAKAWrite_6c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 6;
  let NumMicroOps = 2;
}

def MONAKAWrite_6c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 6;
}

def MONAKAWrite_7c_EXAB : SchedWriteRes<[MONAKAUnitEXAB]> {
  let Latency = 7;
}

def MONAKAWrite_7c_EXAB_FL_u1 : SchedWriteRes<[MONAKAUnitEXAB, MONAKAUnitFL]> {
  let Latency = 7;
}

def MONAKAWrite_7c_FL : SchedWriteRes<[MONAKAUnitFL]> {
  let Latency = 7;
}

def MONAKAWrite_7c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 7;
  let NumMicroOps = 2;
}

def MONAKAWrite_7c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 7;
}

def MONAKAWrite_8c_EAG2_EX_FL2_FLA2_STF2_u7 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 7;
}

def MONAKAWrite_8c_EAG2_EX_FL4_FLA2_STF2_u9 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF,
    MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 9;
}

def MONAKAWrite_8c_EAG2_FL2_FLA2_STF2_u6 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA,
    MONAKAUnitFLA, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 6;
}

def MONAKAWrite_8c_EAG2_FL4_FLA2_STF2_u8 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 8;
}

def MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF,
    MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 9;
}

def MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA,
    MONAKAUnitFLA, MONAKAUnitFLA, MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF,
    MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 12;
}

def MONAKAWrite_8c_EAGAB2_EX_FL2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitFL,
    MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 5;
}

def MONAKAWrite_8c_EAGAB2_FL2 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 4;
}

def MONAKAWrite_8c_EAGAB3_EX_FL3 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEX,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 7;
}

def MONAKAWrite_8c_EAGAB3_FL3 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 6;
}

def MONAKAWrite_8c_EAGAB4_EX_FL4 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB,
    MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 9;
}

def MONAKAWrite_8c_EAGAB4_FL4 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB, MONAKAUnitEAGAB,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 8;
}

def MONAKAWrite_8c_EAGAB_EX_FL : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitEX, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 3;
}

def MONAKAWrite_8c_EAGAB_FL : SchedWriteRes<[MONAKAUnitEAGAB, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 2;
}

def MONAKAWrite_8c_EAG_EX_FL2_FLA_STF_u5 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA,
    MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 5;
}

def MONAKAWrite_8c_EAG_EX_FL_FLA_STF_u4 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEX, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 4;
}

def MONAKAWrite_8c_EAG_FL2_FLA_STF_u4 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 4;
}

def MONAKAWrite_8c_EAG_FL_FLA_STF_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitSTF]> {
  let Latency = 8;
  let NumMicroOps = 3;
}

def MONAKAWrite_8c_EXAB_EXCD : SchedWriteRes<[MONAKAUnitEXAB, MONAKAUnitEXCD]> {
  let Latency = 8;
  let NumMicroOps = 2;
}

def MONAKAWrite_8c_EXAB_FL2_u2 : SchedWriteRes<[
    MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 2;
}

def MONAKAWrite_8c_EXAB_FL_u1 : SchedWriteRes<[MONAKAUnitEXAB, MONAKAUnitFL]> {
  let Latency = 8;
}

def MONAKAWrite_8c_EXA_FLA_u1 : SchedWriteRes<[MONAKAUnitEXA, MONAKAUnitFLA]> {
  let Latency = 8;
}

def MONAKAWrite_8c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 8;
  let NumMicroOps = 2;
}

def MONAKAWrite_8c_FLA : SchedWriteRes<[MONAKAUnitFLA]> {
  let Latency = 8;
}

def MONAKAWrite_8c_FLA_PRX_u1 : SchedWriteRes<[MONAKAUnitFLA, MONAKAUnitPRX]> {
  let Latency = 8;
}

def MONAKAWrite_8c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 8;
  let ReleaseAtCycles = [1, 8];
}

def MONAKAWrite_8c_FL_FLA : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 8;
  let NumMicroOps = 2;
}

def MONAKAWrite_8c_FL_FLA2 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFLA, MONAKAUnitFLA]> {
  let Latency = 8;
  let NumMicroOps = 3;
}

def MONAKAWrite_94c_FL16_FLA : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL,
    MONAKAUnitFL, MONAKAUnitFLA]> {
  let Latency = 94;
  let NumMicroOps = 17;
}

def MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2 : SchedWriteRes<[
    MONAKAUnitEXA, MONAKAUnitEXAB, MONAKAUnitFL, MONAKAUnitPRX]> {
  let Latency = 9;
  let NumMicroOps = 2;
}

def MONAKAWrite_9c_EXA_PRX_u1 : SchedWriteRes<[MONAKAUnitEXA, MONAKAUnitPRX]> {
  let Latency = 9;
}

def MONAKAWrite_9c_FL2 : SchedWriteRes<[MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 9;
  let NumMicroOps = 2;
}

def MONAKAWrite_9c_FL3 : SchedWriteRes<[
    MONAKAUnitFL, MONAKAUnitFL, MONAKAUnitFL]> {
  let Latency = 9;
  let NumMicroOps = 3;
}

def MONAKAWrite_9c_FLA_blk : SchedWriteRes<[
    MONAKAUnitFLA, MONAKAUnitFLABlock]> {
  let Latency = 9;
  let ReleaseAtCycles = [1, 9];
}

def MONAKAWrite_Xc_EAG : SchedWriteRes<[MONAKAUnitEAG]> {
  let Latency = 1;  // No result latency (NA).
}

def MONAKAWrite_Xc_EAG2_STF2_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 1;  // No result latency (NA).
  let NumMicroOps = 2;
}

def MONAKAWrite_Xc_EAG3_STF3_u3 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitSTF, MONAKAUnitSTF,
    MONAKAUnitSTF]> {
  let Latency = 1;  // No result latency (NA).
  let NumMicroOps = 3;
}

def MONAKAWrite_Xc_EAG4_STF4_u4 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitEAG, MONAKAUnitSTF,
    MONAKAUnitSTF, MONAKAUnitSTF, MONAKAUnitSTF]> {
  let Latency = 1;  // No result latency (NA).
  let NumMicroOps = 4;
}

def MONAKAWrite_Xc_EAGAB : SchedWriteRes<[MONAKAUnitEAGAB]> {
  let Latency = 1;  // No result latency (NA).
}

def MONAKAWrite_Xc_EAGAB_STF_u1 : SchedWriteRes<[
    MONAKAUnitEAGAB, MONAKAUnitSTF]> {
  let Latency = 1;  // No result latency (NA).
}

def MONAKAWrite_Xc_EAG_STEA_STEB_u2 : SchedWriteRes<[
    MONAKAUnitEAG, MONAKAUnitSTEA, MONAKAUnitSTEB]> {
  let Latency = 1;  // No result latency (NA).
  let NumMicroOps = 2;
}

def MONAKAWrite_Xc_EAG_STE_u1 : SchedWriteRes<[MONAKAUnitEAG, MONAKAUnitSTE]> {
  let Latency = 1;  // No result latency (NA).
}

def MONAKAWrite_Xc_EAG_STF_u1 : SchedWriteRes<[MONAKAUnitEAG, MONAKAUnitSTF]> {
  let Latency = 1;  // No result latency (NA).
}

def MONAKAWriteExtendedReg : SchedWriteVariant<[
    SchedVar<MCSchedPredicate<CheckExtBy0>, [MONAKAWrite_1c_EX]>,
    SchedVar<NoSchedPred, [MONAKAWrite_2c_EX]>]>;

def MONAKAWriteShiftedReg : SchedWriteVariant<[
    SchedVar<MCSchedPredicate<CheckShiftBy0>, [MONAKAWrite_1c_EX]>,
    SchedVar<NoSchedPred, [MONAKAWrite_2c_EX]>]>;

def MONAKAWriteExtr : SchedWriteVariant<[
    SchedVar<IsRORImmIdiomPred, [MONAKAWrite_2c_EX]>,
    SchedVar<NoSchedPred, [MONAKAWrite_4c_EX2]>]>;

def MONAKAWriteMAdd : SchedWriteVariant<[
    SchedVar<IsReg3ZeroPred, [MONAKAWrite_3c_EXAB]>,
    SchedVar<NoSchedPred, [MONAKAWrite_4c_EX_EXAB]>]>;

def MONAKAWriteAddr : SchedWriteRes<[]> {
  let Latency = 1;
  let NumMicroOps = 0;
}

def MONAKAWriteHi_4c : SchedWriteRes<[]> {
  let Latency = 4;
  let NumMicroOps = 0;
}

def MONAKAWriteHi_6c : SchedWriteRes<[]> {
  let Latency = 6;
  let NumMicroOps = 0;
}

def MONAKAWriteHi_8c : SchedWriteRes<[]> {
  let Latency = 8;
  let NumMicroOps = 0;
}

//===----------------------------------------------------------------------===//
// Base instructions
//===----------------------------------------------------------------------===//

def : InstRW<[MONAKAWrite_1c_EX], (instrs ADCWr, ADCXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ADCSWr, ADCSXr)>;
def : InstRW<[MONAKAWriteExtendedReg], (instrs ADDWrx, ADDXrx, ADDXrx64)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ADDWri, ADDXri, ADDlowTLS)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ADDWrs, ADDXrs)>;
def : InstRW<[MONAKAWriteExtendedReg], (instrs ADDSWrx, ADDSXrx, ADDSXrx64)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ADDSWri, ADDSXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ADDSWrs, ADDSXrs)>;
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs ADR)>;
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs ADRP)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ANDWri, ANDXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ANDWrs, ANDXrs)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ANDSWri, ANDSXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ANDSWrs, ANDSXrs)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ASRVWr, ASRVXr)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTDA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTDZA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTDB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTDZB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIA1716)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIASP)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIAZ)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIZA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIB1716)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIBSP)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIBZ)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs AUTIZB)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs AXFLAG)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs BFMWri, BFMXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs BICWrs, BICXrs)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs BICSWrs, BICSXrs)>;
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs B, BL, Bcc)>;
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs BLR, BLRNoIP, BLR_X16)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BLRAA)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BLRAAZ)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BLRAB)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BLRABZ)>;
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs BR, RET)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BRAA)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BRAAZ)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BRAB)>;
def : InstRW<[MONAKAWrite_8c_EXAB_EXCD], (instrs BRABZ)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CBNZW, CBNZX)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CBZW, CBZX)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CCMNWi, CCMNXi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CCMNWr, CCMNXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CCMPWi, CCMPXi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CCMPWr, CCMPXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CFINV)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CLSWr, CLSXr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CLZWr, CLZXr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32Brr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32CBrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32CHrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32CWrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32CXrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32Hrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32Wrr)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs CRC32Xrr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CSELWr, CSELXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CSINCWr, CSINCXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CSINVWr, CSINVXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CSNEGWr, CSNEGXr)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs EONWrs, EONXrs)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs EORWri, EORXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs EORWrs, EORXrs)>;
def : InstRW<[MONAKAWriteExtr], (instrs EXTRWrri, EXTRXrri)>;
def : InstRW<[MONAKAWrite_4c_EAGAB_EXCD_u1, MONAKAWriteHi_4c],
             (instrs LDNPWi, LDNPXi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX_EXCD_u2,
              MONAKAWriteHi_4c],
             (instrs LDPWpost, LDPXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX_EXCD_u2,
              MONAKAWriteHi_4c],
             (instrs LDPWpre, LDPXpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB_EXCD, MONAKAWriteHi_4c],
             (instrs LDPWi, LDPXi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX_EXCD_u2,
              MONAKAWriteHi_4c],
             (instrs LDPSWpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX_EXCD_u2,
              MONAKAWriteHi_4c],
             (instrs LDPSWpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB_EXCD_u1, MONAKAWriteHi_4c], (instrs LDPSWi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRWpost, LDRXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRWpre, LDRXpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRWui, LDRXui)>;
def : InstRW<[MONAKAWrite_5c_EAGAB_EXCD], (instrs LDRWl, LDRXl)>;
def : InstRW<[MONAKAWrite_4c_EAGAB],
             (instrs LDRWroW, LDRWroX, LDRXroW, LDRXroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRBBpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRBBpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRBBui)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRBBroW, LDRBBroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRHHpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRHHpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRHHui)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRHHroW, LDRHHroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRSBWpost, LDRSBXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRSBWpre, LDRSBXpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRSBWui, LDRSBXui)>;
def : InstRW<[MONAKAWrite_4c_EAGAB],
             (instrs LDRSBWroW, LDRSBWroX, LDRSBXroW, LDRSBXroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRSHWpost, LDRSHXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRSHWpre, LDRSHXpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRSHWui, LDRSHXui)>;
def : InstRW<[MONAKAWrite_4c_EAGAB],
             (instrs LDRSHWroW, LDRSHWroX, LDRSHXroW, LDRSHXroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRSWpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX], (instrs LDRSWpre)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRSWui)>;
def : InstRW<[MONAKAWrite_5c_EAGAB_EXCD], (instrs LDRSWl)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRSWroW, LDRSWroX)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRWi, LDTRXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRBi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRHi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRSBWi, LDTRSBXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRSHWi, LDTRSHXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDTRSWi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURWi, LDURXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURBBi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURHHi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURSBWi, LDURSBXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURSHWi, LDURSHXi)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDURSWi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs LSLVWr, LSLVXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs LSRVWr, LSRVXr)>;
def : InstRW<[MONAKAWriteMAdd], (instrs MADDWrrr, MADDXrrr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs MOVKWi, MOVKXi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs MOVNWi, MOVNXi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs MOVZWi, MOVZXi)>;
def : InstRW<[MONAKAWrite_4c_EX_EXAB], (instrs MSUBWrrr, MSUBXrrr)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ORNWrs, ORNXrs)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ORRWri, ORRXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs ORRWrs, ORRXrs)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACDA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACDZA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACDB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACDZB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACGA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIA1716)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIASP)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIAZ)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIZA)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIB)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIB1716)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIBSP)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIBZ)>;
def : InstRW<[MONAKAWrite_7c_EXAB], (instrs PACIZB)>;
def : InstRW<[MONAKAWrite_Xc_EAG], (instrs PRFMui)>;
def : InstRW<[MONAKAWrite_1c_EAGAB_EXCD], (instrs PRFMl)>;
def : InstRW<[MONAKAWrite_Xc_EAG], (instrs PRFMroW, PRFMroX)>;
def : InstRW<[MONAKAWrite_Xc_EAG], (instrs PRFUMi)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs RBITWr, RBITXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs REVWr, REVXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs REV16Wr, REV16Xr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs REV32Xr)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs RMIF)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs RORVWr, RORVXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SBCWr, SBCXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SBCSWr, SBCSXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SBFMWri, SBFMXri)>;
def : InstRW<[MONAKAWrite_16c_SE_blk], (instrs SDIVWr)>;
def : InstRW<[MONAKAWrite_20c_SE_blk], (instrs SDIVXr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SETF8)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SETF16)>;
def : InstRW<[MONAKAWriteMAdd], (instrs SMADDLrrr)>;
def : InstRW<[MONAKAWrite_4c_EX_EXAB], (instrs SMSUBLrrr)>;
def : InstRW<[MONAKAWrite_3c_EXAB], (instrs SMULHrr)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STEA_STEB_u2], (instrs STNPWi, STNPXi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STEA_STEB_u3],
             (instrs STPWpost, STPXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STEA_STEB_u3],
             (instrs STPWpre, STPXpre)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STEA_STEB_u2], (instrs STPWi, STPXi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRWpost, STRXpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRWpre, STRXpre)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STRWui, STRXui)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1],
             (instrs STRWroW, STRWroX, STRXroW, STRXroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRBBpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRBBpre)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STRBBui)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STRBBroW, STRBBroX)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRHHpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STE_u2],
             (instrs STRHHpre)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STRHHui)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STRHHroW, STRHHroX)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STTRWi, STTRXi)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STTRBi)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STTRHi)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STURWi, STURXi)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STURBBi)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STE_u1], (instrs STURHHi)>;
def : InstRW<[MONAKAWriteExtendedReg], (instrs SUBWrx, SUBXrx, SUBXrx64)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SUBWri, SUBXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs SUBWrs, SUBXrs)>;
def : InstRW<[MONAKAWriteExtendedReg], (instrs SUBSWrx, SUBSXrx, SUBSXrx64)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs SUBSWri, SUBSXri)>;
def : InstRW<[MONAKAWriteShiftedReg], (instrs SUBSWrs, SUBSXrs)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs TBNZW, TBNZX)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs TBZW, TBZX)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs UBFMWri, UBFMXri)>;
def : InstRW<[MONAKAWrite_16c_SE_blk], (instrs UDIVWr)>;
def : InstRW<[MONAKAWrite_20c_SE_blk], (instrs UDIVXr)>;
def : InstRW<[MONAKAWriteMAdd], (instrs UMADDLrrr)>;
def : InstRW<[MONAKAWrite_4c_EX_EXAB], (instrs UMSUBLrrr)>;
def : InstRW<[MONAKAWrite_3c_EXAB], (instrs UMULHrr)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs XAFLAG)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs XPACD)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs XPACI)>;
def : InstRW<[MONAKAWrite_2c_EXAB], (instrs XPACLRI)>;

//===----------------------------------------------------------------------===//
// Advanced SIMD and floating-point instructions
//===----------------------------------------------------------------------===//

def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^ABS(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^ADD(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instrs ADDHNv2i64_v2i32, ADDHNv4i32_v4i16, ADDHNv8i16_v8i8)>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instrs ADDHNv2i64_v4i32, ADDHNv4i32_v8i16, ADDHNv8i16_v16i8)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs ADDPv2i64p)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^ADDP(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_12c_FL4], (instrs ADDVv16i8v)>;
def : InstRW<[MONAKAWrite_9c_FL3], (instregex "^ADDV(v8i8|v8i16)v$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instregex "^ADDV(v4i16|v4i32)v$")>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs AESDrr)>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs AESErr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AESIMCrr, AESIMCrrTied)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AESMCrr, AESMCrrTied)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^AND(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BCAX)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF1CVTL)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF1CVTL2)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF2CVTL)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF2CVTL2)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs BFCVT)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs BFCVTN)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs BFCVTN2)>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^BF16DOTlane(v4b|v8b)f16$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^BFDOT(v4b|v8b)f16$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALBIdx)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALB)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALTIdx)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs BFMLALT)>;
def : InstRW<[MONAKAWrite_14c_FL2], (instrs BFMMLA)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^BIC(v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^BIC(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^BIF(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^BIT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^BSL(v8i8|v16i8)$", "^BSP(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^CLS(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^CLZ(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMEQ(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMEQ(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMGE(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMGE(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMGT(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMGT(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMHI(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMHS(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMLE(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMLT(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^CMTST(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^CNT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^DUP(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)lane$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs DUPi16, DUPi32, DUPi64, DUPi8)>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1],
             (instregex "^DUP(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)gpr$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^EOR(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs EOR3)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instregex "^EXT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F1CVTL)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F1CVTL2)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F2CVTL)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F2CVTL2)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FABD(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FABD16, FABD32, FABD64)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FABSDr, FABSHr, FABSSr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FABS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FACGE(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FACGE16, FACGE32, FACGE64)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FACGT(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FACGT16, FACGT32, FACGT64)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FADDDrr, FADDHrr, FADDSrr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FADD(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FADDP(v2i16|v2i32|v2i64)p$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^FADDP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FAMAX(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FAMIN(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^FCADD(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCCMPDrr, FCCMPHrr, FCCMPSrr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCCMPEDrr, FCCMPEHrr, FCCMPESrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FCMEQ(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCMEQ16, FCMEQ32, FCMEQ64)>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^FCMEQ(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FCMGE(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCMGE16, FCMGE32, FCMGE64)>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^FCMGE(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FCMGT(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCMGT16, FCMGT32, FCMGT64)>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^FCMGT(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)rz$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^FCMLA(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^FCMLA(v4f16|v4f32|v8f16)_indexed$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^FCMLE(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^FCMLT(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)rz$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instrs FCMPDri, FCMPDrr, FCMPHri, FCMPHrr, FCMPSri, FCMPSrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instrs FCMPEDri, FCMPEDrr, FCMPEHri, FCMPEHrr, FCMPESri,
                     FCMPESrr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FCSELDrrr, FCSELHrrr, FCSELSrrr)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs FCVTDHr, FCVTDSr, FCVTSHr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTHDr, FCVTHSr, FCVTSDr)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTAS(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTASDHr, FCVTASDSr, FCVTASSDr, FCVTASSHr, FCVTASUWDr,
                     FCVTASUWHr, FCVTASUWSr, FCVTASUXDr, FCVTASUXHr,
                     FCVTASUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTAS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTAU(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTAUDHr, FCVTAUDSr, FCVTAUSDr, FCVTAUSHr, FCVTAUUWDr,
                     FCVTAUUWHr, FCVTAUUWSr, FCVTAUUXDr, FCVTAUUXHr,
                     FCVTAUUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTAU(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^FCVTL(v2i32|v4i16)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^FCVTL(v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTMS(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTMSDHr, FCVTMSDSr, FCVTMSSDr, FCVTMSSHr, FCVTMSUWDr,
                     FCVTMSUWHr, FCVTMSUWSr, FCVTMSUXDr, FCVTMSUXHr,
                     FCVTMSUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTMS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTMU(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTMUDHr, FCVTMUDSr, FCVTMUSDr, FCVTMUSHr, FCVTMUUWDr,
                     FCVTMUUWHr, FCVTMUUWSr, FCVTMUUXDr, FCVTMUUXHr,
                     FCVTMUUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTMU(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FCVTN_F16(v8f8|v16f8)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTN_F32v8f8)>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^FCVTN(v2i32|v4i16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTN_F322v16f8)>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^FCVTN(v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTNS(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTNSDHr, FCVTNSDSr, FCVTNSSDr, FCVTNSSHr, FCVTNSUWDr,
                     FCVTNSUWHr, FCVTNSUWSr, FCVTNSUXDr, FCVTNSUXHr,
                     FCVTNSUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTNS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTNU(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTNUDHr, FCVTNUDSr, FCVTNUSDr, FCVTNUSHr, FCVTNUUWDr,
                     FCVTNUUWHr, FCVTNUUWSr, FCVTNUUXDr, FCVTNUUXHr,
                     FCVTNUUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTNU(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTPS(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTPSDHr, FCVTPSDSr, FCVTPSSDr, FCVTPSSHr, FCVTPSUWDr,
                     FCVTPSUWHr, FCVTPSUWSr, FCVTPSUXDr, FCVTPSUXHr,
                     FCVTPSUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTPS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instregex "^FCVTPU(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTPUDHr, FCVTPUDSr, FCVTPUSDr, FCVTPUSHr, FCVTPUUWDr,
                     FCVTPUUWHr, FCVTPUUWSr, FCVTPUUXDr, FCVTPUUXHr,
                     FCVTPUUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTPU(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTXNv1i64)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FCVTXNv2f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FCVTXNv4f32)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTZSSWDri, FCVTZSSWHri, FCVTZSSWSri, FCVTZSSXDri,
                     FCVTZSSXHri, FCVTZSSXSri)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2], (instregex "^FCVTZS(v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTZSDHr, FCVTZSDSr, FCVTZSSDr, FCVTZSSHr, FCVTZSUWDr,
                     FCVTZSUWHr, FCVTZSUWSr, FCVTZSUXDr, FCVTZSUXHr,
                     FCVTZSUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTZS(v2i32|v2i64|v4i16|v4i32|v8i16)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTZSd, FCVTZSs)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTZS(v1f16|v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTZSh)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTZUSWDri, FCVTZUSWHri, FCVTZUSWSri, FCVTZUSXDri,
                     FCVTZUSXHri, FCVTZUSXSri)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2], (instregex "^FCVTZU(v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2],
             (instrs FCVTZUDHr, FCVTZUDSr, FCVTZUSDr, FCVTZUSHr, FCVTZUUWDr,
                     FCVTZUUWHr, FCVTZUUWSr, FCVTZUUXDr, FCVTZUUXHr,
                     FCVTZUUXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTZU(v2i32|v2i64|v4i16|v4i32|v8i16)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTZUd, FCVTZUs)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FCVTZU(v1f16|v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTZUh)>;
def : InstRW<[MONAKAWrite_11c_FLA_blk], (instrs FDIVHrr)>;
def : InstRW<[MONAKAWrite_13c_FLA_blk], (instrs FDIVSrr)>;
def : InstRW<[MONAKAWrite_16c_FLA_blk], (instrs FDIVDrr)>;
def : InstRW<[MONAKAWrite_18c_FLA_blk], (instregex "^FDIV(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_13c_FLA_blk], (instregex "^FDIV(v2f32|v4f32)$")>;
def : InstRW<[MONAKAWrite_16c_FLA_blk], (instrs FDIVv2f64)>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^FDOTlane(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FDOT(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^FDOTlane(v2f32|v4f32)$")>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instrs FDOTlanev4f16_v2f32, FDOTlanev8f16_v4f32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FDOT(v2f32|v4f32)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FDOTv4f16_v2f32, FDOTv8f16_v4f32)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL2_u2], (instrs FJCVTZS)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMADDDrrr, FMADDHrrr, FMADDSrrr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMAXDrr, FMAXHrr, FMAXSrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAX(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMAXNMDrr, FMAXNMHrr, FMAXNMSrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAXNM(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXNMP(v2i16|v2i32|v2i64)p$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^FMAXNMP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXNMV(v4i16|v4i32|v8i16)v$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXP(v2i16|v2i32|v2i64)p$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^FMAXP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXV(v4i16|v4i32|v8i16)v$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMINDrr, FMINHrr, FMINSrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMIN(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMINNMDrr, FMINNMHrr, FMINNMSrr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMINNM(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINNMP(v2i16|v2i32|v2i64)p$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^FMINNMP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINNMV(v4i16|v4i32|v8i16)v$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINP(v2i16|v2i32|v2i64)p$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^FMINP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINV(v4i16|v4i32|v8i16)v$")>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^FMLA(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMLA(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLALlane(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLAL(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLAL2lane(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLAL2(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALBlanev8f16)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALBv16i8_v8f16)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBBlanev4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBBv4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBTlanev4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBTv4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTBlanev4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTBv4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTTlanev4f32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALLTTv4f32)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALTlanev8f16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALTv16i8_v8f16)>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^FMLS(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMLS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLSLlane(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLSL(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLSL2lane(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLSL2(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1],
             (instrs FMOVWHr, FMOVWSr, FMOVXDr, FMOVXHr)>;
def : InstRW<[MONAKAWrite_3c_EXAB_FL_u1],
             (instrs FMOVDXr, FMOVHWr, FMOVHXr, FMOVSWr)>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1], (instrs FMOVXDHighr)>;
def : InstRW<[MONAKAWrite_6c_EXAB_FL2_u2], (instrs FMOVDXHighr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMOVDr, FMOVHr, FMOVSr)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMOVDi, FMOVHi, FMOVSi)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMOV(v2f32|v2f64|v4f16|v4f32|v8f16)_ns$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMSUBDrrr, FMSUBHrrr, FMSUBSrrr)>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^FMUL(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMULDrr, FMULHrr, FMULSrr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMUL(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMULX(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMULX16, FMULX32, FMULX64)>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^FMULX(v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FNEGDr, FNEGHr, FNEGSr)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FNEG(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FNMADDDrrr, FNMADDHrrr, FNMADDSrrr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FNMSUBDrrr, FNMSUBHrrr, FNMSUBSrrr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FNMULDrr, FNMULHrr, FNMULSrr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRECPE(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^FRECPE(v1f16|v1i32|v1i64|v2f32|v2f64|v4f32)$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRECPS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRECPS16, FRECPS32, FRECPS64)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^FRECPX(v1f16|v1i32|v1i64)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINT32XDr, FRINT32XSr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRINT32X(v2f32|v2f64|v4f32)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINT32ZDr, FRINT32ZSr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRINT32Z(v2f32|v2f64|v4f32)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINT64XDr, FRINT64XSr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRINT64X(v2f32|v2f64|v4f32)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINT64ZDr, FRINT64ZSr)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRINT64Z(v2f32|v2f64|v4f32)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTADr, FRINTAHr, FRINTASr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTA(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTIDr, FRINTIHr, FRINTISr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTI(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTMDr, FRINTMHr, FRINTMSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTM(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTNDr, FRINTNHr, FRINTNSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTN(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTPDr, FRINTPHr, FRINTPSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTP(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTXDr, FRINTXHr, FRINTXSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTX(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRINTZDr, FRINTZHr, FRINTZSr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTZ(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^FRSQRTE(v1f16|v1i32|v1i64|v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRSQRTS(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRSQRTS16, FRSQRTS32, FRSQRTS64)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSCALE(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_17c_FLA_blk], (instrs FSQRTHr)>;
def : InstRW<[MONAKAWrite_24c_FLA_blk], (instrs FSQRTSr)>;
def : InstRW<[MONAKAWrite_38c_FLA_blk], (instrs FSQRTDr)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk], (instregex "^FSQRT(v4f16|v8f16)$")>;
def : InstRW<[MONAKAWrite_24c_FLA_blk], (instregex "^FSQRT(v2f32|v4f32)$")>;
def : InstRW<[MONAKAWrite_38c_FLA_blk], (instrs FSQRTv2f64)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FSUBDrr, FSUBHrr, FSUBSrr)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSUB(v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instrs INSvi16lane, INSvi32lane, INSvi64lane, INSvi8lane)>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1],
             (instrs INSvi16gpr, INSvi32gpr, INSvi64gpr, INSvi8gpr)>;
def : InstRW<[MONAKAWrite_6c_EAGAB],
             (instregex "^LD1One(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB2],
             (instregex "^LD1Two(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB3],
             (instregex "^LD1Three(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB4],
             (instregex "^LD1Four(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX],
             (instregex "^LD1One(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB2_EX],
             (instregex "^LD1Two(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB3_EX],
             (instregex "^LD1Three(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB4_EX],
             (instregex "^LD1Four(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_8c_EAGAB_FL], (instrs LD1i16, LD1i32, LD1i64, LD1i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAGAB_EX_FL],
             (instrs LD1i16_POST, LD1i32_POST, LD1i64_POST, LD1i8_POST)>;
def : InstRW<[MONAKAWrite_6c_EAGAB],
             (instregex "^LD1R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX],
             (instregex "^LD1R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_11c_EAGAB_FL2], (instregex "^LD2Two(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_15c_EAGAB_FL_FLA],
             (instregex "^LD2Two(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_11c_EAGAB_EX_FL2],
             (instregex "^LD2Two(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_15c_EAGAB_EX_FL_FLA],
             (instregex "^LD2Two(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_8c_EAGAB2_FL2],
             (instrs LD2i16, LD2i32, LD2i64, LD2i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAGAB2_EX_FL2],
             (instrs LD2i16_POST, LD2i32_POST, LD2i64_POST, LD2i8_POST)>;
def : InstRW<[MONAKAWrite_6c_EAGAB2],
             (instregex "^LD2R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB2_EX],
             (instregex "^LD2R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_15c_EAGAB_FL2_FLA],
             (instregex "^LD3Three(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_15c_EAGAB2_FL2_FLA],
             (instregex "^LD3Three(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_15c_EAGAB_EXA_FL2_FLA],
             (instregex "^LD3Three(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_15c_EAGAB2_EXA_FL2_FLA],
             (instregex "^LD3Three(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_8c_EAGAB3_FL3],
             (instrs LD3i16, LD3i32, LD3i64, LD3i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAGAB3_EX_FL3],
             (instrs LD3i16_POST, LD3i32_POST, LD3i64_POST, LD3i8_POST)>;
def : InstRW<[MONAKAWrite_6c_EAGAB3],
             (instregex "^LD3R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB3_EX],
             (instregex "^LD3R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_15c_EAGAB_FL2_FLA2],
             (instregex "^LD4Four(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_15c_EAGAB2_FL2_FLA2],
             (instregex "^LD4Four(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_15c_EAGAB_EXA_FL2_FLA2],
             (instregex "^LD4Four(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_15c_EAGAB2_EXA_FL2_FLA2],
             (instregex "^LD4Four(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_8c_EAGAB4_FL4],
             (instrs LD4i16, LD4i32, LD4i64, LD4i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAGAB4_EX_FL4],
             (instrs LD4i16_POST, LD4i32_POST, LD4i64_POST, LD4i8_POST)>;
def : InstRW<[MONAKAWrite_6c_EAGAB4],
             (instregex "^LD4R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB4_EX],
             (instregex "^LD4R(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB_FL, MONAKAWriteHi_8c],
             (instrs LDNPDi, LDNPSi)>;
def : InstRW<[MONAKAWrite_6c_EAGAB2, MONAKAWriteHi_6c], (instrs LDNPQi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX_FL, MONAKAWriteHi_8c],
             (instrs LDPDpost, LDPSpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB2_EX, MONAKAWriteHi_6c],
             (instrs LDPQpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX_FL, MONAKAWriteHi_8c],
             (instrs LDPDpre, LDPSpre)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB2_EX, MONAKAWriteHi_6c],
             (instrs LDPQpre)>;
def : InstRW<[MONAKAWrite_6c_EAGAB_FL, MONAKAWriteHi_8c],
             (instrs LDPDi, LDPSi)>;
def : InstRW<[MONAKAWrite_6c_EAGAB2, MONAKAWriteHi_6c], (instrs LDPQi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX],
             (instrs LDRBpost, LDRDpost, LDRHpost, LDRQpost, LDRSpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAGAB_EX],
             (instrs LDRBpre, LDRDpre, LDRHpre, LDRQpre, LDRSpre)>;
def : InstRW<[MONAKAWrite_6c_EAGAB],
             (instrs LDRBui, LDRDui, LDRHui, LDRQui, LDRSui)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDRDl, LDRQl, LDRSl)>;
def : InstRW<[MONAKAWrite_6c_EAGAB],
             (instrs LDRBroW, LDRBroX, LDRDroW, LDRDroX, LDRHroW, LDRHroX,
                     LDRQroW, LDRQroX, LDRSroW, LDRSroX)>;
def : InstRW<[MONAKAWrite_6c_EAGAB],
             (instrs LDURBi, LDURDi, LDURHi, LDURQi, LDURSi)>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^MLA(v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MLA(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^MLS(v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MLS(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^MOVI(v2d|v8b|v16b)_ns$",
                        "^MOVI(v2i32|v4i16|v4i32|v8i16)$",
                        "^MOVI(v2s|v4s)_msl$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs FMOVD0, FMOVH0, FMOVS0, MOVID)>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^MUL(v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MUL(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^MVNI(v2i32|v4i16|v4i32|v8i16)$",
                        "^MVNI(v2s|v4s)_msl$")>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^NEG(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^NOT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^ORN(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^ORR(v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^ORR(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FLA], (instregex "^PMUL(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FLA], (instregex "^PMULL(v1i64|v8i8)$")>;
def : InstRW<[MONAKAWrite_4c_FLA], (instregex "^PMULL(v2i64|v16i8)$")>;
def : InstRW<[MONAKAWrite_6c_FL2],
             (instrs RADDHNv2i64_v2i32, RADDHNv4i32_v4i16, RADDHNv8i16_v8i8)>;
def : InstRW<[MONAKAWrite_6c_FL2],
             (instrs RADDHNv2i64_v4i32, RADDHNv4i32_v8i16, RADDHNv8i16_v16i8)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs RAX1)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^RBIT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^REV16(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^REV32(v4i16|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^REV64(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_10c_FL2],
             (instregex "^RSHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_10c_FL2],
             (instregex "^RSHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_6c_FL2],
             (instrs RSUBHNv2i64_v2i32, RSUBHNv4i32_v4i16, RSUBHNv8i16_v8i8)>;
def : InstRW<[MONAKAWrite_6c_FL2],
             (instrs RSUBHNv2i64_v4i32, RSUBHNv4i32_v8i16, RSUBHNv8i16_v16i8)>;
def : InstRW<[MONAKAWrite_4c_FL2],
             (instregex "^SABA(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instrs SABALv2i32_v2i64, SABALv4i16_v4i32, SABALv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instrs SABALv16i8_v8i16, SABALv4i32_v2i64, SABALv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SABD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SABDLv2i32_v2i64, SABDLv4i16_v4i32, SABDLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SABDLv16i8_v8i16, SABDLv4i32_v2i64, SABDLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_7c_FL2],
             (instrs SADALPv16i8_v8i16, SADALPv2i32_v1i64, SADALPv4i16_v2i32,
                     SADALPv4i32_v2i64, SADALPv8i16_v4i32, SADALPv8i8_v4i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SADDLv2i32_v2i64, SADDLv4i16_v4i32, SADDLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SADDLv16i8_v8i16, SADDLv4i32_v2i64, SADDLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SADDLPv16i8_v8i16, SADDLPv2i32_v1i64, SADDLPv4i16_v2i32,
                     SADDLPv4i32_v2i64, SADDLPv8i16_v4i32, SADDLPv8i8_v4i16)>;
def : InstRW<[MONAKAWrite_14c_FL4], (instrs SADDLVv16i8v)>;
def : InstRW<[MONAKAWrite_11c_FL3], (instregex "^SADDLV(v8i8|v8i16)v$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^SADDLV(v4i16|v4i32)v$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SADDWv2i32_v2i64, SADDWv4i16_v4i32, SADDWv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SADDWv16i8_v8i16, SADDWv4i32_v2i64, SADDWv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1],
             (instrs SCVTFSWDri, SCVTFSWHri, SCVTFSWSri, SCVTFSXDri, SCVTFSXHri,
                     SCVTFSXSri)>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1],
             (instrs SCVTFDSr, SCVTFHDr, SCVTFHSr, SCVTFSDr, SCVTFUWDri,
                     SCVTFUWHri, SCVTFUWSri, SCVTFUXDri, SCVTFUXHri,
                     SCVTFUXSri)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SCVTF(v2i32|v2i64|v4i16|v4i32|v8i16)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SCVTFd, SCVTFs)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SCVTF(v1i16|v1i32|v1i64|v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SCVTFh)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SDOTlane(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SDOT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SHA1Crrr)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SHA1Hrr)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SHA1Mrrr)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SHA1Prrr)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SHA1SU0rrr)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SHA1SU1rr)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SHA256Hrrr)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SHA256H2rrr)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SHA256SU0rr)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SHA256SU1rrr)>;
def : InstRW<[MONAKAWrite_4c_FLA], (instrs SHA512H)>;
def : InstRW<[MONAKAWrite_4c_FLA], (instrs SHA512H2)>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs SHA512SU0)>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs SHA512SU1)>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SHADD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
  (instregex
    "^SHL(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs SHLd)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SHLL(v2i32|v4i16|v8i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SHLL(v4i32|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^SHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SHSUB(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
  (instregex
    "^SLI(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs SLId)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3PARTW1)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3PARTW2)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3SS1)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3TT1A)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3TT1B)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3TT2A)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instrs SM3TT2B)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SM4E)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SM4ENCKEY)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMAX(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^SMAXP(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs SMAXVv4i32v)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^SMAXV(v4i16|v8i8|v8i16|v16i8)v$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMIN(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^SMINP(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs SMINVv4i32v)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^SMINV(v4i16|v8i8|v8i16|v16i8)v$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLAL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMLALv2i32_v2i64, SMLALv4i16_v4i32, SMLALv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLAL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMLALv16i8_v8i16, SMLALv4i32_v2i64, SMLALv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLSL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMLSLv2i32_v2i64, SMLSLv4i16_v4i32, SMLSLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLSL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMLSLv16i8_v8i16, SMLSLv4i32_v2i64, SMLSLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs SMMLA)>;
def : InstRW<[MONAKAWrite_5c_EXAB_FL2_u2],
             (instrs SMOVvi16to32, SMOVvi16to32_idx0, SMOVvi16to64,
                     SMOVvi16to64_idx0, SMOVvi32to64, SMOVvi32to64_idx0,
                     SMOVvi8to32, SMOVvi8to32_idx0, SMOVvi8to64,
                     SMOVvi8to64_idx0)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMULL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMULLv2i32_v2i64, SMULLv4i16_v4i32, SMULLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMULL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SMULLv16i8_v8i16, SMULLv4i32_v2i64, SMULLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQABS(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQADD(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQDMLAL(v1i32|v1i64|v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_10c_FL2], (instrs SQDMLALi16, SQDMLALi32)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instrs SQDMLALv2i32_v2i64, SQDMLALv4i16_v4i32)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQDMLAL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instrs SQDMLALv4i32_v2i64, SQDMLALv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQDMLSL(v1i32|v1i64|v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_10c_FL2], (instrs SQDMLSLi16, SQDMLSLi32)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instrs SQDMLSLv2i32_v2i64, SQDMLSLv4i16_v4i32)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQDMLSL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instrs SQDMLSLv4i32_v2i64, SQDMLSLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^SQDMULH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQDMULH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instregex "^SQDMULL(v1i32|v1i64|v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQDMULLi16, SQDMULLi32)>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SQDMULLv2i32_v2i64, SQDMULLv4i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQDMULL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs SQDMULLv4i32_v2i64, SQDMULLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQNEG(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^SQRDMLAH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQRDMLAH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^SQRDMLSH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQRDMLSH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
  (instregex
    "^SQRDMULH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQRDMULH(v1i16|v1i32|v2i32|v4i16|v4i32|v8i16)$")>;
def : InstRW<[MONAKAWrite_9c_FL2],
  (instregex
    "^SQRSHL(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_9c_FL2], (instrs SQRSHRNb, SQRSHRNh, SQRSHRNs)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQRSHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQRSHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instrs SQRSHRUNb, SQRSHRUNh, SQRSHRUNs)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQRSHRUN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^SQRSHRUN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQSHL(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQSHLb, SQSHLd, SQSHLh, SQSHLs)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQSHL(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQSHLU(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQSHLUb, SQSHLUd, SQSHLUh, SQSHLUs)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQSHRNb, SQSHRNh, SQSHRNs)>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^SQSHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^SQSHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQSHRUNb, SQSHRUNh, SQSHRUNs)>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^SQSHRUN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^SQSHRUN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SQSUB(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SQXTN(v1i8|v1i16|v1i32)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTN(v2i32|v4i16|v8i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTN(v4i32|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SQXTUN(v1i8|v1i16|v1i32)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTUN(v2i32|v4i16|v8i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTUN(v4i32|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SRHADD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
  (instregex
    "^SRI(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs SRId)>;
def : InstRW<[MONAKAWrite_8c_FL2],
  (instregex
    "^SRSHL(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
  (instregex
    "^SRSHR(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instrs SRSHRd)>;
def : InstRW<[MONAKAWrite_10c_FL3],
  (instregex
    "^SRSRA(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_10c_FL3], (instrs SRSRAd)>;
def : InstRW<[MONAKAWrite_3c_FL],
  (instregex
    "^SSHL(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SSHLL(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SSHLL(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_3c_FL],
  (instregex
    "^SSHR(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs SSHRd)>;
def : InstRW<[MONAKAWrite_6c_FL2],
  (instregex
    "^SSRA(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instrs SSRAd)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SSUBLv2i32_v2i64, SSUBLv4i16_v4i32, SSUBLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SSUBLv16i8_v8i16, SSUBLv4i32_v2i64, SSUBLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SSUBWv2i32_v2i64, SSUBWv4i16_v4i32, SSUBWv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SSUBWv16i8_v8i16, SSUBWv4i32_v2i64, SSUBWv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STF_u1],
             (instregex "^ST1One(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_Xc_EAG2_STF2_u2],
             (instregex "^ST1Two(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_Xc_EAG3_STF3_u3],
             (instregex "^ST1Three(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWrite_Xc_EAG4_STF4_u4],
             (instregex "^ST1Four(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STF_u2],
             (instregex "^ST1One(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG2_EX_STF2_u3],
             (instregex "^ST1Two(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG3_EX_STF3_u4],
             (instregex "^ST1Three(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG4_EX_STF4_u5],
             (instregex "^ST1Four(v1d|v2d|v2s|v4h|v4s|v8b|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_Xc_EAG_STF_u1],
             (instrs ST1i16, ST1i32, ST1i64, ST1i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STF_u2],
             (instrs ST1i16_POST, ST1i32_POST, ST1i64_POST, ST1i8_POST)>;
def : InstRW<[MONAKAWrite_6c_EAG_FLA_STF_u2],
             (instregex "^ST2Two(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_6c_EAG_FLA_STF_u2],
             (instregex "^ST2Two(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAG_EX_FLA_STF_u3],
             (instregex "^ST2Two(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_6c_EAG_EX_FLA_STF_u3],
             (instregex "^ST2Two(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_Xc_EAG2_STF2_u2],
             (instrs ST2i16, ST2i32, ST2i64, ST2i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG2_EX_STF2_u3],
             (instrs ST2i16_POST, ST2i32_POST, ST2i64_POST, ST2i8_POST)>;
def : InstRW<[MONAKAWrite_8c_EAG_FL_FLA_STF_u3],
             (instregex "^ST3Three(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_8c_EAG2_FL2_FLA2_STF2_u6],
             (instregex "^ST3Three(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAG_EX_FL_FLA_STF_u4],
             (instregex "^ST3Three(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAG2_EX_FL2_FLA2_STF2_u7],
             (instregex "^ST3Three(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_Xc_EAG3_STF3_u3],
             (instrs ST3i16, ST3i32, ST3i64, ST3i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG3_EX_STF3_u4],
             (instrs ST3i16_POST, ST3i32_POST, ST3i64_POST, ST3i8_POST)>;
def : InstRW<[MONAKAWrite_8c_EAG_FL2_FLA_STF_u4],
             (instregex "^ST4Four(v2s|v4h|v8b)$")>;
def : InstRW<[MONAKAWrite_8c_EAG2_FL4_FLA2_STF2_u8],
             (instregex "^ST4Four(v2d|v4s|v8h|v16b)$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAG_EX_FL2_FLA_STF_u5],
             (instregex "^ST4Four(v2s|v4h|v8b)_POST$")>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_8c_EAG2_EX_FL4_FLA2_STF2_u9],
             (instregex "^ST4Four(v2d|v4s|v8h|v16b)_POST$")>;
def : InstRW<[MONAKAWrite_Xc_EAG4_STF4_u4],
             (instrs ST4i16, ST4i32, ST4i64, ST4i8)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG4_EX_STF4_u5],
             (instrs ST4i16_POST, ST4i32_POST, ST4i64_POST, ST4i8_POST)>;
def : InstRW<[MONAKAWrite_2c_EAG_FL_STF_u2], (instrs STNPDi, STNPSi)>;
def : InstRW<[MONAKAWrite_Xc_EAG2_STF2_u2], (instrs STNPQi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_2c_EAG_EX_FL_STF_u3],
             (instrs STPDpost, STPSpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG2_EX_STF2_u3],
             (instrs STPQpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_2c_EAG_EX_FL_STF_u3],
             (instrs STPDpre, STPSpre)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG2_EX_STF2_u3],
             (instrs STPQpre)>;
def : InstRW<[MONAKAWrite_2c_EAG_FL_STF_u2], (instrs STPDi, STPSi)>;
def : InstRW<[MONAKAWrite_Xc_EAG2_STF2_u2], (instrs STPQi)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STF_u1],
             (instrs STRBpost, STRDpost, STRHpost, STRQpost, STRSpost)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_1c_EAG_EX_STF_u1],
             (instrs STRBpre, STRDpre, STRHpre, STRQpre, STRSpre)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STF_u1],
             (instrs STRBui, STRDui, STRHui, STRQui, STRSui)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STF_u1],
             (instrs STRBroW, STRBroX, STRDroW, STRDroX, STRHroW, STRHroX,
                     STRQroW, STRQroX, STRSroW, STRSroX)>;
def : InstRW<[MONAKAWrite_Xc_EAG_STF_u1],
             (instrs STURBi, STURDi, STURHi, STURQi, STURSi)>;
def : InstRW<[MONAKAWrite_2c_FL],
  (instregex
    "^SUB(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instrs SUBHNv2i64_v2i32, SUBHNv4i32_v4i16, SUBHNv8i16_v8i8)>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instrs SUBHNv2i64_v4i32, SUBHNv4i32_v8i16, SUBHNv8i16_v16i8)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SUDOTlane(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^SUQADD(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^TBL(v8i8|v16i8)One$", "^TBL(v8i8|v16i8)Two$")>;
def : InstRW<[MONAKAWrite_10c_FLA2], (instregex "^TBL(v8i8|v16i8)Three$")>;
def : InstRW<[MONAKAWrite_10c_FLA3], (instregex "^TBL(v8i8|v16i8)Four$")>;
def : InstRW<[MONAKAWrite_5c_FLA], (instregex "^TBX(v8i8|v16i8)One$")>;
def : InstRW<[MONAKAWrite_10c_FLA2], (instregex "^TBX(v8i8|v16i8)Two$")>;
def : InstRW<[MONAKAWrite_10c_FLA3], (instregex "^TBX(v8i8|v16i8)Three$")>;
def : InstRW<[MONAKAWrite_15c_FLA4], (instregex "^TBX(v8i8|v16i8)Four$")>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^TRN1(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^TRN2(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL2],
             (instregex "^UABA(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instrs UABALv2i32_v2i64, UABALv4i16_v4i32, UABALv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instrs UABALv16i8_v8i16, UABALv4i32_v2i64, UABALv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UABD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UABDLv2i32_v2i64, UABDLv4i16_v4i32, UABDLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UABDLv16i8_v8i16, UABDLv4i32_v2i64, UABDLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_7c_FL2],
             (instrs UADALPv16i8_v8i16, UADALPv2i32_v1i64, UADALPv4i16_v2i32,
                     UADALPv4i32_v2i64, UADALPv8i16_v4i32, UADALPv8i8_v4i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UADDLv2i32_v2i64, UADDLv4i16_v4i32, UADDLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UADDLv16i8_v8i16, UADDLv4i32_v2i64, UADDLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UADDLPv16i8_v8i16, UADDLPv2i32_v1i64, UADDLPv4i16_v2i32,
                     UADDLPv4i32_v2i64, UADDLPv8i16_v4i32, UADDLPv8i8_v4i16)>;
def : InstRW<[MONAKAWrite_14c_FL4], (instrs UADDLVv16i8v)>;
def : InstRW<[MONAKAWrite_11c_FL3], (instregex "^UADDLV(v8i8|v8i16)v$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^UADDLV(v4i16|v4i32)v$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UADDWv2i32_v2i64, UADDWv4i16_v4i32, UADDWv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UADDWv16i8_v8i16, UADDWv4i32_v2i64, UADDWv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1],
             (instrs UCVTFSWDri, UCVTFSWHri, UCVTFSWSri, UCVTFSXDri, UCVTFSXHri,
                     UCVTFSXSri)>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1],
             (instrs UCVTFDSr, UCVTFHDr, UCVTFHSr, UCVTFSDr, UCVTFUWDri,
                     UCVTFUWHri, UCVTFUWSri, UCVTFUXDri, UCVTFUXHri,
                     UCVTFUXSri)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UCVTF(v2i32|v2i64|v4i16|v4i32|v8i16)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UCVTFd, UCVTFs)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^UCVTF(v1i16|v1i32|v1i64|v2f32|v2f64|v4f16|v4f32|v8f16)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UCVTFh)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UDOTlane(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UDOT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^UHADD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^UHSUB(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMAX(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^UMAXP(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs UMAXVv4i32v)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^UMAXV(v4i16|v8i8|v8i16|v16i8)v$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMIN(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^UMINP(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs UMINVv4i32v)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^UMINV(v4i16|v8i8|v8i16|v16i8)v$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLAL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMLALv2i32_v2i64, UMLALv4i16_v4i32, UMLALv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLAL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMLALv16i8_v8i16, UMLALv4i32_v2i64, UMLALv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLSL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMLSLv2i32_v2i64, UMLSLv4i16_v4i32, UMLSLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLSL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMLSLv16i8_v8i16, UMLSLv4i32_v2i64, UMLSLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs UMMLA)>;
def : InstRW<[MONAKAWrite_5c_EXAB_FL2_u2],
             (instrs UMOVvi16, UMOVvi16_idx0, UMOVvi32, UMOVvi32_idx0, UMOVvi64,
                     UMOVvi64_idx0, UMOVvi8, UMOVvi8_idx0)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMULL(v2i32|v4i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMULLv2i32_v2i64, UMULLv4i16_v4i32, UMULLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMULL(v4i32|v8i16)_indexed$")>;
def : InstRW<[MONAKAWrite_6c_FL],
             (instrs UMULLv16i8_v8i16, UMULLv4i32_v2i64, UMULLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^UQADD(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_9c_FL2],
  (instregex
    "^UQRSHL(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_9c_FL2], (instrs UQRSHRNb, UQRSHRNh, UQRSHRNs)>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^UQRSHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_11c_FL2],
             (instregex "^UQRSHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^UQSHL(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQSHLb, UQSHLd, UQSHLh, UQSHLs)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^UQSHL(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQSHRNb, UQSHRNh, UQSHRNs)>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^UQSHRN(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_7c_FL],
             (instregex "^UQSHRN(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^UQSUB(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^UQXTN(v1i8|v1i16|v1i32)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UQXTN(v2i32|v4i16|v8i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UQXTN(v4i32|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^URECPE(v2i32|v4i32)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^URHADD(v2i32|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
  (instregex
    "^URSHL(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
  (instregex
    "^URSHR(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instrs URSHRd)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^URSQRTE(v2i32|v4i32)$")>;
def : InstRW<[MONAKAWrite_10c_FL3],
  (instregex
    "^URSRA(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_10c_FL3], (instrs URSRAd)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^USDOTlane(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^USDOT(v8i8|v16i8)$")>;
def : InstRW<[MONAKAWrite_3c_FL],
  (instregex
    "^USHL(v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^USHLL(v2i32|v4i16|v8i8)_shift$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^USHLL(v4i32|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_3c_FL],
  (instregex
    "^USHR(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs USHRd)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs USMMLA)>;
def : InstRW<[MONAKAWrite_5c_FL],
  (instregex
    "^USQADD(v1i8|v1i16|v1i32|v1i64|v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$"
  )>;
def : InstRW<[MONAKAWrite_6c_FL2],
  (instregex
    "^USRA(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)_shift$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instrs USRAd)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs USUBLv2i32_v2i64, USUBLv4i16_v4i32, USUBLv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs USUBLv16i8_v8i16, USUBLv4i32_v2i64, USUBLv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs USUBWv2i32_v2i64, USUBWv4i16_v4i32, USUBWv8i8_v8i16)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs USUBWv16i8_v8i16, USUBWv4i32_v2i64, USUBWv8i16_v4i32)>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^UZP1(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^UZP2(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs XAR)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^XTN(v2i32|v4i16|v8i8)$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^XTN(v4i32|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^ZIP1(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;
def : InstRW<[MONAKAWrite_5c_FLA],
             (instregex "^ZIP2(v2i32|v2i64|v4i16|v4i32|v8i8|v8i16|v16i8)$")>;

//===----------------------------------------------------------------------===//
// SVE instructions
//===----------------------------------------------------------------------===//

def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^ABS_ZPmZ_[BHSD]$", "^ABS_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ADCLB_ZZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ADCLT_ZZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^ADD_ZI_[BHSD]$", "^ADD_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^ADD_ZPZZ_[BHSD]_ZERO$", "^ADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^ADD_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^ADDHNB_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^ADDHNT_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ADDP_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ADDPL_XXI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs ADDVL_XXI)>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^ADR_LSL_ZZZ_[SD]_0$", "^ADR_LSL_ZZZ_[SD]_1$",
                        "^ADR_LSL_ZZZ_[SD]_2$", "^ADR_LSL_ZZZ_[SD]_3$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instrs ADR_SXTW_ZZZ_D_0, ADR_SXTW_ZZZ_D_1, ADR_SXTW_ZZZ_D_2,
                     ADR_SXTW_ZZZ_D_3, ADR_UXTW_ZZZ_D_0, ADR_UXTW_ZZZ_D_1,
                     ADR_UXTW_ZZZ_D_2, ADR_UXTW_ZZZ_D_3)>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs AESD_ZZZ_B)>;
def : InstRW<[MONAKAWrite_3c_FLA], (instrs AESE_ZZZ_B)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AESIMC_ZZ_B)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AESMC_ZZ_B)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AND_ZI, AND_ZI_PSEUDO)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs AND_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^AND_ZPZZ_[BHSD]_ZERO$", "^AND_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs AND_ZZZ)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs ANDS_PPzPP)>;
def : InstRW<[MONAKAWrite_23c_FL6_FLA], (instrs ANDV_VPZ_B)>;
def : InstRW<[MONAKAWrite_20c_FL5_FLA], (instrs ANDV_VPZ_H)>;
def : InstRW<[MONAKAWrite_17c_FL4_FLA], (instrs ANDV_VPZ_S)>;
def : InstRW<[MONAKAWrite_13c_FL3_FLA], (instrs ANDV_VPZ_D)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^ASR_ZPZI_[BHSD]_UNDEF$", "^ASR_ZPZI_[BHSD]_ZERO$",
                        "^ASR_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ASR_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^ASR_ZPZZ_[BHSD]_UNDEF$", "^ASR_ZPZZ_[BHSD]_ZERO$",
                        "^ASR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ASR_WIDE_ZPmZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ASR_WIDE_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_7c_FL2],
             (instregex "^ASRD_ZPZI_[BHSD]_ZERO$", "^ASRD_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^ASRR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BCAX_ZZZZ)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instregex "^BDEP_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FLA], (instregex "^BEXT_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs BF1CVT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF1CVTLT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs BF2CVT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs BF2CVTLT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs BFCVT_Z2Z_StoH, BFCVT_ZPmZ)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs BFCVTN_Z2Z_HtoB, BFCVTN_Z2Z_StoH)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs BFCVTNT_ZPmZ)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs BFDOT_ZZI)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFDOT_ZZZ)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALB_ZZZI)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALB_ZZZ)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs BFMLALT_ZZZI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs BFMLALT_ZZZ)>;
def : InstRW<[MONAKAWrite_14c_FL2], (instrs BFMMLA_ZZZ_H, BFMMLA_ZZZ_HtoS)>;
def : InstRW<[MONAKAWrite_5c_FLA], (instregex "^BGRP_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs BIC_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^BIC_ZPZZ_[BHSD]_ZERO$", "^BIC_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BIC_ZZZ)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BICS_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKA_PPmP, BRKA_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKAS_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKB_PPmP, BRKB_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKBS_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKN_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKNS_PPzP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKPA_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKPAS_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKPB_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs BRKPBS_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BSL_ZZZZ)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BSL1N_ZZZZ)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs BSL2N_ZZZZ)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^CADD_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^CDOT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^CDOT_ZZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_10c_EXAB_FL_FLA_u2],
             (instregex "^CLASTA_RPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^CLASTA_VPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^CLASTA_ZPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXAB_FL_FLA_u2],
             (instregex "^CLASTB_RPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^CLASTB_VPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^CLASTB_ZPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^CLS_ZPmZ_[BHSD]$", "^CLS_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^CLZ_ZPmZ_[BHSD]$", "^CLZ_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^CMLA_ZZZI_[HS]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^CMLA_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPEQ_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPEQ_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPEQ_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPGE_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPGE_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPGE_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPGT_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPGT_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPGT_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPHI_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPHI_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPHI_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPHS_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPHS_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPHS_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPLE_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPLE_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPLO_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPLO_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPLS_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPLS_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPLT_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPLT_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPNE_PPzZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^CMPNE_PPzZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1],
             (instregex "^CMPNE_WIDE_PPzZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^CNOT_ZPmZ_[BHSD]$", "^CNOT_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^CNT_ZPmZ_[BHSD]$", "^CNT_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CNTB_XPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CNTD_XPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CNTH_XPiI)>;
def : InstRW<[MONAKAWrite_5c_EXA_PRX_u1], (instregex "^CNTP_XPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs CNTW_XPiI)>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^COMPACT_ZPZ_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^CPY_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^CPY_ZPzI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1], (instregex "^CPY_ZPmR_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^CPY_ZPmV_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs CTERMEQ_WW, CTERMEQ_XX)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs CTERMNE_WW, CTERMNE_XX)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs DECB_XPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs DECD_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs DECD_ZPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs DECH_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs DECH_ZPiI)>;
def : InstRW<[MONAKAWrite_6c_EX_EXA_PRX_u2], (instregex "^DECP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs DECP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2], (instregex "^DECP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs DECW_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs DECW_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^DUP_ZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^DUP_ZZI_[BHSDQ]$")>;
def : InstRW<[MONAKAWrite_4c_EXAB_FL_u1], (instregex "^DUP_ZR_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs DUPM_ZI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs EOR_ZI, EOR_ZI_PSEUDO)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs EOR_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^EOR_ZPZZ_[BHSD]_ZERO$", "^EOR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs EOR_ZZZ)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs EOR3_ZZZZ)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^EORBT_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs EORS_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^EORTB_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_23c_FL6_FLA], (instrs EORV_VPZ_B)>;
def : InstRW<[MONAKAWrite_20c_FL5_FLA], (instrs EORV_VPZ_H)>;
def : InstRW<[MONAKAWrite_17c_FL4_FLA], (instrs EORV_VPZ_S)>;
def : InstRW<[MONAKAWrite_13c_FL3_FLA], (instrs EORV_VPZ_D)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs EXT_ZZI_CONSTRUCTIVE)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs EXT_ZZI, EXT_ZZI_B)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs F1CVT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F1CVTLT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs F2CVT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs F2CVTLT_ZZ_BtoH)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FABD_ZPZZ_[HSD]_UNDEF$", "^FABD_ZPZZ_[HSD]_ZERO$",
                        "^FABD_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FABS_ZPmZ_[HSD]$", "^FABS_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FACGE_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FACGT_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FADD_ZPZI_[HSD]_UNDEF$", "^FADD_ZPZI_[HSD]_ZERO$",
                        "^FADD_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FADD_ZPZZ_[HSD]_UNDEF$", "^FADD_ZPZZ_[HSD]_ZERO$",
                        "^FADD_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FADD_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_94c_FL16_FLA], (instrs FADDA_VPZ_H)>;
def : InstRW<[MONAKAWrite_46c_FL8_FLA], (instrs FADDA_VPZ_S)>;
def : InstRW<[MONAKAWrite_22c_FL4_FLA], (instrs FADDA_VPZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FADDP_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_32c_FL5_FLA], (instrs FADDV_VPZ_H)>;
def : InstRW<[MONAKAWrite_26c_FL4_FLA], (instrs FADDV_VPZ_S)>;
def : InstRW<[MONAKAWrite_19c_FL3_FLA], (instrs FADDV_VPZ_D)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FAMAX_ZPZZ_[HSD]_UNDEF$", "^FAMAX_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FAMIN_ZPZZ_[HSD]_UNDEF$", "^FAMIN_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FCADD_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMEQ_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMGE_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMGT_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMNE_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMEQ_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMGE_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMGT_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FCMLA_ZZZI_[HS]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FCMLA_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMLE_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMLT_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_PRX_u1], (instregex "^FCMNE_PPzZ0_[HSD]$")>;
def : InstRW<[MONAKAWrite_3c_FLA], (instregex "^FCMUO_PPzZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^FCPY_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instrs FCVT_ZPmZ_HtoD, FCVT_ZPmZ_HtoD_UNDEF, FCVT_ZPmZ_HtoS,
                     FCVT_ZPmZ_HtoS_UNDEF, FCVT_ZPmZ_StoD,
                     FCVT_ZPmZ_StoD_UNDEF)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs FCVT_ZPmZ_DtoH, FCVT_ZPmZ_DtoH_UNDEF, FCVT_ZPmZ_DtoS,
                     FCVT_ZPmZ_DtoS_UNDEF, FCVT_ZPmZ_StoH,
                     FCVT_ZPmZ_StoH_UNDEF)>;
def : InstRW<[MONAKAWrite_4c_FL], (instrs FCVTLT_ZPmZ_HtoS, FCVTLT_ZPmZ_StoD)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs FCVTN_Z2Z_HtoB)>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs FCVTNB_Z2Z_StoB)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FCVTNT_ZPmZ_DtoS, FCVTNT_ZPmZ_StoH)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FCVTNT_Z2Z_StoB)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FCVTX_ZPmZ_DtoS)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FCVTXNT_ZPmZ_DtoS)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs FCVTZS_ZPmZ_DtoD, FCVTZS_ZPmZ_DtoD_UNDEF, FCVTZS_ZPmZ_DtoS,
                     FCVTZS_ZPmZ_DtoS_UNDEF, FCVTZS_ZPmZ_HtoD,
                     FCVTZS_ZPmZ_HtoD_UNDEF, FCVTZS_ZPmZ_HtoH,
                     FCVTZS_ZPmZ_HtoH_UNDEF, FCVTZS_ZPmZ_HtoS,
                     FCVTZS_ZPmZ_HtoS_UNDEF, FCVTZS_ZPmZ_StoD,
                     FCVTZS_ZPmZ_StoD_UNDEF, FCVTZS_ZPmZ_StoS,
                     FCVTZS_ZPmZ_StoS_UNDEF)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs FCVTZU_ZPmZ_DtoD, FCVTZU_ZPmZ_DtoD_UNDEF, FCVTZU_ZPmZ_DtoS,
                     FCVTZU_ZPmZ_DtoS_UNDEF, FCVTZU_ZPmZ_HtoD,
                     FCVTZU_ZPmZ_HtoD_UNDEF, FCVTZU_ZPmZ_HtoH,
                     FCVTZU_ZPmZ_HtoH_UNDEF, FCVTZU_ZPmZ_HtoS,
                     FCVTZU_ZPmZ_HtoS_UNDEF, FCVTZU_ZPmZ_StoD,
                     FCVTZU_ZPmZ_StoD_UNDEF, FCVTZU_ZPmZ_StoS,
                     FCVTZU_ZPmZ_StoS_UNDEF)>;
def : InstRW<[MONAKAWrite_32c_FLA_blk],
             (instrs FDIV_ZPZZ_H_UNDEF, FDIV_ZPZZ_H_ZERO, FDIV_ZPmZ_H)>;
def : InstRW<[MONAKAWrite_22c_FLA_blk],
             (instrs FDIV_ZPZZ_S_UNDEF, FDIV_ZPZZ_S_ZERO, FDIV_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk],
             (instrs FDIV_ZPZZ_D_UNDEF, FDIV_ZPZZ_D_ZERO, FDIV_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_32c_FLA_blk],
             (instrs FDIVR_ZPZZ_H_ZERO, FDIVR_ZPmZ_H)>;
def : InstRW<[MONAKAWrite_22c_FLA_blk],
             (instrs FDIVR_ZPZZ_S_ZERO, FDIVR_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk],
             (instrs FDIVR_ZPZZ_D_ZERO, FDIVR_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FDOT_ZZZI_BtoH)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FDOT_ZZZ_BtoH)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FDOT_ZZZI_BtoS, FDOT_ZZZI_S)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FDOT_ZZZ_BtoS, FDOT_ZZZ_S)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^FDUP_ZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^FEXPA_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FLOGB_ZPZZ_[HSD]_ZERO$", "^FLOGB_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FMAD_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAX_ZPZI_[HSD]_UNDEF$", "^FMAX_ZPZI_[HSD]_ZERO$",
                        "^FMAX_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAX_ZPZZ_[HSD]_UNDEF$", "^FMAX_ZPZZ_[HSD]_ZERO$",
                        "^FMAX_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAXNM_ZPZI_[HSD]_UNDEF$", "^FMAXNM_ZPZI_[HSD]_ZERO$",
                        "^FMAXNM_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMAXNM_ZPZZ_[HSD]_UNDEF$", "^FMAXNM_ZPZZ_[HSD]_ZERO$",
                        "^FMAXNM_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXNMP_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXNMV_VPZ_H)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXNMV_VPZ_S)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXNMV_VPZ_D)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMAXP_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXV_VPZ_H)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXV_VPZ_S)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMAXV_VPZ_D)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMIN_ZPZI_[HSD]_UNDEF$", "^FMIN_ZPZI_[HSD]_ZERO$",
                        "^FMIN_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMIN_ZPZZ_[HSD]_UNDEF$", "^FMIN_ZPZZ_[HSD]_ZERO$",
                        "^FMIN_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMINNM_ZPZI_[HSD]_UNDEF$", "^FMINNM_ZPZI_[HSD]_ZERO$",
                        "^FMINNM_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FMINNM_ZPZZ_[HSD]_UNDEF$", "^FMINNM_ZPZZ_[HSD]_ZERO$",
                        "^FMINNM_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINNMP_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINNMV_VPZ_H)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINNMV_VPZ_S)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINNMV_VPZ_D)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FMINP_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINV_VPZ_H)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINV_VPZ_S)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs FMINV_VPZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLA_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMLA_ZPZZZ_[HSD]_UNDEF$", "^FMLA_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALB_ZZZI)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALB_ZZZI_SHH)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALB_ZZZ)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALB_ZZZ_SHH)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBB_ZZZI)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBB_ZZZ)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBT_ZZZI)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLBT_ZZZ)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTB_ZZZI)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTB_ZZZ)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALLTT_ZZZI)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALLTT_ZZZ)>;
def : InstRW<[MONAKAWrite_7c_FL], (instrs FMLALT_ZZZI)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALT_ZZZI_SHH)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLALT_ZZZ)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMLALT_ZZZ_SHH)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMLS_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMLS_ZPZZZ_[HSD]_UNDEF$", "^FMLS_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLSLB_ZZZI_SHH)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLSLB_ZZZ_SHH)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs FMLSLT_ZZZI_SHH)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FMLSLT_ZZZ_SHH)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FMSB_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMUL_ZPZI_[HSD]_UNDEF$", "^FMUL_ZPZI_[HSD]_ZERO$",
                        "^FMUL_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FMUL_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMUL_ZPZZ_[HSD]_UNDEF$", "^FMUL_ZPZZ_[HSD]_ZERO$",
                        "^FMUL_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FMUL_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FMULX_ZPZZ_[HSD]_UNDEF$", "^FMULX_ZPZZ_[HSD]_ZERO$",
                        "^FMULX_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FNEG_ZPmZ_[HSD]$", "^FNEG_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FNMAD_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FNMLA_ZPZZZ_[HSD]_UNDEF$", "^FNMLA_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FNMLS_ZPZZZ_[HSD]_UNDEF$", "^FNMLS_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FNMSB_ZPmZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs FRECPE_ZZ_H)>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^FRECPE_ZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FRECPS_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^FRECPX_ZPmZ_[HSD]$", "^FRECPX_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTA_ZPmZ_[HSD]$", "^FRINTA_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTI_ZPmZ_[HSD]$", "^FRINTI_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTM_ZPmZ_[HSD]$", "^FRINTM_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTN_ZPmZ_[HSD]$", "^FRINTN_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTP_ZPmZ_[HSD]$", "^FRINTP_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTX_ZPmZ_[HSD]$", "^FRINTX_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FRINTZ_ZPmZ_[HSD]$", "^FRINTZ_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL_blk], (instregex "^FRSQRTE_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL_blk], (instregex "^FRSQRTS_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FSCALE_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_48c_FLA_blk],
             (instrs FSQRT_ZPmZ_H, FSQRT_ZPmZ_H_UNDEF)>;
def : InstRW<[MONAKAWrite_40c_FLA_blk],
             (instrs FSQRT_ZPmZ_S, FSQRT_ZPmZ_S_UNDEF)>;
def : InstRW<[MONAKAWrite_68c_FLA_blk],
             (instrs FSQRT_ZPmZ_D, FSQRT_ZPmZ_D_UNDEF)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSUB_ZPZI_[HSD]_UNDEF$", "^FSUB_ZPZI_[HSD]_ZERO$",
                        "^FSUB_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSUB_ZPZZ_[HSD]_UNDEF$", "^FSUB_ZPZZ_[HSD]_ZERO$",
                        "^FSUB_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FSUB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSUBR_ZPZI_[HSD]_UNDEF$", "^FSUBR_ZPZI_[HSD]_ZERO$",
                        "^FSUBR_ZPmI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^FSUBR_ZPZZ_[HSD]_ZERO$", "^FSUBR_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^FTMAD_ZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^FTSMUL_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^FTSSEL_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_9c_FLA_blk], (instregex "^HISTCNT_ZPzZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA_blk], (instrs HISTSEG_ZZZ)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs INCB_XPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs INCD_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs INCD_ZPiI)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs INCH_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs INCH_ZPiI)>;
def : InstRW<[MONAKAWrite_6c_EX_EXA_PRX_u2], (instregex "^INCP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs INCP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2], (instregex "^INCP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs INCW_XPiI)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs INCW_ZPiI)>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL_u1], (instregex "^INDEX_IR_[BH]$")>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1], (instregex "^INDEX_IR_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^INDEX_II_[BH]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^INDEX_II_[SD]$")>;
def : InstRW<[MONAKAWrite_8c_EXAB_FL_u1], (instregex "^INDEX_RI_[BH]$")>;
def : InstRW<[MONAKAWrite_7c_EXAB_FL_u1], (instregex "^INDEX_RI_[SD]$")>;
def : InstRW<[MONAKAWrite_13c_EXAB2_FL2_u2], (instregex "^INDEX_RR_[BH]$")>;
def : InstRW<[MONAKAWrite_12c_EXAB2_FL2_u2], (instregex "^INDEX_RR_[SD]$")>;
def : InstRW<[MONAKAWrite_8c_EXA_FLA_u1], (instregex "^INSR_ZR_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^INSR_ZV_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXAB_FL_FLA_u2],
             (instregex "^LASTA_RPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^LASTA_VPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXAB_FL_FLA_u2],
             (instregex "^LASTB_RPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA], (instregex "^LASTB_VPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1B_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1B_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1B_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1B)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1B_S_SXTW, GLD1B_S_UXTW)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1B_D, GLD1B_D_SXTW, GLD1B_D_UXTW)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1B_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1B_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1D)>;
def : InstRW<[MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1D, GLD1D_SCALED, GLD1D_SXTW, GLD1D_SXTW_SCALED,
                     GLD1D_UXTW, GLD1D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1H_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1H_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1H_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1H)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1H_S_SXTW, GLD1H_S_SXTW_SCALED, GLD1H_S_UXTW,
                     GLD1H_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1H_D, GLD1H_D_SCALED, GLD1H_D_SXTW, GLD1H_D_SXTW_SCALED,
                     GLD1H_D_UXTW, GLD1H_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1H_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1H_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1RB_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RB_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RD_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1RH_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RH_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_B_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_B)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_D)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_H_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_H)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_W_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RQ_W)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1RSB_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1RSH_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RSW_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1RW_D_IMM, LD1RW_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1SB_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1SB_[HSD]$")>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1SB_S_SXTW, GLD1SB_S_UXTW)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1SB_D, GLD1SB_D_SXTW, GLD1SB_D_UXTW)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1SB_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1SB_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1SH_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LD1SH_[SD]$")>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1SH_S_SXTW, GLD1SH_S_SXTW_SCALED, GLD1SH_S_UXTW,
                     GLD1SH_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1SH_D, GLD1SH_D_SCALED, GLD1SH_D_SXTW,
                     GLD1SH_D_SXTW_SCALED, GLD1SH_D_UXTW,
                     GLD1SH_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1SH_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1SH_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1SW_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1SW_D)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1SW_D, GLD1SW_D_SCALED, GLD1SW_D_SXTW,
                     GLD1SW_D_SXTW_SCALED, GLD1SW_D_UXTW,
                     GLD1SW_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1SW_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1W_D_IMM, LD1W_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LD1W, LD1W_D)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLD1W_SXTW, GLD1W_SXTW_SCALED, GLD1W_UXTW,
                     GLD1W_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLD1W_D, GLD1W_D_SCALED, GLD1W_D_SXTW, GLD1W_D_SXTW_SCALED,
                     GLD1W_D_UXTW, GLD1W_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLD1W_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLD1W_D_IMM)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2B_IMM)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2B)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2D_IMM)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2D)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2H_IMM)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2H)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2W_IMM)>;
def : InstRW<[MONAKAWrite_24c_EAGAB2_FLA2], (instrs LD2W)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3B_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3B)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3D_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3D)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3H_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3H)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3W_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB3_FL3_FLA3], (instrs LD3W)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4B_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4B)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4D_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4D)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4H_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4H)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4W_IMM)>;
def : InstRW<[MONAKAWrite_26c_EAGAB4_FL4_FLA4], (instrs LD4W)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDFF1B_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDFF1B)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1B_S_SXTW, GLDFF1B_S_UXTW)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1B_D, GLDFF1B_D_SXTW, GLDFF1B_D_UXTW)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLDFF1B_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1B_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDFF1D)>;
def : InstRW<[MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1D, GLDFF1D_SCALED, GLDFF1D_SXTW, GLDFF1D_SXTW_SCALED,
                     GLDFF1D_UXTW, GLDFF1D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLDFF1D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDFF1H_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDFF1H)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1H_S_SXTW, GLDFF1H_S_SXTW_SCALED, GLDFF1H_S_UXTW,
                     GLDFF1H_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1H_D, GLDFF1H_D_SCALED, GLDFF1H_D_SXTW,
                     GLDFF1H_D_SXTW_SCALED, GLDFF1H_D_UXTW,
                     GLDFF1H_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLDFF1H_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1H_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDFF1SB_[HSD]$")>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1SB_S_SXTW, GLDFF1SB_S_UXTW)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1SB_D, GLDFF1SB_D_SXTW, GLDFF1SB_D_UXTW)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1],
             (instrs GLDFF1SB_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1SB_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDFF1SH_[SD]$")>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1SH_S_SXTW, GLDFF1SH_S_SXTW_SCALED, GLDFF1SH_S_UXTW,
                     GLDFF1SH_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1SH_D, GLDFF1SH_D_SCALED, GLDFF1SH_D_SXTW,
                     GLDFF1SH_D_SXTW_SCALED, GLDFF1SH_D_UXTW,
                     GLDFF1SH_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1],
             (instrs GLDFF1SH_S_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1SH_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDFF1SW_D)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1SW_D, GLDFF1SW_D_SCALED, GLDFF1SW_D_SXTW,
                     GLDFF1SW_D_SXTW_SCALED, GLDFF1SW_D_UXTW,
                     GLDFF1SW_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1SW_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDFF1W, LDFF1W_D)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs GLDFF1W_SXTW, GLDFF1W_SXTW_SCALED, GLDFF1W_UXTW,
                     GLDFF1W_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs GLDFF1W_D, GLDFF1W_D_SCALED, GLDFF1W_D_SXTW,
                     GLDFF1W_D_SXTW_SCALED, GLDFF1W_D_UXTW,
                     GLDFF1W_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STF_u1], (instrs GLDFF1W_IMM)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STF_u1], (instrs GLDFF1W_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDNF1B_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNF1B_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNF1D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDNF1H_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNF1H_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDNF1SB_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instregex "^LDNF1SH_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNF1SW_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNF1W_D_IMM, LDNF1W_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1B_ZRI)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1B_ZRR)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1B_ZZR_S)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1B_ZZR_D)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1D_ZRI)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1D_ZRR)>;
def : InstRW<[MONAKAWrite_14c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1D_ZZR_D)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1H_ZRI)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1H_ZRR)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1H_ZZR_S)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1H_ZZR_D)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1SB_ZZR_S)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1SB_ZZR_D)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1SH_ZZR_S)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1SH_ZZR_D)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1SW_ZZR_D)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1W_ZRI)>;
def : InstRW<[MONAKAWrite_6c_EAGAB], (instrs LDNT1W_ZRR)>;
def : InstRW<[MONAKAWrite_16c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs LDNT1W_ZZR_S)>;
def : InstRW<[MONAKAWrite_14c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs LDNT1W_ZZR_D)>;
def : InstRW<[MONAKAWrite_6c_EAGA], (instrs LDR_PXI)>;
def : InstRW<[MONAKAWrite_6c_EAGA], (instrs LDR_ZXI)>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^LSL_ZPZI_[BHSD]_UNDEF$", "^LSL_ZPZI_[BHSD]_ZERO$",
                        "^LSL_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSL_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^LSL_ZPZZ_[BHSD]_UNDEF$", "^LSL_ZPZZ_[BHSD]_ZERO$",
                        "^LSL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSL_WIDE_ZPmZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSL_WIDE_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^LSR_ZPZI_[BHSD]_UNDEF$", "^LSR_ZPZI_[BHSD]_ZERO$",
                        "^LSR_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSR_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL],
             (instregex "^LSR_ZPZZ_[BHSD]_UNDEF$", "^LSR_ZPZZ_[BHSD]_ZERO$",
                        "^LSR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSR_WIDE_ZPmZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSR_WIDE_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^LSRR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs LUT2_B, LUTI2_ZZZI_B)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs LUT2_H, LUTI2_ZZZI_H)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs LUT4_B, LUTI4_ZZZI_B)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs LUT4_H, LUTI4_ZZZI_H)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instrs LUTI4_Z2ZZI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^MAD_ZPmZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_13c_FLA_PRX_blk8_u1],
             (instregex "^MATCH_PPzZZ_[BH]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^MLA_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MLA_ZPZZZ_[BHSD]_UNDEF$", "^MLA_ZPmZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^MLS_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MLS_ZPZZZ_[BHSD]_UNDEF$", "^MLS_ZPmZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^MOVPRFX_ZPmZ_[BHSD]$", "^MOVPRFX_ZPzZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs MOVPRFX_ZZ)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^MSB_ZPmZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MUL_ZI_[BHSD]$", "^MUL_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^MUL_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^MUL_ZPZZ_[BHSD]_UNDEF$", "^MUL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^MUL_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs NAND_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs NANDS_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs NBSL_ZZZZ)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^NEG_ZPmZ_[BHSD]$", "^NEG_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_13c_FLA_PRX_blk8_u1],
             (instregex "^NMATCH_PPzZZ_[BH]$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs NOR_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs NORS_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^NOT_ZPmZ_[BHSD]$", "^NOT_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs ORN_PPzPP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs ORNS_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs ORR_ZI, ORR_ZI_PSEUDO)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs ORR_PPzPP)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^ORR_ZPZZ_[BHSD]_ZERO$", "^ORR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs ORR_ZZZ)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs ORRS_PPzPP)>;
def : InstRW<[MONAKAWrite_23c_FL6_FLA], (instrs ORV_VPZ_B)>;
def : InstRW<[MONAKAWrite_20c_FL5_FLA], (instrs ORV_VPZ_H)>;
def : InstRW<[MONAKAWrite_17c_FL4_FLA], (instrs ORV_VPZ_S)>;
def : InstRW<[MONAKAWrite_13c_FL3_FLA], (instrs ORV_VPZ_D)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs PFALSE)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs PFIRST_B)>;
def : InstRW<[MONAKAWrite_4c_FLA], (instrs PMUL_ZZZ_B)>;
def : InstRW<[MONAKAWrite_4c_FLA], (instregex "^PMULLB_ZZZ_[HDQ]$")>;
def : InstRW<[MONAKAWrite_4c_FLA], (instregex "^PMULLT_ZZZ_[HDQ]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^PNEXT_[BHSD]$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFB_PRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFB_PRR)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs PRFB_S_SXTW_SCALED, PRFB_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs PRFB_D_SCALED, PRFB_D_SXTW_SCALED, PRFB_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STF_u1], (instrs PRFB_S_PZI)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STF_u1], (instrs PRFB_D_PZI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFD_PRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFD_PRR)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instregex "^PRFD_[SD]_SXTW_SCALED$", "^PRFD_[SD]_UXTW_SCALED$")>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs PRFD_D_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF_u1],
             (instregex "^PRFD_[SD]_PZI$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFH_PRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFH_PRR)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs PRFH_S_SXTW_SCALED, PRFH_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs PRFH_D_SCALED, PRFH_D_SXTW_SCALED, PRFH_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STF_u1], (instrs PRFH_S_PZI)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STF_u1], (instrs PRFH_D_PZI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFW_PRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB], (instrs PRFW_PRR)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STEA_STF_u1],
             (instrs PRFW_S_SXTW_SCALED, PRFW_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF_u1],
             (instrs PRFW_D_SCALED, PRFW_D_SXTW_SCALED, PRFW_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_6c_EAGA2_EAGB2_EAGC_STF_u1], (instrs PRFW_S_PZI)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STF_u1], (instrs PRFW_D_PZI)>;
def : InstRW<[MONAKAWrite_3c_PRX],
             (instrs PTEST_PP, PTEST_PP_ANY, PTEST_PP_FIRST)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^PTRUE_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^PTRUES_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs PUNPKHI_PP)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs PUNPKLO_PP)>;
def : InstRW<[MONAKAWrite_6c_FL2], (instregex "^RADDHNB_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL2], (instregex "^RADDHNT_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs RAX1_ZZZ_D)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^RBIT_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs RDFFR_PPz)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs RDFFR_P)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs RDFFRS_PPz)>;
def : InstRW<[MONAKAWrite_1c_EX], (instrs RDVLI_XI)>;
def : InstRW<[MONAKAWrite_1c_PRX], (instregex "^REV_PP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^REV_ZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^REVB_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^REVH_ZPmZ_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs REVW_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^RSHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_10c_FL2], (instregex "^RSHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instregex "^RSUBHNB_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL2], (instregex "^RSUBHNT_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL2], (instregex "^SABA_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FL2], (instregex "^SABALB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^SABALT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SABD_ZPZZ_[BHSD]_UNDEF$", "^SABD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SABDLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SABDLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_7c_FL2], (instregex "^SADALP_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SADDLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SADDLBT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SADDLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_29c_FL6_FLA], (instrs SADDV_VPZ_B)>;
def : InstRW<[MONAKAWrite_24c_FL5_FLA], (instrs SADDV_VPZ_H)>;
def : InstRW<[MONAKAWrite_18c_FL4_FLA], (instrs SADDV_VPZ_S)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SADDWB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SADDWT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SBCLB_ZZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SBCLT_ZZZ_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs SCVTF_ZPmZ_DtoD, SCVTF_ZPmZ_DtoD_UNDEF, SCVTF_ZPmZ_DtoH,
                     SCVTF_ZPmZ_DtoH_UNDEF, SCVTF_ZPmZ_DtoS,
                     SCVTF_ZPmZ_DtoS_UNDEF, SCVTF_ZPmZ_HtoH,
                     SCVTF_ZPmZ_HtoH_UNDEF, SCVTF_ZPmZ_StoD,
                     SCVTF_ZPmZ_StoD_UNDEF, SCVTF_ZPmZ_StoH,
                     SCVTF_ZPmZ_StoH_UNDEF, SCVTF_ZPmZ_StoS,
                     SCVTF_ZPmZ_StoS_UNDEF)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk],
             (instrs SDIV_ZPZZ_S_UNDEF, SDIV_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_36c_FLA_blk],
             (instrs SDIV_ZPZZ_D_UNDEF, SDIV_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk], (instrs SDIVR_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_36c_FLA_blk], (instrs SDIVR_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs SDOT_ZZZI_BtoS, SDOT_ZZZI_HtoD)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SDOT_ZZZ_BtoS, SDOT_ZZZ_HtoD)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instrs SEL_PPPP)>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SEL_ZPZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SHADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^SHSUB_ZPZZ_[BHSD]_UNDEF$", "^SHSUB_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SHSUBR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SLI_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SM4E_ZZZ_S)>;
def : InstRW<[MONAKAWrite_8c_FLA], (instrs SM4EKEY_ZZZ_S)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMAX_ZI_[BHSD]$", "^SMAX_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMAX_ZPZZ_[BHSD]_UNDEF$", "^SMAX_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SMAXP_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs SMAXV_VPZ_B)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs SMAXV_VPZ_H)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs SMAXV_VPZ_S)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs SMAXV_VPZ_D)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMIN_ZI_[BHSD]$", "^SMIN_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SMIN_ZPZZ_[BHSD]_UNDEF$", "^SMIN_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^SMINP_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs SMINV_VPZ_B)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs SMINV_VPZ_H)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs SMINV_VPZ_S)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs SMINV_VPZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLALB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SMLALB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLALT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLALT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLSLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SMLSLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLSLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMLSLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs SMMLA_ZZZ)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SMULH_ZPZZ_[BHSD]_UNDEF$", "^SMULH_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SMULH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMULLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SMULLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMULLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SMULLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_7c_FLA],
             (instregex "^SPLICE_ZPZZ_[BHSD]$", "^SPLICE_ZPZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQABS_ZPmZ_[BHSD]$", "^SQABS_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQADD_ZI_[BHSD]$", "^SQADD_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQADD_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQCADD_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQDECB_XPiI, SQDECB_XPiWdI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQDECD_XPiI, SQDECD_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQDECD_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQDECH_XPiI, SQDECH_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQDECH_ZPiI)>;
def : InstRW<[MONAKAWrite_5c_EX_EXA_PRX_u2],
             (instregex "^SQDECP_XPWd_[BHSD]$", "^SQDECP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs SQDECP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2],
             (instregex "^SQDECP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQDECW_XPiI, SQDECW_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQDECW_ZPiI)>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLALB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_10c_FL2], (instregex "^SQDMLALB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLALBT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLALT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLALT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLSLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_10c_FL2], (instregex "^SQDMLSLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLSLBT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLSLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQDMLSLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQDMULH_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQDMULH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQDMULLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQDMULLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQDMULLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQDMULLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQINCB_XPiI, SQINCB_XPiWdI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQINCD_XPiI, SQINCD_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQINCD_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQINCH_XPiI, SQINCH_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQINCH_ZPiI)>;
def : InstRW<[MONAKAWrite_5c_EX_EXA_PRX_u2],
             (instregex "^SQINCP_XPWd_[BHSD]$", "^SQINCP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs SQINCP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2],
             (instregex "^SQINCP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs SQINCW_XPiI, SQINCW_XPiWdI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs SQINCW_ZPiI)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQNEG_ZPmZ_[BHSD]$", "^SQNEG_ZPmZ_[BHSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQRDCMLAH_ZZZI_[HS]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQRDCMLAH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQRDMLAH_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQRDMLAH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQRDMLSH_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQRDMLSH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^SQRDMULH_ZZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQRDMULH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_FL2],
             (instregex "^SQRSHL_ZPZZ_[BHSD]_UNDEF$", "^SQRSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instregex "^SQRSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQRSHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instregex "^SQRSHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^SQRSHRUNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instregex "^SQRSHRUNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQSHL_ZPZI_[BHSD]_UNDEF$", "^SQSHL_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQSHL_ZPZZ_[BHSD]_UNDEF$", "^SQSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQSHLU_ZPZI_[BHSD]_ZERO$", "^SQSHLU_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^SQSHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSHRUNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^SQSHRUNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^SQSUB_ZI_[BHSD]$", "^SQSUB_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSUB_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSUB_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SQSUBR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SQXTNB_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTNT_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SQXTUNB_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SQXTUNT_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SRHADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SRI_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instregex "^SRSHL_ZPZZ_[BHSD]_UNDEF$", "^SRSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^SRSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instregex "^SRSHR_ZPZI_[BHSD]_ZERO$", "^SRSHR_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_FL3], (instregex "^SRSRA_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SSHLLB_ZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SSHLLT_ZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instregex "^SSRA_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SSUBLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SSUBLBT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SSUBLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SSUBLTB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SSUBWB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SSUBWT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instregex "^ST1B_[HSD]_IMM$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1B_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instregex "^ST1B_[HSD]$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1B)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STEA2_STF4_u2],
             (instrs SST1B_S_SXTW, SST1B_S_UXTW)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs SST1B_D, SST1B_D_SXTW, SST1B_D_UXTW)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STF4_u2], (instrs SST1B_S_IMM)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF2_u1], (instrs SST1B_D_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1D_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1D)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs SST1D, SST1D_SCALED, SST1D_SXTW, SST1D_SXTW_SCALED,
                     SST1D_UXTW, SST1D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF2_u1], (instrs SST1D_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instregex "^ST1H_[SD]_IMM$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1H_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instregex "^ST1H_[SD]$")>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1H)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STEA2_STF4_u2],
             (instrs SST1H_S_SXTW, SST1H_S_SXTW_SCALED, SST1H_S_UXTW,
                     SST1H_S_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs SST1H_D, SST1H_D_SCALED, SST1H_D_SXTW, SST1H_D_SXTW_SCALED,
                     SST1H_D_UXTW, SST1H_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STF4_u2], (instrs SST1H_S_IMM)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF2_u1], (instrs SST1H_D_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1W_D_IMM, ST1W_IMM)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs ST1W, ST1W_D)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STEA2_STF4_u2],
             (instrs SST1W_SXTW, SST1W_SXTW_SCALED, SST1W_UXTW,
                     SST1W_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs SST1W_D, SST1W_D_SCALED, SST1W_D_SXTW, SST1W_D_SXTW_SCALED,
                     SST1W_D_UXTW, SST1W_D_UXTW_SCALED)>;
def : InstRW<[MONAKAWrite_5c_EAGA4_EAGB4_EAGC2_STF4_u2], (instrs SST1W_IMM)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STF2_u1], (instrs SST1W_D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2B_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2B)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2D_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2D)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2H_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2H)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2W_IMM)>;
def : InstRW<[MONAKAWrite_6c_EAG2_FLA2_STF2_u4], (instrs ST2W)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3B_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3B)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3D_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3D)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3H_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3H)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3W_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG3_FL4_FLA2_STF3_u9], (instrs ST3W)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4B_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4B)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4D_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4D)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4H_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4H)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4W_IMM)>;
def : InstRW<[MONAKAWrite_8c_EAG4_FL4_FLA4_STF4_u12], (instrs ST4W)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1B_ZRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1B_ZRR)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs STNT1B_ZZR_S)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF2_u1],
             (instrs STNT1B_ZZR_D)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1D_ZRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1D_ZRR)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF2_u1],
             (instrs STNT1D_ZZR_D)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1H_ZRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1H_ZRR)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs STNT1H_ZZR_S)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF2_u1],
             (instrs STNT1H_ZZR_D)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1W_ZRI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STNT1W_ZRR)>;
def : InstRW<[MONAKAWrite_5c_EAGA2_EAGB2_EAGC_STEA_STF2_u1],
             (instrs STNT1W_ZZR_S)>;
def : InstRW<[MONAKAWrite_5c_EAGA_EAGB_EAGC_STEA_STF2_u1],
             (instrs STNT1W_ZZR_D)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STR_PXI)>;
def : InstRW<[MONAKAWrite_Xc_EAGAB_STF_u1], (instrs STR_ZXI)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SUB_ZI_[BHSD]$", "^SUB_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SUB_ZPZZ_[BHSD]_ZERO$", "^SUB_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SUB_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^SUBHNB_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^SUBHNT_ZZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SUBR_ZI_[BHSD]$", "^SUBR_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SUBR_ZPZZ_[BHSD]_ZERO$", "^SUBR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs SUDOT_ZZZI)>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^SUNPKHI_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^SUNPKLO_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^SUQADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SXTB_ZPmZ_[HSD]$", "^SXTB_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^SXTH_ZPmZ_[SD]$", "^SXTH_ZPmZ_[SD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs SXTW_ZPmZ_D, SXTW_ZPmZ_D_UNDEF)>;
def : InstRW<[MONAKAWrite_8c_FL_FLA2],
             (instregex "^TBL_ZZZZ_[BHSD]$", "^TBL_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL_FLA], (instregex "^TBX_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^TRN1_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^TRN1_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^TRN2_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^TRN2_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL2], (instregex "^UABA_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_7c_FL2], (instregex "^UABALB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^UABALT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UABD_ZPZZ_[BHSD]_UNDEF$", "^UABD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UABDLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UABDLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_7c_FL2], (instregex "^UADALP_ZPmZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UADDLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UADDLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_29c_FL6_FLA], (instrs UADDV_VPZ_B)>;
def : InstRW<[MONAKAWrite_24c_FL5_FLA], (instrs UADDV_VPZ_H)>;
def : InstRW<[MONAKAWrite_18c_FL4_FLA], (instrs UADDV_VPZ_S)>;
def : InstRW<[MONAKAWrite_13c_FL3_FLA], (instrs UADDV_VPZ_D)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UADDWB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UADDWT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs UCVTF_ZPmZ_DtoD, UCVTF_ZPmZ_DtoD_UNDEF, UCVTF_ZPmZ_DtoH,
                     UCVTF_ZPmZ_DtoH_UNDEF, UCVTF_ZPmZ_DtoS,
                     UCVTF_ZPmZ_DtoS_UNDEF, UCVTF_ZPmZ_HtoH,
                     UCVTF_ZPmZ_HtoH_UNDEF, UCVTF_ZPmZ_StoD,
                     UCVTF_ZPmZ_StoD_UNDEF, UCVTF_ZPmZ_StoH,
                     UCVTF_ZPmZ_StoH_UNDEF, UCVTF_ZPmZ_StoS,
                     UCVTF_ZPmZ_StoS_UNDEF)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk],
             (instrs UDIV_ZPZZ_S_UNDEF, UDIV_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_36c_FLA_blk],
             (instrs UDIV_ZPZZ_D_UNDEF, UDIV_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_28c_FLA_blk], (instrs UDIVR_ZPmZ_S)>;
def : InstRW<[MONAKAWrite_36c_FLA_blk], (instrs UDIVR_ZPmZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs UDOT_ZZZI_BtoS, UDOT_ZZZI_HtoD)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UDOT_ZZZ_BtoS, UDOT_ZZZ_HtoD)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UHADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL],
             (instregex "^UHSUB_ZPZZ_[BHSD]_UNDEF$", "^UHSUB_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UHSUBR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMAX_ZI_[BHSD]$", "^UMAX_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMAX_ZPZZ_[BHSD]_UNDEF$", "^UMAX_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^UMAXP_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs UMAXV_VPZ_B)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs UMAXV_VPZ_H)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs UMAXV_VPZ_S)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs UMAXV_VPZ_D)>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMIN_ZI_[BHSD]$", "^UMIN_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UMIN_ZPZZ_[BHSD]_UNDEF$", "^UMIN_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instregex "^UMINP_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs UMINV_VPZ_B)>;
def : InstRW<[MONAKAWrite_11c_FL2_FLA], (instrs UMINV_VPZ_H)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs UMINV_VPZ_S)>;
def : InstRW<[MONAKAWrite_10c_FL2_FLA], (instrs UMINV_VPZ_D)>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLALB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UMLALB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLALT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLALT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLSLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UMLSLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLSLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMLSLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs UMMLA_ZZZ)>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UMULH_ZPZZ_[BHSD]_UNDEF$", "^UMULH_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UMULH_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMULLB_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UMULLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMULLT_ZZZI_[SD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instregex "^UMULLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UQADD_ZI_[BHSD]$", "^UQADD_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQADD_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQDECB_WPiI, UQDECB_XPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQDECD_WPiI, UQDECD_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQDECD_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQDECH_WPiI, UQDECH_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQDECH_ZPiI)>;
def : InstRW<[MONAKAWrite_5c_EX_EXA_PRX_u2],
             (instregex "^UQDECP_WP_[BHSD]$", "^UQDECP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs UQDECP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2],
             (instregex "^UQDECP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQDECW_WPiI, UQDECW_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQDECW_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQINCB_WPiI, UQINCB_XPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQINCD_WPiI, UQINCD_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQINCD_ZPiI)>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQINCH_WPiI, UQINCH_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQINCH_ZPiI)>;
def : InstRW<[MONAKAWrite_5c_EX_EXA_PRX_u2],
             (instregex "^UQINCP_WP_[BHSD]$", "^UQINCP_XP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_10c_EXA_EXAB_FL_PRX_u2], (instrs UQINCP_ZP_H)>;
def : InstRW<[MONAKAWrite_9c_EXA_EXAB_FL_PRX_u2],
             (instregex "^UQINCP_ZP_[SD]$")>;
def : InstRW<[MONAKAWrite_2c_EX], (instrs UQINCW_WPiI, UQINCW_XPiI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs UQINCW_ZPiI)>;
def : InstRW<[MONAKAWrite_9c_FL2],
             (instregex "^UQRSHL_ZPZZ_[BHSD]_UNDEF$", "^UQRSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instregex "^UQRSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_FL2], (instregex "^UQRSHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_11c_FL2], (instregex "^UQRSHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UQSHL_ZPZI_[BHSD]_UNDEF$", "^UQSHL_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UQSHL_ZPZZ_[BHSD]_UNDEF$", "^UQSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQSHRNB_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_7c_FL], (instregex "^UQSHRNT_ZZI_[BHS]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instregex "^UQSUB_ZI_[BHSD]$", "^UQSUB_ZI_[BHSD]_PSEUDO$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQSUB_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQSUB_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^UQSUBR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instregex "^UQXTNB_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^UQXTNT_ZZ_[BHS]$")>;
def : InstRW<[MONAKAWrite_3c_FL], (instrs URECPE_ZPmZ_S, URECPE_ZPmZ_S_UNDEF)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^URHADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instregex "^URSHL_ZPZZ_[BHSD]_UNDEF$", "^URSHL_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2], (instregex "^URSHLR_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_8c_FL2],
             (instregex "^URSHR_ZPZI_[BHSD]_ZERO$", "^URSHR_ZPmI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL],
             (instrs URSQRTE_ZPmZ_S, URSQRTE_ZPmZ_S_UNDEF)>;
def : InstRW<[MONAKAWrite_10c_FL3], (instregex "^URSRA_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs USDOT_ZZZI)>;
def : InstRW<[MONAKAWrite_5c_FL], (instrs USDOT_ZZZ)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^USHLLB_ZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^USHLLT_ZZI_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL], (instrs USMMLA_ZZZ)>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^USQADD_ZPmZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FL2], (instregex "^USRA_ZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^USUBLB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^USUBLT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^USUBWB_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_5c_FL], (instregex "^USUBWT_ZZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^UUNPKHI_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^UUNPKLO_ZZ_[HSD]$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UXTB_ZPmZ_[HSD]$", "^UXTB_ZPmZ_[HSD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_2c_FL],
             (instregex "^UXTH_ZPmZ_[SD]$", "^UXTH_ZPmZ_[SD]_UNDEF$")>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs UXTW_ZPmZ_D, UXTW_ZPmZ_D_UNDEF)>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^UZP1_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^UZP1_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^UZP2_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^UZP2_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILEGE_PWW_[BHSD]$", "^WHILEGE_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILEGT_PWW_[BHSD]$", "^WHILEGT_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILEHI_PWW_[BHSD]$", "^WHILEHI_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILEHS_PWW_[BHSD]$", "^WHILEHS_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILELE_PWW_[BHSD]$", "^WHILELE_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILELO_PWW_[BHSD]$", "^WHILELO_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILELS_PWW_[BHSD]$", "^WHILELS_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1],
             (instregex "^WHILELT_PWW_[BHSD]$", "^WHILELT_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1], (instregex "^WHILERW_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_9c_EXA_PRX_u1], (instregex "^WHILEWR_PXX_[BHSD]$")>;
def : InstRW<[MONAKAWrite_1c_PRX], (instrs WRFFR)>;
def : InstRW<[MONAKAWrite_4c_FL], (instregex "^XAR_ZZZI_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^ZIP1_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^ZIP1_ZZZ_[BHSD]$")>;
def : InstRW<[MONAKAWrite_3c_PRX], (instregex "^ZIP2_PPP_[BHSD]$")>;
def : InstRW<[MONAKAWrite_6c_FLA], (instregex "^ZIP2_ZZZ_[BHSD]$")>;

def : InstRW<[MONAKAWrite_1c_EX], (instrs COPY)>;
def : InstRW<[MONAKAWrite_2c_FL], (instrs EON_ZZZ, NAND_ZZZ, NOR_ZZZ)>;
def : InstRW<[MONAKAWrite_1c_EX],
             (instrs ADDWrr, ADDXrr, ADDSWrr, ADDSXrr,
                     SUBWrr, SUBXrr, SUBSWrr, SUBSXrr,
                     ANDWrr, ANDXrr, ANDSWrr, ANDSXrr,
                     BICWrr, BICXrr, BICSWrr, BICSXrr,
                     EONWrr, EONXrr, EORWrr, EORXrr,
                     ORNWrr, ORNXrr, ORRWrr, ORRXrr)>;

// Default estimates for instructions without an explicit InstRW.
def : SchedAlias<WriteImm, MONAKAWrite_1c_EX>;
def : SchedAlias<WriteI, MONAKAWrite_1c_EX>;
def : SchedAlias<WriteISReg, MONAKAWrite_2c_EX>;
def : SchedAlias<WriteIEReg, MONAKAWrite_2c_EX>;
def : SchedAlias<WriteExtr, MONAKAWrite_4c_EX2>;
def : SchedAlias<WriteIS, MONAKAWrite_1c_EX>;
def : SchedAlias<WriteID32, MONAKAWrite_16c_SE_blk>;
def : SchedAlias<WriteID64, MONAKAWrite_20c_SE_blk>;
def : SchedAlias<WriteIM32, MONAKAWrite_3c_EXAB>;
def : SchedAlias<WriteIM64, MONAKAWrite_3c_EXAB>;
def : SchedAlias<WriteBr, MONAKAWrite_1c_EXCD>;
def : SchedAlias<WriteBrReg, MONAKAWrite_1c_EXCD>;

def : SchedAlias<WriteAdr, MONAKAWrite_1c_EX>;
def : SchedAlias<WriteLD, MONAKAWrite_4c_EAGAB>;
def : SchedAlias<WriteLDIdx, MONAKAWrite_4c_EAGAB>;
def : SchedAlias<WriteST, MONAKAWrite_Xc_EAG_STE_u1>;
def : SchedAlias<WriteSTIdx, MONAKAWrite_Xc_EAG_STE_u1>;
def : SchedAlias<WriteSTP, MONAKAWrite_Xc_EAG_STEA_STEB_u2>;
// Together with WriteLD, match the resource usage of an integer LDP.
def : WriteRes<WriteLDHi, [MONAKAUnitEXCD]> { let Latency = 4; }

def : SchedAlias<WriteF, MONAKAWrite_5c_FL>;
def : SchedAlias<WriteFCmp, MONAKAWrite_2c_FL>;
def : SchedAlias<WriteFCvt, MONAKAWrite_3c_FL>;
def : SchedAlias<WriteFCopy, MONAKAWrite_4c_EXAB_FL_u1>;
def : SchedAlias<WriteFImm, MONAKAWrite_2c_FL>;
def : SchedAlias<WriteFMul, MONAKAWrite_5c_FL>;
def : SchedAlias<WriteFDiv, MONAKAWrite_16c_FLA_blk>;
def : SchedAlias<WriteVd, MONAKAWrite_2c_FL>;
def : SchedAlias<WriteVq, MONAKAWrite_2c_FL>;
def : SchedAlias<WriteVLD, MONAKAWrite_6c_EAGAB>;
def : SchedAlias<WriteVST, MONAKAWrite_Xc_EAG_STF_u1>;

// Estimate authenticated returns and loads using their plain counterparts.
def : InstRW<[MONAKAWrite_1c_EXCD], (instrs ERETAA, ERETAB, RETAA, RETAB)>;
def : InstRW<[MONAKAWrite_4c_EAGAB], (instrs LDRAAindexed, LDRABindexed)>;
def : InstRW<[MONAKAWriteAddr, MONAKAWrite_4c_EAGAB_EX],
             (instrs LDRAAwriteback, LDRABwriteback)>;

def : InstRW<[MONAKAWrite_1c_PRX], (instrs SETFFR)>;

}
