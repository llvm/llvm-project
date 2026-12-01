//===- AArch64SchedC1Pro.td - Arm C1Pro Scheduling Definitions -*- tablegen -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the scheduling model for the Arm C1Pro processor.
//
// Information is taken from:
//
// - Arm® C1-Pro Core Software Optimization Guide
//   Issue: 06; Revision: r1p3; Document ID: 109879_0103_06_en.
//   URL: https://support.arm.com/documentation/109879/0103/
//
// - Arm® C1-Scalable Matrix Extension 2 Software Optimization Guide
//   Issue: 0103-02; Revision: r1p3; Document ID: 111048.
//   URL: https://developer.arm.com/documentation/111048/0103
//
//===----------------------------------------------------------------------===//

def C1ProModel : SchedMachineModel {
  // Maximum number of micro-ops buffered for out-of-order execution.
  let MicroOpBufferSize = 224;
  // Maximum number of micro-ops that can issue per cycle.
  let IssueWidth = 5;
  // Representative load-to-use latency in cycles.
  let LoadLatency = 4;
  // Additional cycles charged for a branch misprediction.
  let MispredictPenalty = 10;
  // Maximum micro-ops retained in the loop buffer.
  let LoopMicroOpBufferSize = 16;
  // One requires complete instruction coverage.
  // Zero permits an incomplete model.
  let CompleteModel = 0;

  // ISA feature predicates intentionally unsupported by this model.
  list<Predicate> UnsupportedFeatures = !listconcat(SVE2p1Unsupported.F,
    SME2p1Unsupported.F);
}

let SchedModel = C1ProModel in {

// -----------------------------------------------------------------------------
// Pipeline resources.

// ProcResource widths are bounded to 8 to avoid
// unrealistic fixed-point scaling. Resource occupancy is derived from SWOG
// execution throughput and rounded when it cannot be represented exactly.
def C1ProUnitB0 : ProcResource<1>;
def C1ProUnitB1 : ProcResource<1>;
def C1ProUnitB : ProcResGroup<[C1ProUnitB0, C1ProUnitB1]>;
def C1ProUnitS0 : ProcResource<1>;
def C1ProUnitS1 : ProcResource<1>;
def C1ProUnitS : ProcResGroup<[C1ProUnitS0, C1ProUnitS1]>;
def C1ProUnitM0 : ProcResource<1>;
def C1ProUnitM1 : ProcResource<1>;
def C1ProUnitM : ProcResGroup<[C1ProUnitM0, C1ProUnitM1]>;
def C1ProUnitI : ProcResGroup<[C1ProUnitS0, C1ProUnitS1, C1ProUnitM0,
    C1ProUnitM1]>;
def C1ProUnitL0 : ProcResource<1>;
def C1ProUnitL1 : ProcResource<1>;
def C1ProUnitL01 : ProcResGroup<[C1ProUnitL0, C1ProUnitL1]>;
def C1ProUnitL2 : ProcResource<1>;
def C1ProUnitL : ProcResGroup<[C1ProUnitL0, C1ProUnitL1, C1ProUnitL2]>;
def C1ProUnitID0 : ProcResource<1>;
def C1ProUnitID1 : ProcResource<1>;
def C1ProUnitID : ProcResGroup<[C1ProUnitID0, C1ProUnitID1]>;
def C1ProUnitV0 : ProcResource<1>;
def C1ProUnitV1 : ProcResource<1>;
def C1ProUnitV : ProcResGroup<[C1ProUnitV0, C1ProUnitV1]>;
def C1ProUnitCMEVX0ALU : ProcResource<1>;
def C1ProUnitCMEVX1ALU : ProcResource<1>;
def C1ProUnitCMEVXALU : ProcResGroup<[C1ProUnitCMEVX0ALU, C1ProUnitCMEVX1ALU]>;
def C1ProUnitCMEVX0FPDOT : ProcResource<1>;
def C1ProUnitCMEVX1FPDOT : ProcResource<1>;
def C1ProUnitCMEVXFPDOT : ProcResGroup<[C1ProUnitCMEVX0FPDOT,
    C1ProUnitCMEVX1FPDOT]>;
def C1ProUnitCMEVX0MUL : ProcResource<1>;
def C1ProUnitCMEVX1MUL : ProcResource<1>;
def C1ProUnitCMEVXMUL : ProcResGroup<[C1ProUnitCMEVX0MUL, C1ProUnitCMEVX1MUL]>;
def C1ProUnitCMEPERMS : ProcResource<1>;
def C1ProUnitCMEPERMF : ProcResource<1>;
def C1ProUnitCMEPERM : ProcResGroup<[C1ProUnitCMEPERMS, C1ProUnitCMEPERMF]>;
def C1ProUnitCME : ProcResource<4>;
def C1ProUnitCMELD : ProcResource<1>;
def C1ProUnitCMEST : ProcResource<1>;
def C1ProUnitCMEMML0 : ProcResource<1>;
def C1ProUnitCMEMML1 : ProcResource<1>;
def C1ProUnitCMEMC : ProcResource<1>;
def C1ProUnitCMEPF : ProcResource<1>;
def C1ProUnitCMERNMRET : ProcResource<3>;

// -----------------------------------------------------------------------------
// Baseline AArch64 scheduling writes.

def : WriteRes<WriteBarrier, []> { let Latency = 1; }
def : WriteRes<WriteHint, []> { let Latency = 1; }
def : WriteRes<WriteLDHi, []> { let Latency = 4; let NumMicroOps = 0; }
def : WriteRes<WriteST, [C1ProUnitL01, C1ProUnitID]> { let Latency = 1; let NumMicroOps = 2; }
def : WriteRes<WriteSTIdx, [C1ProUnitL01, C1ProUnitID]> { let Latency = 1; let NumMicroOps = 2; }
def : WriteRes<WriteSTP, [C1ProUnitL01, C1ProUnitID]> { let Latency = 1; let NumMicroOps = 2; }
def : WriteRes<WriteAtomic, []> { let Unsupported = 1; }

// -----------------------------------------------------------------------------
// Baseline AArch64 scheduling reads.

def : ReadAdvance<ReadI, 0>;
def : ReadAdvance<ReadISReg, 0>;
def : ReadAdvance<ReadIEReg, 0>;
def : ReadAdvance<ReadIM, 0>;
def : ReadAdvance<ReadIMA, 0>;
def : ReadAdvance<ReadID, 0>;
def : ReadAdvance<ReadExtrHi, 0>;
def : ReadAdvance<ReadAdrBase, 0>;
def : ReadAdvance<ReadST, 0>;
def : ReadAdvance<ReadVLD, 0>;
def : ReadAdvance<ReadVMAC, 0>;
def : ReadAdvance<ReadVMACAccum, 0>;

// -----------------------------------------------------------------------------
// Reusable write resources derived from latency/throughput/pipeline tuples.

// Scheduling interpretation:
//
// - Latency is dependency latency. A consumer can use the result after this
//   many cycles. It is independent of resource occupancy.
// - Each entry in SchedWriteRes<[...]> is one unit of pipeline demand.
//   Repeating a resource increases demand on that pipeline.
// - ProcResource<N> provides N interchangeable pipeline units per cycle.
// - ReleaseAtCycles aligns one-for-one with the resource entries and
//   specifies each entry's occupancy. If omitted, each entry uses one cycle.
// - Configured in-order models mark writes occupying a resource for more
//   than one cycle as BeginGroup. This is an issue-group policy, separate
//   from the throughput and latency reported by the SWOG.
// - CPU-specific SWOG rules can also mark writes as BeginGroup when
//   the handwritten model requires it despite short resource occupancy.
// - For resource R, demand is the sum of its ReleaseAtCycles entries.
//   Resource reciprocal throughput is demand divided by ProcResource width.
// - Overall reciprocal throughput is the largest resource value and is at
//   least 1 divided by IssueWidth (ordinary writes use one micro-op).
//   Synthetic additional-result writes use zero and add no issue demand.
//   Throughput in instructions/cycle is the reciprocal of that result.
//
//   demand(R) = sum(ReleaseAtCycles[i] for entries i using R)
//
//   resource_cycles(R) = demand(R) / ProcResourceWidth(R)
//
//   issue_cycles = NumMicroOps / IssueWidth
//
//   reciprocal_throughput = max(issue_cycles, max_R(resource_cycles(R)))
//
//   throughput = 1 / reciprocal_throughput  (instructions/cycle)
//
//   More entries or longer occupancy reduce throughput; wider resources
//   increase it. None of these changes the separately specified Latency.
//
// Naming scheme: C1ProWrite_<latency>c_<count><pipeline>...[_<release>rc][_T<th
// roughput>][_U<micro-ops>][_BG].
// - 1c means result latency 1 cycle.
// - 1I means one instance of the I pipeline resource.
// - 1I_12rc means the I resource is released after 12 cycles.
// - 4L_3I_4V_4d1d2rc means L resources release after 4 cycles, I after 1, V
// after 2.
// - Mixed releases inside a resource group use the expanded per-resource cycle
// list.
// - T1p2 means throughput 1/2 instruction per cycle; T2 means 2 per cycle.
// - The T suffix is emitted only when needed to disambiguate otherwise
// identical write names.
// - U2 means an explicit two-micro-op write; one is the default.
// - BG means a CPU-specific SWOG rule forces BeginGroup.
// - Repeated resources are combined in first-seen order, e.g. 3I_4V.
def C1ProWrite_0c_NoPipe_T2 : SchedWriteRes<[]> {
  let Latency = 0;
}
def C1ProWrite_1c_1CMEPERMS_T1 : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 1;
}
def C1ProWrite_1c_1B : SchedWriteRes<[C1ProUnitB]> {
  let Latency = 1;
}
def C1ProWrite_1c_1B_1S : SchedWriteRes<[C1ProUnitB, C1ProUnitS]> {
  let Latency = 1;
}
def C1ProWrite_1c_1CMEPERMS_T2 : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 1;
}
def C1ProWrite_1c_1L01 : SchedWriteRes<[C1ProUnitL01]> {
  let Latency = 1;
}
def C1ProWrite_1c_1L01_1CME_1d2rc : SchedWriteRes<[C1ProUnitL01,
    C1ProUnitCME]> {
  let Latency = 1;
  let ReleaseAtCycles = [1, 2];
}
def C1ProWrite_1c_1L01_1ID : SchedWriteRes<[C1ProUnitL01, C1ProUnitID]> {
  let Latency = 1;
}
def C1ProWrite_1c_1L01_1ID_U2 : SchedWriteRes<[C1ProUnitL01, C1ProUnitID]> {
  let Latency = 1;
  let NumMicroOps = 2;
}
def C1ProWrite_1c_1L01_1ID_1I_1d1d2rc : SchedWriteRes<[C1ProUnitL01,
    C1ProUnitID, C1ProUnitI]> {
  let Latency = 1;
  let ReleaseAtCycles = [1, 1, 2];
}
def C1ProWrite_1c_1M : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 1;
}
def C1ProWrite_1c_1S : SchedWriteRes<[C1ProUnitS]> {
  let Latency = 1;
}
def C1ProWrite_1c_1CMERNMRET : SchedWriteRes<[C1ProUnitCMERNMRET]> {
  let Latency = 1;
}
def C1ProWrite_1c_1I : SchedWriteRes<[C1ProUnitI]> {
  let Latency = 1;
}
def C1ProWrite_2c_1CMELD_2rc : SchedWriteRes<[C1ProUnitCMELD]> {
  let Latency = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_2c_1CMEMML0_2rc : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_2c_1CMEPF_2rc : SchedWriteRes<[C1ProUnitCMEPF]> {
  let Latency = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_2c_1CMEST_2rc : SchedWriteRes<[C1ProUnitCMEST]> {
  let Latency = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_2c_1V_1L01_3rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 2;
  let ReleaseAtCycles = [3, 3];
}
def C1ProWrite_2c_1CMELD : SchedWriteRes<[C1ProUnitCMELD]> {
  let Latency = 2;
}
def C1ProWrite_2c_1CMEMML0 : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1CMEST : SchedWriteRes<[C1ProUnitCMEST]> {
  let Latency = 2;
}
def C1ProWrite_2c_1L01_1L_2d3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitL]> {
  let Latency = 2;
  let ReleaseAtCycles = [2, 3];
}
def C1ProWrite_2c_1L01_1V_2rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 2;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_2c_1M0 : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M0_Fwd1 : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M0_Fwd1_2 : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M0_Fwd4 : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1V_1L01_2rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 2;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_2c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 2;
}
def C1ProWrite_2c_1V1 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 2;
}
def C1ProWrite_2c_1I_1L01_1V_2d1d1rc : SchedWriteRes<[C1ProUnitI, C1ProUnitL01,
    C1ProUnitV]> {
  let Latency = 2;
  let ReleaseAtCycles = [2, 1, 1];
}
def C1ProWrite_2c_1L01_1I_1V_1d2d1rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 2;
  let ReleaseAtCycles = [1, 2, 1];
}
def C1ProWrite_2c_1L01_1V : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 2;
}
def C1ProWrite_2c_1L01_1V_1I_1d1d2rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 2;
  let ReleaseAtCycles = [1, 1, 2];
}
def C1ProWrite_2c_1M : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M_Fwd1 : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M_Fwd1_2 : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 2;
}
def C1ProWrite_2c_1M_1B : SchedWriteRes<[C1ProUnitM, C1ProUnitB]> {
  let Latency = 2;
}
def C1ProWrite_2c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 2;
}
def C1ProWrite_2c_1V_1L01 : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 2;
}
def C1ProWrite_3c_1L01_1I_1V_4d8d4rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 3;
  let ReleaseAtCycles = [4, 8, 4];
}
def C1ProWrite_3c_1L01_1V_4rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 3;
  let ReleaseAtCycles = [4, 4];
}
def C1ProWrite_3c_1L01_1I_1V_3d6d3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 3;
  let ReleaseAtCycles = [3, 6, 3];
}
def C1ProWrite_3c_1L01_1V_3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 3;
  let ReleaseAtCycles = [3, 3];
}
def C1ProWrite_3c_1M0 : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V1 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 3;
}
def C1ProWrite_3c_1L01_1V_1I_1d1d2rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 3;
  let ReleaseAtCycles = [1, 1, 2];
}
def C1ProWrite_3c_1M : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd3 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_1S : SchedWriteRes<[C1ProUnitV, C1ProUnitS]> {
  let Latency = 3;
}
def C1ProWrite_4c_1CMEMML0_4rc : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 4;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_4c_1CMEMML0_3rc : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 4;
  let ReleaseAtCycles = [3];
}
def C1ProWrite_4c_1CMEMML0_2rc : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF_2rc : SchedWriteRes<[C1ProUnitCMEVX0ALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_4c_1CMEVXALU_4rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_4c_1V_1L01_4rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 4;
  let ReleaseAtCycles = [4, 4];
}
def C1ProWrite_4c_1V0_2rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1CMEVX0ALU_2rc : SchedWriteRes<[C1ProUnitCMEVX0ALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1L01_1I_1V_3d6d3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 6, 3];
}
def C1ProWrite_4c_1L01_1V_3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 3];
}
def C1ProWrite_4c_1V_3rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
  let ReleaseAtCycles = [3];
}
def C1ProWrite_4c_1V_1L01_3rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 3];
}
def C1ProWrite_4c_1CMEVXALU_2rc_T5p6 : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1CMEMML0 : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEPERMF_T1 : SchedWriteRes<[C1ProUnitCMEPERMF]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEPERMS_T1 : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF : SchedWriteRes<[C1ProUnitCMEVX0ALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVXALU_2rc_T1 : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1CMEVXALU_2rc_Fwd3 : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1CMEVXALU_1CMEPERMF_2d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_4c_1CMEVXALU_1CMEPERMS_2d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_4c_1V_2rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1V_1L01_2rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL01]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_4c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1I_1L_3d2rc : SchedWriteRes<[C1ProUnitI, C1ProUnitL]> {
  let Latency = 4;
  let ReleaseAtCycles = [3, 2];
}
def C1ProWrite_4c_1L_2rc_U2 : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 4;
  let NumMicroOps = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1L_1I_2d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 3];
}
def C1ProWrite_4c_1CMEPERMS_T2 : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVXALU : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVXFPDOT : SchedWriteRes<[C1ProUnitCMEVXFPDOT]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVXMUL : SchedWriteRes<[C1ProUnitCMEVXMUL]> {
  let Latency = 4;
}
def C1ProWrite_4c_1M : SchedWriteRes<[C1ProUnitM]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd3 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEPERMF_T3 : SchedWriteRes<[C1ProUnitCMEPERMF]> {
  let Latency = 4;
}
def C1ProWrite_4c_1L : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 4;
}
def C1ProWrite_4c_1L_1I : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 4;
}
def C1ProWrite_5c_1CMEPERMF_2rc : SchedWriteRes<[C1ProUnitCMEPERMF]> {
  let Latency = 5;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_5c_1CMEVXALU_4rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 5;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_5c_1CMEMML0 : SchedWriteRes<[C1ProUnitCMEMML0]> {
  let Latency = 5;
}
def C1ProWrite_5c_1CMEVXALU_2rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 5;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_5c_1M0_1V_1d2rc : SchedWriteRes<[C1ProUnitM0, C1ProUnitV]> {
  let Latency = 5;
  let ReleaseAtCycles = [1, 2];
}
def C1ProWrite_5c_1V_1V1_2d1rc : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 5;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_5c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V1_1V_1d2rc : SchedWriteRes<[C1ProUnitV1, C1ProUnitV]> {
  let Latency = 5;
  let ReleaseAtCycles = [1, 2];
}
def C1ProWrite_5c_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 5;
}
def C1ProWrite_5c_1L_1M_2d1rc : SchedWriteRes<[C1ProUnitL, C1ProUnitM]> {
  let Latency = 5;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_5c_1L_1S_2d1rc : SchedWriteRes<[C1ProUnitL, C1ProUnitS]> {
  let Latency = 5;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_5c_1M_1L_1I_1d2d2rc : SchedWriteRes<[C1ProUnitM, C1ProUnitL,
    C1ProUnitI]> {
  let Latency = 5;
  let ReleaseAtCycles = [1, 2, 2];
}
def C1ProWrite_5c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 5;
}
def C1ProWrite_5c_1L_1I : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 5;
}
def C1ProWrite_6c_1CMEVXALU_4rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 6;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_6c_1V_4rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 6;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_6c_1V1_2rc : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 6;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_6c_1L01_1I_1V_3d6d3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 6;
  let ReleaseAtCycles = [3, 6, 3];
}
def C1ProWrite_6c_1L01_1V_3rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 6;
  let ReleaseAtCycles = [3, 3];
}
def C1ProWrite_6c_1V_3rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 6;
  let ReleaseAtCycles = [3];
}
def C1ProWrite_6c_1L_4rc : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_6c_1L_3rc : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [3];
}
def C1ProWrite_6c_1V1 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 6;
}
def C1ProWrite_6c_1I_1L_3d2rc : SchedWriteRes<[C1ProUnitI, C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [3, 2];
}
def C1ProWrite_6c_1L_2rc : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_6c_1L_1I_2d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 6;
  let ReleaseAtCycles = [2, 3];
}
def C1ProWrite_6c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 6;
}
def C1ProWrite_6c_1L : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 6;
}
def C1ProWrite_6c_1L_1I : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 6;
}
def C1ProWrite_7c_1CMEPERMF_4rc : SchedWriteRes<[C1ProUnitCMEPERMF]> {
  let Latency = 7;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_7c_1CMEVXALU_4rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 7;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_7c_1L_4rc : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 7;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_7c_1CMELD : SchedWriteRes<[C1ProUnitCMELD]> {
  let Latency = 7;
}
def C1ProWrite_7c_1CMEVXALU_1CMEPERMS_2d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 7;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_7c_1M_1M0_1V_2d1d2rc : SchedWriteRes<[C1ProUnitM, C1ProUnitM0,
    C1ProUnitV]> {
  let Latency = 7;
  let ReleaseAtCycles = [2, 1, 2];
}
def C1ProWrite_7c_1V_1V1_2d1rc : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 7;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_7c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 7;
}
def C1ProWrite_8c_1V0_8rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 8;
  let ReleaseAtCycles = [8];
}
def C1ProWrite_8c_1V0_4rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 8;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_8c_1L_1V_6d4rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [6, 4];
}
def C1ProWrite_8c_1V_4rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_8c_1V_1L_4d6rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 8;
  let ReleaseAtCycles = [4, 6];
}
def C1ProWrite_8c_1V_1V1_4d2rc : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 8;
  let ReleaseAtCycles = [4, 2];
}
def C1ProWrite_8c_1V0_2rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 8;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_8c_1L_1V_5d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [5, 3];
}
def C1ProWrite_8c_1V_1L_3d5rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 8;
  let ReleaseAtCycles = [3, 5];
}
def C1ProWrite_8c_1CMEPERMF_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEPERMF,
    C1ProUnitCMEPERMS]> {
  let Latency = 8;
}
def C1ProWrite_8c_1CMEPERMF_1CMEVX0ALU : SchedWriteRes<[C1ProUnitCMEPERMF,
    C1ProUnitCMEVX0ALU]> {
  let Latency = 8;
}
def C1ProWrite_8c_1CMEVXALU_2rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 8;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_8c_1CMEVXALU_1CMEPERMF_2d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_8c_1CMEVXMUL_2rc : SchedWriteRes<[C1ProUnitCMEVXMUL]> {
  let Latency = 8;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_8c_1M0_1V_1d2rc : SchedWriteRes<[C1ProUnitM0, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [1, 2];
}
def C1ProWrite_8c_1L_1V_2d1rc_T3p2 : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_8c_1L_1V_2d1rc_T2 : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_8c_1V_1L_1d2rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 8;
  let ReleaseAtCycles = [1, 2];
}
def C1ProWrite_9c_1CMEMML1_5rc : SchedWriteRes<[C1ProUnitCMEMML1]> {
  let Latency = 9;
  let ReleaseAtCycles = [5];
}
def C1ProWrite_9c_1CMEMML1_2rc : SchedWriteRes<[C1ProUnitCMEMML1]> {
  let Latency = 9;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_9c_1L_1V_1I_6d4d8rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 9;
  let ReleaseAtCycles = [6, 4, 8];
}
def C1ProWrite_9c_1V_1L_1I_3d5d6rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL,
    C1ProUnitI]> {
  let Latency = 9;
  let ReleaseAtCycles = [3, 5, 6];
}
def C1ProWrite_9c_1CMEMML1 : SchedWriteRes<[C1ProUnitCMEMML1]> {
  let Latency = 9;
}
def C1ProWrite_9c_1V_2rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 9;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_10c_1CMEMC_10rc : SchedWriteRes<[C1ProUnitCMEMC]> {
  let Latency = 10;
  let ReleaseAtCycles = [10];
}
def C1ProWrite_10c_1V0_4rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 10;
  let ReleaseAtCycles = [4];
}
def C1ProWrite_10c_1V_1L_6d9rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 10;
  let ReleaseAtCycles = [6, 9];
}
def C1ProWrite_10c_1L_1V_5d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 10;
  let ReleaseAtCycles = [5, 3];
}
def C1ProWrite_11c_1CMEMC_11rc : SchedWriteRes<[C1ProUnitCMEMC]> {
  let Latency = 11;
  let ReleaseAtCycles = [11];
}
def C1ProWrite_11c_1V_1L_1I_6d9d12rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL,
    C1ProUnitI]> {
  let Latency = 11;
  let ReleaseAtCycles = [6, 9, 12];
}
def C1ProWrite_11c_1CMEVXALU_2rc : SchedWriteRes<[C1ProUnitCMEVXALU]> {
  let Latency = 11;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_11c_1CMEST : SchedWriteRes<[C1ProUnitCMEST]> {
  let Latency = 11;
}
def C1ProWrite_12c_1CMEMC_12rc : SchedWriteRes<[C1ProUnitCMEMC]> {
  let Latency = 12;
  let ReleaseAtCycles = [12];
}
def C1ProWrite_12c_1M0_12rc : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 12;
  let ReleaseAtCycles = [12];
}
def C1ProWrite_12c_1V0_8rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 12;
  let ReleaseAtCycles = [8];
}
def C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_3d3d5rc : SchedWriteRes<[
    C1ProUnitCMEVX0ALU, C1ProUnitCMEPERMS, C1ProUnitCMEVXALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [3, 3, 5];
}
def C1ProWrite_12c_1V_1L_5d8rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 12;
  let ReleaseAtCycles = [5, 8];
}
def C1ProWrite_12c_1CMEPERMF_1CMEVX0ALU_2rc : SchedWriteRes<[C1ProUnitCMEPERMF,
    C1ProUnitCMEVX0ALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc : SchedWriteRes<[
    C1ProUnitCMEVXALU, C1ProUnitCMEPERMS, C1ProUnitCMEVX0ALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [4, 2, 2];
}
def C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 12;
  let ReleaseAtCycles = [3, 2];
}
def C1ProWrite_12c_1V_3rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 12;
  let ReleaseAtCycles = [3];
}
def C1ProWrite_12c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 12;
}
def C1ProWrite_13c_1CMEMML1_1CMEPERM_5d10rc : SchedWriteRes<[C1ProUnitCMEMML1,
    C1ProUnitCMEPERM]> {
  let Latency = 13;
  let ReleaseAtCycles = [5, 10];
}
def C1ProWrite_13c_1L_1V_1I_8d5d10rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 13;
  let ReleaseAtCycles = [8, 5, 10];
}
def C1ProWrite_13c_1V0_2rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 13;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_16c_1V0_16rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 16;
  let ReleaseAtCycles = [16];
}
def C1ProWrite_16c_1V_8rc : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 16;
  let ReleaseAtCycles = [8];
}
def C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d2rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 16;
  let ReleaseAtCycles = [3, 2];
}
def C1ProWrite_16c_1CMEVXALU_1CMEPERMS_3d2rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 16;
  let ReleaseAtCycles = [3, 2];
}
def C1ProWrite_17c_1CMEMC_17rc : SchedWriteRes<[C1ProUnitCMEMC]> {
  let Latency = 17;
  let ReleaseAtCycles = [17];
}
def C1ProWrite_20c_1M0_20rc : SchedWriteRes<[C1ProUnitM0]> {
  let Latency = 20;
  let ReleaseAtCycles = [20];
}
def C1ProWrite_20c_1CMEVXALU_1CMEPERMS_4d2rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 20;
  let ReleaseAtCycles = [4, 2];
}
def C1ProWrite_24c_1CMEVXALU_1CMEPERMS_5d3rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 24;
  let ReleaseAtCycles = [5, 3];
}
def C1ProWrite_25c_1CMEMC_25rc : SchedWriteRes<[C1ProUnitCMEMC]> {
  let Latency = 25;
  let ReleaseAtCycles = [25];
}

// -----------------------------------------------------------------------------
// Baseline AArch64 scheduling aliases.

def : SchedAlias<WriteImm, C1ProWrite_1c_1I>;
def : SchedAlias<WriteI, C1ProWrite_1c_1I>;
def : SchedAlias<WriteISReg, C1ProWrite_1c_1I>;
def : SchedAlias<WriteExtr, C1ProWrite_1c_1I>;
def : SchedAlias<WriteIS, C1ProWrite_1c_1I>;
def : SchedAlias<WriteSys, C1ProWrite_1c_1I>;
def : SchedAlias<WriteAdr, C1ProWrite_1c_1I>;
def : SchedAlias<WriteIEReg, C1ProWrite_2c_1M>;
def : SchedAlias<WriteIM32, C1ProWrite_2c_1M0>;
def : SchedAlias<WriteIM64, C1ProWrite_2c_1M0>;
def : SchedAlias<WriteID32, C1ProWrite_12c_1M0_12rc>;
def : SchedAlias<WriteID64, C1ProWrite_20c_1M0_20rc>;
def : SchedAlias<WriteBr, C1ProWrite_1c_1B>;
def : SchedAlias<WriteBrReg, C1ProWrite_1c_1B>;
def : SchedAlias<WriteLD, C1ProWrite_4c_1L>;
def : SchedAlias<WriteLDIdx, C1ProWrite_4c_1L>;
def : SchedAlias<WriteF, C1ProWrite_2c_1V>;
def : SchedAlias<WriteFCmp, C1ProWrite_2c_1V>;
def : SchedAlias<WriteFImm, C1ProWrite_2c_1V>;
def : SchedAlias<WriteVd, C1ProWrite_2c_1V>;
def : SchedAlias<WriteVq, C1ProWrite_2c_1V>;
def : SchedAlias<WriteFCvt, C1ProWrite_3c_1V>;
def : SchedAlias<WriteFCopy, C1ProWrite_3c_1V>;
def : SchedAlias<WriteFMul, C1ProWrite_3c_1V>;
def : SchedAlias<WriteFDiv, C1ProWrite_12c_1V0>;

// -----------------------------------------------------------------------------
// Select scheduling resources according to architectural streaming mode.

class C1ProStreamingSchedWrite<SchedWrite StreamingWrite,
    SchedWrite BaseWrite> : SchedWriteVariant<[
  SchedVar<SMEMCStreamingSchedPred, [StreamingWrite]>,
  SchedVar<NoSchedPred, [BaseWrite]>
]>;

// -----------------------------------------------------------------------------
// Operand-sensitive writes derived from MRS alias constraints.

def C1ProIsImm3ZeroPred : MCSchedPredicate<CheckImmOperand<3, 0>>;
def C1ProIsImm4Eq1Pred : MCSchedPredicate<CheckImmOperand<4, 1>>;
def C1ProIsSameReg0And3Pred : MCSchedPredicate<CheckSameRegOperand<0, 3>>;
def C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred : AllOfSchedPreds<[
  SMEMCStreamingSchedPred, C1ProIsSameReg0And3Pred
]>;

def C1ProWriteVariant_ADDSWrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_ADDSXrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_ADDWrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_ADDXrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_ANDSWrs : SchedWriteVariant<[
  SchedVar<C1ProIsImm3ZeroPred, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_ANDSXrs : SchedWriteVariant<[
  SchedVar<C1ProIsImm3ZeroPred, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_BICSWrs : SchedWriteVariant<[
  SchedVar<C1ProIsImm3ZeroPred, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_BICSXrs : SchedWriteVariant<[
  SchedVar<C1ProIsImm3ZeroPred, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_MADDWrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1]>
]>;
def C1ProWriteVariant_MADDXrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;
def C1ProWriteVariant_MSUBWrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1]>
]>;
def C1ProWriteVariant_MSUBXrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;
def C1ProWriteVariant_SEL_ZPZZ_B : SchedWriteVariant<[
  SchedVar<C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred, [C1ProWrite_4c_1CMEVXALU]>,
  SchedVar<SMEMCStreamingSchedPred, [C1ProWrite_1c_1CMEPERMS_T1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1V]>
]>;
def C1ProWriteVariant_SEL_ZPZZ_D : SchedWriteVariant<[
  SchedVar<C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred, [C1ProWrite_4c_1CMEVXALU]>,
  SchedVar<SMEMCStreamingSchedPred, [C1ProWrite_1c_1CMEPERMS_T1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1V]>
]>;
def C1ProWriteVariant_SEL_ZPZZ_H : SchedWriteVariant<[
  SchedVar<C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred, [C1ProWrite_4c_1CMEVXALU]>,
  SchedVar<SMEMCStreamingSchedPred, [C1ProWrite_1c_1CMEPERMS_T1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1V]>
]>;
def C1ProWriteVariant_SEL_ZPZZ_S : SchedWriteVariant<[
  SchedVar<C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred, [C1ProWrite_4c_1CMEVXALU]>,
  SchedVar<SMEMCStreamingSchedPred, [C1ProWrite_1c_1CMEPERMS_T1]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1V]>
]>;
def C1ProWriteVariant_SMADDLrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;
def C1ProWriteVariant_SMSUBLrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;
def C1ProWriteVariant_STRQroW : SchedWriteVariant<[
  SchedVar<C1ProIsImm4Eq1Pred, [C1ProWrite_2c_1I_1L01_1V_2d1d1rc]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1L01_1V]>
]>;
def C1ProWriteVariant_STRQroX : SchedWriteVariant<[
  SchedVar<C1ProIsImm4Eq1Pred, [C1ProWrite_2c_1I_1L01_1V_2d1d1rc]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1L01_1V]>
]>;
def C1ProWriteVariant_SUBSWrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_SUBSXrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_SUBWrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_SUBXrs : SchedWriteVariant<[
  SchedVar<IsCheapLSL, [C1ProWrite_1c_1I]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M]>
]>;
def C1ProWriteVariant_UMADDLrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;
def C1ProWriteVariant_UMSUBLrrr : SchedWriteVariant<[
  SchedVar<IsReg3ZeroPred, [C1ProWrite_2c_1M_Fwd1_2]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1M0_Fwd1_2]>
]>;

// -----------------------------------------------------------------------------
// Forwarding paths.

// C1 Pro SWOG section 2.5: 32-bit integer MAC accumulator forwarding.
def C1ProReadAdvance_1 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd1,
    C1ProWrite_2c_1M0_Fwd1_2, C1ProWrite_2c_1M_Fwd1, C1ProWrite_2c_1M_Fwd1_2]>;

// C1 Pro SWOG section 2.5: 64-bit and widening integer MAC accumulator
// forwarding.
def C1ProReadAdvance_2 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd1_2,
    C1ProWrite_2c_1M_Fwd1_2]>;

// C1 Pro SWOG section 2.23: CRC accumulator forwarding.
def C1ProReadAdvance_3 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd4]>;

// C1 Pro SWOG section 2.12: scalar FP multiply and MAC forwarding to a MAC
// accumulator.
def C1ProReadAdvance_4 : SchedReadAdvance<1, [C1ProWrite_3c_1V_Fwd3,
    C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_4c_1V_Fwd3], [0, 1, 1]>;

// -----------------------------------------------------------------------------
// Per-instruction mappings in SWOG table order.

// Mapped pseudos share their mapped instruction's timing.
// _ZERO pseudos can require MOVPRFX; timing omits that cost.
// _UNDEF pseudos use mapped timing; their timing is unverified.
// _PSEUDO forms may need custom lowering; their timing is unverified.

// -----------------------------------------------------------------------------
// 2.3 Branch instructions / 2-2 AArch64 Branch instructions

// Branch, immed
def : InstRW<[C1ProWrite_0c_NoPipe_T2], (instrs B, Bcc)>;

// Branch, register
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1B], (instrs BR, RET)>;

// Branch and link, immed
def : InstRW<[C1ProWrite_1c_1S], (instrs BL)>;

// Branch and link, register
def : InstRW<[C1ProWrite_1c_1B_1S], (instrs BLR)>;

// Compare and branch
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1B], (instrs CBNZW, CBNZX, CBZW, CBZX, TBNZW, TBNZX,
//     TBZW, TBZX)>;

// -----------------------------------------------------------------------------
// 2.4 Arithmetic and logical instructions / 2-3 AArch64 Arithmetic and logical
// instructions

// ALU, basic
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^(A(D(C(W|X)r|D(W|X)ri)|ND(W|X)r(i|s))|BIC(W|X)rs)$",
    "^(EO(N(W|X)rs|R(W|X)r(i|s))|OR(N(W|X)rs|R(W|X)r(i|s)))$",
    "^S(BC(W|X)r|UB(W|X)ri)$")>;

// ALU, basic, ﬂagset
def : InstRW<[C1ProWrite_1c_1I], (instrs ADCSWr, ADCSXr, ADDSWri, ADDSXri,
    ANDSWri, ANDSXri, SBCSWr, SBCSXr)>;
def : InstRW<[C1ProWrite_1c_1I], (instrs SUBSWri, SUBSXri)>;

// MRS alias: ANDS; predicate: C1ProIsImm3ZeroPred.
def : InstRW<[C1ProWriteVariant_ANDSWrs], (instrs ANDSWrs)>;

// MRS alias: ANDS; predicate: C1ProIsImm3ZeroPred.
def : InstRW<[C1ProWriteVariant_ANDSXrs], (instrs ANDSXrs)>;

// MRS alias: BICS; predicate: C1ProIsImm3ZeroPred.
def : InstRW<[C1ProWriteVariant_BICSWrs], (instrs BICSWrs)>;

// MRS alias: BICS; predicate: C1ProIsImm3ZeroPred.
def : InstRW<[C1ProWriteVariant_BICSXrs], (instrs BICSXrs)>;

// ALU, extend and shift
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^ADD(S(Wrx|Xrx(64)?)|Wrx|Xrx(64)?)$",
    "^SUB(S(Wrx|Xrx(64)?)|Wrx|Xrx(64)?)$")>;

// MRS alias: ADD; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_ADDWrs], (instrs ADDWrs)>;

// MRS alias: ADD; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_ADDXrs], (instrs ADDXrs)>;

// MRS alias: SUB; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_SUBWrs], (instrs SUBWrs)>;

// MRS alias: SUB; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_SUBXrs], (instrs SUBXrs)>;

// MRS alias: ADDS; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_ADDSWrs], (instrs ADDSWrs)>;

// MRS alias: ADDS; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_ADDSXrs], (instrs ADDSXrs)>;

// MRS alias: SUBS; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_SUBSWrs], (instrs SUBSWrs)>;

// MRS alias: SUBS; predicate: IsCheapLSL.
def : InstRW<[C1ProWriteVariant_SUBSXrs], (instrs SUBSXrs)>;

// Arithmetic, immediate to logical address tag
def : InstRW<[C1ProWrite_1c_1I], (instrs ADDG, SUBG)>;

// Conditional compare
def : InstRW<[C1ProWrite_1c_1I], (instrs CCMNWi, CCMNWr, CCMNXi, CCMNXr, CCMPWi,
    CCMPWr, CCMPXi, CCMPXr)>;

// Conditional select
def : InstRW<[C1ProWrite_1c_1I], (instrs CSELWr, CSELXr, CSINCWr, CSINCXr,
    CSINVWr, CSINVXr, CSNEGWr, CSNEGXr)>;

// Convert ﬂoating-point condition ﬂags
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1I], (instrs AXFLAG, XAFLAG)>;

// Flag manipulation instructions
def : InstRW<[C1ProWrite_1c_1I], (instrs CFINV, RMIF, SETF16, SETF8)>;

// Insert Random Tags
def : InstRW<[C1ProWrite_2c_1M0], (instrs IRG)>;

// Insert Tag Mask
def : InstRW<[C1ProWrite_1c_1I], (instrs GMI)>;

// Subtract Pointer, no/with ﬂagset
def : InstRW<[C1ProWrite_1c_1I], (instrs SUBP, SUBPS)>;

// -----------------------------------------------------------------------------
// 2.5 Divide and multiply instructions / 2-4 AArch64 Divide and multiply
// instructions

// Divide, W-form
def : InstRW<[C1ProWrite_12c_1M0_12rc], (instrs SDIVWr, UDIVWr)>;

// Divide, X-form
def : InstRW<[C1ProWrite_20c_1M0_20rc], (instrs SDIVXr, UDIVXr)>;

// MRS alias: MADD; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_MADDWrrr, ReadDefault, ReadDefault, C1ProReadAdvance_1], (instrs
    MADDWrrr)>;

// MRS alias: MADD; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_MADDXrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    MADDXrrr)>;

// MRS alias: MSUB; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_MSUBWrrr, ReadDefault, ReadDefault, C1ProReadAdvance_1], (instrs
    MSUBWrrr)>;

// MRS alias: MSUB; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_MSUBXrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    MSUBXrrr)>;

// MRS alias: SMADDL; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_SMADDLrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    SMADDLrrr)>;

// MRS alias: SMSUBL; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_SMSUBLrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    SMSUBLrrr)>;

// MRS alias: UMADDL; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_UMADDLrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    UMADDLrrr)>;

// MRS alias: UMSUBL; predicate: IsReg3ZeroPred.
def : InstRW<[C1ProWriteVariant_UMSUBLrrr, ReadDefault, ReadDefault, C1ProReadAdvance_2], (instrs
    UMSUBLrrr)>;

// Multiply high
def : InstRW<[C1ProWrite_3c_1M], (instrs SMULHrr, UMULHrr)>;

// -----------------------------------------------------------------------------
// 2.6 Pointer Authentication Instructions / 2-5 AArch64 pointer authentication
// instructions

// Authenticate data address
def : InstRW<[C1ProWrite_1c_1M], (instrs AUTDA, AUTDB, AUTDZA, AUTDZB)>;

// Authenticate instruction address
def : InstRW<[C1ProWrite_1c_1M], (instrs AUTIA, AUTIA1716, AUTIASP, AUTIAZ,
    AUTIB, AUTIB1716, AUTIBSP, AUTIBZ)>;
def : InstRW<[C1ProWrite_1c_1M], (instrs AUTIZA, AUTIZB)>;

// Branch and link, register, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instrs BLRAA, BLRAAZ, BLRAB, BLRABZ)>;

// Branch, register, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instrs BRAA, BRAAZ, BRAB, BRABZ)>;

// Branch, return, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instrs RETAA, RETAB)>;

// Compute pointer authentication code for data address
def : InstRW<[C1ProWrite_4c_1M], (instrs PACDA, PACDB, PACDZA, PACDZB)>;

// Compute pointer authentication code, using generic key
def : InstRW<[C1ProWrite_4c_1M], (instrs PACGA)>;

// Compute pointer authentication code for instruction address
def : InstRW<[C1ProWrite_4c_1M], (instrs PACIA, PACIA1716, PACIASP, PACIAZ,
    PACIB, PACIB1716, PACIBSP, PACIBZ)>;
def : InstRW<[C1ProWrite_4c_1M], (instrs PACIZA, PACIZB)>;

// Load register, with pointer authentication
def : InstRW<[C1ProWrite_5c_1M_1L_1I_1d2d2rc], (instrs LDRAAindexed,
    LDRAAwriteback, LDRABindexed, LDRABwriteback)>;

// Strip pointer authentication code
def : InstRW<[C1ProWrite_1c_1M], (instrs XPACD, XPACI, XPACLRI)>;

// -----------------------------------------------------------------------------
// 2.7 Miscellaneous data-processing instructions / 2-6 AArch64 Miscellaneous
// data-processing instructions

// Address generation
def : InstRW<[C1ProWrite_1c_1S], (instrs ADR, ADRP)>;

// Bitﬁeld extract, one, two regs
def : InstRW<[C1ProWrite_1c_1I], (instrs EXTRWrri, EXTRXrri)>;

// Bitﬁeld move, basic
def : InstRW<[C1ProWrite_1c_1I], (instrs SBFMWri, SBFMXri, UBFMWri, UBFMXri)>;

// Bitﬁeld move, insert
def : InstRW<[C1ProWrite_1c_1I], (instrs BFMWri, BFMXri)>;

// Count leading
def : InstRW<[C1ProWrite_1c_1I], (instrs CLSWr, CLSXr, CLZWr, CLZXr)>;

// Move immed
def : InstRW<[C1ProWrite_1c_1I], (instrs MOVKWi, MOVKXi, MOVNWi, MOVNXi, MOVZWi,
    MOVZXi)>;

// Reverse bits/bytes
def : InstRW<[C1ProWrite_1c_1I], (instrs RBITWr, RBITXr, REV16Wr, REV16Xr,
    REV32Xr, REVWr, REVXr)>;

// Variable shift
def : InstRW<[C1ProWrite_1c_1I], (instrs ASRVWr, ASRVXr, LSLVWr, LSLVXr, LSRVWr,
    LSRVXr, RORVWr, RORVXr)>;

// -----------------------------------------------------------------------------
// 2.8 Load instructions / 2-7 AArch64 Load instructions

// Load register, literal
def : InstRW<[C1ProWrite_5c_1L_1S_2d1rc], (instrs LDRSWl, LDRXl, PRFMl)>;

// Load register, unscaled immed
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs LDURBBi, LDURHHi, LDURSBWi, LDURSBXi,
//     LDURSHWi, LDURSHXi, LDURSWi, LDURWi)>;
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs PRFUMi)>;

// Load register, immed post-index
def : InstRW<[C1ProWrite_4c_1L_1I], (instrs LDRBBpost, LDRHHpost, LDRSBWpost,
    LDRSBXpost, LDRSHWpost, LDRSHXpost, LDRSWpost, LDRWpost)>;

// Load register, immed pre-index
def : InstRW<[C1ProWrite_4c_1L_1I], (instrs LDRBBpre, LDRHHpre, LDRSBWpre,
    LDRSBXpre, LDRSHWpre, LDRSHXpre, LDRSWpre, LDRWpre)>;

// Load register, immed unprivileged
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs LDTRBi, LDTRHi, LDTRSBWi, LDTRSBXi,
//     LDTRSHWi, LDTRSHXi, LDTRSWi, LDTRWi)>;
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs LDTRXi)>;

// Load register, unsigned immed
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs LDRBBui, LDRHHui, LDRSBWui, LDRSBXui,
//     LDRSHWui, LDRSHXui, LDRSWui, LDRWui)>;
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_4c_1L], (instrs PRFMui)>;

// Load register, register oﬀset, basic
def : InstRW<[C1ProWrite_4c_1L], (instregex
    "^LDR(BBro(W|X)|HHro(W|X)|S((B|H)(W|X)ro(W|X)|Wro(W|X)))$",
    "^(LDRWro(W|X)|PRFMro(W|X))$")>;

// Load register, register oﬀset, scale by 4/8
def : InstRW<[C1ProWrite_4c_1L], (instrs LDRXroW, LDRXroX)>;

// Load pair, signed immed oﬀset, normal, W- form
def : InstRW<[C1ProWrite_4c_1L], (instrs LDNPWi, LDPWi)>;

// Load pair, signed immed oﬀset, normal, X- form
def : InstRW<[C1ProWrite_4c_1L_2rc_U2], (instrs LDNPXi, LDPXi)>;

// Load pair, signed immed oﬀset, signed words
def : InstRW<[C1ProWrite_4c_1I_1L_3d2rc], (instrs LDPSWi)>;

// Load pair, immed post-index or immed pre- index, normal, W-form
def : InstRW<[C1ProWrite_4c_1L_1I], (instrs LDPWpost, LDPWpre)>;

// Load pair, immed post-index or immed pre- index, normal, X-form
def : InstRW<[C1ProWrite_4c_1L_1I_2d3rc], (instrs LDPXpost, LDPXpre)>;

// Load pair, immed post-index or immed pre- index, signed words
def : InstRW<[C1ProWrite_4c_1I_1L_3d2rc], (instrs LDPSWpost, LDPSWpre)>;

// -----------------------------------------------------------------------------
// 2.9 Store instructions / 2-8 AArch64 Store instructions

// Store register, unscaled immed
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1L01_1ID_U2], (instrs STURBBi, STURHHi, STURWi,
//     STURXi)>;

// Store register, immed post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STRBBpost, STRHHpost,
    STRWpost, STRXpost)>;

// Store register, immed pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STRBBpre, STRHHpre,
    STRWpre, STRXpre)>;

// Store register, immed unprivileged
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STTRBi, STTRHi, STTRWi, STTRXi)>;

// Store register, unsigned immed
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1L01_1ID_U2], (instrs STRBBui, STRHHui, STRWui,
//     STRXui)>;

// Store register, register oﬀset, basic
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STRBBroW, STRBBroX, STRHHroW,
    STRHHroX, STRWroW, STRWroX, STRXroW, STRXroX)>;

// Store pair, immed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STNPWi, STNPXi, STPWi)>;
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_1c_1L01_1ID_U2], (instrs STPXi)>;

// Store pair, immed post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STPWpost, STPXpost)>;

// Store pair, immed pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STPWpre, STPXpre)>;

// -----------------------------------------------------------------------------
// 2.10 Tag Load Instructions / 2-9 AArch64 Tag load instructions

// Load allocation tag
def : InstRW<[C1ProWrite_5c_1L_1I], (instrs LDG)>;

// Load multiple allocation tags
def : InstRW<[C1ProWrite_4c_1L], (instrs LDGM)>;

// -----------------------------------------------------------------------------
// 2.11 Tag Store instructions / 2-10 AArch64 Tag store instructions

// Store allocation tags to one or two granules, post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs ST2GPostIndex,
    STGPostIndex)>;

// Store allocation tags to one or two granules, pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs ST2GPreIndex,
    STGPreIndex)>;

// Store allocation tags to one or two granules, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs ST2Gi, STGi)>;

// Store allocation tag to one or two granules, zeroing, post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STZ2GPostIndex,
    STZGPostIndex)>;

// Store Allocation Tag to one or two granules, zeroing, pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STZ2GPreIndex,
    STZGPreIndex)>;

// Store allocation tag to two granules, zeroing, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STZ2Gi, STZGi)>;

// Store allocation tag and reg pair to memory, post-Index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STGPpost)>;

// Store allocation tag and reg pair to memory, pre-Index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I_1d1d2rc], (instrs STGPpre)>;

// Store allocation tag and reg pair to memory, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STGPi)>;

// Store multiple allocation tags
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STGM)>;

// Store multiple allocation tags, zeroing
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STZGM)>;

// -----------------------------------------------------------------------------
// 2.12 FP data processing instructions when not in Streaming SVE mode / 2-11
// AArch64 FP data processing instructions

// FP absolute value
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FABD16, FABD32, FABD64, FABSDr, FABSHr,
//     FABSSr)>;

// FP arithmetic
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FADDDrr, FADDHrr, FADDSrr, FSUBDrr,
//     FSUBHrr, FSUBSrr)>;

// FP compare
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_T1, C1ProWrite_2c_1V>], (instregex
    "^FC(CMP((D|H|S)rr|E(D|H|S)rr)|MP(D|H|S)r(i|r))$")>;

// FP compare
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FCMPEDri, FCMPEDrr, FCMPEHri, FCMPEHrr,
//     FCMPESri, FCMPESrr)>;

// FP divide, H- form
def : InstRW<[C1ProWrite_5c_1V0], (instrs FDIVHrr)>;

// FP divide, S- form
def : InstRW<[C1ProWrite_7c_1V0], (instrs FDIVSrr)>;

// FP divide, D- form
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_12c_1V0], (instrs FDIVDrr)>;

// FP min/max
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^FM(AX((D|H|S)rr|NM(D|H|S)rr)|IN((D|H|S)rr|NM(D|H|S)rr))$")>;

// FP multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FMULv1i16_indexed, FMULv1i32_indexed, FMULv1i64_indexed)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_3c_1V_Fwd3>], (instrs
    FNMULDrr, FNMULHrr, FNMULSrr)>;

// FP multiply
def : InstRW<[C1ProWrite_3c_1V_Fwd3], (instrs FMULDrr, FMULHrr, FMULSrr)>;

// FP multiply accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_4c_1V_Fwd3>, ReadDefault, ReadDefault, C1ProReadAdvance_4], (instrs
    FMADDDrrr, FMADDHrrr, FMADDSrrr, FNMADDDrrr, FNMADDHrrr, FNMADDSrrr,
    FNMSUBDrrr, FNMSUBHrrr)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_4c_1V_Fwd3>, ReadDefault, ReadDefault, C1ProReadAdvance_4], (instrs
    FNMSUBSrrr)>;

// FP multiply accumulate
def : InstRW<[C1ProWrite_4c_1V_Fwd3, ReadDefault, ReadDefault, C1ProReadAdvance_4], (instrs
    FMSUBDrrr, FMSUBHrrr, FMSUBSrrr)>;

// FP negate
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FNEGDr, FNEGHr, FNEGSr)>;

// FP round to integral
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FRINT(32(X|Z)(D|S)r|64(X|Z)(D|S)r|(A|I|M|N|P|X|Z)(D|H|S)r)$")>;

// FP select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T1, C1ProWrite_2c_1V>], (instrs
    FCSELDrrr, FCSELHrrr, FCSELSrrr)>;

// FP square root H-form
def : InstRW<[C1ProWrite_5c_1V0], (instrs FSQRTHr)>;

// FP square root S-form
def : InstRW<[C1ProWrite_7c_1V0], (instrs FSQRTSr)>;

// FP square root D-form
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_12c_1V0], (instrs FSQRTDr)>;

// -----------------------------------------------------------------------------
// 2.13 FP miscellaneous instructions when not in Streaming SVE mode / 2-12
// AArch64 FP miscellaneous instructions

// FP convert, from gen to vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEVX0ALU, C1ProWrite_3c_1M0>], (instregex
    "^(S|U)CVTF(S|U)(W|X)(D|H|S)ri$")>;

// FP convert, from vec to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc, C1ProWrite_3c_1V_1S>], (instregex
    "^FCVT(A|M|N|P)(S|U)U(W|X)(D|H|S)r$",
    "^FCVTZ(S|U)(S(W|X)(D|H|S)ri|U(W|X)(D|H|S)r)$")>;

// FP convert, Javascript from vec to gen reg
def : InstRW<[C1ProWrite_3c_1V_1S], (instrs FJCVTZS)>;

// FP convert, from vec to vec reg
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTXNv1i64)>;

// FP convert, from vec to vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc, C1ProWrite_3c_1V>], (instrs
    FCVTDHr, FCVTDSr, FCVTHDr, FCVTHSr, FCVTSDr, FCVTSHr)>;

// FP move, immed
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FMOVDi, FMOVHi, FMOVSi)>;

// FP move, register
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FMOVDr, FMOVHr, FMOVSr)>;

// FP transfer, from gen to low half of vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1M0>], (instrs
    FMOVWHr, FMOVWSr, FMOVXDr, FMOVXHr)>;

// FP transfer, from gen to high half of vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    FMOVXDHighr)>;

// FP transfer, from vec to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc, C1ProWrite_3c_1V_1S>], (instrs
    FMOVDXHighr, FMOVDXr, FMOVHWr, FMOVHXr, FMOVSWr)>;

// -----------------------------------------------------------------------------
// 2.14 FP load instructions when not in Streaming SVE mode / 2-13 AArch64 FP
// load instructions

// Load vector reg, literal, S/D/Q forms
def : InstRW<[C1ProWrite_6c_1L], (instrs LDRDl, LDRQl, LDRSl)>;

// Load vector reg, unscaled immed
def : InstRW<[C1ProWrite_6c_1L], (instrs LDURBi, LDURDi, LDURHi, LDURQi,
    LDURSi)>;

// Load vector reg, immed post-index
def : InstRW<[C1ProWrite_6c_1L_1I], (instrs LDRBpost, LDRDpost, LDRHpost,
    LDRQpost, LDRSpost)>;

// Load vector reg, immed pre-index
def : InstRW<[C1ProWrite_6c_1L_1I], (instrs LDRBpre, LDRDpre, LDRHpre, LDRQpre,
    LDRSpre)>;

// Load vector reg, unsigned immed
def : InstRW<[C1ProWrite_6c_1L], (instrs LDRBui, LDRDui, LDRHui, LDRQui,
    LDRSui)>;

// Load vector reg, register oﬀset, basic
def : InstRW<[C1ProWrite_6c_1L], (instrs LDRBroW, LDRBroX, LDRDroW, LDRDroX,
    LDRHroW, LDRHroX, LDRQroW, LDRQroX)>;
def : InstRW<[C1ProWrite_6c_1L], (instrs LDRSroW, LDRSroX)>;

// Load vector pair, immed oﬀset, S/D-form
def : InstRW<[C1ProWrite_6c_1L], (instrs LDNPDi, LDNPSi, LDPDi, LDPSi)>;

// Load vector pair, immed oﬀset, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LDNPQi, LDPQi)>;

// Load vector pair, immed post-index, S/D-form
def : InstRW<[C1ProWrite_6c_1I_1L_3d2rc], (instrs LDPDpost, LDPSpost)>;

// Load vector pair, immed post-index, Q-form
def : InstRW<[C1ProWrite_6c_1L_1I_2d3rc], (instrs LDPQpost)>;

// Load vector pair, immed pre-index, S/D-form
def : InstRW<[C1ProWrite_6c_1I_1L_3d2rc], (instrs LDPDpre, LDPSpre)>;

// Load vector pair, immed pre-index, Q-form
def : InstRW<[C1ProWrite_6c_1L_1I_2d3rc], (instrs LDPQpre)>;

// -----------------------------------------------------------------------------
// 2.15 FP store instructions when not in Streaming SVE mode / 2-14 AArch64 FP
// store instructions

// Store vector reg, unscaled immed, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STURBi, STURDi, STURHi, STURSi)>;

// Store vector reg, unscaled immed, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STURQi)>;

// Store vector reg, immed post-index, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I_1d1d2rc], (instrs STRBpost, STRDpost,
    STRHpost, STRSpost)>;

// Store vector reg, immed post-index, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I_1d1d2rc], (instrs STRQpost)>;

// Store vector reg, immed pre-index, B/H/S/D-form
def : InstRW<[C1ProWrite_3c_1L01_1V_1I_1d1d2rc], (instrs STRBpre, STRDpre,
    STRHpre, STRSpre)>;

// Store vector reg, immed pre-index, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I_1d1d2rc], (instrs STRQpre)>;

// Store vector reg, unsigned immed, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STRBui, STRDui, STRHui, STRSui)>;

// Store vector reg, unsigned immed, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STRQui)>;

// Store vector reg, register oﬀset, basic, B/H/S/D- form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STRDroW, STRDroX)>;

// MRS alias: STR; predicate: C1ProIsImm4Eq1Pred.
def : InstRW<[C1ProWriteVariant_STRQroW], (instrs STRQroW)>;

// MRS alias: STR; predicate: C1ProIsImm4Eq1Pred.
def : InstRW<[C1ProWriteVariant_STRQroX], (instrs STRQroX)>;

// Store vector reg, register oﬀset, scale, H-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STRHroW, STRHroX)>;

// Store vector reg, register oﬀset, scale, S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STRSroW, STRSroX)>;

// Store vector pair, immed oﬀset, S-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNPSi, STPSi)>;

// Store vector pair, immed oﬀset, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNPDi, STPDi)>;

// Store vector pair, immed oﬀset, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNPQi, STPQi)>;

// Store vector pair, immed post-index, S-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPSpost)>;

// Store vector pair, immed post-index, D-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPDpost)>;

// Store vector pair, immed post-index, Q-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPQpost)>;

// Store vector pair, immed pre-index, S-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPSpre)>;

// Store vector pair, immed pre-index, D-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPDpre)>;

// Store vector pair, immed pre-index, Q-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V_2d1d1rc], (instrs STPQpre)>;

// -----------------------------------------------------------------------------
// 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer instructions

// ASIMD absolute diﬀ
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^(S|U)ABDv(16i8|2i32|4i(16|32)|8i(16|8))$")>;

// ASIMD absolute diﬀ accum
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^(S|U)ABAv(16i8|2i32|4i(16|32)|8i(16|8))$")>;

// ASIMD absolute diﬀ accum long
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^SABALv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
    "^SABALv8i(16_v4i32|8_v8i16)$",
    "^UABALv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
    "^UABALv8i(16_v4i32|8_v8i16)$")>;

// ASIMD absolute diﬀ long
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^SABDLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^SABDLv8i(16_v4i32|8_v8i16)$",
//     "^UABDLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^UABDLv8i(16_v4i32|8_v8i16)$")>;

// ASIMD arith, basic
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^ABSv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^ADDv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^NEGv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^SADDLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^SADDLv8i(16_v4i32|8_v8i16)$",
//     "^SADDWv(2i32_v2i64|4i16_v4i32|8i8_v8i16)$",
//     "^SHADDv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SHSUBv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SSUBLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^SSUBLv8i(16_v4i32|8_v8i16)$",
//     "^SSUBWv(2i32_v2i64|4i16_v4i32|8i8_v8i16)$",
//     "^SUBv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^UADDLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^UADDLv8i(16_v4i32|8_v8i16)$",
//     "^UADDWv(2i32_v2i64|4i16_v4i32|8i8_v8i16)$",
//     "^UHADDv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^UHSUBv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^USUBLv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
//     "^USUBLv8i(16_v4i32|8_v8i16)$",
//     "^USUBWv(2i32_v2i64|4i16_v4i32|8i8_v8i16)$")>;

// ASIMD arith, complex
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^ADDHNv(2i64_v2i32|4i32_v4i16|8i16_v8i8)$",
//     "^RADDHNv(2i64_v2i32|4i32_v4i16|8i16_v8i8)$",
//     "^RSUBHNv(2i64_v2i32|4i32_v4i16|8i16_v8i8)$",
//     "^SQABSv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^SQADDv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^SQNEGv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^SQSUBv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^SRHADDv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SUBHNv(2i64_v2i32|4i32_v4i16|8i16_v8i8)$",
//     "^SUQADDv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^UQADDv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^UQSUBv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^URHADDv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^USQADDv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// ASIMD arith, pair-wise
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^ADDPv(16i8|2i(32|64(p)?)|4i(16|32)|8i(16|8))$",
//     "^SADDLPv(16i8_v8i16|2i32_v1i64|4i(16_v2i32|32_v2i64))$",
//     "^SADDLPv8i(16_v4i32|8_v4i16)$",
//     "^UADDLPv(16i8_v8i16|2i32_v1i64|4i(16_v2i32|32_v2i64))$",
//     "^UADDLPv8i(16_v4i32|8_v4i16)$")>;

// ASIMD arith, reduce, 4H/4S
def : InstRW<[C1ProWrite_3c_1V1], (instrs ADDVv4i16v, ADDVv4i32v, SADDLVv4i16v,
    SADDLVv4i32v, UADDLVv4i16v, UADDLVv4i32v)>;

// ASIMD arith, reduce, 8B/8H
def : InstRW<[C1ProWrite_5c_1V1_1V_1d2rc], (instrs ADDVv8i16v, ADDVv8i8v,
    SADDLVv8i16v, SADDLVv8i8v, UADDLVv8i16v, UADDLVv8i8v)>;

// ASIMD arith, reduce, 16B
def : InstRW<[C1ProWrite_6c_1V1_2rc], (instrs ADDVv16i8v, SADDLVv16i8v,
    UADDLVv16i8v)>;

// ASIMD compare
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^CMEQv(1(6i8(rz)?|i64(rz)?)|2i(32(rz)?|64(rz)?))$",
//     "^CMEQv(4i(16(rz)?|32(rz)?)|8i(16(rz)?|8(rz)?))$",
//     "^CMGEv(1(6i8(rz)?|i64(rz)?)|2i(32(rz)?|64(rz)?))$",
//     "^CMGEv(4i(16(rz)?|32(rz)?)|8i(16(rz)?|8(rz)?))$",
//     "^CMGTv(1(6i8(rz)?|i64(rz)?)|2i(32(rz)?|64(rz)?))$",
//     "^CMGTv(4i(16(rz)?|32(rz)?)|8i(16(rz)?|8(rz)?))$",
//     "^CMH(I|S)v(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^CMLEv(1(6i8rz|i64rz)|2i(32rz|64rz)|4i(16rz|32rz))$",
//     "^CMLEv8i(16rz|8rz)$",
//     "^CMLTv(1(6i8rz|i64rz)|2i(32rz|64rz)|4i(16rz|32rz))$",
//     "^CMLTv8i(16rz|8rz)$",
//     "^CMTSTv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// ASIMD dot product
def : InstRW<[C1ProWrite_3c_1V], (instrs SDOTlanev16i8, SDOTlanev8i8, SDOTv16i8,
    SDOTv8i8, UDOTlanev16i8, UDOTlanev8i8, UDOTv16i8, UDOTv8i8)>;

// ASIMD dot product using signed and unsigned integers
def : InstRW<[C1ProWrite_3c_1V], (instrs SUDOTlanev16i8, SUDOTlanev8i8,
    USDOTlanev16i8, USDOTlanev8i8, USDOTv16i8, USDOTv8i8)>;

// ASIMD logical
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^(ANDv(16i8|8i8)|BICv(16i8|2i32|4i(16|32)|8i(16|8)))$",
//     "^EORv(16i8|8i8)$",
//     "^MOVI(D|v(16b_ns|2(d_ns|i32|s_msl)|4(i(16|32)|s_msl)))$",
//     "^MOVIv8(b_ns|i16)$",
//     "^MVNIv(2(i32|s_msl)|4(i(16|32)|s_msl)|8i16)$",
//     "^NOTv(16i8|8i8)$",
//     "^OR(Nv(16i8|8i8)|Rv(16i8|2i32|4i(16|32)|8i(16|8)))$")>;

// ASIMD logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FMOVv2f32_ns, FMOVv2f64_ns, FMOVv4f32_ns)>;

// ASIMD matrix multiply- accumulate
def : InstRW<[C1ProWrite_3c_1V], (instrs SMMLA, UMMLA, USMMLA)>;

// ASIMD max/min, basic and pair-wise
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^SMAXPv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SMAXv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SMINPv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^SMINv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^UMAXPv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^UMAXv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^UMINPv(16i8|2i32|4i(16|32)|8i(16|8))$",
//     "^UMINv(16i8|2i32|4i(16|32)|8i(16|8))$")>;

// ASIMD max/min, reduce 4H/4S
def : InstRW<[C1ProWrite_3c_1V1], (instrs SMAXVv4i16v, SMAXVv4i32v, SMINVv4i16v,
    SMINVv4i32v, UMAXVv4i16v, UMAXVv4i32v, UMINVv4i16v, UMINVv4i32v)>;

// ASIMD max/min, reduce 8B/8H
def : InstRW<[C1ProWrite_5c_1V1_1V_1d2rc], (instrs SMAXVv8i16v, SMAXVv8i8v,
    SMINVv8i16v, SMINVv8i8v, UMAXVv8i16v, UMAXVv8i8v, UMINVv8i16v, UMINVv8i8v)>;

// ASIMD max/min, reduce 16B
def : InstRW<[C1ProWrite_6c_1V1_2rc], (instrs SMAXVv16i8v, SMINVv16i8v,
    UMAXVv16i8v, UMINVv16i8v)>;

// ASIMD multiply
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^MULv(16i8|2i32(_indexed)?|4i(16(_indexed)?|32(_indexed)?))$",
    "^MULv8i(16(_indexed)?|8)$",
    "^SQDMULHv(1i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$",
    "^SQDMULHv(4i(16(_indexed)?|32(_indexed)?)|8i16(_indexed)?)$",
    "^SQRDMULHv(1i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$",
    "^SQRDMULHv(4i(16(_indexed)?|32(_indexed)?)|8i16(_indexed)?)$")>;

// ASIMD multiply accumulate
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^MLAv(16i8|2i32(_indexed)?|4i(16(_indexed)?|32(_indexed)?))$",
    "^MLAv8i(16(_indexed)?|8)$",
    "^MLSv(16i8|2i32(_indexed)?|4i(16(_indexed)?|32(_indexed)?))$",
    "^MLSv8i(16(_indexed)?|8)$")>;

// ASIMD multiply accumulate high
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^SQRDMLAHv(1i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$",
    "^SQRDMLAHv(4i(16(_indexed)?|32(_indexed)?)|8i16(_indexed)?)$",
    "^SQRDMLSHv(1i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$",
    "^SQRDMLSHv(4i(16(_indexed)?|32(_indexed)?)|8i16(_indexed)?)$")>;

// ASIMD multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^SMLALv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^SMLALv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^SMLALv8i(16_v4i32|8_v8i16)$",
    "^SMLSLv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^SMLSLv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^SMLSLv8i(16_v4i32|8_v8i16)$",
    "^UMLALv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^UMLALv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^UMLALv8i(16_v4i32|8_v8i16)$",
    "^UMLSLv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^UMLSLv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^UMLSLv8i(16_v4i32|8_v8i16)$")>;

// ASIMD multiply accumulate saturating long
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^SQDMLALi(16|32)$",
    "^SQDMLALv(1i(32_indexed|64_indexed)|2i32_(indexed|v2i64))$",
    "^SQDMLALv(4i(16_(indexed|v4i32)|32_v2i64)|8i16_v4i32)$",
    "^SQDMLSLi(16|32)$",
    "^SQDMLSLv(1i(32_indexed|64_indexed)|2i32_(indexed|v2i64))$",
    "^SQDMLSLv(4i(16_(indexed|v4i32)|32_v2i64)|8i16_v4i32)$")>;

// ASIMD multiply/multiply long (8x8) polynomial, D-form
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv8i8, PMULv8i8)>;

// ASIMD multiply/multiply long (8x8) polynomial, Q-form
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv16i8, PMULv16i8)>;

// ASIMD multiply long
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^SMULLv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^SMULLv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^S(MULLv8i(16_v4i32|8_v8i16)|QDMULLi(16|32))$",
    "^SQDMULLv(1i(32_indexed|64_indexed)|2i32_(indexed|v2i64))$",
    "^SQDMULLv(4i(16_(indexed|v4i32)|32_v2i64)|8i16_v4i32)$",
    "^UMULLv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^UMULLv4i(16_(indexed|v4i32)|32_v2i64)$",
    "^UMULLv8i(16_v4i32|8_v8i16)$")>;

// ASIMD pairwise add and accumulate long
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^SADALPv(16i8_v8i16|2i32_v1i64|4i(16_v2i32|32_v2i64))$",
    "^SADALPv8i(16_v4i32|8_v4i16)$",
    "^UADALPv(16i8_v8i16|2i32_v1i64|4i(16_v2i32|32_v2i64))$",
    "^UADALPv8i(16_v4i32|8_v4i16)$")>;

// ASIMD shift accumulate
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^SRSRA(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^SRSRAv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^SSRA(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^SSRAv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^URSRA(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^URSRAv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^USRA(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^USRAv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$")>;

// ASIMD shift by immed, basic
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^SHL(Lv(16i8|2i32|4i(16|32)|8i(16|8))|d)$",
//     "^SHLv(16i8_shift|2i(32_shift|64_shift))$",
//     "^SHLv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
//     "^SSHR(d|v(16i8_shift|2i(32_shift|64_shift)))$",
//     "^SSHRv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
//     "^USHR(d|v(16i8_shift|2i(32_shift|64_shift)))$",
//     "^USHRv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$")>;

// ASIMD shift by immed, basic with rounding
def : InstRW<[C1ProWrite_2c_1V1], (instregex
    "^SHRNv(2i32_shift|4i16_shift|8i8_shift)$",
    "^SSHLLv(16i8_shift|2i32_shift|4i(16_shift|32_shift))$",
    "^SSHLLv8i(16_shift|8_shift)$",
    "^USHLLv(16i8_shift|2i32_shift|4i(16_shift|32_shift))$",
    "^USHLLv8i(16_shift|8_shift)$")>;

// ASIMD shift by immed and insert, basic
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^SLI(d|v(16i8_shift|2i(32_shift|64_shift)))$",
//     "^SLIv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
//     "^SRI(d|v(16i8_shift|2i(32_shift|64_shift)))$",
//     "^SRIv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$")>;

// ASIMD shift by immed, complex
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^RSHRNv(2i32_shift|4i16_shift|8i8_shift)$",
    "^SQRSHRN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^SQRSHRUN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^SQSHLU((b|d|h|s)|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^SQSHL(Uv(4i(16_shift|32_shift)|8i(16_shift|8_shift))|b)$",
    "^SQSHL((d|h|s)|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^SQSHLv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^SQSHRN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^SQSHRUN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^SRSHR(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^SRSHRv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^UQRSHRN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^UQSHL((b|d|h|s)|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^UQSHLv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$",
    "^UQSHRN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^URSHR(d|v(16i8_shift|2i(32_shift|64_shift)))$",
    "^URSHRv(4i(16_shift|32_shift)|8i(16_shift|8_shift))$")>;

// ASIMD shift by register, basic
def : InstRW<[C1ProWrite_2c_1V1], (instregex
    "^(S|U)SHLv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// ASIMD shift by register, complex
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^SQRSHLv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^SQSHLv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^SRSHLv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^UQRSHLv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^UQSHLv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^URSHLv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// -----------------------------------------------------------------------------
// 2.17 ASIMD ﬂoating-point instructions / 2-16 AArch64 ASIMD ﬂoating-point
// instructions

// ASIMD FP absolute value/ diﬀerence
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FABSv2f32, FABSv2f64, FABSv4f16, FABSv4f32, FABSv8f16)>;

// ASIMD FP absolute value/ diﬀerence
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs FABDv2f32, FABDv2f64, FABDv4f16,
//     FABDv4f32, FABDv8f16)>;

// ASIMD FP arith, normal
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FADDv2f32, FADDv2f64, FADDv4f16, FADDv4f32, FADDv8f16, FSUBv2f32, FSUBv2f64,
    FSUBv4f16)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FSUBv4f32, FSUBv8f16)>;

// ASIMD FP compare
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^FACG(E|T)(16|32|64|v(2f(32|64)|4f(16|32)|8f16))$",
//     "^FCMEQ(16|32|64)$",
//     "^FCMEQv(1i(16rz|32rz|64rz)|2(f(32|64)|i(32rz|64rz)))$",
//     "^FCMEQv(4(f(16|32)|i(16rz|32rz))|8(f16|i16rz))$",
//     "^FCMGE(16|32|64)$",
//     "^FCMGEv(1i(16rz|32rz|64rz)|2(f(32|64)|i(32rz|64rz)))$",
//     "^FCMGEv(4(f(16|32)|i(16rz|32rz))|8(f16|i16rz))$",
//     "^FCMGT(16|32|64)$",
//     "^FCMGTv(1i(16rz|32rz|64rz)|2(f(32|64)|i(32rz|64rz)))$",
//     "^FCMGTv(4(f(16|32)|i(16rz|32rz))|8(f16|i16rz))$",
//     "^FCMLEv(1i(16rz|32rz|64rz)|2i(32rz|64rz)|4i(16rz|32rz))$",
//     "^FCMLEv8i16rz$",
//     "^FCMLTv(1i(16rz|32rz|64rz)|2i(32rz|64rz)|4i(16rz|32rz))$",
//     "^FCMLTv8i16rz$")>;

// ASIMD FP complex add
def : InstRW<[C1ProWrite_3c_1V], (instrs FCADDv2f32, FCADDv2f64, FCADDv4f16,
    FCADDv4f32, FCADDv8f16)>;

// ASIMD FP complex multiply add
def : InstRW<[C1ProWrite_4c_1V], (instrs FCMLAv2f32, FCMLAv2f64, FCMLAv4f16,
    FCMLAv4f16_indexed, FCMLAv4f32, FCMLAv4f32_indexed, FCMLAv8f16,
    FCMLAv8f16_indexed)>;

// ASIMD FP convert, long (F16 to F32)
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FCVTLv4i16, FCVTLv8i16)>;

// ASIMD FP convert, long (F32 to F64)
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTLv2i32, FCVTLv4i32)>;

// ASIMD FP convert, narrow (F32 to F16)
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FCVTNv4i16)>;

// ASIMD FP convert, narrow (F64 to F32)
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTNv2i32)>;

// ASIMD FP convert, other, D- form F32 and Q-form F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc, C1ProWrite_3c_1V>], (instregex
    "^FCVT(A|M|N|P)(S|U)v2f(32|64)$",
    "^FCVTZ(S|U)v2(f(32|64)|i(32_shift|64_shift))$")>;

// ASIMD FP convert, other, D- form F32 and Q-form F64
def : InstRW<[C1ProWrite_3c_1V], (instrs SCVTFv2f32, SCVTFv2f64,
    SCVTFv2i32_shift, SCVTFv2i64_shift, UCVTFv2f32, UCVTFv2f64,
    UCVTFv2i32_shift, UCVTFv2i64_shift)>;

// ASIMD FP convert, other, D- form F16 and Q-form F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc, C1ProWrite_4c_1V_2rc>], (instregex
    "^FCVT(A|M|N|P)(S|U)v4f(16|32)$",
    "^FCVTZ(S|U)v4(f(16|32)|i(16_shift|32_shift))$")>;

// ASIMD FP convert, other, D- form F16 and Q-form F32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs SCVTFv4f16, SCVTFv4f32,
    SCVTFv4i16_shift, SCVTFv4i32_shift, UCVTFv4f16, UCVTFv4f32,
    UCVTFv4i16_shift, UCVTFv4i32_shift)>;

// ASIMD FP convert, other, Q- form F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_4d2d2rc, C1ProWrite_6c_1V_4rc>], (instregex
    "^FCVT((A|M|N|P)(S|U)v8f16|Z(S|U)v8(f16|i16_shift))$")>;

// ASIMD FP convert, other, Q- form F16
def : InstRW<[C1ProWrite_6c_1V_4rc], (instrs SCVTFv8f16, SCVTFv8i16_shift,
    UCVTFv8f16, UCVTFv8i16_shift)>;

// ASIMD FP divide, D-form, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_8c_1V0_4rc>], (instrs
    FDIVv4f16)>;

// ASIMD FP divide, D-form, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_8c_1V0_2rc>], (instrs
    FDIVv2f32)>;

// ASIMD FP divide, Q-form, F16
def : InstRW<[C1ProWrite_12c_1V0_8rc], (instrs FDIVv8f16)>;

// ASIMD FP divide, Q-form, F32
def : InstRW<[C1ProWrite_10c_1V0_4rc], (instrs FDIVv4f32)>;

// ASIMD FP divide, Q-form, F64
def : InstRW<[C1ProWrite_13c_1V0_2rc], (instrs FDIVv2f64)>;

// ASIMD FP max/min, normal
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FMAXNMv(2f(32|64)|4f(16|32)|8f16)$",
    "^FMAXv(2f(32|64)|4f(16|32)|8f16)$",
    "^FMINNMv(2f(32|64)|4f(16|32)|8f16)$",
    "^FMINv(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP arith, max/min, pairwise
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FADDPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$",
    "^FMAXNMPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$",
    "^FMAXPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$",
    "^FMINNMPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$",
    "^FMINPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$")>;

// ASIMD FP max/min, reduce, F32 and D-form F16
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FMAXNMVv4i16v, FMAXNMVv4i32v,
    FMAXVv4i16v, FMAXVv4i32v, FMINNMVv4i16v, FMINNMVv4i32v, FMINVv4i16v,
    FMINVv4i32v)>;

// ASIMD FP max/min, reduce, Q-form F16
def : InstRW<[C1ProWrite_6c_1V_3rc], (instrs FMAXNMVv8i16v, FMAXVv8i16v,
    FMINNMVv8i16v, FMINVv8i16v)>;

// ASIMD FP multiply
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FMULX(16|32|64|v1i(16_indexed|32_indexed|64_indexed))$",
    "^FMULXv2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FMULXv4(f(16|32)|i(16_indexed|32_indexed))$",
    "^FMULXv8(f16|i16_indexed)$")>;

// ASIMD FP multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FMULv2f32, FMULv2f64, FMULv2i32_indexed, FMULv2i64_indexed, FMULv4f16,
    FMULv4f32, FMULv4i16_indexed, FMULv4i32_indexed)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FMULv8f16, FMULv8i16_indexed)>;

// ASIMD FP multiply accumulate
def : InstRW<[C1ProWrite_4c_1V], (instregex
    "^FMLAv1i(16_indexed|32_indexed|64_indexed)$",
    "^FMLAv2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FMLAv4(f(16|32)|i(16_indexed|32_indexed))$",
    "^FMLAv8(f16|i16_indexed)$",
    "^FMLSv1i(16_indexed|32_indexed|64_indexed)$",
    "^FMLSv2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FMLSv4(f(16|32)|i(16_indexed|32_indexed))$",
    "^FMLSv8(f16|i16_indexed)$")>;

// ASIMD FP multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V], (instrs FMLALlanev4f16, FMLALlanev8f16,
    FMLALv4f16, FMLALv8f16, FMLSLlanev4f16, FMLSLlanev8f16, FMLSLv4f16,
    FMLSLv8f16)>;

// ASIMD FP negate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FNEGv2f32, FNEGv2f64, FNEGv4f16, FNEGv4f32, FNEGv8f16)>;

// ASIMD FP round, D-form F32 and Q-form F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FRINT(32(X|Z)v2f(32|64)|64(X|Z)v2f(32|64)|(A|I)v2f(32|64))$",
    "^FRINT(M|N|P|X|Z)v2f(32|64)$")>;

// ASIMD FP round, D-form F16 and Q-form F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FRINT(32(X|Z)v4f32|64(X|Z)v4f32|(A|I|M|N|P|X|Z)v4f(16|32))$")>;

// ASIMD FP round, Q-form F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instrs
    FRINTAv8f16, FRINTIv8f16, FRINTMv8f16, FRINTNv8f16, FRINTPv8f16,
    FRINTXv8f16, FRINTZv8f16)>;

// ASIMD FP square root, D- form, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_8c_1V0_4rc>], (instrs
    FSQRTv4f16)>;

// ASIMD FP square root, D- form, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEMC_12rc, C1ProWrite_8c_1V0_2rc>], (instrs
    FSQRTv2f32)>;

// ASIMD FP square root, Q- form, F16
def : InstRW<[C1ProWrite_12c_1V0_8rc], (instrs FSQRTv8f16)>;

// ASIMD FP square root, Q- form, F32
def : InstRW<[C1ProWrite_10c_1V0_4rc], (instrs FSQRTv4f32)>;

// ASIMD FP square root, Q- form, F64
def : InstRW<[C1ProWrite_13c_1V0_2rc], (instrs FSQRTv2f64)>;

// -----------------------------------------------------------------------------
// 2.18 ASIMD BFloat16 (BF16) instructions / 2-17 AArch64 ASIMD BFloat (BF16)
// instructions

// ASIMD convert, F32 to BF16
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs BFCVTN, BFCVTN2)>;

// ASIMD dot product
def : InstRW<[C1ProWrite_4c_1V], (instrs BF16DOTlanev4bf16, BF16DOTlanev8bf16,
    BFDOTv4bf16, BFDOTv8bf16)>;

// ASIMD matrix multiply accumulate
def : InstRW<[C1ProWrite_5c_1V], (instrs BFMMLA)>;

// ASIMD multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V], (instrs BFMLALB, BFMLALBIdx, BFMLALT,
    BFMLALTIdx)>;

// Scalar convert, F32 to BF16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    BFCVT)>;

// -----------------------------------------------------------------------------
// 2.19 ASIMD miscellaneous instructions / 2-18 AArch64 ASIMD miscellaneous
// instructions

// ASIMD bit reverse
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs RBITv16i8, RBITv8i8)>;

// ASIMD bitwise insert
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs BIFv16i8, BIFv8i8, BITv16i8, BITv8i8,
//     BSLv16i8, BSLv8i8)>;

// ASIMD count
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^C(L(S|Z)v(16i8|2i32|4i(16|32)|8i(16|8))|NTv(16i8|8i8))$")>;

// ASIMD duplicate, gen reg
def : InstRW<[C1ProWrite_3c_1M0], (instrs DUPv16i8gpr, DUPv2i32gpr, DUPv2i64gpr,
    DUPv4i16gpr, DUPv4i32gpr, DUPv8i16gpr, DUPv8i8gpr)>;

// ASIMD duplicate, element
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs DUPi16, DUPi32, DUPi64, DUPi8,
//     DUPv16i8lane, DUPv2i32lane, DUPv2i64lane, DUPv4i16lane)>;
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs DUPv4i32lane, DUPv8i16lane,
//     DUPv8i8lane)>;

// ASIMD extract
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs EXTv16i8, EXTv8i8)>;

// ASIMD extract narrow
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs XTNv2i32, XTNv4i16, XTNv8i8)>;

// ASIMD extract narrow, saturating
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^SQXTNv(1i(16|32|8)|2i32|4i16|8i8)$",
    "^SQXTUNv(1i(16|32|8)|2i32|4i16|8i8)$",
    "^UQXTNv(1i(16|32|8)|2i32|4i16|8i8)$")>;

// ASIMD insert, element to element
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs INSvi16lane, INSvi32lane, INSvi64lane,
//     INSvi8lane)>;

// ASIMD move, FP immed
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    FMOVv4f16_ns, FMOVv8f16_ns)>;

// ASIMD reciprocal and square root estimate, D-form U32
def : InstRW<[C1ProWrite_3c_1V], (instrs URECPEv2i32, URSQRTEv2i32)>;

// ASIMD reciprocal and square root estimate, Q-form U32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs URECPEv4i32, URSQRTEv4i32)>;

// ASIMD reciprocal and square root estimate, D-form F32 and scalar forms
def : InstRW<[C1ProWrite_3c_1V], (instrs FRECPEv2f32, FRSQRTEv2f32)>;

// ASIMD reciprocal and square root estimate, D-form F16 and Q-form F32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FRECPEv4f16, FRECPEv4f32,
    FRSQRTEv4f16, FRSQRTEv4f32)>;

// ASIMD reciprocal and square root estimate, Q-form F16
def : InstRW<[C1ProWrite_6c_1V_4rc], (instrs FRECPEv8f16, FRSQRTEv8f16)>;

// ASIMD reciprocal exponent
def : InstRW<[C1ProWrite_3c_1V], (instrs FRECPXv1f16, FRECPXv1i32,
    FRECPXv1i64)>;

// ASIMD reciprocal step
def : InstRW<[C1ProWrite_4c_1V], (instregex
    "^FRECPS(16|32|64|v(2f(32|64)|4f(16|32)|8f16))$",
    "^FRSQRTS(16|32|64|v(2f(32|64)|4f(16|32)|8f16))$")>;

// ASIMD reverse
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^REV(16v(16i8|8i8)|32v(16i8|4i16|8i(16|8)))$",
//     "^REV64v(16i8|2i32|4i(16|32)|8i(16|8))$")>;

// ASIMD table lookup, 1 or 2 table regs
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs TBLv16i8Two, TBLv8i8Two)>;

// ASIMD table lookup, 3 table regs
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs TBLv16i8Three, TBLv8i8Three)>;

// ASIMD table lookup, 4 table regs
def : InstRW<[C1ProWrite_4c_1V_3rc], (instrs TBLv16i8Four, TBLv8i8Four)>;

// ASIMD table lookup extension, 1 table reg
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs TBXv16i8One, TBXv8i8One)>;

// ASIMD table lookup extension, 2 table reg
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs TBXv16i8Two, TBXv8i8Two)>;

// ASIMD table lookup extension, 3 table reg
def : InstRW<[C1ProWrite_6c_1V_3rc], (instrs TBXv16i8Three, TBXv8i8Three)>;

// ASIMD table lookup extension, 4 table reg
def : InstRW<[C1ProWrite_6c_1V_4rc], (instrs TBXv16i8Four, TBXv8i8Four)>;

// ASIMD transfer, element to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc, C1ProWrite_3c_1V_1S>], (instregex
    "^SMOVvi(16to(32(_idx0)?|64(_idx0)?)|32to64(_idx0)?)$",
    "^SMOVvi8to(32(_idx0)?|64(_idx0)?)$",
    "^UMOVvi(16(_idx0)?|32(_idx0)?|64_idx0|8(_idx0)?)$")>;

// ASIMD transfer, gen reg to element
def : InstRW<[C1ProWrite_5c_1M0_1V_1d2rc], (instrs INSvi16gpr, INSvi32gpr,
    INSvi64gpr, INSvi8gpr)>;

// ASIMD transpose
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^TRN(1|2)v(16i8|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// ASIMD unzip/zip
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instregex
//     "^UZP(1|2)v(16i8|2i(32|64)|4i(16|32)|8i(16|8))$",
//     "^ZIP(1|2)v(16i8|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// -----------------------------------------------------------------------------
// 2.20 ASIMD load instructions / 2-19 AArch64 ASIMD load instructions

// ASIMD load, 1 element, multiple, 1 reg, D-form
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Onev1d, LD1Onev1d_POST, LD1Onev2s,
    LD1Onev2s_POST, LD1Onev4h, LD1Onev4h_POST, LD1Onev8b, LD1Onev8b_POST)>;

// ASIMD load, 1 element, multiple, 1 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Onev16b, LD1Onev16b_POST, LD1Onev2d,
    LD1Onev2d_POST, LD1Onev4s, LD1Onev4s_POST, LD1Onev8h, LD1Onev8h_POST)>;

// ASIMD load, 1 element, multiple, 2 reg, D-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD1Twov1d, LD1Twov1d_POST,
    LD1Twov2s, LD1Twov2s_POST, LD1Twov4h, LD1Twov4h_POST, LD1Twov8b,
    LD1Twov8b_POST)>;

// ASIMD load, 1 element, multiple, 2 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD1Twov16b, LD1Twov16b_POST,
    LD1Twov2d, LD1Twov2d_POST, LD1Twov4s, LD1Twov4s_POST, LD1Twov8h,
    LD1Twov8h_POST)>;

// ASIMD load, 1 element, multiple, 3 reg, D-form
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD1Threev1d, LD1Threev1d_POST,
    LD1Threev2s, LD1Threev2s_POST, LD1Threev4h, LD1Threev4h_POST, LD1Threev8b,
    LD1Threev8b_POST)>;

// ASIMD load, 1 element, multiple, 3 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD1Threev16b, LD1Threev16b_POST,
    LD1Threev2d, LD1Threev2d_POST, LD1Threev4s, LD1Threev4s_POST, LD1Threev8h,
    LD1Threev8h_POST)>;

// ASIMD load, 1 element, multiple, 4 reg, D-form
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs LD1Fourv1d, LD1Fourv1d_POST,
    LD1Fourv2s, LD1Fourv2s_POST, LD1Fourv4h, LD1Fourv4h_POST, LD1Fourv8b,
    LD1Fourv8b_POST)>;

// ASIMD load, 1 element, multiple, 4 reg, Q-form
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs LD1Fourv16b, LD1Fourv16b_POST,
    LD1Fourv2d, LD1Fourv2d_POST, LD1Fourv4s, LD1Fourv4s_POST, LD1Fourv8h,
    LD1Fourv8h_POST)>;

// ASIMD load, 1 element, one lane, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD1i16, LD1i16_POST,
    LD1i32, LD1i32_POST, LD1i8, LD1i8_POST)>;

// ASIMD load, 1 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD1i64, LD1i64_POST)>;

// ASIMD load, 1 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Rv2s, LD1Rv2s_POST, LD1Rv4h,
    LD1Rv4h_POST, LD1Rv8b, LD1Rv8b_POST)>;

// ASIMD load, 1 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Rv1d, LD1Rv1d_POST)>;

// ASIMD load, 1 element, all lanes, Q-form
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Rv16b, LD1Rv16b_POST, LD1Rv2d,
    LD1Rv2d_POST, LD1Rv4s, LD1Rv4s_POST, LD1Rv8h, LD1Rv8h_POST)>;

// ASIMD load, 2 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD2Twov2s, LD2Twov2s_POST,
    LD2Twov4h, LD2Twov4h_POST, LD2Twov8b, LD2Twov8b_POST)>;

// ASIMD load, 2 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T3p2], (instrs LD2Twov16b,
    LD2Twov16b_POST, LD2Twov4s, LD2Twov4s_POST, LD2Twov8h, LD2Twov8h_POST)>;

// ASIMD load, 2 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T3p2], (instrs LD2Twov2d,
    LD2Twov2d_POST)>;

// ASIMD load, 2 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD2i16, LD2i16_POST, LD2i8,
    LD2i8_POST)>;

// ASIMD load, 2 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD2i32, LD2i32_POST)>;

// ASIMD load, 2 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc_T2], (instrs LD2i64, LD2i64_POST)>;

// ASIMD load, 2 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD2Rv2s, LD2Rv2s_POST, LD2Rv4h,
    LD2Rv4h_POST, LD2Rv8b, LD2Rv8b_POST)>;

// ASIMD load, 2 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD2Rv1d, LD2Rv1d_POST)>;

// ASIMD load, 2 element, all lanes, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD2Rv16b, LD2Rv16b_POST, LD2Rv2d,
    LD2Rv2d_POST, LD2Rv4s, LD2Rv4s_POST, LD2Rv8h, LD2Rv8h_POST)>;

// ASIMD load, 3 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD3Threev2s, LD3Threev2s_POST,
    LD3Threev4h, LD3Threev4h_POST, LD3Threev8b, LD3Threev8b_POST)>;

// ASIMD load, 3 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_10c_1L_1V_5d3rc], (instrs LD3Threev16b,
    LD3Threev16b_POST, LD3Threev4s, LD3Threev4s_POST, LD3Threev8h,
    LD3Threev8h_POST)>;

// ASIMD load, 3 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_10c_1L_1V_5d3rc], (instrs LD3Threev2d,
    LD3Threev2d_POST)>;

// ASIMD load, 3 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD3i16, LD3i16_POST, LD3i8,
    LD3i8_POST)>;

// ASIMD load, 3 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD3i32, LD3i32_POST)>;

// ASIMD load, 3 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD3i64, LD3i64_POST)>;

// ASIMD load, 3 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv2s, LD3Rv2s_POST, LD3Rv4h,
    LD3Rv4h_POST, LD3Rv8b, LD3Rv8b_POST)>;

// ASIMD load, 3 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv1d, LD3Rv1d_POST)>;

// ASIMD load, 3 element, all lanes, Q-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv16b, LD3Rv16b_POST, LD3Rv4s,
    LD3Rv4s_POST, LD3Rv8h, LD3Rv8h_POST)>;

// ASIMD load, 3 element, all lanes, Q-form, D
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv2d, LD3Rv2d_POST)>;

// ASIMD load, 4 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Fourv2s, LD4Fourv2s_POST,
    LD4Fourv4h, LD4Fourv4h_POST, LD4Fourv8b, LD4Fourv8b_POST)>;

// ASIMD load, 4 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Fourv16b, LD4Fourv16b_POST,
    LD4Fourv4s, LD4Fourv4s_POST, LD4Fourv8h, LD4Fourv8h_POST)>;

// ASIMD load, 4 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Fourv2d, LD4Fourv2d_POST)>;

// ASIMD load, 4 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4i16, LD4i16_POST, LD4i8,
    LD4i8_POST)>;

// ASIMD load, 4 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4i32, LD4i32_POST)>;

// ASIMD load, 4 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4i64, LD4i64_POST)>;

// ASIMD load, 4 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD4Rv2s, LD4Rv2s_POST,
    LD4Rv4h, LD4Rv4h_POST, LD4Rv8b, LD4Rv8b_POST)>;

// ASIMD load, 4 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Rv1d, LD4Rv1d_POST)>;

// ASIMD load, 4 element, all lanes, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_5d3rc], (instrs LD4Rv16b, LD4Rv16b_POST,
    LD4Rv4s, LD4Rv4s_POST, LD4Rv8h, LD4Rv8h_POST)>;

// ASIMD load, 4 element, all lanes, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Rv2d, LD4Rv2d_POST)>;

// -----------------------------------------------------------------------------
// 2.21 ASIMD store instructions / 2-20 AArch64 ASIMD store instructions

// ASIMD store, 1 element, multiple, 1 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1Onev1d, ST1Onev1d_POST,
    ST1Onev2s, ST1Onev2s_POST, ST1Onev4h, ST1Onev4h_POST, ST1Onev8b,
    ST1Onev8b_POST)>;

// ASIMD store, 1 element, multiple, 1 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1Onev16b, ST1Onev16b_POST,
    ST1Onev2d, ST1Onev2d_POST, ST1Onev4s, ST1Onev4s_POST, ST1Onev8h,
    ST1Onev8h_POST)>;

// ASIMD store, 1 element, multiple, 2 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1Twov1d, ST1Twov1d_POST,
    ST1Twov2s, ST1Twov2s_POST, ST1Twov4h, ST1Twov4h_POST, ST1Twov8b,
    ST1Twov8b_POST)>;

// ASIMD store, 1 element, multiple, 2 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1Twov16b, ST1Twov16b_POST,
    ST1Twov2d, ST1Twov2d_POST, ST1Twov4s, ST1Twov4s_POST, ST1Twov8h,
    ST1Twov8h_POST)>;

// ASIMD store, 1 element, multiple, 3 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs ST1Threev1d, ST1Threev1d_POST,
    ST1Threev2s, ST1Threev2s_POST, ST1Threev4h, ST1Threev4h_POST, ST1Threev8b,
    ST1Threev8b_POST)>;

// ASIMD store, 1 element, multiple, 3 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs ST1Threev16b,
    ST1Threev16b_POST, ST1Threev2d, ST1Threev2d_POST, ST1Threev4s,
    ST1Threev4s_POST, ST1Threev8h, ST1Threev8h_POST)>;

// ASIMD store, 1 element, multiple, 4 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs ST1Fourv1d, ST1Fourv1d_POST,
    ST1Fourv2s, ST1Fourv2s_POST, ST1Fourv4h, ST1Fourv4h_POST, ST1Fourv8b,
    ST1Fourv8b_POST)>;

// ASIMD store, 1 element, multiple, 4 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs ST1Fourv16b, ST1Fourv16b_POST,
    ST1Fourv2d, ST1Fourv2d_POST, ST1Fourv4s, ST1Fourv4s_POST, ST1Fourv8h,
    ST1Fourv8h_POST)>;

// ASIMD store, 1 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1i16, ST1i16_POST, ST1i32,
    ST1i32_POST, ST1i8, ST1i8_POST)>;

// ASIMD store, 1 element, one lane, D
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1i64, ST1i64_POST)>;

// ASIMD store, 2 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2Twov2s, ST2Twov2s_POST,
    ST2Twov4h, ST2Twov4h_POST, ST2Twov8b, ST2Twov8b_POST)>;

// ASIMD store, 2 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2Twov16b, ST2Twov16b_POST,
    ST2Twov4s, ST2Twov4s_POST, ST2Twov8h, ST2Twov8h_POST)>;

// ASIMD store, 2 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2Twov2d, ST2Twov2d_POST)>;

// ASIMD store, 2 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2i16, ST2i16_POST, ST2i32,
    ST2i32_POST, ST2i8, ST2i8_POST)>;

// ASIMD store, 2 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2i64, ST2i64_POST)>;

// ASIMD store, 3 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_2rc], (instrs ST3Threev2s, ST3Threev2s_POST,
    ST3Threev4h, ST3Threev4h_POST, ST3Threev8b, ST3Threev8b_POST)>;

// ASIMD store, 3 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_3rc], (instrs ST3Threev16b,
    ST3Threev16b_POST, ST3Threev4s, ST3Threev4s_POST, ST3Threev8h,
    ST3Threev8h_POST)>;

// ASIMD store, 3 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01_3rc], (instrs ST3Threev2d,
    ST3Threev2d_POST)>;

// ASIMD store, 3 element, one lane, B/H
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST3i16, ST3i16_POST, ST3i8,
    ST3i8_POST)>;

// ASIMD store, 3 element, one lane, S
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST3i32, ST3i32_POST)>;

// ASIMD store, 3 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST3i64, ST3i64_POST)>;

// ASIMD store, 4 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_2rc], (instrs ST4Fourv2s, ST4Fourv2s_POST,
    ST4Fourv4h, ST4Fourv4h_POST, ST4Fourv8b, ST4Fourv8b_POST)>;

// ASIMD store, 4 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_4rc], (instrs ST4Fourv16b, ST4Fourv16b_POST,
    ST4Fourv4s, ST4Fourv4s_POST, ST4Fourv8h, ST4Fourv8h_POST)>;

// ASIMD store, 4 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST4Fourv2d, ST4Fourv2d_POST)>;

// ASIMD store, 4 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST4i16, ST4i16_POST, ST4i32,
    ST4i32_POST, ST4i8, ST4i8_POST)>;

// ASIMD store, 4 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST4i64, ST4i64_POST)>;

// -----------------------------------------------------------------------------
// 2.22 Cryptography extensions / 2-21 AArch64 Cryptography extensions

// Crypto AES ops
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs AESDrr, AESErr, AESIMCrr, AESMCrr)>;

// Crypto polynomial (64x64) multiply long
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv1i64, PMULLv2i64)>;

// Crypto SHA1 hash acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA1Crrr, SHA1Hrr, SHA1Mrrr,
    SHA1Prrr)>;

// Crypto SHA1 schedule acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA1SU0rrr, SHA1SU1rr)>;

// Crypto SHA256 hash acceleration ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SHA256H2rrr, SHA256Hrrr)>;

// Crypto SHA256 schedule acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA256SU0rr, SHA256SU1rrr)>;

// Crypto SHA512 hash acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA512H, SHA512H2, SHA512SU0,
    SHA512SU1)>;

// Crypto SHA3 ops
// Redundant override omitted because the base SchedRW has identical scheduling.
// def : InstRW<[C1ProWrite_2c_1V], (instrs BCAX, EOR3, RAX1, XAR)>;

// Crypto SM3 ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SM3PARTW1, SM3PARTW2, SM3SS1, SM3TT1A,
    SM3TT1B, SM3TT2A, SM3TT2B)>;

// Crypto SM4 ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SM4E, SM4ENCKEY)>;

// -----------------------------------------------------------------------------
// 2.23 CRC / 2-22 AArch64 CRC

// CRC checksum ops
def : InstRW<[C1ProWrite_2c_1M0_Fwd4, C1ProReadAdvance_3], (instrs CRC32Brr,
    CRC32CBrr, CRC32CHrr, CRC32CWrr, CRC32CXrr, CRC32Hrr, CRC32Wrr, CRC32Xrr)>;

// -----------------------------------------------------------------------------
// 2.24 SVE Predicate instructions / 2-23 SVE Predicate Instructions

// Loop control based on predicate
def : InstRW<[C1ProWrite_2c_1M], (instrs BRKA_PPmP, BRKA_PPzP, BRKB_PPmP,
    BRKB_PPzP)>;

// Loop control based on predicate and ﬂag setting
def : InstRW<[C1ProWrite_2c_1M], (instrs BRKAS_PPzP, BRKBS_PPzP)>;

// Loop control propagating
def : InstRW<[C1ProWrite_2c_1M], (instrs BRKN_PPzP, BRKPA_PPzPP, BRKPB_PPzPP)>;

// Loop control propagating and ﬂag setting
def : InstRW<[C1ProWrite_2c_1M], (instrs BRKNS_PPzP, BRKPAS_PPzPP,
    BRKPBS_PPzPP)>;

// Loop control based on GPR
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^WHILEG(E|T)_P(WW_(B|D|H|S)|XX_(B|D|H|S))$",
    "^WHILEH(I|S)_P(WW_(B|D|H|S)|XX_(B|D|H|S))$",
    "^WHILEL(E|O|S|T)_P(WW_(B|D|H|S)|XX_(B|D|H|S))$",
    "^WHILE(RW_PXX_(B|D|H|S)|WR_PXX_(B|D|H|S))$")>;

// Loop terminate
def : InstRW<[C1ProWrite_1c_1M], (instrs CTERMEQ_WW, CTERMEQ_XX, CTERMNE_WW,
    CTERMNE_XX)>;

// Predicate counting scalar
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^(ADD(P|V)L_XXI|CNT(B|D|H|W)_XPiI|DEC(B|D|H|W)_XPiI)$",
    "^(INC(B|D|H|W)_XPiI|RDVLI_XI)$",
    "^SQ(DEC(B|D|H|W)_XPi(I|WdI)|INC(B|D|H|W)_XPi(I|WdI))$",
    "^UQ(DEC(B|D|H|W)_(W|X)PiI|INC(B|D|H|W)_(W|X)PiI)$")>;

// Predicate counting scalar, active predicate
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^(CNTP_XPP_(B|D|H|S)|DECP_XP_(B|D|H|S)|INCP_XP_(B|D|H|S))$",
    "^SQDECP_XP(Wd_(B|D|H|S)|_(B|D|H|S))$",
    "^SQINCP_XP(Wd_(B|D|H|S)|_(B|D|H|S))$",
    "^UQ(DECP_(W|X)P_(B|D|H|S)|INCP_(W|X)P_(B|D|H|S))$")>;

// Predicate counting vector, active predicate
def : InstRW<[C1ProWrite_7c_1M_1M0_1V_2d1d2rc], (instregex
    "^(DECP_ZP_(D|H|S)|INCP_ZP_(D|H|S))$",
    "^(S|U)Q(DECP_ZP_(D|H|S)|INCP_ZP_(D|H|S))$")>;

// Predicate logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_1c_1M>], (instrs
    AND_PPzPP, BIC_PPzPP, EOR_PPzPP, ORN_PPzPP, ORR_PPzPP)>;

// Predicate logical
def : InstRW<[C1ProWrite_1c_1M], (instrs NAND_PPzPP, NOR_PPzPP)>;

// Predicate logical, ﬂag setting
def : InstRW<[C1ProWrite_1c_1M], (instrs ANDS_PPzPP, BICS_PPzPP, EORS_PPzPP,
    NANDS_PPzPP, NORS_PPzPP, ORNS_PPzPP, ORRS_PPzPP)>;

// Predicate reverse
def : InstRW<[C1ProWrite_2c_1M], (instrs REV_PP_B, REV_PP_D, REV_PP_H,
    REV_PP_S)>;

// Predicate select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_1c_1M>], (instrs
    SEL_PPPP)>;

// Predicate set
def : InstRW<[C1ProWrite_2c_1M], (instrs PFALSE, PTRUE_B, PTRUE_D, PTRUE_H,
    PTRUE_S)>;

// Predicate set/initialize, set ﬂags
def : InstRW<[C1ProWrite_2c_1M], (instrs PTRUES_B, PTRUES_D, PTRUES_H,
    PTRUES_S)>;

// Predicate ﬁnd ﬁrst/ next
def : InstRW<[C1ProWrite_2c_1M], (instrs PFIRST_B, PNEXT_B, PNEXT_D, PNEXT_H,
    PNEXT_S)>;

// Predicate test
def : InstRW<[C1ProWrite_1c_1M], (instrs PTEST_PP)>;

// Predicate transpose
def : InstRW<[C1ProWrite_2c_1M], (instrs TRN1_PPP_B, TRN1_PPP_D, TRN1_PPP_H,
    TRN1_PPP_S, TRN2_PPP_B, TRN2_PPP_D, TRN2_PPP_H, TRN2_PPP_S)>;

// Predicate unpack and widen
def : InstRW<[C1ProWrite_2c_1M], (instrs PUNPKHI_PP, PUNPKLO_PP)>;

// Predicate zip/unzip
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1M>], (instregex
    "^(UZP(1|2)_PPP_(B|D|H|S)|ZIP(1|2)_PPP_(B|D|H|S))$")>;

// -----------------------------------------------------------------------------
// 2.25 SVE ﬂoating-point instructions when not in Streaming SVE mode / 2-24 SVE
// ﬂoating-point instructions when not in Streaming SVE mode

// Floating point absolute value/diﬀerence
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FABD_ZP(ZZ_(D|H|S)_(UNDEF|ZERO)|mZ_(D|H|S))$",
    "^FABS_ZPmZ_(D|H|S)(_UNDEF)?$")>;

// Floating point arithmetic
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FADD_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^F(ADD_ZZZ_(D|H|S)|NEG_ZPmZ_(D|H|S)(_UNDEF)?)$",
    "^FSUBR_ZPZ(I_(D|H|S)_(UNDEF|ZERO)|Z_(D|H|S)_ZERO)$",
    "^FSUBR_ZPm(I|Z)_(D|H|S)$",
    "^FSUB_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^FSUB_ZZZ_(D|H|S)$")>;

// Floating point associative add, F16
def : InstRW<[C1ProWrite_16c_1V_8rc], (instrs FADDA_VPZ_H)>;

// Floating point associative add, F32
def : InstRW<[C1ProWrite_8c_1V_4rc], (instrs FADDA_VPZ_S)>;

// Floating point associative add, F64
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FADDA_VPZ_D)>;

// Floating point compare
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_T1, C1ProWrite_2c_1V>], (instregex
    "^FACG(E|T)_PPzZZ_(D|H|S)$",
    "^FCM(EQ_PPzZ(0|Z)_(D|H|S)|G(E|T)_PPzZ(0|Z)_(D|H|S))$",
    "^FCM(L(E|T)_PPzZ0_(D|H|S)|NE_PPzZ(0|Z)_(D|H|S))$",
    "^FCMUO_PPzZZ_(D|H|S)$")>;

// Floating point complex add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FCADD_ZPmZ_D, FCADD_ZPmZ_H, FCADD_ZPmZ_S)>;

// Floating point complex multiply add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instrs
    FCMLA_ZPmZZ_D, FCMLA_ZPmZZ_H, FCMLA_ZPmZZ_S, FCMLA_ZZZI_H, FCMLA_ZZZI_S)>;

// Floating point convert, long or narrow (F16 to F32 or F32 to F16)
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    FCVTLT_ZPmZ_HtoS, FCVTNT_ZPmZ_StoH, FCVT_ZPmZ_HtoS, FCVT_ZPmZ_HtoS_UNDEF,
    FCVT_ZPmZ_StoH, FCVT_ZPmZ_StoH_UNDEF)>;

// Floating point convert, long or narrow (F16 to F64, F32 to F64, F64 to F32 or
// F64 to F16)
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    FCVTLT_ZPmZ_StoD, FCVTNT_ZPmZ_DtoS, FCVT_ZPmZ_DtoH, FCVT_ZPmZ_DtoH_UNDEF,
    FCVT_ZPmZ_DtoS, FCVT_ZPmZ_DtoS_UNDEF, FCVT_ZPmZ_HtoD, FCVT_ZPmZ_HtoD_UNDEF,
    FCVT_ZPmZ_StoD, FCVT_ZPmZ_StoD_UNDEF)>;

// Floating point convert, round to odd
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    FCVTXNT_ZPmZ_DtoS, FCVTX_ZPmZ_DtoS)>;

// Floating point base2 log, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_6c_1V_4rc>], (instrs
    FLOGB_ZPmZ_H, FLOGB_ZPZZ_H_ZERO)>;

// Floating point base2 log, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_2rc>], (instrs
    FLOGB_ZPmZ_S, FLOGB_ZPZZ_S_ZERO)>;

// Floating point base2 log, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FLOGB_ZPmZ_D, FLOGB_ZPZZ_D_ZERO)>;

// Floating point convert to integer, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instregex
    "^FCVTZ(S|U)_ZPmZ_Hto(D|H|S)(_UNDEF)?$")>;

// Floating point convert to integer, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    FCVTZS_ZPmZ_StoD, FCVTZS_ZPmZ_StoD_UNDEF, FCVTZS_ZPmZ_StoS,
    FCVTZS_ZPmZ_StoS_UNDEF, FCVTZU_ZPmZ_StoD, FCVTZU_ZPmZ_StoD_UNDEF,
    FCVTZU_ZPmZ_StoS, FCVTZU_ZPmZ_StoS_UNDEF)>;

// Floating point convert to integer, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    FCVTZS_ZPmZ_DtoD, FCVTZS_ZPmZ_DtoD_UNDEF, FCVTZS_ZPmZ_DtoS,
    FCVTZS_ZPmZ_DtoS_UNDEF, FCVTZU_ZPmZ_DtoD, FCVTZU_ZPmZ_DtoD_UNDEF,
    FCVTZU_ZPmZ_DtoS, FCVTZU_ZPmZ_DtoS_UNDEF)>;

// Floating point copy
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_1c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    FCPY_ZPmI_D, FCPY_ZPmI_H, FCPY_ZPmI_S, FDUP_ZI_D, FDUP_ZI_H, FDUP_ZI_S)>;

// Floating point divide, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_12c_1V0_8rc>], (instrs
    FDIVR_ZPmZ_H, FDIVR_ZPZZ_H_ZERO, FDIV_ZPmZ_H, FDIV_ZPZZ_H_UNDEF,
    FDIV_ZPZZ_H_ZERO)>;

// Floating point divide, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_10c_1V0_4rc>], (instrs
    FDIVR_ZPmZ_S, FDIVR_ZPZZ_S_ZERO, FDIV_ZPmZ_S, FDIV_ZPZZ_S_UNDEF,
    FDIV_ZPZZ_S_ZERO)>;

// Floating point divide, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_17c_1CMEMC_17rc, C1ProWrite_13c_1V0_2rc>], (instrs
    FDIVR_ZPmZ_D, FDIVR_ZPZZ_D_ZERO, FDIV_ZPmZ_D, FDIV_ZPZZ_D_UNDEF,
    FDIV_ZPZZ_D_ZERO)>;

// Floating point arith, min/max pairwise
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FADDP_ZPmZZ_(D|H|S)$",
    "^FMAX(NMP_ZPmZZ_(D|H|S)|P_ZPmZZ_(D|H|S))$",
    "^FMIN(NMP_ZPmZZ_(D|H|S)|P_ZPmZZ_(D|H|S))$")>;

// Floating point min/max
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FMAXNM_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^FMAX_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^FMINNM_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^FMIN_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$")>;

// Floating point multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instregex
    "^FMULX_ZP(ZZ_(D|H|S)_(UNDEF|ZERO)|mZ_(D|H|S))$",
    "^FMUL_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^F(MUL_ZZZ(I_(D|H|S)|_(D|H|S))|SCALE_ZPmZ_(D|H|S))$")>;

// Floating point multiply accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instregex
    "^FMAD_ZPmZZ_(D|H|S)$",
    "^FML(A|S)_Z(P(ZZZ_(D|H|S)_UNDEF|mZZ_(D|H|S))|ZZI_(D|H|S))$",
    "^F(MSB_ZPmZZ_(D|H|S)|NMAD_ZPmZZ_(D|H|S))$",
    "^FNML(A|S)_ZP(ZZZ_(D|H|S)_UNDEF|mZZ_(D|H|S))$",
    "^FNMSB_ZPmZZ_(D|H|S)$")>;

// Floating point multiply add/sub accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instrs
    FMLALB_ZZZI_SHH, FMLALB_ZZZ_SHH, FMLALT_ZZZI_SHH, FMLALT_ZZZ_SHH,
    FMLSLB_ZZZI_SHH, FMLSLB_ZZZ_SHH, FMLSLT_ZZZI_SHH, FMLSLT_ZZZ_SHH)>;

// Floating point reciprocal estimate, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instrs
    FRECPX_ZPmZ_H, FRECPX_ZPmZ_H_UNDEF)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_6c_1V_4rc>], (instrs
    FRECPE_ZZ_H, FRSQRTE_ZZ_H)>;

// Floating point reciprocal estimate, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    FRECPX_ZPmZ_S, FRECPX_ZPmZ_S_UNDEF)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_2rc>], (instrs
    FRECPE_ZZ_S, FRSQRTE_ZZ_S)>;

// Floating point reciprocal estimate, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    FRECPX_ZPmZ_D, FRECPX_ZPmZ_D_UNDEF)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FRECPE_ZZ_D, FRSQRTE_ZZ_D)>;

// Floating point reciprocal step
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instrs
    FRECPS_ZZZ_D, FRECPS_ZZZ_H, FRECPS_ZZZ_S, FRSQRTS_ZZZ_D, FRSQRTS_ZZZ_H,
    FRSQRTS_ZZZ_S)>;

// Floating point reduction, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_24c_1CMEVXALU_1CMEPERMS_5d3rc, C1ProWrite_12c_1V_3rc>], (instrs
    FADDV_VPZ_H)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_12c_1V_3rc>], (instrs
    FMAXNMV_VPZ_H, FMAXV_VPZ_H, FMINNMV_VPZ_H, FMINV_VPZ_H)>;

// Floating point reduction, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_20c_1CMEVXALU_1CMEPERMS_4d2rc, C1ProWrite_9c_1V_2rc>], (instrs
    FADDV_VPZ_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_9c_1V_2rc>], (instrs
    FMAXNMV_VPZ_S, FMAXV_VPZ_S, FMINNMV_VPZ_S, FMINV_VPZ_S)>;

// Floating point reduction, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMS_3d2rc, C1ProWrite_6c_1V>], (instrs
    FADDV_VPZ_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_6c_1V>], (instrs
    FMAXNMV_VPZ_D, FMAXV_VPZ_D, FMINNMV_VPZ_D, FMINV_VPZ_D)>;

// Floating point round to integral, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instregex
    "^FRINT(A|M|N|P|X|Z)_ZPmZ_H(_UNDEF)?$")>;

// Floating point round to integral, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FRINT(A|M|N|P|X|Z)_ZPmZ_S(_UNDEF)?$")>;

// Floating point round to integral, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FRINT(A|M|N|P|X|Z)_ZPmZ_D(_UNDEF)?$")>;

// Floating point square root, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_12c_1V0_8rc>], (instrs
    FSQRT_ZPmZ_H, FSQRT_ZPmZ_H_UNDEF)>;

// Floating point square root, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEMC_12rc, C1ProWrite_10c_1V0_4rc>], (instrs
    FSQRT_ZPmZ_S, FSQRT_ZPmZ_S_UNDEF)>;

// Floating point square root F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_25c_1CMEMC_25rc, C1ProWrite_13c_1V0_2rc>], (instrs
    FSQRT_ZPmZ_D, FSQRT_ZPmZ_D_UNDEF)>;

// Floating point trigonometric exponentiation
def : InstRW<[C1ProWrite_2c_1V], (instrs FEXPA_ZZ_D, FEXPA_ZZ_H, FEXPA_ZZ_S)>;

// Floating point trigonometric multiply add
def : InstRW<[C1ProWrite_4c_1V], (instrs FTMAD_ZZI_D, FTMAD_ZZI_H,
    FTMAD_ZZI_S)>;

// Floating point trigonometric, miscellaneous
def : InstRW<[C1ProWrite_3c_1V], (instrs FTSMUL_ZZZ_D, FTSMUL_ZZZ_H,
    FTSMUL_ZZZ_S, FTSSEL_ZZZ_D, FTSSEL_ZZZ_H, FTSSEL_ZZZ_S)>;

// -----------------------------------------------------------------------------
// 2.26 SVE BFloat16 (BF16) instructions when not in Streaming SVE mode / 2-25
// SVE Bﬂoat16 (BF16) instructions when not in Streaming SVE mode

// Convert, F32 to BF16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    BFCVTNT_ZPmZ, BFCVT_ZPmZ)>;

// Dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXFPDOT, C1ProWrite_4c_1V>], (instrs
    BFDOT_ZZI, BFDOT_ZZZ)>;

// Matrix multiply accumulate
def : InstRW<[C1ProWrite_5c_1V], (instrs BFMMLA_ZZZ_HtoS)>;

// Multiply accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instrs
    BFMLALB_ZZZ, BFMLALB_ZZZI, BFMLALT_ZZZ, BFMLALT_ZZZI)>;

// -----------------------------------------------------------------------------
// 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode

// Arithmetic, absolute diﬀ
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)ABD_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$")>;

// Arithmetic, absolute diﬀ accum
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1>], (instrs
    SABA_ZZZ_B, SABA_ZZZ_D, SABA_ZZZ_H, SABA_ZZZ_S, UABA_ZZZ_B, UABA_ZZZ_D,
    UABA_ZZZ_H, UABA_ZZZ_S)>;

// Arithmetic, absolute diﬀ accum long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1>], (instregex
    "^(S|U)ABAL(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, absolute diﬀ long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)ABDL(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, basic
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^A(BS_ZPmZ_(B|D|H|S)(_UNDEF)?|DD_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^ADD_Z(P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ_(B|D|H|S))$",
    "^ADR_(LSL_ZZZ_(D|S)_(0|1|2|3)|(S|U)XTW_ZZZ_D_(0|1|2|3))$",
    "^(CNOT_ZPmZ_(B|D|H|S)(_UNDEF)?|NEG_ZPmZ_(B|D|H|S)(_UNDEF)?)$",
    "^SADDL(B(T_ZZZ_(D|H|S)|_ZZZ_(D|H|S))|T_ZZZ_(D|H|S))$",
    "^SADDW(B|T)_ZZZ_(D|H|S)$",
    "^SH(ADD_ZPmZ_(B|D|H|S)|SUBR_ZPmZ_(B|D|H|S))$",
    "^SHSUB_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^SSUBLB(T_ZZZ_(D|H|S)|_ZZZ_(D|H|S))$",
    "^SSUB(LT(B_ZZZ_(D|H|S)|_ZZZ_(D|H|S))|W(B|T)_ZZZ_(D|H|S))$",
    "^SUB(HN(B|T)_ZZZ_(B|H|S)|R_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^SUBR_ZP(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))$",
    "^SUB_ZI_(B|D|H|S)(_PSEUDO)?$",
    "^SUB_Z(P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ_(B|D|H|S))$",
    "^UADD(L|W)(B|T)_ZZZ_(D|H|S)$",
    "^UH(ADD_ZPmZ_(B|D|H|S)|SUBR_ZPmZ_(B|D|H|S))$",
    "^UHSUB_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^USUB(L|W)(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, complex
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^ADDHN(B|T)_ZZZ_(B|H|S)$",
    "^R(ADDHN(B|T)_ZZZ_(B|H|S)|SUBHN(B|T)_ZZZ_(B|H|S))$",
    "^SQABS_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^SQADD_Z(I_(B|D|H|S)(_PSEUDO)?|PmZ_(B|D|H|S)|ZZ_(B|D|H|S))$",
    "^SQ(NEG_ZPmZ_(B|D|H|S)(_UNDEF)?|SUBR_ZPmZ_(B|D|H|S))$",
    "^SQSUB_Z(I_(B|D|H|S)(_PSEUDO)?|PmZ_(B|D|H|S)|ZZ_(B|D|H|S))$",
    "^S(RHADD_ZPmZ_(B|D|H|S)|UQADD_ZPmZ_(B|D|H|S))$",
    "^UQADD_Z(I_(B|D|H|S)(_PSEUDO)?|PmZ_(B|D|H|S)|ZZ_(B|D|H|S))$",
    "^UQSUBR_ZPmZ_(B|D|H|S)$",
    "^UQSUB_Z(I_(B|D|H|S)(_PSEUDO)?|PmZ_(B|D|H|S)|ZZ_(B|D|H|S))$",
    "^U(RHADD_ZPmZ_(B|D|H|S)|SQADD_ZPmZ_(B|D|H|S))$")>;

// Arithmetic, large integer
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    ADCLB_ZZZ_D, ADCLB_ZZZ_S, ADCLT_ZZZ_D, ADCLT_ZZZ_S, SBCLB_ZZZ_D,
    SBCLB_ZZZ_S, SBCLT_ZZZ_D, SBCLT_ZZZ_S)>;

// Arithmetic, pairwise add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    ADDP_ZPmZ_B, ADDP_ZPmZ_D, ADDP_ZPmZ_H, ADDP_ZPmZ_S)>;

// Arithmetic, pairwise add and accum long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1>], (instrs
    SADALP_ZPmZ_D, SADALP_ZPmZ_H, SADALP_ZPmZ_S, UADALP_ZPmZ_D, UADALP_ZPmZ_H,
    UADALP_ZPmZ_S)>;

// Arithmetic, shift by vector or by wide elements
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^ASR(R_ZPmZ_(B|D|H|S)|_WIDE_Z(PmZ_(B|H|S)|ZZ_(B|H|S)))$",
    "^ASR_ZP(ZZ_(B|D|H|S)_(UNDEF|ZERO)|mZ_(B|D|H|S))$",
    "^LSL(R_ZPmZ_(B|D|H|S)|_WIDE_Z(PmZ_(B|H|S)|ZZ_(B|H|S)))$",
    "^LSL_ZP(ZZ_(B|D|H|S)_(UNDEF|ZERO)|mZ_(B|D|H|S))$",
    "^LSR(R_ZPmZ_(B|D|H|S)|_WIDE_Z(PmZ_(B|H|S)|ZZ_(B|H|S)))$",
    "^LSR_ZP(ZZ_(B|D|H|S)_(UNDEF|ZERO)|mZ_(B|D|H|S))$")>;

// Arithmetic, shift by immediate predicated
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V1>], (instregex
    "^ASR_ZP(ZI_(B|D|H|S)_(UNDEF|ZERO)|mI_(B|D|H|S))$",
    "^LS(L|R)_ZP(ZI_(B|D|H|S)_(UNDEF|ZERO)|mI_(B|D|H|S))$")>;

// Arithmetic, shift by immediate unpredicated
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ASR_ZZI_(B|D|H|S)|LS(L|R)_ZZI_(B|D|H|S))$")>;

// Arithmetic, shift and accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1>], (instregex
    "^(S|U)(RSRA_ZZI_(B|D|H|S)|SRA_ZZI_(B|D|H|S))$")>;

// Arithmetic, shift by immediate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)SHLL(B|T)_ZZI_(D|H|S)$")>;

// Arithmetic, shift right narrow by immediate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V1>], (instrs
    SHRNB_ZZI_B, SHRNB_ZZI_H, SHRNB_ZZI_S, SHRNT_ZZI_B, SHRNT_ZZI_H,
    SHRNT_ZZI_S)>;

// Arithmetic, shift by immediate and insert
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    SLI_ZZI_B, SLI_ZZI_D, SLI_ZZI_H, SLI_ZZI_S, SRI_ZZI_B, SRI_ZZI_D, SRI_ZZI_H,
    SRI_ZZI_S)>;

// Arithmetic, shift complex
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^(RSHRN(B|T)_ZZI_(B|H|S)|SQRSHLR_ZPmZ_(B|D|H|S))$",
    "^SQRSHL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^SQRSHR(N(B|T)_ZZI_(B|H|S)|UN(B|T)_ZZI_(B|H|S))$",
    "^SQSHLR_ZPmZ_(B|D|H|S)$",
    "^SQSHLU_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$",
    "^SQSHL_ZP(Z(I|Z)_(B|D|H|S)_UNDEF|m(I|Z)_(B|D|H|S))$",
    "^SQSHR(N(B|T)_ZZI_(B|H|S)|UN(B|T)_ZZI_(B|H|S))$",
    "^UQRSHLR_ZPmZ_(B|D|H|S)$",
    "^UQRSHL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^UQ(RSHRN(B|T)_ZZI_(B|H|S)|SHLR_ZPmZ_(B|D|H|S))$",
    "^UQSHL_ZP(Z(I|Z)_(B|D|H|S)_UNDEF|m(I|Z)_(B|D|H|S))$",
    "^UQSHRN(B|T)_ZZI_(B|H|S)$")>;

// Arithmetic, shift right for divide
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instrs
    ASRD_ZPmI_B, ASRD_ZPZI_B_ZERO, ASRD_ZPmI_D, ASRD_ZPZI_D_ZERO, ASRD_ZPmI_H,
    ASRD_ZPZI_H_ZERO, ASRD_ZPmI_S, ASRD_ZPZI_S_ZERO)>;

// Arithmetic, shift rounding
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^SRSHLR_ZPmZ_(B|D|H|S)$",
    "^SRSHL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^SRSHR_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$",
    "^URSHLR_ZPmZ_(B|D|H|S)$",
    "^URSHL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^URSHR_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$")>;

// Bit manipulation
def : InstRW<[C1ProWrite_4c_1V0_2rc], (instregex
    "^B(DEP_ZZZ_(B|D|H|S)|EXT_ZZZ_(B|D|H|S)|GRP_ZZZ_(B|D|H|S))$")>;

// Bitwise select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    BSL1N_ZZZZ, BSL2N_ZZZZ, BSL_ZZZZ, NBSL_ZZZZ)>;

// Count/reverse bits
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(CL(S|Z)_ZPmZ_(B|D|H|S)(_UNDEF)?|RBIT_ZPmZ_(B|D|H|S))$")>;

// Broadcast logical bitmask immediate to vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    DUPM_ZI, DUP_ZZI_B, DUP_ZZI_D, DUP_ZZI_H, DUP_ZZI_Q, DUP_ZZI_S)>;

// Compare and set ﬂags
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVX0ALU_2rc, C1ProWrite_2c_1V>], (instregex
    "^CMPEQ_(PPzZ(I|Z)_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$",
    "^CMPG(E|T)_(PPzZ(I|Z)_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$",
    "^CMPH(I|S)_(PPzZ(I|Z)_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$",
    "^CMPL(E|O|S|T)_(PPzZI_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$",
    "^CMPNE_(PPzZ(I|Z)_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$")>;

// Complex add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instrs
    CADD_ZZI_B, CADD_ZZI_D, CADD_ZZI_H, CADD_ZZI_S, SQCADD_ZZI_B, SQCADD_ZZI_D,
    SQCADD_ZZI_H, SQCADD_ZZI_S)>;

// Complex dot product 8 bit and 16 bit elements vector and indexed forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    CDOT_ZZZI_D, CDOT_ZZZI_S, CDOT_ZZZ_D, CDOT_ZZZ_S)>;

// Complex multiply-add B H, S element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    CMLA_ZZZI_H, CMLA_ZZZI_S, CMLA_ZZZ_H, CMLA_ZZZ_S)>;

// Complex multiply-add D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    CMLA_ZZZ_D)>;

// Conditional extract operations, scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEPERMF_1CMEVX0ALU_2rc, C1ProWrite_8c_1M0_1V_1d2rc>], (instrs
    CLASTA_RPZ_B, CLASTA_RPZ_D, CLASTA_RPZ_H, CLASTA_RPZ_S, CLASTB_RPZ_B,
    CLASTB_RPZ_D, CLASTB_RPZ_H, CLASTB_RPZ_S)>;

// Conditional extract operations, SIMD&FP scalar and vector forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instregex
    "^C(LAST(A|B)_(V|Z)PZ_(B|D|H|S)|OMPACT_ZPZ_(D|S))$",
    "^SPLICE_ZPZ(Z_(B|D|H|S)|_(B|D|H|S))$")>;

// Convert to ﬂoating point, 64b to ﬂoat or convert to double
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^(S|U)CVTF_ZPmZ_(Dto(D|S)(_UNDEF)?|StoD(_UNDEF)?)$")>;

// Convert to ﬂoating point, 32b to single or half
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    SCVTF_ZPmZ_StoH, SCVTF_ZPmZ_StoH_UNDEF, SCVTF_ZPmZ_StoS,
    SCVTF_ZPmZ_StoS_UNDEF, UCVTF_ZPmZ_StoH, UCVTF_ZPmZ_StoH_UNDEF,
    UCVTF_ZPmZ_StoS, UCVTF_ZPmZ_StoS_UNDEF)>;

// Convert to ﬂoating point, 16b to half
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instrs
    SCVTF_ZPmZ_HtoH, SCVTF_ZPmZ_HtoH_UNDEF, UCVTF_ZPmZ_HtoH,
    UCVTF_ZPmZ_HtoH_UNDEF)>;

// Copy, scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEPERMS, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    CPY_ZPmR_B, CPY_ZPmR_D, CPY_ZPmR_H, CPY_ZPmR_S)>;

// Copy, scalar SIMD&FP or imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEPERMS, C1ProWrite_2c_1V>], (instregex
    "^CPY_ZP(m(I|V)_(B|D|H|S)|zI_(B|D|H|S))$")>;

// Divides, 32 bit
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_8c_1V0_8rc>], (instrs
    SDIVR_ZPmZ_S, SDIV_ZPmZ_S, SDIV_ZPZZ_S_UNDEF, UDIVR_ZPmZ_S, UDIV_ZPmZ_S,
    UDIV_ZPZZ_S_UNDEF)>;

// Divides, 64 bit
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_16c_1V0_16rc>], (instrs
    SDIVR_ZPmZ_D, SDIV_ZPmZ_D, SDIV_ZPZZ_D_UNDEF, UDIVR_ZPmZ_D, UDIV_ZPmZ_D,
    UDIV_ZPZZ_D_UNDEF)>;

// Dot product, 8 bit and 16 bit vector and indexed forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXMUL_2rc, C1ProWrite_3c_1V>], (instrs
    SDOT_ZZZI_HtoD, SDOT_ZZZI_HtoS, SDOT_ZZZ_HtoD, SDOT_ZZZ_HtoS,
    UDOT_ZZZI_HtoD, UDOT_ZZZI_HtoS, UDOT_ZZZ_HtoD, UDOT_ZZZ_HtoS)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    SDOT_ZZZI_BtoS, SDOT_ZZZ_BtoS, UDOT_ZZZI_BtoS, UDOT_ZZZ_BtoS)>;

// Dot product, 8 bit, using signed and unsigned integers
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    SUDOT_ZZZI, USDOT_ZZZ, USDOT_ZZZI)>;

// Duplicate, immediate and indexed form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    DUP_ZI_B, DUP_ZI_D, DUP_ZI_H, DUP_ZI_S)>;

// Duplicate, scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T3, C1ProWrite_3c_1M0>], (instrs
    DUP_ZR_B, DUP_ZR_D, DUP_ZR_H, DUP_ZR_S)>;

// Extend, sign or zero
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^SXT(B_ZPmZ_(D|H|S)(_UNDEF)?|H_ZPmZ_(D|S)(_UNDEF)?)$",
    "^SXTW_ZPmZ_D(_UNDEF)?$",
    "^UXT(B_ZPmZ_(D|H|S)(_UNDEF)?|H_ZPmZ_(D|S)(_UNDEF)?)$",
    "^UXTW_ZPmZ_D(_UNDEF)?$")>;

// Extract
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    EXT_ZZI, EXT_ZZI_B)>;

// Extract narrow saturating
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^SQXT(N(B|T)_ZZ_(B|H|S)|UN(B|T)_ZZ_(B|H|S))$",
    "^UQXTN(B|T)_ZZ_(B|H|S)$")>;

// Extract/insert operation SIMD and FP scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instregex
    "^(INSR_ZV_(B|D|H|S)|LAST(A|B)_VPZ_(B|D|H|S))$")>;

// Extract/insert operation scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMF_2d1rc, C1ProWrite_5c_1V>], (instrs
    LASTA_RPZ_B, LASTA_RPZ_D, LASTA_RPZ_H, LASTA_RPZ_S, LASTB_RPZ_B,
    LASTB_RPZ_D, LASTB_RPZ_H, LASTB_RPZ_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T1, C1ProWrite_5c_1V>], (instrs
    INSR_ZR_B, INSR_ZR_D, INSR_ZR_H, INSR_ZR_S)>;

// Histogram operations
def : InstRW<[C1ProWrite_2c_1V], (instrs HISTCNT_ZPzZZ_D, HISTCNT_ZPzZZ_S,
    HISTSEG_ZZZ)>;

// Horizontal operations, B, H, S form, immediate operands only
def : InstRW<[C1ProWrite_2c_1V], (instrs INDEX_II_B, INDEX_II_H, INDEX_II_S)>;

// Horizontal operations, B, H, S form, scalar, immediate operands)/ scalar
// operands only / immediate, scalar operands
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_1CMEPERMF_2d1rc, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    INDEX_IR_B, INDEX_IR_H, INDEX_IR_S, INDEX_RI_B, INDEX_RI_H, INDEX_RI_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_3d3d5rc, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    INDEX_RR_B, INDEX_RR_H, INDEX_RR_S)>;

// Horizontal operations, D form, immediate operands only
def : InstRW<[C1ProWrite_2c_1V], (instrs INDEX_II_D)>;

// Horizontal operations, D form, scalar, immediate operands)/ scalar operands
// only / immediate, scalar operands
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_1CMEPERMF_2d1rc, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    INDEX_IR_D, INDEX_RI_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_3d3d5rc, C1ProWrite_5c_1M0_1V_1d2rc>], (instrs
    INDEX_RR_D)>;

// Logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^AND_Z(I(_PSEUDO)?|P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$",
    "^BIC_Z(P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$",
    "^EOR(BT_ZZZ_(B|D|H|S)|TB_ZZZ_(B|D|H|S))$",
    "^EOR_Z(I(_PSEUDO)?|P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$",
    "^NOT_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^ORR_Z(I(_PSEUDO)?|P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$")>;

// Max/min, basic and pairwise
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^SMAX(P_ZPmZ_(B|D|H|S)|_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^SMAX_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^SMIN(P_ZPmZ_(B|D|H|S)|_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^SMIN_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^UMAX(P_ZPmZ_(B|D|H|S)|_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^UMAX_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^UMIN(P_ZPmZ_(B|D|H|S)|_ZI_(B|D|H|S)(_PSEUDO)?)$",
    "^UMIN_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$")>;

// Matching operations
def : InstRW<[C1ProWrite_2c_1V], (instrs MATCH_PPzZZ_B, MATCH_PPzZZ_H,
    NMATCH_PPzZZ_B, NMATCH_PPzZZ_H)>;

// Matrix multiply- accumulate
def : InstRW<[C1ProWrite_3c_1V], (instrs SMMLA_ZZZ, UMMLA_ZZZ, USMMLA_ZZZ)>;

// Move preﬁx
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    MOVPRFX_ZPmZ_B, MOVPRFX_ZPmZ_D, MOVPRFX_ZPmZ_H, MOVPRFX_ZPmZ_S,
    MOVPRFX_ZPzZ_B, MOVPRFX_ZPzZ_D, MOVPRFX_ZPzZ_H, MOVPRFX_ZPzZ_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    MOVPRFX_ZZ)>;

// Multiply, B, H, S, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^MUL_ZI_(B|D|H|S)(_PSEUDO)?$",
    "^MUL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^MUL_ZZZ(I_(D|H|S)|_(B|D|H|S))$",
    "^SMULH_Z(P(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))|ZZ_(B|D|H|S))$",
    "^UMULH_Z(P(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))|ZZ_(B|D|H|S))$")>;

// Multiply long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^(S|U)MULL(B|T)_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply accumulate, B, H, S element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^ML(A|S)_Z(P(ZZZ_(B|H|S)_UNDEF|mZZ_(B|H|S))|ZZI_(H|S))$")>;

// Multiply accumulate, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    MAD_ZPmZZ_D, MLA_ZPmZZ_D, MLA_ZPZZZ_D_UNDEF, MLA_ZZZI_D, MLS_ZPmZZ_D,
    MLS_ZPZZZ_D_UNDEF, MLS_ZZZI_D, MSB_ZPmZZ_D)>;

// Multiply accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^(S|U)ML(A|S)L(B|T)_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply accumulate saturating doubling long regular
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^SQDMLALB(T_ZZZ_(D|H|S)|_ZZZ(I_(D|S)|_(D|H|S)))$",
    "^SQDMLALT_ZZZ(I_(D|S)|_(D|H|S))$",
    "^SQDMLSLB(T_ZZZ_(D|H|S)|_ZZZ(I_(D|S)|_(D|H|S)))$",
    "^SQDMLSLT_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply saturating doubling high, B, H, S, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    SQDMULH_ZZZI_D, SQDMULH_ZZZI_H, SQDMULH_ZZZI_S, SQDMULH_ZZZ_B,
    SQDMULH_ZZZ_D, SQDMULH_ZZZ_H, SQDMULH_ZZZ_S)>;

// Multiply saturating doubling long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    SQDMULLB_ZZZI_D, SQDMULLB_ZZZI_S, SQDMULLB_ZZZ_D, SQDMULLB_ZZZ_H,
    SQDMULLB_ZZZ_S, SQDMULLT_ZZZI_D, SQDMULLT_ZZZI_S, SQDMULLT_ZZZ_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    SQDMULLT_ZZZ_H, SQDMULLT_ZZZ_S)>;

// Multiply saturating rounding doubling regular/complex accumulate, B, H, S, D
// element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^SQRDCMLAH_ZZZ(I_(H|S)|_(B|D|H|S))$",
    "^SQRDML(A|S)H_ZZZ(I_(D|H|S)|_(B|D|H|S))$")>;

// Multiply saturating rounding doubling regular/complex, B, H, S, D element
// size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instrs
    SQRDMULH_ZZZI_D, SQRDMULH_ZZZI_H, SQRDMULH_ZZZI_S, SQRDMULH_ZZZ_B,
    SQRDMULH_ZZZ_D, SQRDMULH_ZZZ_H, SQRDMULH_ZZZ_S)>;

// Multiply/multiply long, (8x8) polynomial
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLB_ZZZ_H, PMULLT_ZZZ_H,
    PMUL_ZZZ_B)>;

// Predicate counting vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(CNT_ZPmZ_(B|D|H|S)(_UNDEF)?|DEC(D|H|W)_ZPiI)$",
    "^(INC(D|H|W)_ZPiI|(S|U)Q(DEC(D|H|W)_ZPiI|INC(D|H|W)_ZPiI))$")>;

// Reduction, arithmetic, B form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_8c_1V_1V1_4d2rc>], (instrs
    SADDV_VPZ_B, SMAXV_VPZ_B, SMINV_VPZ_B, UADDV_VPZ_B, UMAXV_VPZ_B,
    UMINV_VPZ_B)>;

// Reduction, arithmetic, H form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_7c_1V_1V1_2d1rc>], (instrs
    SADDV_VPZ_H, SMAXV_VPZ_H, SMINV_VPZ_H, UADDV_VPZ_H, UMAXV_VPZ_H,
    UMINV_VPZ_H)>;

// Reduction, arithmetic, S form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_5c_1V>], (instrs
    SADDV_VPZ_S, SMAXV_VPZ_S, SMINV_VPZ_S, UADDV_VPZ_S, UMAXV_VPZ_S,
    UMINV_VPZ_S)>;

// Reduction, arithmetic, D form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_4c_1V>], (instrs
    SMAXV_VPZ_D, SMINV_VPZ_D, UADDV_VPZ_D, UMAXV_VPZ_D, UMINV_VPZ_D)>;

// Reduction, logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d2rc, C1ProWrite_5c_1V_1V1_2d1rc>], (instregex
    "^(ANDV_VPZ_(B|D|H|S)|EORV_VPZ_(B|D|H|S)|ORV_VPZ_(B|D|H|S))$")>;

// Reverse, vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    REVB_ZPmZ_D, REVB_ZPmZ_H, REVB_ZPmZ_S, REVH_ZPmZ_D, REVH_ZPmZ_S,
    REVW_ZPmZ_D, REV_ZZ_B, REV_ZZ_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    REV_ZZ_H, REV_ZZ_S)>;

// MRS alias: MOV; predicate: C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred.
// MRS alias: SEL; predicate: SMEMCStreamingSchedPred.
def : InstRW<[C1ProWriteVariant_SEL_ZPZZ_B], (instrs SEL_ZPZZ_B)>;

// MRS alias: MOV; predicate: C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred.
// MRS alias: SEL; predicate: SMEMCStreamingSchedPred.
def : InstRW<[C1ProWriteVariant_SEL_ZPZZ_D], (instrs SEL_ZPZZ_D)>;

// MRS alias: MOV; predicate: C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred.
// MRS alias: SEL; predicate: SMEMCStreamingSchedPred.
def : InstRW<[C1ProWriteVariant_SEL_ZPZZ_H], (instrs SEL_ZPZZ_H)>;

// MRS alias: MOV; predicate: C1ProIsSameReg0And3PredAndSMEMCStreamingSchedPred.
// MRS alias: SEL; predicate: SMEMCStreamingSchedPred.
def : InstRW<[C1ProWriteVariant_SEL_ZPZZ_S], (instrs SEL_ZPZZ_S)>;

// Table lookup
def : InstRW<[C1ProWrite_2c_1V], (instrs TBL_ZZZ_B, TBL_ZZZ_D, TBL_ZZZ_H,
    TBL_ZZZ_S)>;

// Table lookup extension
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instrs
    TBX_ZZZ_B, TBX_ZZZ_D, TBX_ZZZ_H, TBX_ZZZ_S)>;

// Transpose, vector form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    TRN1_ZZZ_B, TRN1_ZZZ_D, TRN1_ZZZ_H, TRN1_ZZZ_S, TRN2_ZZZ_B, TRN2_ZZZ_D,
    TRN2_ZZZ_H, TRN2_ZZZ_S)>;

// Unpack and extend
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^(S|U)UNPK(HI_ZZ_(D|H|S)|LO_ZZ_(D|H|S))$")>;

// Zip/unzip
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^(UZP(1|2)_ZZZ_(B|D|H|S)|ZIP(1|2)_ZZZ_(B|D|H|S))$")>;

// -----------------------------------------------------------------------------
// 2.28 SVE Load instructions when not in Streaming SVE mode / 2-27 SVE Load
// instructions when not in Streaming SVE mode

// Load vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instrs
    LDR_ZXI)>;

// Load predicate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_5c_1L_1M_2d1rc>], (instrs
    LDR_PXI)>;

// Contiguous load, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instrs
    LD1B_2Z_IMM, LD1D_2Z_IMM, LD1H_2Z_IMM, LD1W_2Z_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instrs
    LD1B_4Z_IMM, LD1D_4Z_IMM, LD1H_4Z_IMM, LD1W_4Z_IMM)>;

// Contiguous load, scalar + imm
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1(B_((D|H|S)_IMM|IMM)|D_IMM|H_((D|S)_IMM|IMM))$",
    "^LD1(S(B_(D|H|S)_IMM|H_(D|S)_IMM|W_D_IMM)|W_(D_IMM|IMM))$")>;

// Contiguous load, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instregex
    "^LD1(B(_(2Z|(D|H|S)))?|D(_2Z)?|H(_(2Z|(D|S)))?)$",
    "^LD1(S(B_(D|H|S)|H_(D|S)|W_D)|W(_(2Z|D))?)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instrs
    LD1B_4Z, LD1D_4Z, LD1H_4Z, LD1W_4Z)>;

// Contiguous load broadcast, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1L01_1L_2d3rc, C1ProWrite_6c_1L>], (instregex
    "^LD1R(B_((D|H|S)_IMM|IMM)|D_IMM|H_((D|S)_IMM|IMM))$",
    "^LD1R(Q_(B|D|H|W)_IMM|S(B_(D|H|S)_IMM|H_(D|S)_IMM|W_IMM))$",
    "^LD1RW_(D_IMM|IMM)$")>;

// Contiguous load broadcast, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1RQ_B, LD1RQ_D, LD1RQ_H, LD1RQ_W)>;

// Non temporal load, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instrs
    LDNT1B_2Z_IMM, LDNT1D_2Z_IMM, LDNT1H_2Z_IMM, LDNT1W_2Z_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instrs
    LDNT1B_4Z_IMM, LDNT1D_4Z_IMM, LDNT1H_4Z_IMM, LDNT1W_4Z_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1L01_1L_2d3rc, C1ProWrite_6c_1L>], (instrs
    LDNT1B_ZRI, LDNT1D_ZRI, LDNT1H_ZRI, LDNT1W_ZRI)>;

// Non temporal load, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instrs
    LDNT1B_2Z, LDNT1D_2Z, LDNT1H_2Z, LDNT1W_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instrs
    LDNT1B_4Z, LDNT1D_4Z, LDNT1H_4Z, LDNT1W_4Z)>;

// Non temporal load, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instrs LDNT1B_ZRR, LDNT1D_ZRR, LDNT1H_ZRR,
    LDNT1W_ZRR)>;

// Non temporal gather load, vector + scalar 32-bit element size
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs LDNT1B_ZZR_S, LDNT1H_ZZR_S,
    LDNT1SB_ZZR_S, LDNT1W_ZZR_S)>;

// Non temporal gather load, vector + scalar 64-bit element size
def : InstRW<[C1ProWrite_6c_1L_4rc], (instrs LDNT1B_ZZR_D, LDNT1D_ZZR_D,
    LDNT1H_ZZR_D, LDNT1SB_ZZR_D, LDNT1SH_ZZR_D, LDNT1SW_ZZR_D, LDNT1W_ZZR_D)>;

// Contiguous ﬁrst faulting load, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDFF1(B(_(D|H|S))?|D|H(_(D|S))?|S(B_(D|H|S)|H_(D|S)|W_D))$",
    "^LDFF1W(_D)?$")>;

// Contiguous non faulting load, scalar + imm
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDNF1(B_((D|H|S)_IMM|IMM)|D_IMM|H_((D|S)_IMM|IMM))$",
    "^LDNF1(S(B_(D|H|S)_IMM|H_(D|S)_IMM|W_D_IMM)|W_(D_IMM|IMM))$")>;

// Contiguous Load two structures to two vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_8c_1V_1L_1d2rc>], (instrs
    LD2B_IMM, LD2D_IMM, LD2H_IMM, LD2W_IMM)>;

// Contiguous Load two structures to two vectors, scalar + scalar
def : InstRW<[C1ProWrite_8c_1V_1L_1d2rc], (instrs LD2B, LD2D, LD2H, LD2W)>;

// Contiguous Load three structures to three vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_8c_1V_1L_3d5rc>], (instrs
    LD3D_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_10c_1V_1L_6d9rc>], (instrs
    LD3B_IMM, LD3H_IMM, LD3W_IMM)>;

// Contiguous Load three structures to three vectors, scalar + scalar
def : InstRW<[C1ProWrite_9c_1V_1L_1I_3d5d6rc], (instrs LD3D)>;
def : InstRW<[C1ProWrite_11c_1V_1L_1I_6d9d12rc], (instrs LD3B, LD3H, LD3W)>;

// Contiguous Load four structures to four vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_8c_1V_1L_4d6rc>], (instrs
    LD4D_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_12c_1V_1L_5d8rc>], (instrs
    LD4B_IMM, LD4H_IMM, LD4W_IMM)>;

// Contiguous Load four structures to four vectors, scalar + scalar
def : InstRW<[C1ProWrite_9c_1L_1V_1I_6d4d8rc], (instrs LD4D)>;
def : InstRW<[C1ProWrite_13c_1L_1V_1I_8d5d10rc], (instrs LD4B, LD4H, LD4W)>;

// Gather load, vector + imm, 32-bit element size
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs GLD1B_S_IMM, GLD1H_S_IMM,
    GLD1SB_S_IMM, GLD1SH_S_IMM, GLD1W_IMM, GLDFF1B_S_IMM, GLDFF1H_S_IMM,
    GLDFF1SB_S_IMM)>;
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs GLDFF1SH_S_IMM, GLDFF1W_IMM)>;

// Gather load, vector + imm, 64-bit element size
def : InstRW<[C1ProWrite_6c_1L_4rc], (instregex
    "^GLD1((B|H|W)_D_IMM|D_IMM|S(B|H|W)_D_IMM)$",
    "^GLDFF1((B|H|W)_D_IMM|D_IMM|S(B|H|W)_D_IMM)$")>;

// Gather load, 32-bit scaled, unscaled oﬀset
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^GLD1(H_S_(S|U)XTW(_SCALED)?|SH_S_(S|U)XTW(_SCALED)?)$",
    "^GLD1W_(S|U)XTW(_SCALED)?$",
    "^GLDFF1(H_S_(S|U)XTW(_SCALED)?|SH_S_(S|U)XTW(_SCALED)?)$",
    "^GLDFF1W_(S|U)XTW(_SCALED)?$")>;

// Gather load, 32-bit unpacked unscaled oﬀset, 64 bit scaled, unscaled oﬀset
def : InstRW<[C1ProWrite_6c_1L_4rc], (instregex
    "^GLD1((B|H|W)_D_(S|U)XTW|D_(S|U)XTW|S(B|H|W)_D_(S|U)XTW)$",
    "^GLDFF1((B|H|W)_D_(S|U)XTW|D_(S|U)XTW|S(B|H|W)_D_(S|U)XTW)$")>;

// Gather load, 32-bit unscaled oﬀset
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs GLD1B_S_SXTW, GLD1B_S_UXTW,
    GLD1SB_S_SXTW, GLD1SB_S_UXTW, GLDFF1B_S_SXTW, GLDFF1B_S_UXTW,
    GLDFF1SB_S_SXTW, GLDFF1SB_S_UXTW)>;

// -----------------------------------------------------------------------------
// 2.29 SVE Store instructions when not in Streaming SVE mode / 2-28 SVE Store
// instructions when not in Streaming SVE mode

// Store from predicate reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_1c_1L01_1CME_1d2rc, C1ProWrite_1c_1L01>], (instrs
    STR_PXI)>;

// Store from vector reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STR_ZXI)>;

// Contiguous store, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instregex
    "^ST1(B_(2Z_IMM|(D|H|S)_IMM|IMM)|D_(2Z_IMM|IMM))$",
    "^ST1(H_(2Z_IMM|(D|S)_IMM|IMM)|W_(2Z_IMM|D_IMM|IMM))$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instrs
    ST1B_4Z_IMM, ST1D_4Z_IMM, ST1H_4Z_IMM, ST1W_4Z_IMM)>;

// Contiguous store, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1I_1V_1d2d1rc>], (instrs
    ST1H_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1I_1V_1d2d1rc>], (instrs
    ST1H_4Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    ST1B_2Z, ST1D_2Z, ST1W_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instrs
    ST1B_4Z, ST1D_4Z, ST1W_4Z)>;

// Contiguous store, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1I_1V_1d2d1rc], (instrs ST1H, ST1H_D, ST1H_S)>;
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1B, ST1B_D, ST1B_H, ST1B_S,
    ST1D, ST1W, ST1W_D)>;

// Contiguous store two structures from two vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    ST2B_IMM, ST2D_IMM, ST2H_IMM, ST2W_IMM)>;

// Contiguous store two structures from two vectors, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST2B, ST2D, ST2H, ST2W)>;

// Contiguous store three structures from three vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_4c_1L01_1V_3rc>], (instrs
    ST3B_IMM, ST3H_IMM, ST3W_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_3c_1L01_1V_3rc>], (instrs
    ST3D_IMM)>;

// Contiguous store three structures from three vectors, scalar + scalar
def : InstRW<[C1ProWrite_4c_1L01_1I_1V_3d6d3rc], (instrs ST3B, ST3H, ST3W)>;
def : InstRW<[C1ProWrite_3c_1L01_1I_1V_3d6d3rc], (instrs ST3D)>;

// Contiguous store four structures from four vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_6c_1L01_1V_3rc>], (instrs
    ST4B_IMM, ST4H_IMM, ST4W_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_3c_1L01_1V_4rc>], (instrs
    ST4D_IMM)>;

// Contiguous store four structures from four vectors, scalar + scalar
def : InstRW<[C1ProWrite_3c_1L01_1I_1V_4d8d4rc], (instrs ST4D)>;
def : InstRW<[C1ProWrite_6c_1L01_1I_1V_3d6d3rc], (instrs ST4B, ST4H, ST4W)>;

// Non temporal store, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_2Z_IMM, STNT1B_ZRI, STNT1D_2Z_IMM, STNT1H_2Z_IMM, STNT1H_ZRI,
    STNT1W_2Z_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_4Z_IMM, STNT1D_4Z_IMM, STNT1H_4Z_IMM, STNT1W_4Z_IMM)>;

// Non temporal store, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_2Z, STNT1D_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_4Z, STNT1D_4Z)>;

// Non temporal store, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNT1B_ZRR)>;

// Scatter non temporal store, vector + scalar 32-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs STNT1B_ZZR_S, STNT1H_ZZR_S,
    STNT1W_ZRR, STNT1W_ZZR_S)>;

// Scatter non temporal store, vector + scalar 32-bit element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V_2rc>], (instrs
    STNT1W_ZRI)>;

// Scatter non temporal store, vector + scalar 64-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNT1B_ZZR_D, STNT1D_ZRR,
    STNT1D_ZZR_D, STNT1H_ZZR_D, STNT1W_ZZR_D)>;

// Scatter non temporal store, vector + scalar 64-bit element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1D_ZRI)>;

// Scatter store vector + imm 32-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs SST1B_S_IMM, SST1H_S_IMM,
    SST1W_IMM)>;

// Scatter store vector + imm 64-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs SST1B_D_IMM, SST1D_IMM,
    SST1H_D_IMM, SST1W_D_IMM)>;

// Scatter store, 32-bit scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs SST1H_S_SXTW_SCALED,
    SST1H_S_UXTW_SCALED, SST1W_SXTW_SCALED, SST1W_UXTW_SCALED)>;

// Scatter store, 32-bit unpacked unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs SST1B_D_SXTW, SST1B_D_UXTW,
    SST1D_SXTW, SST1D_UXTW, SST1H_D_SXTW, SST1H_D_UXTW, SST1W_D_SXTW,
    SST1W_D_UXTW)>;

// Scatter store, 32-bit unpacked scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs SST1D_SXTW_SCALED,
    SST1D_UXTW_SCALED, SST1H_D_SXTW_SCALED, SST1H_D_UXTW_SCALED,
    SST1W_D_SXTW_SCALED, SST1W_D_UXTW_SCALED)>;

// Scatter store, 32-bit unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instrs SST1B_S_SXTW, SST1B_S_UXTW,
    SST1H_S_SXTW, SST1H_S_UXTW, SST1W_SXTW, SST1W_UXTW)>;

// Scatter store, 64-bit scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs SST1D_SCALED, SST1H_D_SCALED,
    SST1W_D_SCALED)>;

// Scatter store, 64-bit unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs SST1B_D, SST1D, SST1H_D,
    SST1W_D)>;

// -----------------------------------------------------------------------------
// 2.30 SVE Miscellaneous instructions / 2-29 SVE miscellaneous instructions

// Read ﬁrst fault register, unpredicated
def : InstRW<[C1ProWrite_2c_1M], (instrs RDFFR_P)>;

// Read ﬁrst fault register, predicated
def : InstRW<[C1ProWrite_2c_1M], (instrs RDFFR_PPz)>;

// Read ﬁrst fault register and set ﬂags
def : InstRW<[C1ProWrite_2c_1M], (instrs RDFFRS_PPz)>;

// Write to ﬁrst fault register
def : InstRW<[C1ProWrite_2c_1M0], (instrs WRFFR)>;

// -----------------------------------------------------------------------------
// 2.31 SVE Cryptographic instructions when not in Streaming SVE mode / 2-30 SVE
// cryptographic instructions when not in Streaming SVE mode

// Crypto AES ops
def : InstRW<[C1ProWrite_2c_1V], (instrs AESD_ZZZ_B, AESE_ZZZ_B, AESIMC_ZZ_B,
    AESMC_ZZ_B)>;

// Crypto SHA3 ops
def : InstRW<[C1ProWrite_2c_1V], (instrs BCAX_ZZZZ, EOR3_ZZZZ, RAX1_ZZZ_D,
    XAR_ZZZI_B, XAR_ZZZI_D, XAR_ZZZI_H, XAR_ZZZI_S)>;

// Crypto SM4 ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SM4EKEY_ZZZ_S, SM4E_ZZZ_S)>;

// -----------------------------------------------------------------------------
// 2.32 SVE instructions added by SME and available when not in Streaming SVE
// mode / 2-31 SME instructions available when not in Streaming SVE mode

// BFloat16 ﬂoating-point multiply-subtract long from single-precision vector
// and indexed forms
def : InstRW<[C1ProWrite_4c_1V], (instrs BFMLSLB_ZZZI_S, BFMLSLB_ZZZ_S,
    BFMLSLT_ZZZI_S, BFMLSLT_ZZZ_S)>;

// Floating-point clamp to minimum/maximum number
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_5c_1CMEVXALU_2rc, C1ProWrite_2c_1V>], (instrs
    FCLAMP_VG2_2Z2Z_D, FCLAMP_VG2_2Z2Z_H, FCLAMP_VG2_2Z2Z_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_7c_1CMEVXALU_4rc, C1ProWrite_2c_1V>], (instrs
    FCLAMP_VG4_4Z4Z_D, FCLAMP_VG4_4Z4Z_H, FCLAMP_VG4_4Z4Z_S)>;

// Floating-point clamp to minimum/maximum number
def : InstRW<[C1ProWrite_2c_1V], (instrs FCLAMP_ZZZ_D, FCLAMP_ZZZ_H,
    FCLAMP_ZZZ_S)>;

// Half-precision ﬂoating-point indexed or vector forms dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V>], (instrs
    FDOT_ZZZI_S, FDOT_ZZZ_S)>;

// Predicate select between predicate register or all-false
def : InstRW<[C1ProWrite_2c_1M], (instrs PSEL_PPPRI_B, PSEL_PPPRI_D,
    PSEL_PPPRI_H, PSEL_PPPRI_S)>;

// Reverse 64-bit doublewords in elements
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    REVD_ZPmZ)>;

// Range Prefetch Memory
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEPF_2rc, C1ProWrite_4c_1L>], (instrs
    RPRFM)>;

// Signed or unsigned clamp to minimum/maximum vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_5c_1CMEVXALU_2rc, C1ProWrite_2c_1V>], (instrs
    SCLAMP_VG2_2Z2Z_B, SCLAMP_VG2_2Z2Z_D, SCLAMP_VG2_2Z2Z_H, SCLAMP_VG2_2Z2Z_S,
    UCLAMP_VG2_2Z2Z_B, UCLAMP_VG2_2Z2Z_D, UCLAMP_VG2_2Z2Z_H,
    UCLAMP_VG2_2Z2Z_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_7c_1CMEVXALU_4rc, C1ProWrite_2c_1V>], (instrs
    SCLAMP_VG4_4Z4Z_B, SCLAMP_VG4_4Z4Z_D, SCLAMP_VG4_4Z4Z_H, SCLAMP_VG4_4Z4Z_S,
    UCLAMP_VG4_4Z4Z_B, UCLAMP_VG4_4Z4Z_D, UCLAMP_VG4_4Z4Z_H,
    UCLAMP_VG4_4Z4Z_S)>;

// Signed or unsigned clamp to minimum/maximum vector
def : InstRW<[C1ProWrite_2c_1V], (instrs SCLAMP_ZZZ_B, SCLAMP_ZZZ_D,
    SCLAMP_ZZZ_H, SCLAMP_ZZZ_S, UCLAMP_ZZZ_B, UCLAMP_ZZZ_D, UCLAMP_ZZZ_H,
    UCLAMP_ZZZ_S)>;

// Signed or unsigned integer indexed or vector forms dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEMML0, C1ProWrite_3c_1V>], (instregex
    "^SDOT_VG2_M2ZZ(I_(B|H)ToS(_PSEUDO)?|_(B|H)toS(_PSEUDO)?)$",
    "^UDOT_VG2_M2ZZ(I_(B|H)ToS(_PSEUDO)?|_(B|H)toS(_PSEUDO)?)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEMML0_2rc, C1ProWrite_3c_1V>], (instregex
    "^SDOT_VG4_M4ZZ(I_(B|H)ToS(_PSEUDO)?|_(B|H)toS(_PSEUDO)?)$",
    "^UDOT_VG4_M4ZZI_(BtoS(_PSEUDO)?|HToS(_PSEUDO)?)$",
    "^UDOT_VG4_M4ZZ_(B|H)toS(_PSEUDO)?$")>;

// Signed or unsigned integer indexed or vector forms dot product
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^SDOT_VG2_M2Z2Z_(B|H)toS(_PSEUDO)?$",
    "^SDOT_VG4_M4Z4Z_(B|H)toS(_PSEUDO)?$",
    "^UDOT_VG2_M2Z2Z_(B|H)toS(_PSEUDO)?$",
    "^UDOT_VG4_M4Z4Z_(B|H)toS(_PSEUDO)?$")>;

// Signed or unsigned saturating (unsigned) extract narrow and interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc, C1ProWrite_2c_1V>], (instrs
    SQCVTN_Z4Z_DtoH, SQCVTN_Z4Z_StoB, SQCVTUN_Z4Z_DtoH, SQCVTUN_Z4Z_StoB,
    UQCVTN_Z4Z_DtoH, UQCVTN_Z4Z_StoB)>;

// Signed or unsigned saturating (unsigned) extract narrow and interleave
def : InstRW<[C1ProWrite_2c_1V], (instrs SQCVTN_Z2Z_StoH, SQCVTUN_Z2Z_StoH,
    UQCVTN_Z2Z_StoH)>;

// Signed saturating rounding shift right (unsigned) narrow by immediate and
// interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc, C1ProWrite_6c_1V1>], (instrs
    SQRSHRN_VG4_Z4ZI_B, SQRSHRN_VG4_Z4ZI_H, SQRSHRUN_VG4_Z4ZI_B,
    SQRSHRUN_VG4_Z4ZI_H)>;

// Signed saturating rounding shift right (unsigned) narrow by immediate and
// interleave
def : InstRW<[C1ProWrite_6c_1V1], (instrs SQRSHRN_Z2ZI_StoH,
    SQRSHRUN_Z2ZI_StoH)>;

// Unsigned saturating rounding shift right narrow by immediate and interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc, C1ProWrite_4c_1V1>], (instrs
    UQRSHRN_VG4_Z4ZI_B, UQRSHRN_VG4_Z4ZI_H)>;

// Unsigned saturating rounding shift right narrow by immediate and interleave
def : InstRW<[C1ProWrite_4c_1V1], (instrs UQRSHRN_Z2ZI_StoH)>;

// Loop control, based on GPR generating predicate pair
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^WHILE(G(E|T)_2PXX_(B|D|H|S)|H(I|S)_2PXX_(B|D|H|S))$",
    "^WHILEL(E|O|S|T)_2PXX_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 2.33 SVE instructions added by SME but not sent to CME when in Streaming SVE
// mode / 2-32 SME instructions not sent to CME when in Streaming SVE mode

// Add/Read multiple of Streaming SVE predicate/vector register size to scalar
// register
def : InstRW<[C1ProWrite_1c_1I], (instrs ADDSPL_XXI, ADDSVL_XXI, RDSVLI_XI)>;

// Predicate counting scalar to count from predicate-as-counter
def : InstRW<[C1ProWrite_2c_1M], (instrs CNTP_XCI_B, CNTP_XCI_D, CNTP_XCI_H,
    CNTP_XCI_S)>;

// Set pair of predicates from predicate-as- counter
def : InstRW<[C1ProWrite_4c_1M], (instrs PEXT_2PCI_B, PEXT_2PCI_D, PEXT_2PCI_H,
    PEXT_2PCI_S)>;

// Predicate as counter set
def : InstRW<[C1ProWrite_1c_1M], (instrs PTRUE_C_B, PTRUE_C_D, PTRUE_C_H,
    PTRUE_C_S)>;

// Loop control, based on GPR generating predicate as counter
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^WHILE(G(E|T)_CXX_(B|D|H|S)|H(I|S)_CXX_(B|D|H|S))$",
    "^WHILEL(E|O|S|T)_CXX_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 3.11 SME Integer instructions / 3-10 SME Integer instructions.

// Add multi-vector to ZA array vector accumulators, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs ADD_VG2_M2Z_S,
    ADD_VG2_M2Z_S_PSEUDO)>;

// Add multi-vector to ZA array vector accumulators, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs ADD_VG4_M4Z_S,
    ADD_VG4_M4Z_S_PSEUDO)>;

// Add replicated single vector to multi-vector with ZA array vector results,
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs ADD_VG2_M2ZZ_S,
    ADD_VG2_M2ZZ_S_PSEUDO)>;

// Add replicated single vector to multi-vector with ZA array vector results,
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs ADD_VG4_M4ZZ_S,
    ADD_VG4_M4ZZ_S_PSEUDO)>;

// Add multi-vector to multi-vector with ZA array vector results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs ADD_VG2_M2Z2Z_S,
    ADD_VG2_M2Z2Z_S_PSEUDO)>;

// Add multi-vector to multi-vector with ZA array vector results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs ADD_VG4_M4Z4Z_S,
    ADD_VG4_M4Z4Z_S_PSEUDO)>;

// Add replicated single vector to multi-vector with multi-vector result, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instrs ADD_VG2_2ZZ_B,
    ADD_VG2_2ZZ_D, ADD_VG2_2ZZ_H, ADD_VG2_2ZZ_S)>;

// Add replicated single vector to multi-vector with multi-vector result, 4-reg.
def : InstRW<[C1ProWrite_6c_1CMEVXALU_4rc], (instrs ADD_VG4_4ZZ_B,
    ADD_VG4_4ZZ_D, ADD_VG4_4ZZ_H, ADD_VG4_4ZZ_S)>;

// Add horizontally vector elements to ZA tile.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instrs ADDHA_MPPZ_S,
    ADDHA_MPPZ_S_PSEUDO_S)>;

// Add vertically vector elements to ZA tile.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instrs ADDVA_MPPZ_S,
    ADDVA_MPPZ_S_PSEUDO_S)>;

// Bitwise exclusive population count outer product and accumulate/sub.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs BMOPA_MPPZZ_S,
    BMOPA_MPPZZ_S_PSEUDO, BMOPS_MPPZZ_S, BMOPS_MPPZZ_S_PSEUDO)>;

// Multi-vector integer convert to floating-point, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF], (instrs SCVTF_2Z2Z_StoS,
    UCVTF_2Z2Z_StoS)>;

// Multi-vector integer convert to floating-point, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF_2rc], (instrs SCVTF_4Z4Z_StoS,
    UCVTF_4Z4Z_StoS)>;

// Multi-vector integer dot-product by indexed elements, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUDOT_VG2_M2ZZI_BToS,
    SUDOT_VG2_M2ZZI_BToS_PSEUDO, USDOT_VG2_M2ZZI_BToS,
    USDOT_VG2_M2ZZI_BToS_PSEUDO)>;

// Multi-vector integer dot-product by indexed elements, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUDOT_VG4_M4ZZI_BToS,
    SUDOT_VG4_M4ZZI_BToS_PSEUDO, USDOT_VG4_M4ZZI_BToS,
    USDOT_VG4_M4ZZI_BToS_PSEUDO)>;

// Multi-vector integer dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUDOT_VG2_M2ZZ_BToS,
    SUDOT_VG2_M2ZZ_BToS_PSEUDO, USDOT_VG2_M2ZZ_BToS,
    USDOT_VG2_M2ZZ_BToS_PSEUDO)>;

// Multi-vector integer dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUDOT_VG4_M4ZZ_BToS,
    SUDOT_VG4_M4ZZ_BToS_PSEUDO, USDOT_VG4_M4ZZ_BToS,
    USDOT_VG4_M4ZZ_BToS_PSEUDO)>;

// Multi-vector unsigned by signed integer dot-product, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs USDOT_VG2_M2Z2Z_BToS,
    USDOT_VG2_M2Z2Z_BToS_PSEUDO)>;

// Multi-vector unsigned by signed integer dot-product, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs USDOT_VG4_M4Z4Z_BToS,
    USDOT_VG4_M4Z4Z_BToS_PSEUDO)>;

// Multi-vector maximum by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^(S|U)M(AX_VG2_2ZZ_(B|D|H|S)|IN_VG2_2ZZ_(B|D|H|S))$")>;

// Multi-vector maximum by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^(S|U)M(AX_VG4_4ZZ_(B|D|H|S)|IN_VG4_4ZZ_(B|D|H|S))$")>;

// Multi-vector maximum, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^(S|U)M(AX_VG2_2Z2Z_(B|D|H|S)|IN_VG2_2Z2Z_(B|D|H|S))$")>;

// Multi-vector maximum, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^(S|U)M(AX_VG4_4Z4Z_(B|D|H|S)|IN_VG4_4Z4Z_(B|D|H|S))$")>;

// Multi-vector integer multiply-add long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLAL_MZZ_HtoS,
    SMLAL_MZZ_HtoS_PSEUDO, UMLAL_MZZ_HtoS, UMLAL_MZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLAL_MZZI_HtoS,
    SMLAL_MZZI_HtoS_PSEUDO, UMLAL_MZZI_HtoS, UMLAL_MZZI_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLAL_VG2_M2ZZI_S,
    SMLAL_VG2_M2ZZI_S_PSEUDO, UMLAL_VG2_M2ZZI_S, UMLAL_VG2_M2ZZI_S_PSEUDO)>;

// Multi-vector integer multiply-add long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLAL_VG4_M4ZZI_HtoS,
    SMLAL_VG4_M4ZZI_HtoS_PSEUDO, UMLAL_VG4_M4ZZI_HtoS,
    UMLAL_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLAL_VG2_M2ZZ_HtoS,
    SMLAL_VG2_M2ZZ_HtoS_PSEUDO, UMLAL_VG2_M2ZZ_HtoS,
    UMLAL_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLAL_VG4_M4ZZ_HtoS,
    SMLAL_VG4_M4ZZ_HtoS_PSEUDO, UMLAL_VG4_M4ZZ_HtoS,
    UMLAL_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLAL_VG2_M2Z2Z_HtoS,
    SMLAL_VG2_M2Z2Z_HtoS_PSEUDO, UMLAL_VG2_M2Z2Z_HtoS,
    UMLAL_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector integer multiply-add long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLAL_VG4_M4Z4Z_HtoS,
    SMLAL_VG4_M4Z4Z_HtoS_PSEUDO, UMLAL_VG4_M4Z4Z_HtoS,
    UMLAL_VG4_M4Z4Z_HtoS_PSEUDO)>;

// Multi-vector unsigned by signed integer multiply-add long-long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs USMLALL_MZZI_BtoS,
    USMLALL_MZZI_BtoS_PSEUDO, USMLALL_MZZ_BtoS, USMLALL_MZZ_BtoS_PSEUDO)>;

// Multi-vector integer multiply-add long-long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^SMLALL_MZZI_BtoS(_PSEUDO)?$",
    "^SMLALL_VG(2_M2ZZI_BtoS(_PSEUDO)?|4_M4ZZI_BtoS(_PSEUDO)?)$",
    "^UMLALL_MZZI_BtoS(_PSEUDO)?$",
    "^UMLALL_VG(2_M2ZZI_BtoS(_PSEUDO)?|4_M4ZZI_BtoS(_PSEUDO)?)$")>;

// Multi-vector integer multiply-add long-long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUMLALL_VG2_M2ZZI_BtoS,
    SUMLALL_VG2_M2ZZI_BtoS_PSEUDO, USMLALL_VG2_M2ZZI_BtoS,
    USMLALL_VG2_M2ZZI_BtoS_PSEUDO)>;

// Multi-vector integer multiply-add long-long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUMLALL_VG4_M4ZZI_BtoS,
    SUMLALL_VG4_M4ZZI_BtoS_PSEUDO, USMLALL_VG4_M4ZZI_BtoS,
    USMLALL_VG4_M4ZZI_BtoS_PSEUDO)>;

// Multi-vector integer multiply-add long-long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUMLALL_VG2_M2ZZ_BtoS,
    SUMLALL_VG2_M2ZZ_BtoS_PSEUDO, USMLALL_VG2_M2ZZ_BtoS,
    USMLALL_VG2_M2ZZ_BtoS_PSEUDO)>;

// Multi-vector integer multiply-add long-long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUMLALL_VG4_M4ZZ_BtoS,
    SUMLALL_VG4_M4ZZ_BtoS_PSEUDO, USMLALL_VG4_M4ZZ_BtoS,
    USMLALL_VG4_M4ZZ_BtoS_PSEUDO)>;

// Multi-vector unsigned by signed integer multiply-add long-long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs USMLALL_VG2_M2Z2Z_BtoS,
    USMLALL_VG2_M2Z2Z_BtoS_PSEUDO)>;

// Multi-vector unsigned by signed integer multiply-add long-long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs USMLALL_VG4_M4Z4Z_BtoS,
    USMLALL_VG4_M4Z4Z_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSL_MZZ_HtoS,
    SMLSL_MZZ_HtoS_PSEUDO, UMLSL_MZZ_HtoS, UMLSL_MZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSL_MZZI_HtoS,
    SMLSL_MZZI_HtoS_PSEUDO, UMLSL_MZZI_HtoS, UMLSL_MZZI_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSL_VG2_M2ZZI_S,
    SMLSL_VG2_M2ZZI_S_PSEUDO, UMLSL_VG2_M2ZZI_S, UMLSL_VG2_M2ZZI_S_PSEUDO)>;

// Multi-vector integer multiply-subtract long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSL_VG4_M4ZZI_HtoS,
    SMLSL_VG4_M4ZZI_HtoS_PSEUDO, UMLSL_VG4_M4ZZI_HtoS,
    UMLSL_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSL_VG2_M2ZZ_HtoS,
    SMLSL_VG2_M2ZZ_HtoS_PSEUDO, UMLSL_VG2_M2ZZ_HtoS,
    UMLSL_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSL_VG4_M4ZZ_HtoS,
    SMLSL_VG4_M4ZZ_HtoS_PSEUDO, UMLSL_VG4_M4ZZ_HtoS,
    UMLSL_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSL_VG2_M2Z2Z_HtoS,
    SMLSL_VG2_M2Z2Z_HtoS_PSEUDO, UMLSL_VG2_M2Z2Z_HtoS,
    UMLSL_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSL_VG4_M4Z4Z_HtoS,
    SMLSL_VG4_M4Z4Z_HtoS_PSEUDO, UMLSL_VG4_M4Z4Z_HtoS,
    UMLSL_VG4_M4Z4Z_HtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSLL_MZZ_BtoS,
    SMLSLL_MZZ_BtoS_PSEUDO, UMLSLL_MZZ_BtoS, UMLSLL_MZZ_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSLL_MZZI_BtoS,
    SMLSLL_MZZI_BtoS_PSEUDO, UMLSLL_MZZI_BtoS, UMLSLL_MZZI_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSLL_VG2_M2ZZI_BtoS,
    SMLSLL_VG2_M2ZZI_BtoS_PSEUDO, UMLSLL_VG2_M2ZZI_BtoS,
    UMLSLL_VG2_M2ZZI_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSLL_VG4_M4ZZI_BtoS,
    SMLSLL_VG4_M4ZZI_BtoS_PSEUDO, UMLSLL_VG4_M4ZZI_BtoS,
    UMLSLL_VG4_M4ZZI_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSLL_VG2_M2ZZ_BtoS,
    SMLSLL_VG2_M2ZZ_BtoS_PSEUDO, UMLSLL_VG2_M2ZZ_BtoS,
    UMLSLL_VG2_M2ZZ_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSLL_VG4_M4ZZ_BtoS,
    SMLSLL_VG4_M4ZZ_BtoS_PSEUDO, UMLSLL_VG4_M4ZZ_BtoS,
    UMLSLL_VG4_M4ZZ_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLSLL_VG2_M2Z2Z_BtoS,
    SMLSLL_VG2_M2Z2Z_BtoS_PSEUDO, UMLSLL_VG2_M2Z2Z_BtoS,
    UMLSLL_VG2_M2Z2Z_BtoS_PSEUDO)>;

// Multi-vector integer multiply-subtract long-long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLSLL_VG4_M4Z4Z_BtoS,
    SMLSLL_VG4_M4Z4Z_BtoS_PSEUDO, UMLSLL_VG4_M4Z4Z_BtoS,
    UMLSLL_VG4_M4Z4Z_BtoS_PSEUDO)>;

// Integer sum of outer products and accumulate, 2-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMOPA_MPPZZ_HtoS,
    SMOPA_MPPZZ_HtoS_PSEUDO, UMOPA_MPPZZ_HtoS, UMOPA_MPPZZ_HtoS_PSEUDO)>;

// Integer sum of outer products and accumulate, 4-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMOPA_MPPZZ_S,
    SMOPA_MPPZZ_S_PSEUDO, UMOPA_MPPZZ_S, UMOPA_MPPZZ_S_PSEUDO)>;

// Integer sum of outer products and subtract, 2-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMOPS_MPPZZ_HtoS,
    SMOPS_MPPZZ_HtoS_PSEUDO, UMOPS_MPPZZ_HtoS, UMOPS_MPPZZ_HtoS_PSEUDO)>;

// Integer sum of outer products and subtract, 4-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMOPS_MPPZZ_S,
    SMOPS_MPPZZ_S_PSEUDO, UMOPS_MPPZZ_S, UMOPS_MPPZZ_S_PSEUDO)>;

// Multi-vector saturating extract narrow, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs SQCVT_Z2Z_StoH,
    UQCVT_Z2Z_StoH)>;

// Multi-vector saturating extract narrow, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs SQCVT_Z4Z_DtoH,
    SQCVT_Z4Z_StoB, UQCVT_Z4Z_DtoH, UQCVT_Z4Z_StoB)>;

// Multi-vector signed saturating unsigned extract narrow, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    SQCVTU_Z2Z_StoH)>;

// Multi-vector signed saturating unsigned extract narrow, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs SQCVTU_Z4Z_DtoH,
    SQCVTU_Z4Z_StoB)>;

// Multi-vector signed saturating doubling multiply high by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instrs SQDMULH_VG2_2ZZ_B,
    SQDMULH_VG2_2ZZ_D, SQDMULH_VG2_2ZZ_H, SQDMULH_VG2_2ZZ_S)>;

// Multi-vector signed saturating doubling multiply high by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs SQDMULH_VG4_4ZZ_B,
    SQDMULH_VG4_4ZZ_D, SQDMULH_VG4_4ZZ_H, SQDMULH_VG4_4ZZ_S)>;

// Multi-vector signed saturating doubling multiply high, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs SQDMULH_VG2_2Z2Z_B,
    SQDMULH_VG2_2Z2Z_D, SQDMULH_VG2_2Z2Z_H, SQDMULH_VG2_2Z2Z_S)>;

// Multi-vector signed saturating doubling multiply high, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs SQDMULH_VG4_4Z4Z_B,
    SQDMULH_VG4_4Z4Z_D, SQDMULH_VG4_4Z4Z_H, SQDMULH_VG4_4Z4Z_S)>;

// Multi-vector saturating rounding shift right narrow by immediate, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs SQRSHR_VG2_Z2ZI_H,
    UQRSHR_VG2_Z2ZI_H)>;

// Multi-vector saturating rounding shift right narrow by immediate, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    SQRSHR_VG4_Z4ZI_B, SQRSHR_VG4_Z4ZI_H, UQRSHR_VG4_Z4ZI_B,
    UQRSHR_VG4_Z4ZI_H)>;

// Multi-vector signed saturating rounding shift right unsigned narrow by
// immediate, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    SQRSHRU_VG2_Z2ZI_H)>;

// Multi-vector signed saturating rounding shift right unsigned narrow by
// immediate, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    SQRSHRU_VG4_Z4ZI_B, SQRSHRU_VG4_Z4ZI_H)>;

// Multi-vector signed rounding shift left by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instrs SRSHL_VG2_2ZZ_B,
    SRSHL_VG2_2ZZ_D, SRSHL_VG2_2ZZ_H, SRSHL_VG2_2ZZ_S, URSHL_VG2_2ZZ_B,
    URSHL_VG2_2ZZ_D, URSHL_VG2_2ZZ_H, URSHL_VG2_2ZZ_S)>;

// Multi-vector signed rounding shift left by vector, 4-reg.
def : InstRW<[C1ProWrite_6c_1CMEVXALU_4rc], (instrs SRSHL_VG4_4ZZ_B,
    SRSHL_VG4_4ZZ_D, SRSHL_VG4_4ZZ_H, SRSHL_VG4_4ZZ_S, URSHL_VG4_4ZZ_B,
    URSHL_VG4_4ZZ_D, URSHL_VG4_4ZZ_H, URSHL_VG4_4ZZ_S)>;

// Multi-vector rounding shift left, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs SRSHL_VG2_2Z2Z_B,
    SRSHL_VG2_2Z2Z_D, SRSHL_VG2_2Z2Z_H, SRSHL_VG2_2Z2Z_S, URSHL_VG2_2Z2Z_B,
    URSHL_VG2_2Z2Z_D, URSHL_VG2_2Z2Z_H, URSHL_VG2_2Z2Z_S)>;

// Multi-vector rounding shift left, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instrs SRSHL_VG4_4Z4Z_B,
    SRSHL_VG4_4Z4Z_D, SRSHL_VG4_4Z4Z_H, SRSHL_VG4_4Z4Z_S, URSHL_VG4_4Z4Z_B,
    URSHL_VG4_4Z4Z_D, URSHL_VG4_4Z4Z_H, URSHL_VG4_4Z4Z_S)>;

// Subtract multi-vector from ZA array vecor accumulators, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUB_VG2_M2Z_S,
    SUB_VG2_M2Z_S_PSEUDO)>;

// Subtract multi-vector from ZA array vecor accumulators, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUB_VG4_M4Z_S,
    SUB_VG4_M4Z_S_PSEUDO)>;

// Subtract replicated single vector from multi-vector with ZA array vector
// results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUB_VG2_M2ZZ_S,
    SUB_VG2_M2ZZ_S_PSEUDO)>;

// Subtract replicated single vector from multi-vector with ZA array vector
// results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUB_VG4_M4ZZ_S,
    SUB_VG4_M4ZZ_S_PSEUDO)>;

// Subtract multi-vector from multi-vector with ZA array vector results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SUB_VG2_M2Z2Z_S,
    SUB_VG2_M2Z2Z_S_PSEUDO)>;

// Subtract multi-vector from multi-vector with ZA array vector results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUB_VG4_M4Z4Z_S,
    SUB_VG4_M4Z4Z_S_PSEUDO)>;

// Sum of outer products and accumulate.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUMOPA_MPPZZ_S,
    SUMOPA_MPPZZ_S_PSEUDO, USMOPA_MPPZZ_S, USMOPA_MPPZZ_S_PSEUDO)>;

// Sum of outer products and subtract.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SUMOPS_MPPZZ_S,
    SUMOPS_MPPZZ_S_PSEUDO, USMOPS_MPPZZ_S, USMOPS_MPPZZ_S_PSEUDO)>;

// Unpack and sign-extend multi-vector elements, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instrs SUNPK_VG2_2ZZ_D,
    SUNPK_VG2_2ZZ_H, SUNPK_VG2_2ZZ_S, UUNPK_VG2_2ZZ_D, UUNPK_VG2_2ZZ_H,
    UUNPK_VG2_2ZZ_S)>;

// Unpack and sign-extend multi-vector elements, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instrs SUNPK_VG4_4Z2Z_D,
    SUNPK_VG4_4Z2Z_H, SUNPK_VG4_4Z2Z_S, UUNPK_VG4_4Z2Z_D, UUNPK_VG4_4Z2Z_H,
    UUNPK_VG4_4Z2Z_S)>;

// Multi-vector integer vertical dot-product by indexed element.
def : InstRW<[C1ProWrite_4c_1CMEMML0_3rc], (instrs SUVDOT_VG4_M4ZZI_BToS,
    SUVDOT_VG4_M4ZZI_BToS_PSEUDO, USVDOT_VG4_M4ZZI_BToS,
    USVDOT_VG4_M4ZZI_BToS_PSEUDO)>;

// Multi-vector integer vertical dot-product by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SVDOT_VG2_M2ZZI_HtoS,
    SVDOT_VG2_M2ZZI_HtoS_PSEUDO, UVDOT_VG2_M2ZZI_HtoS,
    UVDOT_VG2_M2ZZI_HtoS_PSEUDO)>;

// Multi-vector integer vertical dot-product by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_4rc], (instrs SVDOT_VG4_M4ZZI_BtoS,
    SVDOT_VG4_M4ZZI_BtoS_PSEUDO, UVDOT_VG4_M4ZZI_BtoS,
    UVDOT_VG4_M4ZZI_BtoS_PSEUDO)>;

// -----------------------------------------------------------------------------
// 3.12 SME Misc instructions / 3-11 SME Misc instructions.

// Multi-vector conditionally select elements from two vectors, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instrs SEL_VG2_2ZC2Z2Z_B,
    SEL_VG2_2ZC2Z2Z_D, SEL_VG2_2ZC2Z2Z_H, SEL_VG2_2ZC2Z2Z_S)>;

// Multi-vector conditionally select elements from two vectors, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEPERMS], (instrs SEL_VG4_4ZC4Z4Z_B,
    SEL_VG4_4ZC4Z4Z_D, SEL_VG4_4ZC4Z4Z_H, SEL_VG4_4ZC4Z4Z_S)>;

// Concatenate elements from two vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instrs UZP_VG2_2ZZZ_B,
    UZP_VG2_2ZZZ_D, UZP_VG2_2ZZZ_H, UZP_VG2_2ZZZ_Q, UZP_VG2_2ZZZ_S)>;

// Concatenate elements from four vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instrs UZP_VG4_4Z4Z_B,
    UZP_VG4_4Z4Z_D, UZP_VG4_4Z4Z_H, UZP_VG4_4Z4Z_Q, UZP_VG4_4Z4Z_S)>;

// Zero ZT0.
def : InstRW<[C1ProWrite_1c_1CMERNMRET], (instrs ZERO_T)>;

// Interleave elements from two vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instrs ZIP_VG2_2ZZZ_B,
    ZIP_VG2_2ZZZ_D, ZIP_VG2_2ZZZ_H, ZIP_VG2_2ZZZ_Q, ZIP_VG2_2ZZZ_S)>;

// Interleave elements from four vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instrs ZIP_VG4_4Z4Z_B,
    ZIP_VG4_4Z4Z_D, ZIP_VG4_4Z4Z_H, ZIP_VG4_4Z4Z_Q, ZIP_VG4_4Z4Z_S)>;

// -----------------------------------------------------------------------------
// 3.13 SME MOV instructions / 3-12 SME MOV instructions.

// Move two ZA single-vector groups to two vector registers.
def : InstRW<[C1ProWrite_9c_1CMEMML1_5rc], (instrs MOVA_2ZMXI_H_B,
    MOVA_2ZMXI_H_D, MOVA_2ZMXI_H_H, MOVA_2ZMXI_H_S, MOVA_2ZMXI_V_B,
    MOVA_2ZMXI_V_D, MOVA_2ZMXI_V_H, MOVA_2ZMXI_V_S)>;

// Move four ZA single-vector groups to four vector registers.
def : InstRW<[C1ProWrite_13c_1CMEMML1_1CMEPERM_5d10rc], (instrs MOVA_4ZMXI_H_B,
    MOVA_4ZMXI_H_D, MOVA_4ZMXI_H_H, MOVA_4ZMXI_H_S, MOVA_4ZMXI_V_B,
    MOVA_4ZMXI_V_D, MOVA_4ZMXI_V_H, MOVA_4ZMXI_V_S)>;

// Move one or two ZA tile slices to one or two vector registers.
def : InstRW<[C1ProWrite_9c_1CMEMML1], (instrs EXTRACT_ZPMXI_H_B,
    EXTRACT_ZPMXI_H_D, EXTRACT_ZPMXI_H_H, EXTRACT_ZPMXI_H_Q, EXTRACT_ZPMXI_H_S,
    EXTRACT_ZPMXI_V_B, EXTRACT_ZPMXI_V_D, EXTRACT_ZPMXI_V_H)>;
def : InstRW<[C1ProWrite_9c_1CMEMML1], (instrs EXTRACT_ZPMXI_V_Q,
    EXTRACT_ZPMXI_V_S, MOVA_VG2_2ZMXI)>;

// Move four ZA tile slices to four vector registers.
def : InstRW<[C1ProWrite_9c_1CMEMML1_2rc], (instrs MOVA_VG4_4ZMXI)>;

// Move two vector registers to two ZA single-vector groups.
def : InstRW<[C1ProWrite_5c_1CMEMML0], (instregex
    "^MOVA_MXI2Z_(H|V)_(B|D|H|S)(_PSEUDO)?$")>;

// Move four vector registers to four ZA single-vector groups.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^MOVA_MXI4Z_(H|V)_(B|D|H|S)(_PSEUDO)?$")>;

// Move vector register to ZA tile slice.
def : InstRW<[C1ProWrite_5c_1CMEMML0], (instregex
    "^INSERT_MXIPZ_(H|V)_((B|D|H|Q|S)|PSEUDO_(B|D|H|Q|S))$")>;

// Move two vector registers to two ZA tile slices.
def : InstRW<[C1ProWrite_5c_1CMEMML0], (instrs MOVA_VG2_MXI2Z,
    MOVA_VG2_MXI2Z_PSEUDO)>;

// Move four vector registers to four ZA tile slices.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs MOVA_VG4_MXI4Z,
    MOVA_VG4_MXI4Z_PSEUDO)>;

// Move 8 bytes from general-purpose register to ZT0.
def : InstRW<[C1ProWrite_4c_1CMEPERMF_T1], (instrs MOVT_TIX)>;

// Move 8 bytes from ZT0 to general-purpose register.
def : InstRW<[C1ProWrite_8c_1CMEPERMF_1CMEVX0ALU], (instrs MOVT_XTI)>;

// -----------------------------------------------------------------------------
// 3.14 SME LOOKUP instructions / 3-13 SME LOOKUP instructions.

// Lookup table read with 2-bit/4-bit indexes.
def : InstRW<[C1ProWrite_4c_1CMEPERMF_T1], (instrs LUTI2_ZTZI_B, LUTI2_ZTZI_H,
    LUTI2_ZTZI_S, LUTI4_ZTZI_B, LUTI4_ZTZI_H, LUTI4_ZTZI_S)>;

// Lookup table read with 2-bit/4-bit indexes, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEPERMF_2rc], (instrs LUTI2_2ZTZI_B,
    LUTI2_2ZTZI_H, LUTI2_2ZTZI_S, LUTI4_2ZTZI_B, LUTI4_2ZTZI_H, LUTI4_2ZTZI_S)>;

// Lookup table read with 2-bit/4-bit indexes, 4-reg.
def : InstRW<[C1ProWrite_7c_1CMEPERMF_4rc], (instrs LUTI2_4ZTZI_B,
    LUTI2_4ZTZI_H, LUTI2_4ZTZI_S, LUTI4_4ZTZI_H, LUTI4_4ZTZI_S)>;

// -----------------------------------------------------------------------------
// 3.15 SME FP instructions / 3-14 SME FP instructions.

// Floating-point add multi-vector to ZA array vector accumulators, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FADD_VG2_M2Z_S,
    FADD_VG2_M2Z_S_PSEUDO, FSUB_VG2_M2Z_S, FSUB_VG2_M2Z_S_PSEUDO)>;

// Floating-point add multi-vector to ZA array vector accumulators, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FADD_VG4_M4Z_S,
    FADD_VG4_M4Z_S_PSEUDO, FSUB_VG4_M4Z_S, FSUB_VG4_M4Z_S_PSEUDO)>;

// Multi-vector floating-point convert from single-precision to packed
// half-precision.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T5p6], (instrs FCVT_Z2Z_StoH)>;

// Multi-vector floating-point convert from single-precision to interleaved
// half-precision.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    FCVTN_Z2Z_StoH)>;

// Multi-vector floating-point convert to integer, rounding toward zero, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs FCVTZS_2Z2Z_StoS,
    FCVTZU_2Z2Z_StoS)>;

// Multi-vector floating-point convert to integer, rounding toward zero, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instrs FCVTZS_4Z4Z_StoS,
    FCVTZU_4Z4Z_StoS)>;

// Multi-vector half-precision floating-point dot-product by indexed element,
// 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FDOT_VG2_M2ZZI_HtoS,
    FDOT_VG2_M2ZZI_HtoS_PSEUDO)>;

// Multi-vector half-precision floating-point dot-product by indexed element,
// 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FDOT_VG4_M4ZZI_HtoS,
    FDOT_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector half-precision floating-point dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FDOT_VG2_M2ZZ_HtoS,
    FDOT_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector half-precision floating-point dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FDOT_VG4_M4ZZ_HtoS,
    FDOT_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector half-precision floating-point dot-product, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FDOT_VG2_M2Z2Z_HtoS,
    FDOT_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector half-precision floating-point dot-product, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FDOT_VG4_M4Z4Z_HtoS,
    FDOT_VG4_M4Z4Z_HtoS_PSEUDO)>;

// Multi-vector floating-point min/max by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instrs FMAX_VG2_2ZZ_D,
    FMAX_VG2_2ZZ_H, FMAX_VG2_2ZZ_S, FMIN_VG2_2ZZ_D, FMIN_VG2_2ZZ_H,
    FMIN_VG2_2ZZ_S)>;

// Multi-vector floating-point min/max by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs FMAX_VG4_4ZZ_D,
    FMAX_VG4_4ZZ_H, FMAX_VG4_4ZZ_S, FMIN_VG4_4ZZ_D, FMIN_VG4_4ZZ_H,
    FMIN_VG4_4ZZ_S)>;

// Multi-vector floating-point min/max number by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs FMAXNM_VG2_2ZZ_D,
    FMAXNM_VG2_2ZZ_H, FMAXNM_VG2_2ZZ_S, FMINNM_VG2_2ZZ_D, FMINNM_VG2_2ZZ_H,
    FMINNM_VG2_2ZZ_S)>;

// Multi-vector floating-point min/max number by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs FMAXNM_VG4_4ZZ_D,
    FMAXNM_VG4_4ZZ_H, FMAXNM_VG4_4ZZ_S, FMINNM_VG4_4ZZ_D, FMINNM_VG4_4ZZ_H,
    FMINNM_VG4_4ZZ_S)>;

// Multi-vector floating-point fused multiply-add by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLA_VG2_M2ZZI_S,
    FMLA_VG2_M2ZZI_S_PSEUDO, FMLS_VG2_M2ZZI_S, FMLS_VG2_M2ZZI_S_PSEUDO)>;

// Multi-vector floating-point fused multiply-add by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLA_VG4_M4ZZI_S,
    FMLA_VG4_M4ZZI_S_PSEUDO, FMLS_VG4_M4ZZI_S, FMLS_VG4_M4ZZI_S_PSEUDO)>;

// Multi-vector floating-point fused multiply-add by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLA_VG2_M2ZZ_S,
    FMLA_VG2_M2ZZ_S_PSEUDO, FMLS_VG2_M2ZZ_S, FMLS_VG2_M2ZZ_S_PSEUDO)>;

// Multi-vector floating-point fused multiply-add by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLA_VG4_M4ZZ_S,
    FMLA_VG4_M4ZZ_S_PSEUDO, FMLS_VG4_M4ZZ_S, FMLS_VG4_M4ZZ_S_PSEUDO)>;

// Multi-vector floating-point fused multiply-add, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLA_VG2_M2Z2Z_S,
    FMLA_VG2_M2Z2Z_S_PSEUDO, FMLS_VG2_M2Z2Z_S, FMLS_VG2_M2Z2Z_S_PSEUDO)>;

// Multi-vector floating-point fused multiply-add, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLA_VG4_M4Z4Z_S,
    FMLA_VG4_M4Z4Z_S_PSEUDO, FMLS_VG4_M4Z4Z_S, FMLS_VG4_M4Z4Z_S_PSEUDO)>;

// Multi-vector floating-point multiply-subtract long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLAL_VG2_M2ZZI_HtoS,
    FMLAL_VG2_M2ZZI_HtoS_PSEUDO, FMLSL_VG2_M2ZZI_HtoS,
    FMLSL_VG2_M2ZZI_HtoS_PSEUDO)>;

// Multi-vector floating-point multiply-subtract long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLAL_VG4_M4ZZI_HtoS,
    FMLAL_VG4_M4ZZI_HtoS_PSEUDO, FMLSL_VG4_M4ZZI_HtoS,
    FMLSL_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector floating-point multiply-add long by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLAL_VG2_M2ZZ_HtoS,
    FMLAL_VG2_M2ZZ_HtoS_PSEUDO, FMLSL_VG2_M2ZZ_HtoS,
    FMLSL_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector floating-point multiply-add long by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLAL_VG4_M4ZZ_HtoS,
    FMLAL_VG4_M4ZZ_HtoS_PSEUDO, FMLSL_VG4_M4ZZ_HtoS,
    FMLSL_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector floating-point multiply-add long, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLAL_VG2_M2Z2Z_HtoS,
    FMLAL_VG2_M2Z2Z_HtoS_PSEUDO, FMLSL_VG2_M2Z2Z_HtoS,
    FMLSL_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector floating-point multiply-add long, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMLAL_VG4_M4Z4Z_HtoS,
    FMLAL_VG4_M4Z4Z_HtoS_PSEUDO, FMLSL_VG4_M4Z4Z_HtoS,
    FMLSL_VG4_M4Z4Z_HtoS_PSEUDO)>;

// Floating-point outer product and accumulate, single precision.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs FMOPAL_MPPZZ,
    FMOPAL_MPPZZ_PSEUDO, FMOPA_MPPZZ_S, FMOPA_MPPZZ_S_PSEUDO, FMOPSL_MPPZZ,
    FMOPSL_MPPZZ_PSEUDO, FMOPS_MPPZZ_S, FMOPS_MPPZZ_S_PSEUDO)>;

// Multi-vector floating-point round to integral value, to nearest with ties
// away from zero, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs FRINTA_2Z2Z_S,
    FRINTM_2Z2Z_S, FRINTN_2Z2Z_S, FRINTP_2Z2Z_S)>;

// Multi-vector floating-point round to integral value, to nearest with ties
// away from zero, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs FRINTA_4Z4Z_S,
    FRINTM_4Z4Z_S, FRINTN_4Z4Z_S, FRINTP_4Z4Z_S)>;

// Multi-vector half-precision floating-point vertical dot-product by indexed
// element.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FVDOT_VG2_M2ZZI_HtoS,
    FVDOT_VG2_M2ZZI_HtoS_PSEUDO)>;

// -----------------------------------------------------------------------------
// 3.16 SME BF16 instructions / 3-15 SME BF16 instructions.

// Multi-vector floating-point convert from single-precision to packed BFloat16
// format.
def : InstRW<[C1ProWrite_11c_1CMEVXALU_2rc], (instrs BFCVT_Z2Z_StoH)>;

// Multi-vector floating-point convert from single-precision to interleaved
// BFloat16 format.
def : InstRW<[C1ProWrite_7c_1CMEVXALU_1CMEPERMS_2d1rc], (instrs
    BFCVTN_Z2Z_StoH)>;

// Multi-vector BFloat16 floating-point dot-product by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFDOT_VG2_M2ZZI_HtoS,
    BFDOT_VG2_M2ZZI_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point dot-product by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFDOT_VG4_M4ZZI_HtoS,
    BFDOT_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFDOT_VG2_M2ZZ_HtoS,
    BFDOT_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFDOT_VG4_M4ZZ_HtoS,
    BFDOT_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point dot-product, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFDOT_VG2_M2Z2Z_HtoS,
    BFDOT_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point dot-product, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFDOT_VG4_M4Z4Z_HtoS,
    BFDOT_VG4_M4Z4Z_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by indexed
// element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFMLAL_VG2_M2ZZI_HtoS,
    BFMLAL_VG2_M2ZZI_HtoS_PSEUDO, BFMLSL_VG2_M2ZZI_HtoS,
    BFMLSL_VG2_M2ZZI_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by indexed
// element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFMLAL_VG4_M4ZZI_HtoS,
    BFMLAL_VG4_M4ZZI_HtoS_PSEUDO, BFMLSL_VG4_M4ZZI_HtoS,
    BFMLSL_VG4_M4ZZI_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFMLAL_VG2_M2ZZ_HtoS,
    BFMLAL_VG2_M2ZZ_HtoS_PSEUDO, BFMLSL_VG2_M2ZZ_HtoS,
    BFMLSL_VG2_M2ZZ_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFMLAL_VG4_M4ZZ_HtoS,
    BFMLAL_VG4_M4ZZ_HtoS_PSEUDO, BFMLSL_VG4_M4ZZ_HtoS,
    BFMLSL_VG4_M4ZZ_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFMLAL_VG2_M2Z2Z_HtoS,
    BFMLAL_VG2_M2Z2Z_HtoS_PSEUDO, BFMLSL_VG2_M2Z2Z_HtoS,
    BFMLSL_VG2_M2Z2Z_HtoS_PSEUDO)>;

// Multi-vector BFloat16 floating-point multiply-add/sub long, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFMLAL_VG4_M4Z4Z_HtoS,
    BFMLAL_VG4_M4Z4Z_HtoS_PSEUDO, BFMLSL_VG4_M4Z4Z_HtoS,
    BFMLSL_VG4_M4Z4Z_HtoS_PSEUDO)>;

// BFloat16 sum of outer products and accumulate/subtract)
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFMOPA_MPPZZ,
    BFMOPA_MPPZZ_PSEUDO, BFMOPS_MPPZZ, BFMOPS_MPPZZ_PSEUDO)>;

// Multi-vector BFloat16 floating-point vertical dot-product by indexed element.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFVDOT_VG2_M2ZZI_HtoS,
    BFVDOT_VG2_M2ZZI_HtoS_PSEUDO)>;

// -----------------------------------------------------------------------------
// 3.17 SME LOAD instructions / 3-16 SME LOAD instructions.

// Contiguous load to multiple strided vectors (immediate index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LD1B_2Z_STRIDED_IMM,
    LD1D_2Z_STRIDED_IMM, LD1H_2Z_STRIDED_IMM, LD1W_2Z_STRIDED_IMM)>;

// Contiguous load to multiple strided vectors (immediate index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instrs LD1B_4Z_STRIDED_IMM,
    LD1D_4Z_STRIDED_IMM, LD1H_4Z_STRIDED_IMM, LD1W_4Z_STRIDED_IMM)>;

// Contiguous load to multiple strided vectors (scalar index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LD1B_2Z_STRIDED, LD1D_2Z_STRIDED,
    LD1H_2Z_STRIDED, LD1W_2Z_STRIDED)>;

// Contiguous load to multiple strided vectors (scalar index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instrs LD1B_4Z_STRIDED,
    LD1D_4Z_STRIDED, LD1H_4Z_STRIDED, LD1W_4Z_STRIDED)>;

// Contiguous load to ZA tile slice.
def : InstRW<[C1ProWrite_7c_1CMELD], (instrs LD1_MXIPXX_H_B, LD1_MXIPXX_H_D,
    LD1_MXIPXX_H_H, LD1_MXIPXX_H_S, LD1_MXIPXX_V_B, LD1_MXIPXX_V_D,
    LD1_MXIPXX_V_H, LD1_MXIPXX_V_S)>;

// Contiguous load non-temporal to multiple strided vectors (immediate index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LDNT1B_2Z_STRIDED_IMM,
    LDNT1D_2Z_STRIDED_IMM, LDNT1H_2Z_STRIDED_IMM, LDNT1W_2Z_STRIDED_IMM)>;

// Contiguous load non-temporal to multiple strided vectors (immediate index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instrs LDNT1B_4Z_STRIDED_IMM,
    LDNT1D_4Z_STRIDED_IMM, LDNT1H_4Z_STRIDED_IMM, LDNT1W_4Z_STRIDED_IMM)>;

// Contiguous load non-temporal to multiple strided vectors (scalar index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LDNT1B_2Z_STRIDED,
    LDNT1D_2Z_STRIDED, LDNT1H_2Z_STRIDED, LDNT1W_2Z_STRIDED)>;

// Contiguous load non-temporal to multiple strided vectors (scalar index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instrs LDNT1B_4Z_STRIDED,
    LDNT1D_4Z_STRIDED, LDNT1H_4Z_STRIDED, LDNT1W_4Z_STRIDED)>;

// Load ZA array vector.
def : InstRW<[C1ProWrite_7c_1CMELD], (instrs LDR_ZA)>;

// Load ZT0 register.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LDR_TX)>;

// Contiguous load of quadwords to 128-bit element ZA tile slice.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LD1_MXIPXX_H_Q, LD1_MXIPXX_V_Q)>;

// -----------------------------------------------------------------------------
// 3.18 SME STORE instructions / 3-17 SME STORE instructions.

// Contiguous store from multiple strided vectors (immediate index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs ST1B_2Z_STRIDED_IMM,
    ST1D_2Z_STRIDED_IMM, ST1H_2Z_STRIDED_IMM, ST1W_2Z_STRIDED_IMM)>;

// Contiguous store from multiple strided vectors (immediate index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instrs ST1B_4Z_STRIDED_IMM,
    ST1D_4Z_STRIDED_IMM, ST1H_4Z_STRIDED_IMM, ST1W_4Z_STRIDED_IMM)>;

// Contiguous store from multiple strided vectors (scalar index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs ST1B_2Z_STRIDED, ST1D_2Z_STRIDED,
    ST1H_2Z_STRIDED, ST1W_2Z_STRIDED)>;

// Contiguous store from multiple strided vectors (scalar index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instrs ST1B_4Z_STRIDED,
    ST1D_4Z_STRIDED, ST1H_4Z_STRIDED, ST1W_4Z_STRIDED)>;

// Contiguous store from ZA tile slice.
def : InstRW<[C1ProWrite_11c_1CMEST], (instrs ST1_MXIPXX_H_B, ST1_MXIPXX_H_D,
    ST1_MXIPXX_H_H, ST1_MXIPXX_H_S, ST1_MXIPXX_V_B, ST1_MXIPXX_V_D,
    ST1_MXIPXX_V_H, ST1_MXIPXX_V_S)>;

// Contiguous store non-temporal from multiple strided vectors (immediate
// index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs STNT1B_2Z_STRIDED_IMM,
    STNT1D_2Z_STRIDED_IMM, STNT1H_2Z_STRIDED_IMM, STNT1W_2Z_STRIDED_IMM)>;

// Contiguous store non-temporal from multiple strided vectors (immediate
// index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instrs STNT1B_4Z_STRIDED_IMM,
    STNT1D_4Z_STRIDED_IMM, STNT1H_4Z_STRIDED_IMM, STNT1W_4Z_STRIDED_IMM)>;

// Contiguous store non-temporal from multiple strided vectors (scalar index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs STNT1B_2Z_STRIDED,
    STNT1D_2Z_STRIDED, STNT1H_2Z_STRIDED, STNT1W_2Z_STRIDED)>;

// Contiguous store non-temporal from multiple strided vectors (scalar index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instrs STNT1B_4Z_STRIDED,
    STNT1D_4Z_STRIDED, STNT1H_4Z_STRIDED, STNT1W_4Z_STRIDED)>;

// Store ZA array vector.
def : InstRW<[C1ProWrite_11c_1CMEST], (instrs STR_ZA)>;

// Store ZT0 register.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs STR_TX)>;

// Contiguous store of quadwords from 128-bit element ZA tile slice.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs ST1_MXIPXX_H_Q, ST1_MXIPXX_V_Q)>;

// -----------------------------------------------------------------------------
// Supplemental mappings for absent or incomplete SWOG metrics.

def C1ProWriteRenameOnly : SchedWriteRes<[]> { let Latency = 0; let NumMicroOps = 1; }
def C1ProWriteSVEPrefetch : SchedWriteRes<[C1ProUnitL]> { let Latency = 4; }
def C1ProWriteSVEDoubleTable : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>;
def C1ProWriteSVEComplexMAC : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>;
def C1ProWriteSVERoundH : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>;
def C1ProWriteSVERoundS : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>;
def C1ProWriteSVERoundD : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>;
def C1ProWriteSVEIntToHalf : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>;
def C1ProWriteSVEUnsignedEstimate : C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>;
def C1ProWriteCMEFP8BFNarrow : SchedWriteRes<[C1ProUnitCMEVXALU, C1ProUnitCMEPERMF]> { let Latency = 7; let ReleaseAtCycles = [2, 1]; }
def C1ProWriteCMEZeroZA : SchedWriteRes<[C1ProUnitCMEMML0]> { let Latency = 1; let ReleaseAtCycles = [2]; }

// The core guide gives no execution-pipe metrics for the rename-stage SETFFR.
// Timing source: C1 Pro SWOG table 2-29 note 1 places SETFFR in rename. The
// model represents it as one micro-op with zero execution latency and no
// execution-pipe use.
def : InstRW<[C1ProWriteRenameOnly], (instrs SETFFR)>;

// The exact B-element CMLA and B/H/S MAD/MSB forms have no resolved
// non-streaming row.
// Timing source: C1 Pro SWOG table 2-26 complex multiply-add and multiply
// accumulate, and C1 SME2 guide VXMUL timings for the same families.
def : InstRW<[C1ProWriteSVEComplexMAC], (instrs CMLA_ZZZ_B, MAD_ZPmZZ_B,
    MAD_ZPmZZ_H, MAD_ZPmZZ_S, MSB_ZPmZZ_B, MSB_ZPmZZ_H, MSB_ZPmZZ_S)>;

// The non-streaming guide does not distinguish the double-table form.
// Timing source: C1 Pro SWOG table 2-26 Table lookup as the base estimate, and
// C1 SME2 guide Table lookup, double table for streaming.
def : InstRW<[C1ProWriteSVEDoubleTable], (instrs TBL_ZZZZ_B, TBL_ZZZZ_D,
    TBL_ZZZZ_H, TBL_ZZZZ_S)>;

// The non-streaming round-to-integral rows omit FRINTI.
// Timing source: Use the same precision-specific C1 Pro SWOG table 2-24 FRINTX
// timing and the C1 SME2 guide round-to-integral timing.
def : InstRW<[C1ProWriteSVERoundH], (instrs FRINTI_ZPmZ_H,
    FRINTI_ZPmZ_H_UNDEF)>;

// The non-streaming round-to-integral rows omit FRINTI.
// Timing source: Use the same precision-specific C1 Pro SWOG table 2-24 FRINTX
// timing and the C1 SME2 guide round-to-integral timing.
def : InstRW<[C1ProWriteSVERoundS], (instrs FRINTI_ZPmZ_S,
    FRINTI_ZPmZ_S_UNDEF)>;

// The non-streaming round-to-integral rows omit FRINTI.
// Timing source: Use the same precision-specific C1 Pro SWOG table 2-24 FRINTX
// timing and the C1 SME2 guide round-to-integral timing.
def : InstRW<[C1ProWriteSVERoundD], (instrs FRINTI_ZPmZ_D,
    FRINTI_ZPmZ_D_UNDEF)>;

// The combined 64-bit-element gather rows did not resolve these offset
// encodings.
// Timing source: C1 Pro SWOG table 2-27 unpacked 32-bit and 64-bit-offset
// gathers, 6 cycles and throughput 4/5 on L.
def : InstRW<[C1ProWrite_6c_1L_4rc], (instrs GLD1B_D, GLD1D, GLD1D_SCALED,
    GLD1D_SXTW_SCALED, GLD1D_UXTW_SCALED, GLD1H_D, GLD1H_D_SCALED,
    GLD1H_D_SXTW_SCALED, GLD1H_D_UXTW_SCALED, GLD1SB_D, GLD1SH_D,
    GLD1SH_D_SCALED, GLD1SH_D_SXTW_SCALED, GLD1SH_D_UXTW_SCALED, GLD1SW_D,
    GLD1SW_D_SCALED, GLD1SW_D_SXTW_SCALED, GLD1SW_D_UXTW_SCALED, GLD1W_D,
    GLD1W_D_SCALED, GLD1W_D_SXTW_SCALED, GLD1W_D_UXTW_SCALED, GLDFF1B_D,
    GLDFF1D, GLDFF1D_SCALED, GLDFF1D_SXTW_SCALED, GLDFF1D_UXTW_SCALED,
    GLDFF1H_D, GLDFF1H_D_SCALED, GLDFF1H_D_SXTW_SCALED, GLDFF1H_D_UXTW_SCALED,
    GLDFF1SB_D, GLDFF1SH_D, GLDFF1SH_D_SCALED, GLDFF1SH_D_SXTW_SCALED,
    GLDFF1SH_D_UXTW_SCALED, GLDFF1SW_D, GLDFF1SW_D_SCALED,
    GLDFF1SW_D_SXTW_SCALED, GLDFF1SW_D_UXTW_SCALED, GLDFF1W_D, GLDFF1W_D_SCALED,
    GLDFF1W_D_SXTW_SCALED, GLDFF1W_D_UXTW_SCALED)>;

// The 32-bit non-temporal gather row omitted the sign-extending halfword form.
// Timing source: C1 Pro SWOG table 2-27 32-bit non-temporal gathers including
// LDNT1SB; the 64-bit row lists LDNT1SH with its peers.
def : InstRW<[C1ProWrite_7c_1L_4rc], (instrs LDNT1SH_ZZR_S)>;

// The C1 Pro guide lists only 8x8 SVE polynomial multiplies.
// Timing source: Estimate 2 cycles on V0 from the identical timings for SVE 8x8
// polynomial multiply in C1 Pro SWOG table 2-26 and ASIMD 64x64 PMULL in table
// 2-21.
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLB_ZZZ_D, PMULLB_ZZZ_Q,
    PMULLT_ZZZ_D, PMULLT_ZZZ_Q)>;

// The C1 Pro guide does not give timing for SVE PRFB, PRFD, PRFH, or PRFW.
// Timing source: ACME measurements of llvm-exegesis snippets using repeated
// prefetches to warm addresses gave 0.333–0.334 cycles per instruction across
// all 36 forms, consistent with the model's reciprocal throughput of 0.33. The
// 4-cycle latency estimate still comes from the non-literal PRFM and PRFUM
// timings in C1 Pro SWOG table 2-7.
def : InstRW<[C1ProWriteSVEPrefetch], (instrs PRFB_D_PZI, PRFB_D_SCALED,
    PRFB_D_SXTW_SCALED, PRFB_D_UXTW_SCALED, PRFB_PRI, PRFB_PRR, PRFB_S_PZI,
    PRFB_S_SXTW_SCALED, PRFB_S_UXTW_SCALED, PRFD_D_PZI, PRFD_D_SCALED,
    PRFD_D_SXTW_SCALED, PRFD_D_UXTW_SCALED, PRFD_PRI, PRFD_PRR, PRFD_S_PZI,
    PRFD_S_SXTW_SCALED, PRFD_S_UXTW_SCALED, PRFH_D_PZI, PRFH_D_SCALED,
    PRFH_D_SXTW_SCALED, PRFH_D_UXTW_SCALED, PRFH_PRI, PRFH_PRR, PRFH_S_PZI,
    PRFH_S_SXTW_SCALED, PRFH_S_UXTW_SCALED, PRFW_D_PZI, PRFW_D_SCALED,
    PRFW_D_SXTW_SCALED, PRFW_D_UXTW_SCALED, PRFW_PRI, PRFW_PRR, PRFW_S_PZI,
    PRFW_S_SXTW_SCALED, PRFW_S_UXTW_SCALED)>;

// The guide does not list conversion from 64-bit integers directly to half
// precision.
// Timing source: ACME measurements of llvm-exegesis snippets give a latency of
// 3 cycles and a reciprocal throughput of 0.5 cycles per instruction in
// non-streaming mode. Streaming measurements agree with the C1 SME2 schedule at
// 4 cycles of latency and 0.5 cycles per instruction.
def : InstRW<[C1ProWriteSVEIntToHalf], (instrs SCVTF_ZPmZ_DtoH,
    SCVTF_ZPmZ_DtoH_UNDEF, UCVTF_ZPmZ_DtoH, UCVTF_ZPmZ_DtoH_UNDEF)>;

// The core guide lists only unavailable B/H encodings for these instructions.
// Timing source: For non-streaming S elements, use the 4-cycle latency of the B
// row in C1 Pro SWOG table 2-26 and conservatively allow one V0 issue per
// cycle. For streaming, use the reciprocal estimate row in C1 SME2 SWOG table
// 3-1, 4 cycles at throughput 2 on VXMUL.
def : InstRW<[C1ProWriteSVEUnsignedEstimate], (instrs URECPE_ZPmZ_S,
    URECPE_ZPmZ_S_UNDEF, URSQRTE_ZPmZ_S, URSQRTE_ZPmZ_S_UNDEF)>;

// The halfword contiguous scalar-index form is missing from the generated
// mappings.
// Timing source: C1 Pro SWOG table 2-28 non-temporal store, scalar + scalar, 2
// cycles at throughput 2 on L01 and V.
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNT1H_ZRR)>;

// The C1 Pro guide lists only extraction of a predicate pair.
// Timing source: Use the C1 Pro SWOG section 2.33 pair-extraction timing for
// the single-result form on the core M ports in both modes.
def : InstRW<[C1ProWrite_4c_1M], (instrs PEXT_PCI_B, PEXT_PCI_D, PEXT_PCI_H,
    PEXT_PCI_S)>;

// The shared guide does not supply a resolved metric for these single-vector
// multiply-add/subtract forms.
// Timing source: Existing LLVM C1 Ultra uses the same four-cycle CMEMML0 timing
// as the C1 SME2 guide two-vector counterparts.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFMLAL_MZZI_HtoS,
    BFMLAL_MZZI_HtoS_PSEUDO, BFMLAL_MZZ_HtoS, BFMLAL_MZZ_HtoS_PSEUDO,
    BFMLSL_MZZI_HtoS, BFMLSL_MZZI_HtoS_PSEUDO, BFMLSL_MZZ_HtoS,
    BFMLSL_MZZ_HtoS_PSEUDO, FMLAL_MZZI_HtoS, FMLAL_MZZI_HtoS_PSEUDO,
    FMLAL_MZZ_HtoS, FMLAL_MZZ_HtoS_PSEUDO, FMLSL_MZZI_HtoS,
    FMLSL_MZZI_HtoS_PSEUDO, FMLSL_MZZ_HtoS, FMLSL_MZZ_HtoS_PSEUDO)>;

// The single-vector long-long accumulate forms do not resolve to a usable
// metric.
// Timing source: C1 SME2 guide 1-reg indexed peers and existing LLVM C1 Ultra
// single-vector long-long accumulate schedule.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instrs SMLALL_MZZ_BtoS,
    SMLALL_MZZ_BtoS_PSEUDO, SUMLALL_MZZI_BtoS, SUMLALL_MZZI_BtoS_PSEUDO,
    UMLALL_MZZ_BtoS, UMLALL_MZZ_BtoS_PSEUDO)>;

// The four-vector long-long accumulate forms do not resolve to a usable metric.
// Timing source: Existing LLVM C1 Ultra uses 2-cycle latency and two cycles of
// CMEMML0 occupancy for these four-vector forms.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instrs SMLALL_VG4_M4ZZ_BtoS,
    SMLALL_VG4_M4ZZ_BtoS_PSEUDO, UMLALL_VG4_M4ZZ_BtoS,
    UMLALL_VG4_M4ZZ_BtoS_PSEUDO)>;

// The four-vector word store loses its streaming timing during mode pairing.
// Timing source: C1 SME2 guide contiguous non-temporal store from four
// consecutive vectors, scalar index, 2 cycles at throughput 1/2 on ST.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instrs STNT1W_4Z)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_11c_1CMEVXALU_2rc).
def : InstRW<[C1ProWrite_11c_1CMEVXALU_2rc], (instrs BF1CVTLT_ZZ_BtoH,
    BF1CVT_2ZZ_BtoH, BF2CVTLT_ZZ_BtoH, BF2CVT_2ZZ_BtoH)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_1c_1CMEMML0_2rc).
def : InstRW<[C1ProWriteCMEZeroZA], (instrs ZERO_MXI_VG2_Z,
    ZERO_MXI_VG2_Z_PSEUDO)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_4c_1CMEMML0).
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs FMLALL_MZZ_BtoS,
    FMLALL_MZZ_BtoS_PSEUDO)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_4c_1CMEMML0_1rc).
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instrs BFADD_VG2_M2Z_H,
    BFADD_VG2_M2Z_H_PSEUDO, BFMLA_VG2_M2ZZ, BFMLA_VG2_M2ZZ_PSEUDO,
    BFMLS_VG2_M2ZZ, BFMLS_VG2_M2ZZ_PSEUDO, BFSUB_VG2_M2Z_H,
    BFSUB_VG2_M2Z_H_PSEUDO)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_4c_1CMEMML0_2rc).
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instrs BFADD_VG4_M4Z_H,
    BFADD_VG4_M4Z_H_PSEUDO, BFMLA_VG4_M4ZZ, BFMLA_VG4_M4ZZ_PSEUDO,
    BFMLS_VG4_M4ZZ, BFMLS_VG4_M4ZZ_PSEUDO, FADD_VG4_M4Z_D,
    FADD_VG4_M4Z_D_PSEUDO, FVDOTB_VG4_M2ZZI_BtoS, FVDOTB_VG4_M2ZZI_BtoS_PSEUDO,
    FVDOTT_VG4_M2ZZI_BtoS, FVDOTT_VG4_M2ZZI_BtoS_PSEUDO)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_4c_1CMEVXALU_1CMEPERMF_1d1rc).
def : InstRW<[C1ProWrite_4c_1CMEVXALU_1CMEPERMF_2d1rc], (instrs
    FCVTNB_Z2Z_StoB)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_4c_1CMEVXALU_2rc).
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instrs BFMAXNM_VG2_2ZZ_H,
    BFMAX_VG2_2ZZ_H, BFMINNM_VG2_2ZZ_H, BFMIN_VG2_2ZZ_H, F1CVTLT_ZZ_BtoH,
    F1CVT_ZZ_BtoH, F2CVTLT_ZZ_BtoH, F2CVT_ZZ_BtoH, FCVT_Z4Z_StoB,
    FSCALE_2ZZ_S)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_5c_1CMEVXALU_1rc).
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instrs BFCLAMP_VG2_2ZZZ_H,
    FAMAX_2Z2Z_S, FAMIN_2Z2Z_S)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_5c_1CMEVXALU_4rc).
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instrs BFMAXNM_VG4_4ZZ_H,
    BFMAX_VG4_4ZZ_H, BFMINNM_VG4_4ZZ_H, BFMIN_VG4_4ZZ_H, FSCALE_4ZZ_S)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_7c_1CMEVXALU_1CMEPERMF_1rc).
def : InstRW<[C1ProWriteCMEFP8BFNarrow], (instrs BFCVTN_Z2Z_HtoB)>;

// The optional forms in the shared streaming SME test have no C1 Pro guide
// timing.
// Timing source: Estimate using the existing LLVM C1 Ultra CME schedule
// (C1UWrite_7c_1CMEVXALU_4rc).
def : InstRW<[C1ProWrite_7c_1CMEVXALU_4rc], (instrs BFCLAMP_VG4_4ZZZ_H)>;

} // SchedModel = C1ProModel
