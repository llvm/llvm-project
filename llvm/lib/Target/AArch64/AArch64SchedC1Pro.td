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
// - BeginGroup requires the instruction to start a new scheduling group.
//   llvm-mca enforces this at issue for in-order pipelines and at dispatch
//   for out-of-order pipelines. Some in-order models set it on writes
//   that occupy a resource for more than one cycle.
// - CPU-specific SWOG rules can also mark writes as BeginGroup when
//   the handwritten model requires it despite short resource occupancy.
// - For resource R, demand is the sum of its ReleaseAtCycles entries.
//   A group also includes demand from resources whose ports it contains.
//   Resource reciprocal throughput is demand divided by ProcResource width.
// - For writes using several resources, occupancy may be lower than the
//   individually rounded values to match the overall SWOG throughput.
//   When one cycle per entry is sufficient, ReleaseAtCycles is omitted.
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
def C1ProWrite_1c_1L01_1CME : SchedWriteRes<[C1ProUnitL01, C1ProUnitCME]> {
  let Latency = 1;
}
def C1ProWrite_1c_1L01_1ID : SchedWriteRes<[C1ProUnitL01, C1ProUnitID]> {
  let Latency = 1;
}
def C1ProWrite_1c_1L01_1ID_U2 : SchedWriteRes<[C1ProUnitL01, C1ProUnitID]> {
  let Latency = 1;
  let NumMicroOps = 2;
}
def C1ProWrite_1c_1L01_1ID_1I : SchedWriteRes<[C1ProUnitL01, C1ProUnitID,
    C1ProUnitI]> {
  let Latency = 1;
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
def C1ProWrite_2c_1L01_1L_2d1rc : SchedWriteRes<[C1ProUnitL01, C1ProUnitL]> {
  let Latency = 2;
  let ReleaseAtCycles = [2, 1];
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
def C1ProWrite_2c_1M0_Fwd21 : SchedWriteRes<[C1ProUnitM0]> {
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
def C1ProWrite_2c_1I_1L01_1V : SchedWriteRes<[C1ProUnitI, C1ProUnitL01,
    C1ProUnitV]> {
  let Latency = 2;
}
def C1ProWrite_2c_1L01_1I_1V : SchedWriteRes<[C1ProUnitL01, C1ProUnitI,
    C1ProUnitV]> {
  let Latency = 2;
}
def C1ProWrite_2c_1L01_1V : SchedWriteRes<[C1ProUnitL01, C1ProUnitV]> {
  let Latency = 2;
}
def C1ProWrite_2c_1L01_1V_1I : SchedWriteRes<[C1ProUnitL01, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 2;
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
def C1ProWrite_3c_1L01_1V_1I : SchedWriteRes<[C1ProUnitL01, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 3;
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
def C1ProWrite_3c_1V_Fwd6 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd7 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd8 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd35 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd38 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd39 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 3;
}
def C1ProWrite_3c_1V_Fwd40 : SchedWriteRes<[C1ProUnitV]> {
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
def C1ProWrite_4c_1CMEVXALU_1CMEPERMF : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 4;
}
def C1ProWrite_4c_1CMEVXALU_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 4;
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
def C1ProWrite_4c_1V0_Fwd9 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd10 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd11 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd12 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd36 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd37 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd41_42 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd43_44_45 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd46 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd47 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V0_Fwd48 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd4 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd5 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd13 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd14 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd31 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd32 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd33 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V1_Fwd34 : SchedWriteRes<[C1ProUnitV1]> {
  let Latency = 4;
}
def C1ProWrite_4c_1I_1L_2rc : SchedWriteRes<[C1ProUnitI, C1ProUnitL]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_4c_1L_2rc_U2 : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 4;
  let NumMicroOps = 2;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_4c_1L_1I_2rc : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 4;
  let ReleaseAtCycles = [2, 2];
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
def C1ProWrite_4c_1V_Fwd15 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd16 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd17 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd18 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd20 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd22_23 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd24_25_26 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd27 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd28 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 4;
}
def C1ProWrite_4c_1V_Fwd30 : SchedWriteRes<[C1ProUnitV]> {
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
def C1ProWrite_5c_1M0_1V : SchedWriteRes<[C1ProUnitM0, C1ProUnitV]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V_1V1 : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V0 : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V1_1V : SchedWriteRes<[C1ProUnitV1, C1ProUnitV]> {
  let Latency = 5;
}
def C1ProWrite_5c_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEPERMS]> {
  let Latency = 5;
}
def C1ProWrite_5c_1L_1M : SchedWriteRes<[C1ProUnitL, C1ProUnitM]> {
  let Latency = 5;
}
def C1ProWrite_5c_1L_1S : SchedWriteRes<[C1ProUnitL, C1ProUnitS]> {
  let Latency = 5;
}
def C1ProWrite_5c_1M_1L : SchedWriteRes<[C1ProUnitM, C1ProUnitL]> {
  let Latency = 5;
}
def C1ProWrite_5c_1M_1L_1I : SchedWriteRes<[C1ProUnitM, C1ProUnitL,
    C1ProUnitI]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V_Fwd19 : SchedWriteRes<[C1ProUnitV]> {
  let Latency = 5;
}
def C1ProWrite_5c_1V_Fwd29 : SchedWriteRes<[C1ProUnitV]> {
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
def C1ProWrite_6c_1I_1L_2rc : SchedWriteRes<[C1ProUnitI, C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_6c_1L_2rc : SchedWriteRes<[C1ProUnitL]> {
  let Latency = 6;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_6c_1L_1I_2rc : SchedWriteRes<[C1ProUnitL, C1ProUnitI]> {
  let Latency = 6;
  let ReleaseAtCycles = [2, 2];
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
def C1ProWrite_7c_1CMEVXALU_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 7;
}
def C1ProWrite_7c_1M_1M0_1V : SchedWriteRes<[C1ProUnitM, C1ProUnitM0,
    C1ProUnitV]> {
  let Latency = 7;
}
def C1ProWrite_7c_1V_1V1 : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 7;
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
def C1ProWrite_8c_1V_1V1_2rc : SchedWriteRes<[C1ProUnitV, C1ProUnitV1]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_8c_1V0_2rc : SchedWriteRes<[C1ProUnitV0]> {
  let Latency = 8;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_8c_1L_1V_4d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [4, 3];
}
def C1ProWrite_8c_1V_1L_3d4rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 8;
  let ReleaseAtCycles = [3, 4];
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
def C1ProWrite_8c_1CMEVXALU_1CMEPERMF : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 8;
}
def C1ProWrite_8c_1CMEVXALU_1CMEPERMS : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 8;
}
def C1ProWrite_8c_1CMEVXMUL_2rc : SchedWriteRes<[C1ProUnitCMEVXMUL]> {
  let Latency = 8;
  let ReleaseAtCycles = [2];
}
def C1ProWrite_8c_1M0_1V : SchedWriteRes<[C1ProUnitM0, C1ProUnitV]> {
  let Latency = 8;
}
def C1ProWrite_8c_1L_1V_2d1rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
  let ReleaseAtCycles = [2, 1];
}
def C1ProWrite_8c_1L_1V : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 8;
}
def C1ProWrite_8c_1V_1L : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 8;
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
def C1ProWrite_9c_1V_1L_1I_3d4d6rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL,
    C1ProUnitI]> {
  let Latency = 9;
  let ReleaseAtCycles = [3, 4, 6];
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
def C1ProWrite_10c_1L_1V_4d3rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV]> {
  let Latency = 10;
  let ReleaseAtCycles = [4, 3];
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
def C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_2d2d3rc : SchedWriteRes<[
    C1ProUnitCMEVX0ALU, C1ProUnitCMEPERMS, C1ProUnitCMEVXALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [2, 2, 3];
}
def C1ProWrite_12c_1V_1L_5d7rc : SchedWriteRes<[C1ProUnitV, C1ProUnitL]> {
  let Latency = 12;
  let ReleaseAtCycles = [5, 7];
}
def C1ProWrite_12c_1CMEPERMF_1CMEVX0ALU_2rc : SchedWriteRes<[C1ProUnitCMEPERMF,
    C1ProUnitCMEVX0ALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [2, 2];
}
def C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc : SchedWriteRes<[
    C1ProUnitCMEVXALU, C1ProUnitCMEPERMS, C1ProUnitCMEVX0ALU]> {
  let Latency = 12;
  let ReleaseAtCycles = [2, 2, 2];
}
def C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 12;
  let ReleaseAtCycles = [3, 1];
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
def C1ProWrite_13c_1L_1V_1I_7d5d10rc : SchedWriteRes<[C1ProUnitL, C1ProUnitV,
    C1ProUnitI]> {
  let Latency = 13;
  let ReleaseAtCycles = [7, 5, 10];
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
def C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMF]> {
  let Latency = 16;
  let ReleaseAtCycles = [3, 1];
}
def C1ProWrite_16c_1CMEVXALU_1CMEPERMS_3d1rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 16;
  let ReleaseAtCycles = [3, 1];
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
def C1ProWrite_24c_1CMEVXALU_1CMEPERMS_5d2rc : SchedWriteRes<[C1ProUnitCMEVXALU,
    C1ProUnitCMEPERMS]> {
  let Latency = 24;
  let ReleaseAtCycles = [5, 2];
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
  SchedVar<C1ProIsImm4Eq1Pred, [C1ProWrite_2c_1I_1L01_1V]>,
  SchedVar<NoSchedPred, [C1ProWrite_2c_1L01_1V]>
]>;
def C1ProWriteVariant_STRQroX : SchedWriteVariant<[
  SchedVar<C1ProIsImm4Eq1Pred, [C1ProWrite_2c_1I_1L01_1V]>,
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
// Define forwarded types

// C1 Pro SWOG section 2.5: 32-bit integer MAC accumulator forwarding.
def C1ProReadAdvance_1 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd1,
    C1ProWrite_2c_1M0_Fwd1_2, C1ProWrite_2c_1M_Fwd1, C1ProWrite_2c_1M_Fwd1_2]>;

// C1 Pro SWOG section 2.5: 64-bit and widening integer MAC accumulator
// forwarding.
def C1ProReadAdvance_2 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd1_2,
    C1ProWrite_2c_1M_Fwd1_2]>;

// SWOG 2.23 CRC / 2-22 AArch64 CRC: CRC checksum ops, accumulator forwarding.
def C1ProReadAdvance_3 : SchedReadAdvance<1, [C1ProWrite_2c_1M0_Fwd21]>;

// C1 Pro SWOG section 2.12: scalar FP multiply and MAC forwarding to a MAC
// accumulator.
def C1ProReadAdvance_4 : SchedReadAdvance<1, [C1ProWrite_3c_1V_Fwd3,
    C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_4c_1V_Fwd3], [0, 1, 1]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD dot product, accumulator forwarding.
def C1ProReadAdvance_5 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd6]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD dot product using signed and unsigned integers,
// accumulator forwarding.
def C1ProReadAdvance_6 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd7]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD matrix multiply- accumulate, accumulator forwarding.
def C1ProReadAdvance_7 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd8]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Complex dot product 8
// bit and 16 bit elements vector and indexed forms, accumulator forwarding.
def C1ProReadAdvance_8 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd35]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Dot product, 8 bit and
// 16 bit vector and indexed forms, accumulator forwarding.
def C1ProReadAdvance_9 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd38]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Dot product, 8 bit,
// using signed and unsigned integers, accumulator forwarding.
def C1ProReadAdvance_10 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd39]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Matrix multiply-
// accumulate, accumulator forwarding.
def C1ProReadAdvance_11 : SchedReadAdvance<2, [C1ProWrite_3c_1V_Fwd40]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD multiply accumulate, accumulator forwarding.
def C1ProReadAdvance_12 : SchedReadAdvance<3, [C1ProWrite_4c_1V0_Fwd9]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD multiply accumulate high, accumulator forwarding.
def C1ProReadAdvance_13 : SchedReadAdvance<2, [C1ProWrite_4c_1V0_Fwd10]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD multiply accumulate long, accumulator forwarding.
def C1ProReadAdvance_14 : SchedReadAdvance<3, [C1ProWrite_4c_1V0_Fwd11]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD multiply accumulate saturating long, accumulator
// forwarding.
def C1ProReadAdvance_15 : SchedReadAdvance<2, [C1ProWrite_4c_1V0_Fwd12]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Complex multiply-add B
// H, S element size, accumulator forwarding.
def C1ProReadAdvance_16 : SchedReadAdvance<3, [C1ProWrite_4c_1V0_Fwd36]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Complex multiply-add D
// element size, accumulator forwarding.
def C1ProReadAdvance_17 : SchedReadAdvance<1, [C1ProWrite_4c_1V0_Fwd37]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Multiply accumulate, B,
// H, S element size, accumulator forwarding.
def C1ProReadAdvance_18 : SchedReadAdvance<3, [C1ProWrite_4c_1V0_Fwd41_42]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Multiply accumulate, D
// element size, accumulator forwarding.
def C1ProReadAdvance_19 : SchedReadAdvance<1, [C1ProWrite_4c_1V0_Fwd43_44_45]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Multiply accumulate
// long, accumulator forwarding.
def C1ProReadAdvance_20 : SchedReadAdvance<3, [C1ProWrite_4c_1V0_Fwd46]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Multiply accumulate
// saturating doubling long regular, accumulator forwarding.
def C1ProReadAdvance_21 : SchedReadAdvance<1, [C1ProWrite_4c_1V0_Fwd47]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Multiply saturating
// rounding doubling regular/complex accumulate, B, H, S, D element size,
// accumulator forwarding.
def C1ProReadAdvance_22 : SchedReadAdvance<1, [C1ProWrite_4c_1V0_Fwd48]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD absolute diﬀ accum, accumulator forwarding.
def C1ProReadAdvance_23 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd4]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD absolute diﬀ accum long, accumulator forwarding.
def C1ProReadAdvance_24 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd5]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD pairwise add and accumulate long, accumulator forwarding.
def C1ProReadAdvance_25 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd13]>;

// SWOG 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer
// instructions: ASIMD shift accumulate, accumulator forwarding.
def C1ProReadAdvance_26 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd14]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Arithmetic, absolute diﬀ
// accum, accumulator forwarding.
def C1ProReadAdvance_27 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd31]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Arithmetic, absolute diﬀ
// accum long, accumulator forwarding.
def C1ProReadAdvance_28 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd32]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Arithmetic, pairwise add
// and accum long, accumulator forwarding.
def C1ProReadAdvance_29 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd33]>;

// SWOG 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode: Arithmetic, shift and
// accumulate, accumulator forwarding.
def C1ProReadAdvance_30 : SchedReadAdvance<3, [C1ProWrite_4c_1V1_Fwd34]>;

// SWOG 2.17 ASIMD ﬂoating-point instructions / 2-16 AArch64 ASIMD ﬂoating-point
// instructions: ASIMD FP complex multiply add, accumulator forwarding.
def C1ProReadAdvance_31 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd15]>;

// SWOG 2.17 ASIMD ﬂoating-point instructions / 2-16 AArch64 ASIMD ﬂoating-point
// instructions: ASIMD FP multiply accumulate, accumulator forwarding.
def C1ProReadAdvance_32 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd16]>;

// SWOG 2.17 ASIMD ﬂoating-point instructions / 2-16 AArch64 ASIMD ﬂoating-point
// instructions: ASIMD FP multiply accumulate long, accumulator forwarding.
def C1ProReadAdvance_33 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd17]>;

// SWOG 2.18 ASIMD BFloat16 (BF16) instructions / 2-17 AArch64 ASIMD BFloat
// (BF16) instructions: ASIMD dot product, accumulator forwarding.
def C1ProReadAdvance_34 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd18]>;

// SWOG 2.18 ASIMD BFloat16 (BF16) instructions / 2-17 AArch64 ASIMD BFloat
// (BF16) instructions: ASIMD multiply accumulate long, accumulator forwarding.
def C1ProReadAdvance_35 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd20]>;

// SWOG 2.25 SVE ﬂoating-point instructions when not in Streaming SVE mode /
// 2-24 SVE ﬂoating-point instructions when not in Streaming SVE mode: Floating
// point complex multiply add, accumulator forwarding.
def C1ProReadAdvance_36 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd22_23]>;

// SWOG 2.25 SVE ﬂoating-point instructions when not in Streaming SVE mode /
// 2-24 SVE ﬂoating-point instructions when not in Streaming SVE mode: Floating
// point multiply accumulate, accumulator forwarding.
def C1ProReadAdvance_37 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd24_25_26]>;

// SWOG 2.25 SVE ﬂoating-point instructions when not in Streaming SVE mode /
// 2-24 SVE ﬂoating-point instructions when not in Streaming SVE mode: Floating
// point multiply add/sub accumulate long, accumulator forwarding.
def C1ProReadAdvance_38 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd27]>;

// SWOG 2.26 SVE BFloat16 (BF16) instructions when not in Streaming SVE mode /
// 2-25 SVE Bﬂoat16 (BF16) instructions when not in Streaming SVE mode: Dot
// product, accumulator forwarding.
def C1ProReadAdvance_39 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd28]>;

// SWOG 2.26 SVE BFloat16 (BF16) instructions when not in Streaming SVE mode /
// 2-25 SVE Bﬂoat16 (BF16) instructions when not in Streaming SVE mode: Multiply
// accumulate long, accumulator forwarding.
def C1ProReadAdvance_40 : SchedReadAdvance<2, [C1ProWrite_4c_1V_Fwd30]>;

// SWOG 2.18 ASIMD BFloat16 (BF16) instructions / 2-17 AArch64 ASIMD BFloat
// (BF16) instructions: ASIMD matrix multiply accumulate, accumulator
// forwarding.
def C1ProReadAdvance_41 : SchedReadAdvance<2, [C1ProWrite_5c_1V_Fwd19]>;

// SWOG 2.26 SVE BFloat16 (BF16) instructions when not in Streaming SVE mode /
// 2-25 SVE Bﬂoat16 (BF16) instructions when not in Streaming SVE mode: Matrix
// multiply accumulate, accumulator forwarding.
def C1ProReadAdvance_42 : SchedReadAdvance<2, [C1ProWrite_5c_1V_Fwd29]>;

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

// Branch and link, immed
def : InstRW<[C1ProWrite_1c_1S], (instrs BL)>;

// Branch and link, register
def : InstRW<[C1ProWrite_1c_1B_1S], (instrs BLR)>;

// -----------------------------------------------------------------------------
// 2.4 Arithmetic and logical instructions / 2-3 AArch64 Arithmetic and logical
// instructions

// ALU, basic
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^A(D(C(W|X)r|D(W|X)ri)|ND(W|X)r(i|s))$",
    "^BIC(W|X)rs$",
    "^(EO|OR)(N(W|X)rs|R(W|X)r(i|s))$",
    "^S(BC(W|X)r|UB(W|X)ri)$")>;

// ALU, basic, ﬂagset
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^A(D(CS(W|X)r|DS(W|X)ri)|NDS(W|X)ri)$",
    "^S(BCS(W|X)r|UBS(W|X)ri)$")>;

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
    "^(ADD|SUB)S?(Wrx|Xrx(64)?)$")>;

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
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^CCM(N|P)(W|X)(i|r)$")>;

// Conditional select
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^CS((EL|NEG)(W|X)r|IN(C|V)(W|X)r)$")>;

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
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^AUTDZ?(A|B)$")>;

// Authenticate instruction address
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^AUTI((A|B)((1716|SP|Z))?|Z(A|B))$")>;

// Branch and link, register, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instregex
    "^BLRA(A|B)(Z)?$")>;

// Branch, register, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instregex
    "^BRA(A|B)(Z)?$")>;

// Branch, return, with pointer authentication
def : InstRW<[C1ProWrite_2c_1M_1B], (instrs RETAA, RETAB)>;

// Compute pointer authentication code for data address
def : InstRW<[C1ProWrite_4c_1M], (instregex
    "^PACDZ?(A|B)$")>;

// Compute pointer authentication code, using generic key
def : InstRW<[C1ProWrite_4c_1M], (instrs PACGA)>;

// Compute pointer authentication code for instruction address
def : InstRW<[C1ProWrite_4c_1M], (instregex
    "^PACI((A|B)((1716|SP|Z))?|Z(A|B))$")>;

// Load register, with pointer authentication
def : InstRW<[C1ProWrite_5c_1M_1L_1I], (instregex
    "^LDRA(A|B)writeback$")>;
def : InstRW<[C1ProWrite_5c_1M_1L], (instregex
    "^LDRA(A|B)indexed$")>;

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
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^(S|U)BFM(W|X)ri$")>;

// Bitﬁeld move, insert
def : InstRW<[C1ProWrite_1c_1I], (instrs BFMWri, BFMXri)>;

// Count leading
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^CL(S|Z)(W|X)r$")>;

// Move immed
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^MOV(K|N|Z)(W|X)i$")>;

// Reverse bits/bytes
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^R(BIT(W|X)r|EV(16(W|X)r|32Xr|(W|X)r))$")>;

// Variable shift
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^(ASRV|RORV)(W|X)r$",
    "^LS(L|R)V(W|X)r$")>;

// -----------------------------------------------------------------------------
// 2.8 Load instructions / 2-7 AArch64 Load instructions

// Load register, literal
def : InstRW<[C1ProWrite_5c_1L_1S], (instrs LDRSWl, LDRXl, PRFMl)>;

// Load register, immed post-index
def : InstRW<[C1ProWrite_4c_1L_1I], (instregex
    "^LDR(BBpost|HHpost|S((B|H)(W|X)post|Wpost)|Wpost)$")>;

// Load register, immed pre-index
def : InstRW<[C1ProWrite_4c_1L_1I], (instregex
    "^LDR(BBpre|HHpre|S((B|H)(W|X)pre|Wpre)|Wpre)$")>;

// Load register, register oﬀset, basic
def : InstRW<[C1ProWrite_4c_1L], (instregex
    "^LDR(BBro(W|X)|HHro(W|X)|S((B|H)(W|X)ro(W|X)|Wro(W|X))|Wro(W|X))$",
    "^PRFMro(W|X)$")>;

// Load register, register oﬀset, scale by 4/8
def : InstRW<[C1ProWrite_4c_1L], (instrs LDRXroW, LDRXroX)>;

// Load pair, signed immed oﬀset, normal, W- form
def : InstRW<[C1ProWrite_4c_1L], (instrs LDNPWi, LDPWi)>;

// Load pair, signed immed oﬀset, normal, X- form
def : InstRW<[C1ProWrite_4c_1L_2rc_U2], (instrs LDNPXi, LDPXi)>;

// Load pair, signed immed oﬀset, signed words
def : InstRW<[C1ProWrite_4c_1I_1L_2rc], (instrs LDPSWi)>;

// Load pair, immed post-index or immed pre- index, normal, W-form
def : InstRW<[C1ProWrite_4c_1L_1I], (instrs LDPWpost, LDPWpre)>;

// Load pair, immed post-index or immed pre- index, normal, X-form
def : InstRW<[C1ProWrite_4c_1L_1I_2rc], (instrs LDPXpost, LDPXpre)>;

// Load pair, immed post-index or immed pre- index, signed words
def : InstRW<[C1ProWrite_4c_1I_1L_2rc], (instrs LDPSWpost, LDPSWpre)>;

// -----------------------------------------------------------------------------
// 2.9 Store instructions / 2-8 AArch64 Store instructions

// Store register, immed post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instregex
    "^STR(BBpost|HHpost|(W|X)post)$")>;

// Store register, immed pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instregex
    "^STR(BBpre|HHpre|(W|X)pre)$")>;

// Store register, immed unprivileged
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instregex
    "^STTR(B|H|W|X)i$")>;

// Store register, register oﬀset, basic
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instregex
    "^STR(BBro(W|X)|HHro(W|X)|(W|X)ro(W|X))$")>;

// Store pair, immed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STNPWi, STNPXi, STPWi)>;

// Store pair, immed post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STPWpost, STPXpost)>;

// Store pair, immed pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STPWpre, STPXpre)>;

// -----------------------------------------------------------------------------
// 2.10 Tag Load Instructions / 2-9 AArch64 Tag load instructions

// Load allocation tag
def : InstRW<[C1ProWrite_5c_1L_1I], (instrs LDG)>;

// Load multiple allocation tags
def : InstRW<[C1ProWrite_4c_1L], (instrs LDGM)>;

// -----------------------------------------------------------------------------
// 2.11 Tag Store instructions / 2-10 AArch64 Tag store instructions

// Store allocation tags to one or two granules, post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs ST2GPostIndex, STGPostIndex)>;

// Store allocation tags to one or two granules, pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs ST2GPreIndex, STGPreIndex)>;

// Store allocation tags to one or two granules, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs ST2Gi, STGi)>;

// Store allocation tag to one or two granules, zeroing, post-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STZ2GPostIndex,
    STZGPostIndex)>;

// Store Allocation Tag to one or two granules, zeroing, pre-index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STZ2GPreIndex, STZGPreIndex)>;

// Store allocation tag to two granules, zeroing, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STZ2Gi, STZGi)>;

// Store allocation tag and reg pair to memory, post-Index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STGPpost)>;

// Store allocation tag and reg pair to memory, pre-Index
def : InstRW<[C1ProWrite_1c_1L01_1ID_1I], (instrs STGPpre)>;

// Store allocation tag and reg pair to memory, signed oﬀset
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STGPi)>;

// Store multiple allocation tags
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STGM)>;

// Store multiple allocation tags, zeroing
def : InstRW<[C1ProWrite_1c_1L01_1ID], (instrs STZGM)>;

// -----------------------------------------------------------------------------
// 2.12 FP data processing instructions when not in Streaming SVE mode / 2-11
// AArch64 FP data processing instructions

// FP compare
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_T1, C1ProWrite_2c_1V>], (instregex
    "^FC(CMPE?(D|H|S)rr|MP(D|H|S)r(i|r))$")>;

// FP divide, H- form
def : InstRW<[C1ProWrite_5c_1V0], (instrs FDIVHrr)>;

// FP divide, S- form
def : InstRW<[C1ProWrite_7c_1V0], (instrs FDIVSrr)>;

// FP multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instregex
    "^FMULv1i(16_indexed|32_indexed|64_indexed)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_3c_1V_Fwd3>], (instregex
    "^FNMUL(D|H|S)rr$")>;

// FP multiply
def : InstRW<[C1ProWrite_3c_1V_Fwd3], (instregex
    "^FMUL(D|H|S)rr$")>;

// FP multiply accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_Fwd3, C1ProWrite_4c_1V_Fwd3>, ReadDefault, ReadDefault, C1ProReadAdvance_4], (instregex
    "^F(MADD(D|H|S)rrr|NM(ADD|SUB)(D|H|S)rrr)$")>;

// FP multiply accumulate
def : InstRW<[C1ProWrite_4c_1V_Fwd3, ReadDefault, ReadDefault, C1ProReadAdvance_4], (instregex
    "^FMSUB(D|H|S)rrr$")>;

// FP round to integral
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FRINT(32(X|Z)(D|S)r|64(X|Z)(D|S)r|(A|I|M|N|P|X|Z)(D|H|S)r)$")>;

// FP select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T1, C1ProWrite_2c_1V>], (instregex
    "^FCSEL(D|H|S)rrr$")>;

// FP square root H-form
def : InstRW<[C1ProWrite_5c_1V0], (instrs FSQRTHr)>;

// FP square root S-form
def : InstRW<[C1ProWrite_7c_1V0], (instrs FSQRTSr)>;

// -----------------------------------------------------------------------------
// 2.13 FP miscellaneous instructions when not in Streaming SVE mode / 2-12
// AArch64 FP miscellaneous instructions

// FP convert, from gen to vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEVX0ALU, C1ProWrite_3c_1M0>], (instregex
    "^(S|U)CVTF(S|U)(W|X)(D|H|S)ri$")>;

// FP convert, from vec to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc, C1ProWrite_3c_1V_1S>], (instregex
    "^FCVT(A|M|N|P)(S|U)U(W|X)(D|H|S)r$",
    "^FCVTZ(S|U)(S(W|X)(D|H|S)ri|U(W|X)(D|H|S)r)$")>;

// FP convert, Javascript from vec to gen reg
def : InstRW<[C1ProWrite_3c_1V_1S], (instrs FJCVTZS)>;

// FP convert, from vec to vec reg
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTXNv1i64)>;

// FP convert, from vec to vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc, C1ProWrite_3c_1V>], (instregex
    "^FCVT(D(H|S)r|H(D|S)r|S(D|H)r)$")>;

// FP transfer, from gen to low half of vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1M0>], (instregex
    "^FMOV(W(H|S)r|X(D|H)r)$")>;

// FP transfer, from gen to high half of vec reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_5c_1M0_1V>], (instrs
    FMOVXDHighr)>;

// FP transfer, from vec to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS, C1ProWrite_3c_1V_1S>], (instregex
    "^FMOV(DX(Highr|r)|H(W|X)r|SWr)$")>;

// -----------------------------------------------------------------------------
// 2.14 FP load instructions when not in Streaming SVE mode / 2-13 AArch64 FP
// load instructions

// Load vector reg, literal, S/D/Q forms
def : InstRW<[C1ProWrite_6c_1L], (instrs LDRDl, LDRQl, LDRSl)>;

// Load vector reg, unscaled immed
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDUR(B|D|H|Q|S)i$")>;

// Load vector reg, immed post-index
def : InstRW<[C1ProWrite_6c_1L_1I], (instregex
    "^LDR(B|D|H|Q|S)post$")>;

// Load vector reg, immed pre-index
def : InstRW<[C1ProWrite_6c_1L_1I], (instregex
    "^LDR(B|D|H|Q|S)pre$")>;

// Load vector reg, unsigned immed
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDR(B|D|H|Q|S)ui$")>;

// Load vector reg, register oﬀset, basic
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDR(B|D|H|Q|S)ro(W|X)$")>;

// Load vector pair, immed oﬀset, S/D-form
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD(NP|P)(D|S)i$")>;

// Load vector pair, immed oﬀset, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LDNPQi, LDPQi)>;

// Load vector pair, immed post-index, S/D-form
def : InstRW<[C1ProWrite_6c_1I_1L_2rc], (instrs LDPDpost, LDPSpost)>;

// Load vector pair, immed post-index, Q-form
def : InstRW<[C1ProWrite_6c_1L_1I_2rc], (instrs LDPQpost)>;

// Load vector pair, immed pre-index, S/D-form
def : InstRW<[C1ProWrite_6c_1I_1L_2rc], (instrs LDPDpre, LDPSpre)>;

// Load vector pair, immed pre-index, Q-form
def : InstRW<[C1ProWrite_6c_1L_1I_2rc], (instrs LDPQpre)>;

// -----------------------------------------------------------------------------
// 2.15 FP store instructions when not in Streaming SVE mode / 2-14 AArch64 FP
// store instructions

// Store vector reg, unscaled immed, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^STUR(B|D|H|S)i$")>;

// Store vector reg, unscaled immed, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STURQi)>;

// Store vector reg, immed post-index, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I], (instregex
    "^STR(B|D|H|S)post$")>;

// Store vector reg, immed post-index, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I], (instrs STRQpost)>;

// Store vector reg, immed pre-index, B/H/S/D-form
def : InstRW<[C1ProWrite_3c_1L01_1V_1I], (instregex
    "^STR(B|D|H|S)pre$")>;

// Store vector reg, immed pre-index, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_1I], (instrs STRQpre)>;

// Store vector reg, unsigned immed, B/H/S/D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^STR(B|D|H|S)ui$")>;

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
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPSpost)>;

// Store vector pair, immed post-index, D-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPDpost)>;

// Store vector pair, immed post-index, Q-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPQpost)>;

// Store vector pair, immed pre-index, S-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPSpre)>;

// Store vector pair, immed pre-index, D-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPDpre)>;

// Store vector pair, immed pre-index, Q-form
def : InstRW<[C1ProWrite_2c_1I_1L01_1V], (instrs STPQpre)>;

// -----------------------------------------------------------------------------
// 2.16 ASIMD integer instructions / 2-15 AArch64 ASIMD integer instructions

// ASIMD absolute diﬀ accum
def : InstRW<[C1ProWrite_4c_1V1_Fwd4, C1ProReadAdvance_23], (instregex
    "^(S|U)ABAv(16i8|2i32|4i(16|32)|8i(16|8))$")>;

// ASIMD absolute diﬀ accum long
def : InstRW<[C1ProWrite_4c_1V1_Fwd5, C1ProReadAdvance_24], (instregex
    "^[SU]ABALv(16i8_v8i16|2i32_v2i64|4i(16_v4i32|32_v2i64))$",
    "^[SU]ABALv8i(16_v4i32|8_v8i16)$")>;

// ASIMD arith, reduce, 4H/4S
def : InstRW<[C1ProWrite_3c_1V1], (instregex
    "^(ADDV|SADDLV|UADDLV)v4i(16v|32v)$")>;

// ASIMD arith, reduce, 8B/8H
def : InstRW<[C1ProWrite_5c_1V1_1V], (instregex
    "^(ADDV|SADDLV|UADDLV)v8i(16v|8v)$")>;

// ASIMD arith, reduce, 16B
def : InstRW<[C1ProWrite_6c_1V1_2rc], (instregex
    "^(ADDV|SADDLV|UADDLV)v16i8v$")>;

// ASIMD dot product
def : InstRW<[C1ProWrite_3c_1V_Fwd6, C1ProReadAdvance_5], (instregex
    "^(S|U)DOT(lanev(16i8|8i8)|v(16i8|8i8))$")>;

// ASIMD dot product using signed and unsigned integers
def : InstRW<[C1ProWrite_3c_1V_Fwd7, C1ProReadAdvance_6], (instregex
    "^SUDOTlanev(16i8|8i8)$",
    "^USDOT(lanev(16i8|8i8)|v(16i8|8i8))$")>;

// ASIMD logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FMOVv(2f(32_ns|64_ns)|4f32_ns)$")>;

// ASIMD matrix multiply- accumulate
def : InstRW<[C1ProWrite_3c_1V_Fwd8, C1ProReadAdvance_7], (instrs SMMLA, UMMLA,
    USMMLA)>;

// ASIMD max/min, reduce 4H/4S
def : InstRW<[C1ProWrite_3c_1V1], (instregex
    "^[SU](MAXV|MINV)v4i(16v|32v)$")>;

// ASIMD max/min, reduce 8B/8H
def : InstRW<[C1ProWrite_5c_1V1_1V], (instregex
    "^[SU](MAXV|MINV)v8i(16v|8v)$")>;

// ASIMD max/min, reduce 16B
def : InstRW<[C1ProWrite_6c_1V1_2rc], (instregex
    "^[SU](MAXV|MINV)v16i8v$")>;

// ASIMD multiply
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^MULv(16i8|2i32(_indexed)?|4i(16(_indexed)?|32(_indexed)?))$",
    "^(MUL|SQDMULH|SQRDMULH)v8i16(_indexed)?$",
    "^MULv8i8$",
    "^SQR?DMULHv((1|4)i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$")>;

// ASIMD multiply accumulate
def : InstRW<[C1ProWrite_4c_1V0_Fwd9, C1ProReadAdvance_12], (instregex
    "^ML[AS]v(16i8|2i32(_indexed)?|4i(16(_indexed)?|32(_indexed)?))$",
    "^ML[AS]v8i(16(_indexed)?|8)$")>;

// ASIMD multiply accumulate high
def : InstRW<[C1ProWrite_4c_1V0_Fwd10, C1ProReadAdvance_13], (instregex
    "^SQRDML(AH|SH)v((1|4)i(16(_indexed)?|32(_indexed)?)|2i32(_indexed)?)$",
    "^SQRDML[AS]Hv8i16(_indexed)?$")>;

// ASIMD multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V0_Fwd11, C1ProReadAdvance_14], (instregex
    "^[SU]ML[AS]Lv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^[SU]ML[AS]Lv(4i(16_(indexed|v4i32)|32_v2i64)|8i(16_v4i32|8_v8i16))$")>;

// ASIMD multiply accumulate saturating long
def : InstRW<[C1ProWrite_4c_1V0_Fwd12, C1ProReadAdvance_15], (instregex
    "^SQDML[AS]Li(16|32)$",
    "^SQDML[AS]Lv(1i(32_indexed|64_indexed)|2i32_(indexed|v2i64))$",
    "^SQDML[AS]Lv(4i(16_(indexed|v4i32)|32_v2i64)|8i16_v4i32)$")>;

// ASIMD multiply/multiply long (8x8) polynomial, D-form
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv8i8, PMULv8i8)>;

// ASIMD multiply/multiply long (8x8) polynomial, Q-form
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv16i8, PMULv16i8)>;

// ASIMD multiply long
def : InstRW<[C1ProWrite_4c_1V0], (instregex
    "^[SU]MULLv(16i8_v8i16|2i32_(indexed|v2i64))$",
    "^(SMULL|UMULL|SQDMULL)v(4i(16_(indexed|v4i32)|32_v2i64)|8i16_v4i32)$",
    "^(S|U)MULLv8i8_v8i16$",
    "^SQDMULLi(16|32)$",
    "^SQDMULLv(1i(32_indexed|64_indexed)|2i32_(indexed|v2i64))$")>;

// ASIMD pairwise add and accumulate long
def : InstRW<[C1ProWrite_4c_1V1_Fwd13, C1ProReadAdvance_25], (instregex
    "^[SU]ADALPv(16i8_v8i16|2i32_v1i64|4i(16_v2i32|32_v2i64))$",
    "^[SU]ADALPv8i(16_v4i32|8_v4i16)$")>;

// ASIMD shift accumulate
def : InstRW<[C1ProWrite_4c_1V1_Fwd14, C1ProReadAdvance_26], (instregex
    "^[SU]RSRAd$",
    "^(SR?|UR?)SRAv(16i8_shift|2i(32_shift|64_shift)|4i(16_shift|32_shift))$",
    "^[SU](RSRAv8i(16_shift|8_shift)|SRA(d|v8i(16_shift|8_shift)))$")>;

// ASIMD shift by immed, basic with rounding
def : InstRW<[C1ProWrite_2c_1V1], (instregex
    "^SHRNv(2i32_shift|4i16_shift|8i8_shift)$",
    "^[SU]SHLLv(16i8_shift|2i32_shift|4i(16_shift|32_shift))$",
    "^[SU]SHLLv8i(16_shift|8_shift)$")>;

// ASIMD shift by immed, complex
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^RSHRNv(2i32_shift|4i16_shift|8i8_shift)$",
    "^SQR?SHR(N|UN)((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$",
    "^(SQSHLU|UQSHL|SQSHL)(b|d|h|s)$",
    "^(SRSHR|URSHR)d$",
    "^(SQSHLU|SQSHL|SRSHR|UQSHL|URSHR)v(16i8|2i(32|64)|4i(16|32))_shift$",
    "^(SQSHLU|SQSHL|UQSHL|SRSHR|URSHR)v8i(16_shift|8_shift)$",
    "^UQR?SHRN((b|h|s)|v(2i32_shift|4i16_shift|8i8_shift))$")>;

// ASIMD shift by register, basic
def : InstRW<[C1ProWrite_2c_1V1], (instregex
    "^(S|U)SHLv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// ASIMD shift by register, complex
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^[SU]QR?SHLv(1(6i8|i(16|32|64|8))|2i(32|64)|4i(16|32)|8i(16|8))$",
    "^[SU]RSHLv(1(6i8|i64)|2i(32|64)|4i(16|32)|8i(16|8))$")>;

// -----------------------------------------------------------------------------
// 2.17 ASIMD ﬂoating-point instructions / 2-16 AArch64 ASIMD ﬂoating-point
// instructions

// ASIMD FP absolute value/ diﬀerence
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FABSv(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP arith, normal
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(FADD|FSUB)v(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP complex add
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FCADDv(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP complex multiply add
def : InstRW<[C1ProWrite_4c_1V_Fwd15, C1ProReadAdvance_31], (instregex
    "^FCMLAv(2f(32|64)|4f(16(_indexed)?|32(_indexed)?))$",
    "^FCMLAv8f16(_indexed)?$")>;

// ASIMD FP convert, long (F16 to F32)
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FCVTLv4i16, FCVTLv8i16)>;

// ASIMD FP convert, long (F32 to F64)
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTLv2i32, FCVTLv4i32)>;

// ASIMD FP convert, narrow (F32 to F16)
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FCVTNv4i16)>;

// ASIMD FP convert, narrow (F64 to F32)
def : InstRW<[C1ProWrite_3c_1V], (instrs FCVTNv2i32)>;

// ASIMD FP convert, other, D- form F32 and Q-form F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc, C1ProWrite_3c_1V>], (instregex
    "^FCVT(A|M|N|P)(S|U)v2f(32|64)$",
    "^FCVTZ(S|U)v2(f(32|64)|i(32_shift|64_shift))$")>;

// ASIMD FP convert, other, D- form F32 and Q-form F64
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^(S|U)CVTFv2(f(32|64)|i(32_shift|64_shift))$")>;

// ASIMD FP convert, other, D- form F16 and Q-form F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc, C1ProWrite_4c_1V_2rc>], (instregex
    "^FCVT(A|M|N|P)(S|U)v4f(16|32)$",
    "^FCVTZ(S|U)v4(f(16|32)|i(16_shift|32_shift))$")>;

// ASIMD FP convert, other, D- form F16 and Q-form F32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instregex
    "^(S|U)CVTFv4(f(16|32)|i(16_shift|32_shift))$")>;

// ASIMD FP convert, other, Q- form F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMS_1CMEVX0ALU_2rc, C1ProWrite_6c_1V_4rc>], (instregex
    "^FCVT((A|M|N|P)(S|U)v8f16|Z(S|U)v8(f16|i16_shift))$")>;

// ASIMD FP convert, other, Q- form F16
def : InstRW<[C1ProWrite_6c_1V_4rc], (instregex
    "^(S|U)CVTFv8(f16|i16_shift)$")>;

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
    "^(FMAX|FMIN)(NM)?v(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP arith, max/min, pairwise
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FADDPv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$",
    "^(FMAX|FMIN)(NM)?Pv(2(f(32|64)|i(16p|32p|64p))|4f(16|32)|8f16)$")>;

// ASIMD FP max/min, reduce, F32 and D-form F16
def : InstRW<[C1ProWrite_4c_1V_2rc], (instregex
    "^(FMAX|FMIN)(NM)?Vv4i(16v|32v)$")>;

// ASIMD FP max/min, reduce, Q-form F16
def : InstRW<[C1ProWrite_6c_1V_3rc], (instregex
    "^(FMAX|FMIN)(NM)?Vv8i16v$")>;

// ASIMD FP multiply
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FMULX(16|32|64|v1i(16_indexed|32_indexed|64_indexed))$",
    "^FMULXv2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FMULXv(4(f(16|32)|i(16_indexed|32_indexed))|8(f16|i16_indexed))$")>;

// ASIMD FP multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instregex
    "^FMULv2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FMULv(4(f(16|32)|i(16_indexed|32_indexed))|8(f16|i16_indexed))$")>;

// ASIMD FP multiply accumulate
def : InstRW<[C1ProWrite_4c_1V_Fwd16, C1ProReadAdvance_32], (instregex
    "^FML[AS]v1i(16_indexed|32_indexed|64_indexed)$",
    "^FML[AS]v2(f(32|64)|i(32_indexed|64_indexed))$",
    "^FML[AS]v(4(f(16|32)|i(16_indexed|32_indexed))|8(f16|i16_indexed))$")>;

// ASIMD FP multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V_Fwd17, C1ProReadAdvance_33], (instregex
    "^FML(A|S)L(lanev(4|8)f16|v(4|8)f16)$")>;

// ASIMD FP negate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FNEGv(2f(32|64)|4f(16|32)|8f16)$")>;

// ASIMD FP round, D-form F32 and Q-form F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FRINT[AIMNPXZ]v2f(32|64)$",
    "^FRINT(32(X|Z)v2f(32|64)|64(X|Z)v2f(32|64))$")>;

// ASIMD FP round, D-form F16 and Q-form F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FRINT(32(X|Z)v4f32|64(X|Z)v4f32|(A|I|M|N|P|X|Z)v4f(16|32))$")>;

// ASIMD FP round, Q-form F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instregex
    "^FRINT(A|I|M|N|P|X|Z)v8f16$")>;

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
def : InstRW<[C1ProWrite_4c_1V_Fwd18, C1ProReadAdvance_34], (instregex
    "^BF(16DOTlanev(4|8)bf16|DOTv(4|8)bf16)$")>;

// ASIMD matrix multiply accumulate
def : InstRW<[C1ProWrite_5c_1V_Fwd19, C1ProReadAdvance_41], (instrs BFMMLA)>;

// ASIMD multiply accumulate long
def : InstRW<[C1ProWrite_4c_1V_Fwd20, C1ProReadAdvance_35], (instregex
    "^BFMLAL(B|T)(Idx)?$")>;

// Scalar convert, F32 to BF16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instrs
    BFCVT)>;

// -----------------------------------------------------------------------------
// 2.19 ASIMD miscellaneous instructions / 2-18 AArch64 ASIMD miscellaneous
// instructions

// ASIMD duplicate, gen reg
def : InstRW<[C1ProWrite_3c_1M0], (instregex
    "^DUPv(16i8gpr|2i(32gpr|64gpr)|4i(16gpr|32gpr)|8i(16gpr|8gpr))$")>;

// ASIMD extract narrow, saturating
def : InstRW<[C1ProWrite_4c_1V1], (instregex
    "^(SQXTN|SQXTUN|UQXTN)v(1i(16|32|8)|2i32|4i16|8i8)$")>;

// ASIMD move, FP immed
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FMOVv(4|8)f16_ns$")>;

// ASIMD reciprocal and square root estimate, D-form U32
def : InstRW<[C1ProWrite_3c_1V], (instrs URECPEv2i32, URSQRTEv2i32)>;

// ASIMD reciprocal and square root estimate, Q-form U32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs URECPEv4i32, URSQRTEv4i32)>;

// ASIMD reciprocal and square root estimate, D-form F32 and scalar forms
def : InstRW<[C1ProWrite_3c_1V], (instrs FRECPEv2f32, FRSQRTEv2f32)>;

// ASIMD reciprocal and square root estimate, D-form F16 and Q-form F32
def : InstRW<[C1ProWrite_4c_1V_2rc], (instregex
    "^FR(ECPEv4f(16|32)|SQRTEv4f(16|32))$")>;

// ASIMD reciprocal and square root estimate, Q-form F16
def : InstRW<[C1ProWrite_6c_1V_4rc], (instrs FRECPEv8f16, FRSQRTEv8f16)>;

// ASIMD reciprocal exponent
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^FRECPXv1(f16|i(32|64))$")>;

// ASIMD reciprocal step
def : InstRW<[C1ProWrite_4c_1V], (instregex
    "^(FRECPS|FRSQRTS)(16|32|64|v(2f(32|64)|4f(16|32)|8f16))$")>;

// ASIMD table lookup, 3 table regs
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs TBLv16i8Three, TBLv8i8Three)>;

// ASIMD table lookup, 4 table regs
def : InstRW<[C1ProWrite_4c_1V_3rc], (instrs TBLv16i8Four, TBLv8i8Four)>;

// ASIMD table lookup extension, 2 table reg
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs TBXv16i8Two, TBXv8i8Two)>;

// ASIMD table lookup extension, 3 table reg
def : InstRW<[C1ProWrite_6c_1V_3rc], (instrs TBXv16i8Three, TBXv8i8Three)>;

// ASIMD table lookup extension, 4 table reg
def : InstRW<[C1ProWrite_6c_1V_4rc], (instrs TBXv16i8Four, TBXv8i8Four)>;

// ASIMD transfer, element to gen reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS, C1ProWrite_3c_1V_1S>], (instregex
    "^SMOVvi(16to(32(_idx0)?|64(_idx0)?)|32to64(_idx0)?)$",
    "^SMOVvi8to(32(_idx0)?|64(_idx0)?)$",
    "^UMOVvi(16(_idx0)?|32(_idx0)?|64_idx0|8(_idx0)?)$")>;

// ASIMD transfer, gen reg to element
def : InstRW<[C1ProWrite_5c_1M0_1V], (instregex
    "^INSvi(16gpr|32gpr|64gpr|8gpr)$")>;

// -----------------------------------------------------------------------------
// 2.20 ASIMD load instructions / 2-19 AArch64 ASIMD load instructions

// ASIMD load, 1 element, multiple, 1 reg, D-form
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1Onev(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 1 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1Onev(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 2 reg, D-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instregex
    "^LD1Twov(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 2 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instregex
    "^LD1Twov(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 3 reg, D-form
def : InstRW<[C1ProWrite_6c_1L_3rc], (instregex
    "^LD1Threev(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 3 reg, Q-form
def : InstRW<[C1ProWrite_6c_1L_3rc], (instregex
    "^LD1Threev(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 4 reg, D-form
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^LD1Fourv(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 1 element, multiple, 4 reg, Q-form
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^LD1Fourv(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 1 element, one lane, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V], (instregex
    "^LD1i(16(_POST)?|32(_POST)?|8(_POST)?)$")>;

// ASIMD load, 1 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V], (instrs LD1i64, LD1i64_POST)>;

// ASIMD load, 1 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1Rv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 1 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L], (instrs LD1Rv1d, LD1Rv1d_POST)>;

// ASIMD load, 1 element, all lanes, Q-form
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1Rv(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 2 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V], (instregex
    "^LD2Twov(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 2 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc], (instregex
    "^LD2Twov(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 2 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_2d1rc], (instrs LD2Twov2d, LD2Twov2d_POST)>;

// ASIMD load, 2 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V], (instregex
    "^LD2i(16(_POST)?|8(_POST)?)$")>;

// ASIMD load, 2 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V], (instrs LD2i32, LD2i32_POST)>;

// ASIMD load, 2 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V], (instrs LD2i64, LD2i64_POST)>;

// ASIMD load, 2 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_2rc], (instregex
    "^LD2Rv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 2 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L_2rc], (instrs LD2Rv1d, LD2Rv1d_POST)>;

// ASIMD load, 2 element, all lanes, Q-form
def : InstRW<[C1ProWrite_6c_1L_2rc], (instregex
    "^LD2Rv(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 3 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instregex
    "^LD3Threev(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 3 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_10c_1L_1V_4d3rc], (instregex
    "^LD3Threev(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 3 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_10c_1L_1V_4d3rc], (instregex
    "^LD3Threev2d(_POST)?$")>;

// ASIMD load, 3 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instregex
    "^LD3i(16(_POST)?|8(_POST)?)$")>;

// ASIMD load, 3 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instrs LD3i32, LD3i32_POST)>;

// ASIMD load, 3 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instrs LD3i64, LD3i64_POST)>;

// ASIMD load, 3 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_3rc], (instregex
    "^LD3Rv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 3 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv1d, LD3Rv1d_POST)>;

// ASIMD load, 3 element, all lanes, Q-form, B/H/S
def : InstRW<[C1ProWrite_6c_1L_3rc], (instregex
    "^LD3Rv(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 3 element, all lanes, Q-form, D
def : InstRW<[C1ProWrite_6c_1L_3rc], (instrs LD3Rv2d, LD3Rv2d_POST)>;

// ASIMD load, 4 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instregex
    "^LD4Fourv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 4 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instregex
    "^LD4Fourv(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 4 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Fourv2d, LD4Fourv2d_POST)>;

// ASIMD load, 4 element, one lane, B/H
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instregex
    "^LD4i(16(_POST)?|8(_POST)?)$")>;

// ASIMD load, 4 element, one lane, S
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4i32, LD4i32_POST)>;

// ASIMD load, 4 element, one lane, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4i64, LD4i64_POST)>;

// ASIMD load, 4 element, all lanes, D-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instregex
    "^LD4Rv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD load, 4 element, all lanes, D-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Rv1d, LD4Rv1d_POST)>;

// ASIMD load, 4 element, all lanes, Q-form, B/H/S
def : InstRW<[C1ProWrite_8c_1L_1V_4d3rc], (instregex
    "^LD4Rv(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD load, 4 element, all lanes, Q-form, D
def : InstRW<[C1ProWrite_8c_1L_1V_6d4rc], (instrs LD4Rv2d, LD4Rv2d_POST)>;

// -----------------------------------------------------------------------------
// 2.21 ASIMD store instructions / 2-20 AArch64 ASIMD store instructions

// ASIMD store, 1 element, multiple, 1 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1Onev(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 1 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1Onev(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 2 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1Twov(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 2 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1Twov(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 3 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^ST1Threev(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 3 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^ST1Threev(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 4 reg, D-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^ST1Fourv(1d(_POST)?|2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 1 element, multiple, 4 reg, Q-form
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^ST1Fourv(16b(_POST)?|2d(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 1 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1i(16(_POST)?|32(_POST)?|8(_POST)?)$")>;

// ASIMD store, 1 element, one lane, D
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs ST1i64, ST1i64_POST)>;

// ASIMD store, 2 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instregex
    "^ST2Twov(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 2 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instregex
    "^ST2Twov(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 2 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2Twov2d, ST2Twov2d_POST)>;

// ASIMD store, 2 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01], (instregex
    "^ST2i(16(_POST)?|32(_POST)?|8(_POST)?)$")>;

// ASIMD store, 2 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01], (instrs ST2i64, ST2i64_POST)>;

// ASIMD store, 3 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_2rc], (instregex
    "^ST3Threev(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 3 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_3rc], (instregex
    "^ST3Threev(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 3 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01_3rc], (instregex
    "^ST3Threev2d(_POST)?$")>;

// ASIMD store, 3 element, one lane, B/H
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instregex
    "^ST3i(16(_POST)?|8(_POST)?)$")>;

// ASIMD store, 3 element, one lane, S
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST3i32, ST3i32_POST)>;

// ASIMD store, 3 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST3i64, ST3i64_POST)>;

// ASIMD store, 4 element, multiple, D-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_2rc], (instregex
    "^ST4Fourv(2s(_POST)?|4h(_POST)?|8b(_POST)?)$")>;

// ASIMD store, 4 element, multiple, Q-form, B/H/S
def : InstRW<[C1ProWrite_4c_1V_1L01_4rc], (instregex
    "^ST4Fourv(16b(_POST)?|4s(_POST)?|8h(_POST)?)$")>;

// ASIMD store, 4 element, multiple, Q-form, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST4Fourv2d, ST4Fourv2d_POST)>;

// ASIMD store, 4 element, one lane, B/H/S
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instregex
    "^ST4i(16(_POST)?|32(_POST)?|8(_POST)?)$")>;

// ASIMD store, 4 element, one lane, D
def : InstRW<[C1ProWrite_2c_1V_1L01_2rc], (instrs ST4i64, ST4i64_POST)>;

// -----------------------------------------------------------------------------
// 2.22 Cryptography extensions / 2-21 AArch64 Cryptography extensions

// Crypto polynomial (64x64) multiply long
def : InstRW<[C1ProWrite_2c_1V0], (instrs PMULLv1i64, PMULLv2i64)>;

// Crypto SHA1 hash acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instregex
    "^SHA1((C|M|P)rrr|Hrr)$")>;

// Crypto SHA1 schedule acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA1SU0rrr, SHA1SU1rr)>;

// Crypto SHA256 hash acceleration ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SHA256H2rrr, SHA256Hrrr)>;

// Crypto SHA256 schedule acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instrs SHA256SU0rr, SHA256SU1rrr)>;

// Crypto SHA512 hash acceleration ops
def : InstRW<[C1ProWrite_2c_1V0], (instregex
    "^SHA512(H(2)?|SU(0|1))$")>;

// Crypto SM3 ops
def : InstRW<[C1ProWrite_2c_1V0], (instregex
    "^SM3(PARTW(1|2)|SS1|TT(1|2)(A|B))$")>;

// Crypto SM4 ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SM4E, SM4ENCKEY)>;

// -----------------------------------------------------------------------------
// 2.23 CRC / 2-22 AArch64 CRC

// CRC checksum ops
def : InstRW<[C1ProWrite_2c_1M0_Fwd21, C1ProReadAdvance_3], (instregex
    "^CRC32C?(B|H|W|X)rr$")>;

// -----------------------------------------------------------------------------
// 2.24 SVE Predicate instructions / 2-23 SVE Predicate Instructions

// Loop control based on predicate
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^BRK(A|B)_PP(m|z)P$")>;

// Loop control based on predicate and ﬂag setting
def : InstRW<[C1ProWrite_2c_1M], (instrs BRKAS_PPzP, BRKBS_PPzP)>;

// Loop control propagating
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^BRK(N_PPzP|P(A|B)_PPzPP)$")>;

// Loop control propagating and ﬂag setting
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^BRK(NS_PPzP|P(A|B)S_PPzPP)$")>;

// Loop control based on GPR
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^WHILE(GE|GT|HI|HS|LE|LO|LS|LT)_P(WW|XX)_(B|D|H|S)$",
    "^WHILE(RW|WR)_PXX_(B|D|H|S)$")>;

// Loop terminate
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^(CTERMEQ|CTERMNE)_(WW|XX)$")>;

// Predicate counting scalar
def : InstRW<[C1ProWrite_1c_1I], (instregex
    "^ADD(P|V)L_XXI$",
    "^(CNT|DEC|INC)(B|D|H|W)_XPiI$",
    "^RDVLI_XI$",
    "^(SQDEC|SQINC)(B|D|H|W)_XPi(I|WdI)$",
    "^(UQDEC|UQINC)(B|D|H|W)_(W|X)PiI$")>;

// Predicate counting scalar, active predicate
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^CNTP_XPP_(B|D|H|S)$",
    "^(DECP|INCP)_XP_(B|D|H|S)$",
    "^(SQDECP|SQINCP)_XP(Wd_(B|D|H|S)|_(B|D|H|S))$",
    "^(UQDECP|UQINCP)_(W|X)P_(B|D|H|S)$")>;

// Predicate counting vector, active predicate
def : InstRW<[C1ProWrite_7c_1M_1M0_1V], (instregex
    "^(DECP|INCP|SQDECP|SQINCP|UQDECP|UQINCP)_ZP_(D|H|S)$")>;

// Predicate logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_1c_1M>], (instregex
    "^(AND|BIC|EOR|OR(N|R))_PPzPP$")>;

// Predicate logical
def : InstRW<[C1ProWrite_1c_1M], (instrs NAND_PPzPP, NOR_PPzPP)>;

// Predicate logical, ﬂag setting
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^(ANDS|BICS|EORS|NANDS|NORS|ORNS|ORRS)_PPzPP$")>;

// Predicate reverse
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^REV_PP_(B|D|H|S)$")>;

// Predicate select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_1c_1M>], (instrs
    SEL_PPPP)>;

// Predicate set
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^P(FALSE|TRUE_(B|D|H|S))$")>;

// Predicate set/initialize, set ﬂags
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^PTRUES_(B|D|H|S)$")>;

// Predicate ﬁnd ﬁrst/ next
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^P(FIRST_B|NEXT_(B|D|H|S))$")>;

// Predicate test
def : InstRW<[C1ProWrite_1c_1M], (instrs PTEST_PP)>;

// Predicate transpose
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^TRN(1|2)_PPP_(B|D|H|S)$")>;

// Predicate unpack and widen
def : InstRW<[C1ProWrite_2c_1M], (instrs PUNPKHI_PP, PUNPKLO_PP)>;

// Predicate zip/unzip
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1M>], (instregex
    "^(UZP|ZIP)(1|2)_PPP_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 2.25 SVE ﬂoating-point instructions when not in Streaming SVE mode / 2-24 SVE
// ﬂoating-point instructions when not in Streaming SVE mode

// Floating point absolute value/diﬀerence
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^FABD_ZP(ZZ_(D|H|S)_(UNDEF|ZERO)|mZ_(D|H|S))$",
    "^FABS_ZPmZ_(D|H|S)(_UNDEF)?$")>;

// Floating point arithmetic
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(FADD|FSUB)_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^(FADD|FSUB)_ZZZ_(D|H|S)$",
    "^FNEG_ZPmZ_(D|H|S)(_UNDEF)?$",
    "^FSUBR_ZPZ(I_(D|H|S)_(UNDEF|ZERO)|Z_(D|H|S)_ZERO)$",
    "^FSUBR_ZPm(I|Z)_(D|H|S)$")>;

// Floating point associative add, F16
def : InstRW<[C1ProWrite_16c_1V_8rc], (instrs FADDA_VPZ_H)>;

// Floating point associative add, F32
def : InstRW<[C1ProWrite_8c_1V_4rc], (instrs FADDA_VPZ_S)>;

// Floating point associative add, F64
def : InstRW<[C1ProWrite_4c_1V_2rc], (instrs FADDA_VPZ_D)>;

// Floating point compare
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_2rc_T1, C1ProWrite_2c_1V>], (instregex
    "^(FACGE|FACGT|FCMEQ|FCMGE|FCMGT|FCMNE|FCMUO)_PPzZZ_(D|H|S)$",
    "^FCM((EQ|NE)_PPzZ0_(D|H|S)|(G|L)(E|T)_PPzZ0_(D|H|S))$")>;

// Floating point complex add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instregex
    "^FCADD_ZPmZ_(D|H|S)$")>;

// Floating point complex multiply add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd22_23>, ReadDefault, C1ProReadAdvance_36], (instregex
    "^FCMLA_ZPmZZ_(D|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd22_23>, C1ProReadAdvance_36], (instregex
    "^FCMLA_ZZZI_(H|S)$")>;

// Floating point convert, long or narrow (F16 to F32 or F32 to F16)
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FCVT(LT_ZPmZ_HtoS|NT_ZPmZ_StoH)$",
    "^FCVT_ZPmZ_(HtoS(_UNDEF)?|StoH(_UNDEF)?)$")>;

// Floating point convert, long or narrow (F16 to F64, F32 to F64, F64 to F32 or
// F64 to F16)
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FCVT(LT_ZPmZ_StoD|NT_ZPmZ_DtoS)$",
    "^FCVT_ZPmZ_(Dto(H|S)(_UNDEF)?|(H|S)toD(_UNDEF)?)$")>;

// Floating point convert, round to odd
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FCVTX(NT)?_ZPmZ_DtoS$")>;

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
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FCVTZ(S|U)_ZPmZ_Sto(D|S)(_UNDEF)?$")>;

// Floating point convert to integer, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FCVTZ(S|U)_ZPmZ_Dto(D|S)(_UNDEF)?$")>;

// Floating point copy
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_1c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^F(CPY_ZPmI_(D|H|S)|DUP_ZI_(D|H|S))$")>;

// Floating point divide, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_12c_1V0_8rc>], (instregex
    "^FDIV(R_ZP(ZZ_H_ZERO|mZ_H)|_ZP(ZZ_H_(UNDEF|ZERO)|mZ_H))$")>;

// Floating point divide, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_10c_1V0_4rc>], (instregex
    "^FDIV(R_ZP(ZZ_S_ZERO|mZ_S)|_ZP(ZZ_S_(UNDEF|ZERO)|mZ_S))$")>;

// Floating point divide, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_17c_1CMEMC_17rc, C1ProWrite_13c_1V0_2rc>], (instregex
    "^FDIV(R_ZP(ZZ_D_ZERO|mZ_D)|_ZP(ZZ_D_(UNDEF|ZERO)|mZ_D))$")>;

// Floating point arith, min/max pairwise
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^F(ADDP_ZPmZZ_(D|H|S)|M(AX|IN)(NMP|P)_ZPmZZ_(D|H|S))$")>;

// Floating point min/max
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(FMAX|FMIN)(NM)?_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$")>;

// Floating point multiply
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instregex
    "^FMULX_ZP(ZZ_(D|H|S)_(UNDEF|ZERO)|mZ_(D|H|S))$",
    "^FMUL_ZP(Z(I|Z)_(D|H|S)_(UNDEF|ZERO)|m(I|Z)_(D|H|S))$",
    "^F(MUL_ZZZ(I_(D|H|S)|_(D|H|S))|SCALE_ZPmZ_(D|H|S))$")>;

// Floating point multiply accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd24_25_26>, ReadDefault, C1ProReadAdvance_37], (instregex
    "^(FML|FNML)(A|S)_ZP(ZZZ_(D|H|S)_UNDEF|mZZ_(D|H|S))$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd24_25_26>, ReadDefault, ReadDefault, ReadDefault, C1ProReadAdvance_37], (instregex
    "^F(M|NM)(AD|SB)_ZPmZZ_(D|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd24_25_26>, C1ProReadAdvance_37], (instregex
    "^FML(A|S)_ZZZI_(D|H|S)$")>;

// Floating point multiply add/sub accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd27>, C1ProReadAdvance_38], (instregex
    "^FML(A|S)L(B|T)_ZZZ(I_SHH|_SHH)$")>;

// Floating point reciprocal estimate, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instregex
    "^FRECPX_ZPmZ_H(_UNDEF)?$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_6c_1V_4rc>], (instrs
    FRECPE_ZZ_H, FRSQRTE_ZZ_H)>;

// Floating point reciprocal estimate, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^FRECPX_ZPmZ_S(_UNDEF)?$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_2rc>], (instrs
    FRECPE_ZZ_S, FRSQRTE_ZZ_S)>;

// Floating point reciprocal estimate, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^FRECPX_ZPmZ_D(_UNDEF)?$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V>], (instrs
    FRECPE_ZZ_D, FRSQRTE_ZZ_D)>;

// Floating point reciprocal step
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V>], (instregex
    "^(FRECPS|FRSQRTS)_ZZZ_(D|H|S)$")>;

// Floating point reduction, F16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_24c_1CMEVXALU_1CMEPERMS_5d2rc, C1ProWrite_12c_1V_3rc>], (instrs
    FADDV_VPZ_H)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_12c_1V_3rc>], (instregex
    "^(FMAX|FMIN)(NMV|V)_VPZ_H$")>;

// Floating point reduction, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_20c_1CMEVXALU_1CMEPERMS_4d2rc, C1ProWrite_9c_1V_2rc>], (instrs
    FADDV_VPZ_S)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_9c_1V_2rc>], (instregex
    "^(FMAX|FMIN)(NMV|V)_VPZ_S$")>;

// Floating point reduction, F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMS_3d1rc, C1ProWrite_6c_1V>], (instrs
    FADDV_VPZ_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_16c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_6c_1V>], (instregex
    "^(FMAX|FMIN)(NMV|V)_VPZ_D$")>;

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
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_10c_1CMEMC_10rc, C1ProWrite_12c_1V0_8rc>], (instregex
    "^FSQRT_ZPmZ_H(_UNDEF)?$")>;

// Floating point square root, F32
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEMC_12rc, C1ProWrite_10c_1V0_4rc>], (instregex
    "^FSQRT_ZPmZ_S(_UNDEF)?$")>;

// Floating point square root F64
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_25c_1CMEMC_25rc, C1ProWrite_13c_1V0_2rc>], (instregex
    "^FSQRT_ZPmZ_D(_UNDEF)?$")>;

// Floating point trigonometric exponentiation
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^FEXPA_ZZ_(D|H|S)$")>;

// Floating point trigonometric multiply add
def : InstRW<[C1ProWrite_4c_1V], (instregex
    "^FTMAD_ZZI_(D|H|S)$")>;

// Floating point trigonometric, miscellaneous
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^(FTSMUL|FTSSEL)_ZZZ_(D|H|S)$")>;

// -----------------------------------------------------------------------------
// 2.26 SVE BFloat16 (BF16) instructions when not in Streaming SVE mode / 2-25
// SVE Bﬂoat16 (BF16) instructions when not in Streaming SVE mode

// Convert, F32 to BF16
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instrs
    BFCVTNT_ZPmZ, BFCVT_ZPmZ)>;

// Dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXFPDOT, C1ProWrite_4c_1V_Fwd28>, C1ProReadAdvance_39], (instrs
    BFDOT_ZZI, BFDOT_ZZZ)>;

// Matrix multiply accumulate
def : InstRW<[C1ProWrite_5c_1V_Fwd29, C1ProReadAdvance_42], (instrs
    BFMMLA_ZZZ_HtoS)>;

// Multiply accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V_Fwd30>, C1ProReadAdvance_40], (instregex
    "^BFMLAL(B|T)_ZZZ(I)?$")>;

// -----------------------------------------------------------------------------
// 2.27 SVE integer instructions when not in Streaming SVE mode / 2-26 SVE
// integer instructions when not in Streaming SVE mode

// Arithmetic, absolute diﬀ
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)ABD_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$")>;

// Arithmetic, absolute diﬀ accum
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1_Fwd31>, C1ProReadAdvance_27], (instregex
    "^(S|U)ABA_ZZZ_(B|D|H|S)$")>;

// Arithmetic, absolute diﬀ accum long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1_Fwd32>, C1ProReadAdvance_28], (instregex
    "^(S|U)ABAL(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, absolute diﬀ long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)ABDL(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, basic
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ABS|CNOT|NEG)_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^(ADD|SUBR?)_Z(I_(B|D|H|S)(_PSEUDO)?|P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S)))$",
    "^(ADD|SUB)_ZZZ_(B|D|H|S)$",
    "^ADR_(LSL_ZZZ_(D|S)_(0|1|2|3)|(S|U)XTW_ZZZ_D_(0|1|2|3))$",
    "^(SADDLBT|SADDLB|SADDLT|SADDWB|SADDWT|SSUBLBT|SSUBLB)_ZZZ_(D|H|S)$",
    "^[SU](HADD|HSUBR)_ZPmZ_(B|D|H|S)$",
    "^(S|U)HSUB_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^(SSUBLTB|SSUBLT|SSUBWB|SSUBWT|UADDLB|UADDLT|UADDWB|UADDWT)_ZZZ_(D|H|S)$",
    "^SUBHN(B|T)_ZZZ_(B|H|S)$",
    "^USUB(L|W)(B|T)_ZZZ_(D|H|S)$")>;

// Arithmetic, complex
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ADDHNB|ADDHNT|RADDHNB|RADDHNT|RSUBHNB|RSUBHNT)_ZZZ_(B|H|S)$",
    "^(SQABS|SQNEG)_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^(SQSUBR|SRHADD|SUQADD|UQSUBR|URHADD|USQADD)_ZPmZ_(B|D|H|S)$",
    "^[SU](QADD|QSUB)_Z(I_(B|D|H|S)(_PSEUDO)?|PmZ_(B|D|H|S)|ZZ_(B|D|H|S))$")>;

// Arithmetic, large integer
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ADCL|SBCL)(B|T)_ZZZ_(D|S)$")>;

// Arithmetic, pairwise add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^ADDP_ZPmZ_(B|D|H|S)$")>;

// Arithmetic, pairwise add and accum long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1_Fwd33>, ReadDefault, C1ProReadAdvance_29], (instregex
    "^(S|U)ADALP_ZPmZ_(D|H|S)$")>;

// Arithmetic, shift by vector or by wide elements
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ASRR|ASR|LSL|LSR|LSLR|LSRR)_ZPmZ_(B|D|H|S)$",
    "^(ASR|LSL|LSR)_WIDE_Z(PmZ_(B|H|S)|ZZ_(B|H|S))$",
    "^(ASR|LSL|LSR)_ZPZZ_(B|D|H|S)_(UNDEF|ZERO)$")>;

// Arithmetic, shift by immediate predicated
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V1>], (instregex
    "^(ASR|LS(L|R))_ZP(ZI_(B|D|H|S)_(UNDEF|ZERO)|mI_(B|D|H|S))$")>;

// Arithmetic, shift by immediate unpredicated
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(ASR|LS(L|R))_ZZI_(B|D|H|S)$")>;

// Arithmetic, shift and accumulate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_2rc, C1ProWrite_4c_1V1_Fwd34>, C1ProReadAdvance_30], (instregex
    "^[SU](RSRA|SRA)_ZZI_(B|D|H|S)$")>;

// Arithmetic, shift by immediate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(S|U)SHLL(B|T)_ZZI_(D|H|S)$")>;

// Arithmetic, shift right narrow by immediate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V1>], (instregex
    "^SHRN(B|T)_ZZI_(B|H|S)$")>;

// Arithmetic, shift by immediate and insert
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^S(L|R)I_ZZI_(B|D|H|S)$")>;

// Arithmetic, shift complex
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^(RSHRNB|RSHRNT|UQSHRNB|UQSHRNT|UQRSHRNB|UQRSHRNT)_ZZI_(B|H|S)$",
    "^[SU](QRSHLR|QSHLR)_ZPmZ_(B|D|H|S)$",
    "^[SU]QRSHL_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))$",
    "^SQSHLU_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$",
    "^SQR?SHR(N|UN)(B|T)_ZZI_(B|H|S)$",
    "^[SU]QSHL_ZP(Z(I|Z)_(B|D|H|S)_UNDEF|m(I|Z)_(B|D|H|S))$")>;

// Arithmetic, shift right for divide
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^ASRD_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$")>;

// Arithmetic, shift rounding
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^[SU]RSHL(R_ZPmZ_(B|D|H|S)|_ZP(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S)))$",
    "^[SU]RSHR_ZP(ZI_(B|D|H|S)_ZERO|mI_(B|D|H|S))$")>;

// Bit manipulation
def : InstRW<[C1ProWrite_4c_1V0_2rc], (instregex
    "^(BDEP|BEXT|BGRP)_ZZZ_(B|D|H|S)$")>;

// Bitwise select
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(BSL1N|BSL2N|BSL|NBSL)_ZZZZ$")>;

// Count/reverse bits
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^CL(S|Z)_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^RBIT_ZPmZ_(B|D|H|S)$")>;

// Broadcast logical bitmask immediate to vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^DUP(M_ZI|_ZZI_(B|D|H|Q|S))$")>;

// Compare and set ﬂags
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVX0ALU_2rc, C1ProWrite_2c_1V>], (instregex
    "^CMP(EQ|G(E|T)|H(I|S)|NE)_(PPzZ(I|Z)_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$",
    "^CMPL(E|O|S|T)_(PPzZI_(B|D|H|S)|WIDE_PPzZZ_(B|H|S))$")>;

// Complex add
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(CADD|SQCADD)_ZZI_(B|D|H|S)$")>;

// Complex dot product 8 bit and 16 bit elements vector and indexed forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V_Fwd35>, C1ProReadAdvance_8], (instregex
    "^CDOT_ZZZ(I_(D|S)|_(D|S))$")>;

// Complex multiply-add B H, S element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd36>, C1ProReadAdvance_16], (instregex
    "^CMLA_ZZZ(I_(H|S)|_(B|H|S))$")>;

// Complex multiply-add D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd37>, C1ProReadAdvance_17], (instrs
    CMLA_ZZZ_D)>;

// Conditional extract operations, scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEPERMF_1CMEVX0ALU_2rc, C1ProWrite_8c_1M0_1V>], (instregex
    "^CLAST(A|B)_RPZ_(B|D|H|S)$")>;

// Conditional extract operations, SIMD&FP scalar and vector forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instregex
    "^C(LAST(A|B)_(V|Z)PZ_(B|D|H|S)|OMPACT_ZPZ_(D|S))$",
    "^SPLICE_ZPZ(Z_(B|D|H|S)|_(B|D|H|S))$")>;

// Convert to ﬂoating point, 64b to ﬂoat or convert to double
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_3c_1V>], (instregex
    "^(S|U)CVTF_ZPmZ_(Dto(D|S)(_UNDEF)?|StoD(_UNDEF)?)$")>;

// Convert to ﬂoating point, 32b to single or half
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V_2rc>], (instregex
    "^(S|U)CVTF_ZPmZ_Sto(H|S)(_UNDEF)?$")>;

// Convert to ﬂoating point, 16b to half
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_6c_1V_4rc>], (instregex
    "^(S|U)CVTF_ZPmZ_HtoH(_UNDEF)?$")>;

// Copy, scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEPERMS, C1ProWrite_5c_1M0_1V>], (instregex
    "^CPY_ZPmR_(B|D|H|S)$")>;

// Copy, scalar SIMD&FP or imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEPERMF_1CMEPERMS, C1ProWrite_2c_1V>], (instregex
    "^CPY_ZP(m(I|V)_(B|D|H|S)|zI_(B|D|H|S))$")>;

// Divides, 32 bit
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_8c_1V0_8rc>], (instregex
    "^(S|U)DIV(R_ZPmZ_S|_ZP(ZZ_S_UNDEF|mZ_S))$")>;

// Divides, 64 bit
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_11c_1CMEMC_11rc, C1ProWrite_16c_1V0_16rc>], (instregex
    "^(S|U)DIV(R_ZPmZ_D|_ZP(ZZ_D_UNDEF|mZ_D))$")>;

// Dot product, 8 bit and 16 bit vector and indexed forms
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXMUL_2rc, C1ProWrite_3c_1V_Fwd38>, C1ProReadAdvance_9], (instregex
    "^(S|U)DOT_ZZZ(I_Hto(D|S)|_Hto(D|S))$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V_Fwd38>, C1ProReadAdvance_9], (instregex
    "^(S|U)DOT_ZZZ(I_BtoS|_BtoS)$")>;

// Dot product, 8 bit, using signed and unsigned integers
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_3c_1V_Fwd39>, C1ProReadAdvance_10], (instrs
    SUDOT_ZZZI, USDOT_ZZZ, USDOT_ZZZI)>;

// Duplicate, immediate and indexed form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^DUP_ZI_(B|D|H|S)$")>;

// Duplicate, scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T3, C1ProWrite_3c_1M0>], (instregex
    "^DUP_ZR_(B|D|H|S)$")>;

// Extend, sign or zero
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^[SU]XT(B_ZPmZ_(D|H|S)(_UNDEF)?|H_ZPmZ_(D|S)(_UNDEF)?)$",
    "^[SU]XTW_ZPmZ_D(_UNDEF)?$")>;

// Extract
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    EXT_ZZI, EXT_ZZI_B)>;

// Extract narrow saturating
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V1>], (instregex
    "^SQXT(N|UN)(B|T)_ZZ_(B|H|S)$",
    "^UQXTN(B|T)_ZZ_(B|H|S)$")>;

// Extract/insert operation SIMD and FP scalar form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instregex
    "^INSR_ZV_(B|D|H|S)$",
    "^LAST(A|B)_VPZ_(B|D|H|S)$")>;

// Extract/insert operation scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMF, C1ProWrite_5c_1V>], (instregex
    "^LAST(A|B)_RPZ_(B|D|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T1, C1ProWrite_5c_1V>], (instregex
    "^INSR_ZR_(B|D|H|S)$")>;

// Histogram operations
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^HIST(CNT_ZPzZZ_(D|S)|SEG_ZZZ)$")>;

// Horizontal operations, B, H, S form, immediate operands only
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^INDEX_II_(B|H|S)$")>;

// Horizontal operations, B, H, S form, scalar, immediate operands)/ scalar
// operands only / immediate, scalar operands
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_1CMEPERMF, C1ProWrite_5c_1M0_1V>], (instregex
    "^INDEX_(IR|RI)_(B|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_2d2d3rc, C1ProWrite_5c_1M0_1V>], (instregex
    "^INDEX_RR_(B|H|S)$")>;

// Horizontal operations, D form, immediate operands only
def : InstRW<[C1ProWrite_2c_1V], (instrs INDEX_II_D)>;

// Horizontal operations, D form, scalar, immediate operands)/ scalar operands
// only / immediate, scalar operands
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU_1CMEPERMF, C1ProWrite_5c_1M0_1V>], (instrs
    INDEX_IR_D, INDEX_RI_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVX0ALU_1CMEPERMS_1CMEVXALU_2d2d3rc, C1ProWrite_5c_1M0_1V>], (instrs
    INDEX_RR_D)>;

// Logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^(AND|EOR|ORR)_Z(I(_PSEUDO)?|P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$",
    "^BIC_Z(P(ZZ_(B|D|H|S)_ZERO|mZ_(B|D|H|S))|ZZ)$",
    "^(EORBT|EORTB)_ZZZ_(B|D|H|S)$",
    "^NOT_ZPmZ_(B|D|H|S)(_UNDEF)?$")>;

// Max/min, basic and pairwise
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^[SU](MAX|MIN)P?_ZPmZ_(B|D|H|S)$",
    "^[SU](MAX|MIN)_Z(I_(B|D|H|S)(_PSEUDO)?|PZZ_(B|D|H|S)_UNDEF)$")>;

// Matching operations
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^(MATCH|NMATCH)_PPzZZ_(B|H)$")>;

// Matrix multiply- accumulate
def : InstRW<[C1ProWrite_3c_1V_Fwd40, C1ProReadAdvance_11], (instrs SMMLA_ZZZ,
    UMMLA_ZZZ, USMMLA_ZZZ)>;

// Move preﬁx
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^MOVPRFX_Z(P(m|z)Z_(B|D|H|S)|Z)$")>;

// Multiply, B, H, S, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^MUL_Z(I_(B|D|H|S)(_PSEUDO)?|P(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S)))$",
    "^MUL_ZZZ(I_(D|H|S)|_(B|D|H|S))$",
    "^(S|U)MULH_Z(P(ZZ_(B|D|H|S)_UNDEF|mZ_(B|D|H|S))|ZZ_(B|D|H|S))$")>;

// Multiply long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^(S|U)MULL(B|T)_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply accumulate, B, H, S element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd41_42>, ReadDefault, C1ProReadAdvance_18], (instregex
    "^ML(A|S)_ZP(ZZZ_(B|H|S)_UNDEF|mZZ_(B|H|S))$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd41_42>, C1ProReadAdvance_18], (instregex
    "^ML(A|S)_ZZZI_(H|S)$")>;

// Multiply accumulate, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd43_44_45>, ReadDefault, ReadDefault, ReadDefault, C1ProReadAdvance_19], (instrs
    MAD_ZPmZZ_D, MSB_ZPmZZ_D)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd43_44_45>, ReadDefault, C1ProReadAdvance_19], (instregex
    "^ML(A|S)_ZP(ZZZ_D_UNDEF|mZZ_D)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd43_44_45>, C1ProReadAdvance_19], (instrs
    MLA_ZZZI_D, MLS_ZZZI_D)>;

// Multiply accumulate long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd46>, C1ProReadAdvance_20], (instregex
    "^(S|U)ML(A|S)L(B|T)_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply accumulate saturating doubling long regular
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd47>, C1ProReadAdvance_21], (instregex
    "^SQDML[AS]LB(T_ZZZ_(D|H|S)|_ZZZ(I_(D|S)|_(D|H|S)))$",
    "^SQDML[AS]LT_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply saturating doubling high, B, H, S, D element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^SQDMULH_ZZZ(I_(D|H|S)|_(B|D|H|S))$")>;

// Multiply saturating doubling long
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^SQDMULL(B|T)_ZZZ(I_(D|S)|_(D|H|S))$")>;

// Multiply saturating rounding doubling regular/complex accumulate, B, H, S, D
// element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0_Fwd48>, C1ProReadAdvance_22], (instregex
    "^SQRDCMLAH_ZZZ(I_(H|S)|_(B|D|H|S))$",
    "^SQRDML(A|S)H_ZZZ(I_(D|H|S)|_(B|D|H|S))$")>;

// Multiply saturating rounding doubling regular/complex, B, H, S, D element
// size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXMUL, C1ProWrite_4c_1V0>], (instregex
    "^SQRDMULH_ZZZ(I_(D|H|S)|_(B|D|H|S))$")>;

// Multiply/multiply long, (8x8) polynomial
def : InstRW<[C1ProWrite_2c_1V0], (instregex
    "^PMUL(L(B|T)_ZZZ_H|_ZZZ_B)$")>;

// Predicate counting vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_2c_1V>], (instregex
    "^CNT_ZPmZ_(B|D|H|S)(_UNDEF)?$",
    "^(DEC|INC)(D|H|W)_ZPiI$",
    "^(S|U)Q(DEC|INC)(D|H|W)_ZPiI$")>;

// Reduction, arithmetic, B form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_8c_1V_1V1_2rc>], (instregex
    "^[SU](ADDV|MAXV|MINV)_VPZ_B$")>;

// Reduction, arithmetic, H form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_7c_1V_1V1>], (instregex
    "^[SU](ADDV|MAXV|MINV)_VPZ_H$")>;

// Reduction, arithmetic, S form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_5c_1V>], (instregex
    "^[SU](ADDV|MAXV|MINV)_VPZ_S$")>;

// Reduction, arithmetic, D form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_4c_1V>], (instregex
    "^(SMAXV|SMINV|UADDV|UMAXV|UMINV)_VPZ_D$")>;

// Reduction, logical
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_12c_1CMEVXALU_1CMEPERMF_3d1rc, C1ProWrite_5c_1V_1V1>], (instregex
    "^(ANDV|EORV|ORV)_VPZ_(B|D|H|S)$")>;

// Reverse, vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^REV(B_ZPmZ_(D|H|S)|H_ZPmZ_(D|S)|W_ZPmZ_D|_ZZ_(B|D|H|S))$")>;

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
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^TBL_ZZZ_(B|D|H|S)$")>;

// Table lookup extension
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMF_T1, C1ProWrite_2c_1V>], (instregex
    "^TBX_ZZZ_(B|D|H|S)$")>;

// Transpose, vector form
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^TRN(1|2)_ZZZ_(B|D|H|S)$")>;

// Unpack and extend
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^(S|U)UNPK(HI|LO)_ZZ_(D|H|S)$")>;

// Zip/unzip
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instregex
    "^(UZP|ZIP)(1|2)_ZZZ_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 2.28 SVE Load instructions when not in Streaming SVE mode / 2-27 SVE Load
// instructions when not in Streaming SVE mode

// Load vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instrs
    LDR_ZXI)>;

// Load predicate
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_5c_1L_1M>], (instrs
    LDR_PXI)>;

// Contiguous load, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instregex
    "^LD1(B|D|H|W)_2Z_IMM$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instregex
    "^LD1(B|D|H|W)_4Z_IMM$")>;

// Contiguous load, scalar + imm
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^(LD1B|LD1D|LD1H|LD1W)_IMM$",
    "^LD1S?(B_(D|H|S)_IMM|H_(D|S)_IMM|W_D_IMM)$")>;

// Contiguous load, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instregex
    "^(LD1B|LD1SB)_H$",
    "^LD1((B|H)(_(2Z|(D|S)))?|D(_2Z)?|S((B|H)_(D|S)|W_D)|W(_(2Z|D))?)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instregex
    "^LD1(B|D|H|W)_4Z$")>;

// Contiguous load broadcast, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1L01_1L_2d1rc, C1ProWrite_6c_1L>], (instregex
    "^(LD1RB|LD1RD|LD1RH|LD1RSW|LD1RW)_IMM$",
    "^LD1R(Q_(B|D|H|W)_IMM|W_D_IMM|S?(B_(D|H|S)_IMM|H_(D|S)_IMM))$")>;

// Contiguous load broadcast, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LD1RQ_(B|D|H|W)$")>;

// Non temporal load, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instregex
    "^LDNT1(B|D|H|W)_2Z_IMM$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instregex
    "^LDNT1(B|D|H|W)_4Z_IMM$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1L01_1L_2d1rc, C1ProWrite_6c_1L>], (instregex
    "^LDNT1(B|D|H|W)_ZRI$")>;

// Non temporal load, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_6c_1L>], (instregex
    "^LDNT1(B|D|H|W)_2Z$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_6c_1L>], (instregex
    "^LDNT1(B|D|H|W)_4Z$")>;

// Non temporal load, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDNT1(B|D|H|W)_ZRR$")>;

// Non temporal gather load, vector + scalar 32-bit element size
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^LDNT1(B|H|W|SB)_ZZR_S$")>;

// Non temporal gather load, vector + scalar 64-bit element size
def : InstRW<[C1ProWrite_6c_1L_4rc], (instregex
    "^LDNT1(D_ZZR_D|S?(B|H|W)_ZZR_D)$")>;

// Contiguous ﬁrst faulting load, scalar + scalar
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^LDFF1(B(_(D|H|S))?|D|H(_(D|S))?|S(B_(D|H|S)|H_(D|S)|W_D))$",
    "^LDFF1W(_D)?$")>;

// Contiguous non faulting load, scalar + imm
def : InstRW<[C1ProWrite_6c_1L], (instregex
    "^(LDNF1B|LDNF1D|LDNF1H|LDNF1W)_IMM$",
    "^LDNF1S?(B_(D|H|S)_IMM|H_(D|S)_IMM|W_D_IMM)$")>;

// Contiguous Load two structures to two vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD, C1ProWrite_8c_1V_1L>], (instregex
    "^LD2(B|D|H|W)_IMM$")>;

// Contiguous Load two structures to two vectors, scalar + scalar
def : InstRW<[C1ProWrite_8c_1V_1L], (instregex
    "^LD2(B|D|H|W)$")>;

// Contiguous Load three structures to three vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_8c_1V_1L_3d4rc>], (instrs
    LD3D_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_10c_1V_1L_6d9rc>], (instregex
    "^LD3(B|H|W)_IMM$")>;

// Contiguous Load three structures to three vectors, scalar + scalar
def : InstRW<[C1ProWrite_9c_1V_1L_1I_3d4d6rc], (instrs LD3D)>;
def : InstRW<[C1ProWrite_11c_1V_1L_1I_6d9d12rc], (instrs LD3B, LD3H, LD3W)>;

// Contiguous Load four structures to four vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_8c_1V_1L_4d6rc>], (instrs
    LD4D_IMM)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMELD_2rc, C1ProWrite_12c_1V_1L_5d7rc>], (instregex
    "^LD4(B|H|W)_IMM$")>;

// Contiguous Load four structures to four vectors, scalar + scalar
def : InstRW<[C1ProWrite_9c_1L_1V_1I_6d4d8rc], (instrs LD4D)>;
def : InstRW<[C1ProWrite_13c_1L_1V_1I_7d5d10rc], (instrs LD4B, LD4H, LD4W)>;

// Gather load, vector + imm, 32-bit element size
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^GLD(FF)?1(W_IMM|S?(B|H)_S_IMM)$")>;

// Gather load, vector + imm, 64-bit element size
def : InstRW<[C1ProWrite_6c_1L_4rc], (instregex
    "^GLD(FF)?1(D_IMM|S?(B|H|W)_D_IMM)$")>;

// Gather load, 32-bit scaled, unscaled oﬀset
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^GLD(FF)?1((H|SH)_S_(S|U)XTW(_SCALED)?|W_(S|U)XTW(_SCALED)?)$")>;

// Gather load, 32-bit unpacked unscaled oﬀset, 64 bit scaled, unscaled oﬀset
def : InstRW<[C1ProWrite_6c_1L_4rc], (instregex
    "^GLD(FF)?1(D_(S|U)XTW|S?(B|H|W)_D_(S|U)XTW)$")>;

// Gather load, 32-bit unscaled oﬀset
def : InstRW<[C1ProWrite_7c_1L_4rc], (instregex
    "^GLD(FF)?1(B|SB)_S_(S|U)XTW$")>;

// -----------------------------------------------------------------------------
// 2.29 SVE Store instructions when not in Streaming SVE mode / 2-28 SVE Store
// instructions when not in Streaming SVE mode

// Store from predicate reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_1c_1L01_1CME, C1ProWrite_1c_1L01>], (instrs
    STR_PXI)>;

// Store from vector reg
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STR_ZXI)>;

// Contiguous store, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instregex
    "^(ST1B|ST1D|ST1H|ST1W)_(2Z_IMM|IMM)$",
    "^ST1(B_(D|H|S)_IMM|H_(D|S)_IMM|W_D_IMM)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instregex
    "^ST1(B|D|H|W)_4Z_IMM$")>;

// Contiguous store, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1I_1V>], (instrs
    ST1H_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1I_1V>], (instrs
    ST1H_4Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instregex
    "^ST1(B|D|W)_2Z$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instregex
    "^ST1(B|D|W)_4Z$")>;

// Contiguous store, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1I_1V], (instrs ST1H, ST1H_D, ST1H_S)>;
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST1(B(_(D|H|S))?|D|W(_D)?)$")>;

// Contiguous store two structures from two vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instregex
    "^ST2(B|D|H|W)_IMM$")>;

// Contiguous store two structures from two vectors, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^ST2(B|D|H|W)$")>;

// Contiguous store three structures from three vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_4c_1L01_1V_3rc>], (instregex
    "^ST3(B|H|W)_IMM$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_3c_1L01_1V_3rc>], (instrs
    ST3D_IMM)>;

// Contiguous store three structures from three vectors, scalar + scalar
def : InstRW<[C1ProWrite_4c_1L01_1I_1V_3d6d3rc], (instrs ST3B, ST3H, ST3W)>;
def : InstRW<[C1ProWrite_3c_1L01_1I_1V_3d6d3rc], (instrs ST3D)>;

// Contiguous store four structures from four vectors, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_6c_1L01_1V_3rc>], (instregex
    "^ST4(B|H|W)_IMM$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_3c_1L01_1V_4rc>], (instrs
    ST4D_IMM)>;

// Contiguous store four structures from four vectors, scalar + scalar
def : InstRW<[C1ProWrite_3c_1L01_1I_1V_4d8d4rc], (instrs ST4D)>;
def : InstRW<[C1ProWrite_6c_1L01_1I_1V_3d6d3rc], (instrs ST4B, ST4H, ST4W)>;

// Non temporal store, scalar + imm
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instregex
    "^STNT1((B|H)_(2Z_IMM|ZRI)|(D|W)_2Z_IMM)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instregex
    "^STNT1(B|D|H|W)_4Z_IMM$")>;

// Non temporal store, scalar + scalar
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_2Z, STNT1D_2Z)>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST_2rc, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1B_4Z, STNT1D_4Z)>;

// Non temporal store, scalar + scalar
def : InstRW<[C1ProWrite_2c_1L01_1V], (instrs STNT1B_ZRR)>;

// Scatter non temporal store, vector + scalar 32-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^STNT1((B|H)_ZZR_S|W_Z(RR|ZR_S))$")>;

// Scatter non temporal store, vector + scalar 32-bit element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V_2rc>], (instrs
    STNT1W_ZRI)>;

// Scatter non temporal store, vector + scalar 64-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^STNT1((B|H|W)_ZZR_D|D_Z(RR|ZR_D))$")>;

// Scatter non temporal store, vector + scalar 64-bit element size
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEST, C1ProWrite_2c_1L01_1V>], (instrs
    STNT1D_ZRI)>;

// Scatter store vector + imm 32-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^SST1((B|H)_S_IMM|W_IMM)$")>;

// Scatter store vector + imm 64-bit element size
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^SST1((B|H|W)_D_IMM|D_IMM)$")>;

// Scatter store, 32-bit scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^SST1(H_S_(S|U)XTW_SCALED|W_(S|U)XTW_SCALED)$")>;

// Scatter store, 32-bit unpacked unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^SST1((B|H|W)_D_(S|U)XTW|D_(S|U)XTW)$")>;

// Scatter store, 32-bit unpacked scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^SST1(D_(S|U)XTW_SCALED|(H|W)_D_(S|U)XTW_SCALED)$")>;

// Scatter store, 32-bit unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V_2rc], (instregex
    "^SST1((B|H)_S_(S|U)XTW|W_(S|U)XTW)$")>;

// Scatter store, 64-bit scaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^SST1(D_SCALED|(H|W)_D_SCALED)$")>;

// Scatter store, 64-bit unscaled oﬀset
def : InstRW<[C1ProWrite_2c_1L01_1V], (instregex
    "^SST1((B|H|W)_D|D)$")>;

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
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^AES((D|E)_ZZZ_B|(IMC|MC)_ZZ_B)$")>;

// Crypto SHA3 ops
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^BCAX_ZZZZ$",
    "^EOR3_ZZZZ$",
    "^RAX1_ZZZ_D$",
    "^XAR_ZZZI_(B|D|H|S)$")>;

// Crypto SM4 ops
def : InstRW<[C1ProWrite_4c_1V0], (instrs SM4EKEY_ZZZ_S, SM4E_ZZZ_S)>;

// -----------------------------------------------------------------------------
// 2.32 SVE instructions added by SME and available when not in Streaming SVE
// mode / 2-31 SME instructions available when not in Streaming SVE mode

// BFloat16 ﬂoating-point multiply-subtract long from single-precision vector
// and indexed forms
def : InstRW<[C1ProWrite_4c_1V], (instregex
    "^BFMLSL(B|T)_ZZZ(I_S|_S)$")>;

// Floating-point clamp to minimum/maximum number
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_5c_1CMEVXALU_2rc, C1ProWrite_2c_1V>], (instregex
    "^FCLAMP_VG2_2Z2Z_(D|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_7c_1CMEVXALU_4rc, C1ProWrite_2c_1V>], (instregex
    "^FCLAMP_VG4_4Z4Z_(D|H|S)$")>;

// Floating-point clamp to minimum/maximum number
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^FCLAMP_ZZZ_(D|H|S)$")>;

// Half-precision ﬂoating-point indexed or vector forms dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEVXALU, C1ProWrite_4c_1V>], (instrs
    FDOT_ZZZI_S, FDOT_ZZZ_S)>;

// Predicate select between predicate register or all-false
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^PSEL_PPPRI_(B|D|H|S)$")>;

// Reverse 64-bit doublewords in elements
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_4c_1CMEPERMS_T2, C1ProWrite_2c_1V>], (instrs
    REVD_ZPmZ)>;

// Range Prefetch Memory
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEPF_2rc, C1ProWrite_4c_1L>], (instrs
    RPRFM)>;

// Signed or unsigned clamp to minimum/maximum vector
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_5c_1CMEVXALU_2rc, C1ProWrite_2c_1V>], (instregex
    "^(S|U)CLAMP_VG2_2Z2Z_(B|D|H|S)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_7c_1CMEVXALU_4rc, C1ProWrite_2c_1V>], (instregex
    "^(S|U)CLAMP_VG4_4Z4Z_(B|D|H|S)$")>;

// Signed or unsigned clamp to minimum/maximum vector
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^(S|U)CLAMP_ZZZ_(B|D|H|S)$")>;

// Signed or unsigned integer indexed or vector forms dot product
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEMML0, C1ProWrite_3c_1V>], (instregex
    "^(S|U)DOT_VG2_M2ZZ(I_(B|H)ToS(_PSEUDO)?|_(B|H)toS(_PSEUDO)?)$")>;
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_2c_1CMEMML0_2rc, C1ProWrite_3c_1V>], (instregex
    "^(SDOT|UDOT)_VG4_M4ZZ_(B|H)toS(_PSEUDO)?$",
    "^SDOT_VG4_M4ZZI_(B|H)ToS(_PSEUDO)?$",
    "^UDOT_VG4_M4ZZI_(BtoS(_PSEUDO)?|HToS(_PSEUDO)?)$")>;

// Signed or unsigned integer indexed or vector forms dot product
def : InstRW<[C1ProWrite_3c_1V], (instregex
    "^(SDOT|UDOT)_VG(2_M2Z2Z_(B|H)toS(_PSEUDO)?|4_M4Z4Z_(B|H)toS(_PSEUDO)?)$")>;

// Signed or unsigned saturating (unsigned) extract narrow and interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS, C1ProWrite_2c_1V>], (instregex
    "^(SQCVTN|SQCVTUN|UQCVTN)_Z4Z_(DtoH|StoB)$")>;

// Signed or unsigned saturating (unsigned) extract narrow and interleave
def : InstRW<[C1ProWrite_2c_1V], (instregex
    "^(SQCVTN|SQCVTUN|UQCVTN)_Z2Z_StoH$")>;

// Signed saturating rounding shift right (unsigned) narrow by immediate and
// interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS, C1ProWrite_6c_1V1>], (instregex
    "^SQRSHR(N|UN)_VG4_Z4ZI_(B|H)$")>;

// Signed saturating rounding shift right (unsigned) narrow by immediate and
// interleave
def : InstRW<[C1ProWrite_6c_1V1], (instregex
    "^SQRSHR(N|UN)_Z2ZI_StoH$")>;

// Unsigned saturating rounding shift right narrow by immediate and interleave
def : InstRW<[C1ProStreamingSchedWrite<C1ProWrite_8c_1CMEVXALU_1CMEPERMS, C1ProWrite_4c_1V1>], (instregex
    "^UQRSHRN_VG4_Z4ZI_(B|H)$")>;

// Unsigned saturating rounding shift right narrow by immediate and interleave
def : InstRW<[C1ProWrite_4c_1V1], (instrs UQRSHRN_Z2ZI_StoH)>;

// Loop control, based on GPR generating predicate pair
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^WHILE(GE|GT|HI|HS|LE|LO|LS|LT)_2PXX_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 2.33 SVE instructions added by SME but not sent to CME when in Streaming SVE
// mode / 2-32 SME instructions not sent to CME when in Streaming SVE mode

// Add/Read multiple of Streaming SVE predicate/vector register size to scalar
// register
def : InstRW<[C1ProWrite_1c_1I], (instrs ADDSPL_XXI, ADDSVL_XXI, RDSVLI_XI)>;

// Predicate counting scalar to count from predicate-as-counter
def : InstRW<[C1ProWrite_2c_1M], (instregex
    "^CNTP_XCI_(B|D|H|S)$")>;

// Set pair of predicates from predicate-as- counter
def : InstRW<[C1ProWrite_4c_1M], (instregex
    "^PEXT_2PCI_(B|D|H|S)$")>;

// Predicate as counter set
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^PTRUE_C_(B|D|H|S)$")>;

// Loop control, based on GPR generating predicate as counter
def : InstRW<[C1ProWrite_1c_1M], (instregex
    "^WHILE(GE|GT|HI|HS|LE|LO|LS|LT)_CXX_(B|D|H|S)$")>;

// -----------------------------------------------------------------------------
// 3.11 SME Integer instructions / 3-10 SME Integer instructions.

// Add multi-vector to ZA array vector accumulators, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^ADD_VG2_M2Z_S(_PSEUDO)?$")>;

// Add multi-vector to ZA array vector accumulators, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^ADD_VG4_M4Z_S(_PSEUDO)?$")>;

// Add replicated single vector to multi-vector with ZA array vector results,
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^ADD_VG2_M2ZZ_S(_PSEUDO)?$")>;

// Add replicated single vector to multi-vector with ZA array vector results,
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^ADD_VG4_M4ZZ_S(_PSEUDO)?$")>;

// Add multi-vector to multi-vector with ZA array vector results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^ADD_VG2_M2Z2Z_S(_PSEUDO)?$")>;

// Add multi-vector to multi-vector with ZA array vector results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^ADD_VG4_M4Z4Z_S(_PSEUDO)?$")>;

// Add replicated single vector to multi-vector with multi-vector result, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instregex
    "^ADD_VG2_2ZZ_(B|D|H|S)$")>;

// Add replicated single vector to multi-vector with multi-vector result, 4-reg.
def : InstRW<[C1ProWrite_6c_1CMEVXALU_4rc], (instregex
    "^ADD_VG4_4ZZ_(B|D|H|S)$")>;

// Add horizontally vector elements to ZA tile.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^ADDHA_MPPZ_S(_PSEUDO_S)?$")>;

// Add vertically vector elements to ZA tile.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^ADDVA_MPPZ_S(_PSEUDO_S)?$")>;

// Bitwise exclusive population count outer product and accumulate/sub.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^BMOP(A|S)_MPPZZ_S(_PSEUDO)?$")>;

// Multi-vector integer convert to floating-point, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF], (instregex
    "^(S|U)CVTF_2Z2Z_StoS$")>;

// Multi-vector integer convert to floating-point, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVX0ALU_1CMEPERMF_2rc], (instregex
    "^(S|U)CVTF_4Z4Z_StoS$")>;

// Multi-vector integer dot-product by indexed elements, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(SUDOT|USDOT)_VG2_M2ZZI_BToS(_PSEUDO)?$")>;

// Multi-vector integer dot-product by indexed elements, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUDOT|USDOT)_VG4_M4ZZI_BToS(_PSEUDO)?$")>;

// Multi-vector integer dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(SUDOT|USDOT)_VG2_M2ZZ_BToS(_PSEUDO)?$")>;

// Multi-vector integer dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUDOT|USDOT)_VG4_M4ZZ_BToS(_PSEUDO)?$")>;

// Multi-vector unsigned by signed integer dot-product, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^USDOT_VG2_M2Z2Z_BToS(_PSEUDO)?$")>;

// Multi-vector unsigned by signed integer dot-product, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^USDOT_VG4_M4Z4Z_BToS(_PSEUDO)?$")>;

// Multi-vector maximum by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^[SU](MAX|MIN)_VG2_2ZZ_(B|D|H|S)$")>;

// Multi-vector maximum by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^[SU](MAX|MIN)_VG4_4ZZ_(B|D|H|S)$")>;

// Multi-vector maximum, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^[SU](MAX|MIN)_VG2_2Z2Z_(B|D|H|S)$")>;

// Multi-vector maximum, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^[SU](MAX|MIN)_VG4_4Z4Z_(B|D|H|S)$")>;

// Multi-vector integer multiply-add long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLAL_MZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLAL_MZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLAL_VG2_M2ZZI_S(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLAL_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLAL_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLAL_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLAL_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLAL_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// Multi-vector unsigned by signed integer multiply-add long-long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^USMLALL_MZZ(I_BtoS(_PSEUDO)?|_BtoS(_PSEUDO)?)$")>;

// Multi-vector integer multiply-add long-long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^[SU]MLALL_MZZI_BtoS(_PSEUDO)?$",
    "^[SU]MLALL_VG(2_M2ZZI_BtoS(_PSEUDO)?|4_M4ZZI_BtoS(_PSEUDO)?)$")>;

// Multi-vector integer multiply-add long-long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(SUMLALL|USMLALL)_VG2_M2ZZI_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long-long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUMLALL|USMLALL)_VG4_M4ZZI_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long-long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(SUMLALL|USMLALL)_VG2_M2ZZ_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-add long-long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUMLALL|USMLALL)_VG4_M4ZZ_BtoS(_PSEUDO)?$")>;

// Multi-vector unsigned by signed integer multiply-add long-long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^USMLALL_VG2_M2Z2Z_BtoS(_PSEUDO)?$")>;

// Multi-vector unsigned by signed integer multiply-add long-long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^USMLALL_VG4_M4Z4Z_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSL_MZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSL_MZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSL_VG2_M2ZZI_S(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSL_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSL_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSL_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSL_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSL_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSLL_MZZ_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long by indexed element.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSLL_MZZI_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSLL_VG2_M2ZZI_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSLL_VG4_M4ZZI_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long by vector, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSLL_VG2_M2ZZ_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long by vector, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSLL_VG4_M4ZZ_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)MLSLL_VG2_M2Z2Z_BtoS(_PSEUDO)?$")>;

// Multi-vector integer multiply-subtract long-long, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MLSLL_VG4_M4Z4Z_BtoS(_PSEUDO)?$")>;

// Integer sum of outer products and accumulate, 2-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MOPA_MPPZZ_HtoS(_PSEUDO)?$")>;

// Integer sum of outer products and accumulate, 4-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MOPA_MPPZZ_S(_PSEUDO)?$")>;

// Integer sum of outer products and subtract, 2-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MOPS_MPPZZ_HtoS(_PSEUDO)?$")>;

// Integer sum of outer products and subtract, 4-way.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(S|U)MOPS_MPPZZ_S(_PSEUDO)?$")>;

// Multi-vector saturating extract narrow, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instregex
    "^(S|U)QCVT_Z2Z_StoH$")>;

// Multi-vector saturating extract narrow, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instregex
    "^(S|U)QCVT_Z4Z_(DtoH|StoB)$")>;

// Multi-vector signed saturating unsigned extract narrow, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instrs SQCVTU_Z2Z_StoH)>;

// Multi-vector signed saturating unsigned extract narrow, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instregex
    "^SQCVTU_Z4Z_(DtoH|StoB)$")>;

// Multi-vector signed saturating doubling multiply high by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instregex
    "^SQDMULH_VG2_2ZZ_(B|D|H|S)$")>;

// Multi-vector signed saturating doubling multiply high by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^SQDMULH_VG4_4ZZ_(B|D|H|S)$")>;

// Multi-vector signed saturating doubling multiply high, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^SQDMULH_VG2_2Z2Z_(B|D|H|S)$")>;

// Multi-vector signed saturating doubling multiply high, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^SQDMULH_VG4_4Z4Z_(B|D|H|S)$")>;

// Multi-vector saturating rounding shift right narrow by immediate, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^(S|U)QRSHR_VG2_Z2ZI_H$")>;

// Multi-vector saturating rounding shift right narrow by immediate, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instregex
    "^(S|U)QRSHR_VG4_Z4ZI_(B|H)$")>;

// Multi-vector signed saturating rounding shift right unsigned narrow by
// immediate, 2-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instrs SQRSHRU_VG2_Z2ZI_H)>;

// Multi-vector signed saturating rounding shift right unsigned narrow by
// immediate, 4-reg.
def : InstRW<[C1ProWrite_8c_1CMEVXALU_1CMEPERMS], (instregex
    "^SQRSHRU_VG4_Z4ZI_(B|H)$")>;

// Multi-vector signed rounding shift left by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instregex
    "^(S|U)RSHL_VG2_2ZZ_(B|D|H|S)$")>;

// Multi-vector signed rounding shift left by vector, 4-reg.
def : InstRW<[C1ProWrite_6c_1CMEVXALU_4rc], (instregex
    "^(S|U)RSHL_VG4_4ZZ_(B|D|H|S)$")>;

// Multi-vector rounding shift left, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^(S|U)RSHL_VG2_2Z2Z_(B|D|H|S)$")>;

// Multi-vector rounding shift left, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^(S|U)RSHL_VG4_4Z4Z_(B|D|H|S)$")>;

// Subtract multi-vector from ZA array vecor accumulators, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^SUB_VG2_M2Z_S(_PSEUDO)?$")>;

// Subtract multi-vector from ZA array vecor accumulators, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^SUB_VG4_M4Z_S(_PSEUDO)?$")>;

// Subtract replicated single vector from multi-vector with ZA array vector
// results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^SUB_VG2_M2ZZ_S(_PSEUDO)?$")>;

// Subtract replicated single vector from multi-vector with ZA array vector
// results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^SUB_VG4_M4ZZ_S(_PSEUDO)?$")>;

// Subtract multi-vector from multi-vector with ZA array vector results, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^SUB_VG2_M2Z2Z_S(_PSEUDO)?$")>;

// Subtract multi-vector from multi-vector with ZA array vector results, 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^SUB_VG4_M4Z4Z_S(_PSEUDO)?$")>;

// Sum of outer products and accumulate.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUMOPA|USMOPA)_MPPZZ_S(_PSEUDO)?$")>;

// Sum of outer products and subtract.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^(SUMOPS|USMOPS)_MPPZZ_S(_PSEUDO)?$")>;

// Unpack and sign-extend multi-vector elements, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instregex
    "^(S|U)UNPK_VG2_2ZZ_(D|H|S)$")>;

// Unpack and sign-extend multi-vector elements, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instregex
    "^(S|U)UNPK_VG4_4Z2Z_(D|H|S)$")>;

// Multi-vector integer vertical dot-product by indexed element.
def : InstRW<[C1ProWrite_4c_1CMEMML0_3rc], (instregex
    "^(SUVDOT|USVDOT)_VG4_M4ZZI_BToS(_PSEUDO)?$")>;

// Multi-vector integer vertical dot-product by indexed element, 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEMML0], (instregex
    "^(S|U)VDOT_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector integer vertical dot-product by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_4rc], (instregex
    "^(S|U)VDOT_VG4_M4ZZI_BtoS(_PSEUDO)?$")>;

// -----------------------------------------------------------------------------
// 3.12 SME Misc instructions / 3-11 SME Misc instructions.

// Multi-vector conditionally select elements from two vectors, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instregex
    "^SEL_VG2_2ZC2Z2Z_(B|D|H|S)$")>;

// Multi-vector conditionally select elements from two vectors, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEPERMS], (instregex
    "^SEL_VG4_4ZC4Z4Z_(B|D|H|S)$")>;

// Concatenate elements from two vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instregex
    "^UZP_VG2_2ZZZ_(B|D|H|Q|S)$")>;

// Concatenate elements from four vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instregex
    "^UZP_VG4_4Z4Z_(B|D|H|Q|S)$")>;

// Zero ZT0.
def : InstRW<[C1ProWrite_1c_1CMERNMRET], (instrs ZERO_T)>;

// Interleave elements from two vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T2], (instregex
    "^ZIP_VG2_2ZZZ_(B|D|H|Q|S)$")>;

// Interleave elements from four vectors.
def : InstRW<[C1ProWrite_4c_1CMEPERMS_T1], (instregex
    "^ZIP_VG4_4Z4Z_(B|D|H|Q|S)$")>;

// -----------------------------------------------------------------------------
// 3.13 SME MOV instructions / 3-12 SME MOV instructions.

// Move two ZA single-vector groups to two vector registers.
def : InstRW<[C1ProWrite_9c_1CMEMML1_5rc], (instregex
    "^MOVA_2ZMXI_(H|V)_(B|D|H|S)$")>;

// Move four ZA single-vector groups to four vector registers.
def : InstRW<[C1ProWrite_13c_1CMEMML1_1CMEPERM_5d10rc], (instregex
    "^MOVA_4ZMXI_(H|V)_(B|D|H|S)$")>;

// Move one or two ZA tile slices to one or two vector registers.
def : InstRW<[C1ProWrite_9c_1CMEMML1], (instregex
    "^EXTRACT_ZPMXI_(H|V)_(B|D|H|Q|S)$",
    "^MOVA_VG2_2ZMXI$")>;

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
def : InstRW<[C1ProWrite_5c_1CMEMML0], (instregex
    "^MOVA_VG2_MXI2Z(_PSEUDO)?$")>;

// Move four vector registers to four ZA tile slices.
def : InstRW<[C1ProWrite_2c_1CMEMML0_2rc], (instregex
    "^MOVA_VG4_MXI4Z(_PSEUDO)?$")>;

// Move 8 bytes from general-purpose register to ZT0.
def : InstRW<[C1ProWrite_4c_1CMEPERMF_T1], (instrs MOVT_TIX)>;

// Move 8 bytes from ZT0 to general-purpose register.
def : InstRW<[C1ProWrite_8c_1CMEPERMF_1CMEVX0ALU], (instrs MOVT_XTI)>;

// -----------------------------------------------------------------------------
// 3.14 SME LOOKUP instructions / 3-13 SME LOOKUP instructions.

// Lookup table read with 2-bit/4-bit indexes.
def : InstRW<[C1ProWrite_4c_1CMEPERMF_T1], (instregex
    "^LUTI(2|4)_ZTZI_(B|H|S)$")>;

// Lookup table read with 2-bit/4-bit indexes, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEPERMF_2rc], (instregex
    "^LUTI(2|4)_2ZTZI_(B|H|S)$")>;

// Lookup table read with 2-bit/4-bit indexes, 4-reg.
def : InstRW<[C1ProWrite_7c_1CMEPERMF_4rc], (instregex
    "^LUTI(2_4ZTZI_(B|H|S)|4_4ZTZI_(H|S))$")>;

// -----------------------------------------------------------------------------
// 3.15 SME FP instructions / 3-14 SME FP instructions.

// Floating-point add multi-vector to ZA array vector accumulators, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^(FADD|FSUB)_VG2_M2Z_S(_PSEUDO)?$")>;

// Floating-point add multi-vector to ZA array vector accumulators, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^(FADD|FSUB)_VG4_M4Z_S(_PSEUDO)?$")>;

// Multi-vector floating-point convert from single-precision to packed
// half-precision.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T5p6], (instrs FCVT_Z2Z_StoH)>;

// Multi-vector floating-point convert from single-precision to interleaved
// half-precision.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_1CMEPERMS], (instrs FCVTN_Z2Z_StoH)>;

// Multi-vector floating-point convert to integer, rounding toward zero, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^FCVTZ(S|U)_2Z2Z_StoS$")>;

// Multi-vector floating-point convert to integer, rounding toward zero, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_4rc], (instregex
    "^FCVTZ(S|U)_4Z4Z_StoS$")>;

// Multi-vector half-precision floating-point dot-product by indexed element,
// 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FDOT_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector half-precision floating-point dot-product by indexed element,
// 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FDOT_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector half-precision floating-point dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FDOT_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector half-precision floating-point dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FDOT_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector half-precision floating-point dot-product, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FDOT_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector half-precision floating-point dot-product, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FDOT_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point min/max by vector, 2-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_2rc], (instregex
    "^(FMAX|FMIN)_VG2_2ZZ_(D|H|S)$")>;

// Multi-vector floating-point min/max by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^(FMAX|FMIN)_VG4_4ZZ_(D|H|S)$")>;

// Multi-vector floating-point min/max number by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^(FMAXNM|FMINNM)_VG2_2ZZ_(D|H|S)$")>;

// Multi-vector floating-point min/max number by vector, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^(FMAXNM|FMINNM)_VG4_4ZZ_(D|H|S)$")>;

// Multi-vector floating-point fused multiply-add by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)_VG2_M2ZZI_S(_PSEUDO)?$")>;

// Multi-vector floating-point fused multiply-add by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)_VG4_M4ZZI_S(_PSEUDO)?$")>;

// Multi-vector floating-point fused multiply-add by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)_VG2_M2ZZ_S(_PSEUDO)?$")>;

// Multi-vector floating-point fused multiply-add by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)_VG4_M4ZZ_S(_PSEUDO)?$")>;

// Multi-vector floating-point fused multiply-add, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)_VG2_M2Z2Z_S(_PSEUDO)?$")>;

// Multi-vector floating-point fused multiply-add, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)_VG4_M4Z4Z_S(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-subtract long by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)L_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-subtract long by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)L_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-add long by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)L_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-add long by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)L_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-add long, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FML(A|S)L_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector floating-point multiply-add long, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FML(A|S)L_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// Floating-point outer product and accumulate, single precision.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^FMOP(A|S)(L_MPPZZ(_PSEUDO)?|_MPPZZ_S(_PSEUDO)?)$")>;

// Multi-vector floating-point round to integral value, to nearest with ties
// away from zero, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEVXALU_2rc_T1], (instregex
    "^FRINT(A|M|N|P)_2Z2Z_S$")>;

// Multi-vector floating-point round to integral value, to nearest with ties
// away from zero, 4-reg.
def : InstRW<[C1ProWrite_5c_1CMEVXALU_4rc], (instregex
    "^FRINT(A|M|N|P)_4Z4Z_S$")>;

// Multi-vector half-precision floating-point vertical dot-product by indexed
// element.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^FVDOT_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// -----------------------------------------------------------------------------
// 3.16 SME BF16 instructions / 3-15 SME BF16 instructions.

// Multi-vector floating-point convert from single-precision to packed BFloat16
// format.
def : InstRW<[C1ProWrite_11c_1CMEVXALU_2rc], (instrs BFCVT_Z2Z_StoH)>;

// Multi-vector floating-point convert from single-precision to interleaved
// BFloat16 format.
def : InstRW<[C1ProWrite_7c_1CMEVXALU_1CMEPERMS], (instrs BFCVTN_Z2Z_StoH)>;

// Multi-vector BFloat16 floating-point dot-product by indexed element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFDOT_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point dot-product by indexed element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFDOT_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point dot-product by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFDOT_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point dot-product by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFDOT_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point dot-product, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFDOT_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point dot-product, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFDOT_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by indexed
// element, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFML(A|S)L_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by indexed
// element, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFML(A|S)L_VG4_M4ZZI_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by vector, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFML(A|S)L_VG2_M2ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long by vector, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFML(A|S)L_VG4_M4ZZ_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long, 2-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFML(A|S)L_VG2_M2Z2Z_HtoS(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point multiply-add/sub long, 4-reg.
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFML(A|S)L_VG4_M4Z4Z_HtoS(_PSEUDO)?$")>;

// BFloat16 sum of outer products and accumulate/subtract)
def : InstRW<[C1ProWrite_4c_1CMEMML0_2rc], (instregex
    "^BFMOP(A|S)_MPPZZ(_PSEUDO)?$")>;

// Multi-vector BFloat16 floating-point vertical dot-product by indexed element.
def : InstRW<[C1ProWrite_4c_1CMEMML0], (instregex
    "^BFVDOT_VG2_M2ZZI_HtoS(_PSEUDO)?$")>;

// -----------------------------------------------------------------------------
// 3.17 SME LOAD instructions / 3-16 SME LOAD instructions.

// Contiguous load to multiple strided vectors (immediate index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instregex
    "^LD1(B|D|H|W)_2Z_STRIDED_IMM$")>;

// Contiguous load to multiple strided vectors (immediate index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instregex
    "^LD1(B|D|H|W)_4Z_STRIDED_IMM$")>;

// Contiguous load to multiple strided vectors (scalar index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instregex
    "^LD1(B|D|H|W)_2Z_STRIDED$")>;

// Contiguous load to multiple strided vectors (scalar index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instregex
    "^LD1(B|D|H|W)_4Z_STRIDED$")>;

// Contiguous load to ZA tile slice.
def : InstRW<[C1ProWrite_7c_1CMELD], (instregex
    "^LD1_MXIPXX_(H|V)_(B|D|H|S)$")>;

// Contiguous load non-temporal to multiple strided vectors (immediate index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instregex
    "^LDNT1(B|D|H|W)_2Z_STRIDED_IMM$")>;

// Contiguous load non-temporal to multiple strided vectors (immediate index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instregex
    "^LDNT1(B|D|H|W)_4Z_STRIDED_IMM$")>;

// Contiguous load non-temporal to multiple strided vectors (scalar index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMELD], (instregex
    "^LDNT1(B|D|H|W)_2Z_STRIDED$")>;

// Contiguous load non-temporal to multiple strided vectors (scalar index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMELD_2rc], (instregex
    "^LDNT1(B|D|H|W)_4Z_STRIDED$")>;

// Load ZA array vector.
def : InstRW<[C1ProWrite_7c_1CMELD], (instrs LDR_ZA)>;

// Load ZT0 register.
def : InstRW<[C1ProWrite_2c_1CMELD], (instrs LDR_TX)>;

// Contiguous load of quadwords to 128-bit element ZA tile slice.
def : InstRW<[C1ProWrite_2c_1CMELD], (instregex
    "^LD1_MXIPXX_(H|V)_Q$")>;

// -----------------------------------------------------------------------------
// 3.18 SME STORE instructions / 3-17 SME STORE instructions.

// Contiguous store from multiple strided vectors (immediate index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instregex
    "^ST1(B|D|H|W)_2Z_STRIDED_IMM$")>;

// Contiguous store from multiple strided vectors (immediate index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instregex
    "^ST1(B|D|H|W)_4Z_STRIDED_IMM$")>;

// Contiguous store from multiple strided vectors (scalar index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instregex
    "^ST1(B|D|H|W)_2Z_STRIDED$")>;

// Contiguous store from multiple strided vectors (scalar index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instregex
    "^ST1(B|D|H|W)_4Z_STRIDED$")>;

// Contiguous store from ZA tile slice.
def : InstRW<[C1ProWrite_11c_1CMEST], (instregex
    "^ST1_MXIPXX_(H|V)_(B|D|H|S)$")>;

// Contiguous store non-temporal from multiple strided vectors (immediate
// index), 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instregex
    "^STNT1(B|D|H|W)_2Z_STRIDED_IMM$")>;

// Contiguous store non-temporal from multiple strided vectors (immediate
// index), 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instregex
    "^STNT1(B|D|H|W)_4Z_STRIDED_IMM$")>;

// Contiguous store non-temporal from multiple strided vectors (scalar index),
// 2-reg.
def : InstRW<[C1ProWrite_2c_1CMEST], (instregex
    "^STNT1(B|D|H|W)_2Z_STRIDED$")>;

// Contiguous store non-temporal from multiple strided vectors (scalar index),
// 4-reg.
def : InstRW<[C1ProWrite_2c_1CMEST_2rc], (instregex
    "^STNT1(B|D|H|W)_4Z_STRIDED$")>;

// Store ZA array vector.
def : InstRW<[C1ProWrite_11c_1CMEST], (instrs STR_ZA)>;

// Store ZT0 register.
def : InstRW<[C1ProWrite_2c_1CMEST], (instrs STR_TX)>;

// Contiguous store of quadwords from 128-bit element ZA tile slice.
def : InstRW<[C1ProWrite_2c_1CMEST], (instregex
    "^ST1_MXIPXX_(H|V)_Q$")>;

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

// The B/H/S MAD/MSB forms have no resolved non-streaming row.
// Timing source: C1 Pro SWOG table 2-26 multiply accumulate, and C1 SME2 guide
// VXMUL timings for the same family.
def : InstRW<[C1ProWriteSVEComplexMAC], (instrs MAD_ZPmZZ_B, MAD_ZPmZZ_H,
    MAD_ZPmZZ_S, MSB_ZPmZZ_B, MSB_ZPmZZ_H, MSB_ZPmZZ_S)>;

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
def : InstRW<[C1ProWrite_4c_1CMEVXALU_1CMEPERMF], (instrs FCVTNB_Z2Z_StoB)>;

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
