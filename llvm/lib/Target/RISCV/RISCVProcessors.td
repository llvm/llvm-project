//===-- RISCVProcessors.td - RISC-V Processors -------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// RISC-V processors supported.
//===----------------------------------------------------------------------===//

// Predefined scheduling direction.
defvar TopDown       = [{ MISched::TopDown }];
defvar BottomUp      = [{ MISched::BottomUp }];
defvar Bidirectional = [{ MISched::Bidirectional }];

class RISCVTuneInfo {
  bits<8> PrefFunctionAlignment = 1;
  bits<8> PrefLoopAlignment = 1;

  // Information needed by LoopDataPrefetch.
  bits<16> CacheLineSize = 0;
  bits<16> PrefetchDistance = 0;
  bits<16> MinPrefetchStride = 1;
  bits<32> MaxPrefetchIterationsAhead = -1;

  bits<32> MinimumJumpTableEntries = 5;

  // Tail duplication threshold at -O3.
  bits<32> TailDupAggressiveThreshold = 6;

  bits<32> MaxStoresPerMemsetOptSize = 4;
  bits<32> MaxStoresPerMemset = 8;

  bits<32> MaxGluedStoresPerMemcpy = 0;
  bits<32> MaxStoresPerMemcpyOptSize = 4;
  bits<32> MaxStoresPerMemcpy = 8;

  bits<32> MaxStoresPerMemmoveOptSize = 4;
  bits<32> MaxStoresPerMemmove = 8;

  bits<32> MaxLoadsPerMemcmpOptSize = 4;
  bits<32> MaxLoadsPerMemcmp = 8;

  bits<8> MaxVectorCoalesceElts = 1;

  // The direction of PostRA scheduling.
  code PostRASchedDirection = TopDown;

  bit IsJumpExpensive = false;
}

def RISCVTuneInfoTable : GenericTable {
  let FilterClass = "RISCVTuneInfo";
  let CppTypeName = "RISCVTuneInfo";
  let Fields = ["Name", "PrefFunctionAlignment", "PrefLoopAlignment",
                "CacheLineSize", "PrefetchDistance", "MinPrefetchStride",
                "MaxPrefetchIterationsAhead", "MinimumJumpTableEntries",
                "TailDupAggressiveThreshold", "MaxStoresPerMemsetOptSize",
                "MaxStoresPerMemset", "MaxGluedStoresPerMemcpy",
                "MaxStoresPerMemcpyOptSize", "MaxStoresPerMemcpy",
                "MaxStoresPerMemmoveOptSize", "MaxStoresPerMemmove",
                "MaxLoadsPerMemcmpOptSize", "MaxLoadsPerMemcmp",
                "MaxVectorCoalesceElts", "PostRASchedDirection",
                "IsJumpExpensive"];
}

def getRISCVTuneInfo : SearchIndex {
  let Table = RISCVTuneInfoTable;
  let Key = ["Name"];
}

class GenericTuneInfo: RISCVTuneInfo;

class RISCVProcessorModel<string n,
                          SchedMachineModel m,
                          list<SubtargetFeature> f,
                          list<SubtargetFeature> tunef = [],
                          string default_march = "">
    :  ProcessorModel<n, m, f, tunef> {
  string DefaultMarch = default_march;
  int MVendorID = 0;
  int MArchID = 0;
  int MImpID = 0;

  list<RISCVTuneFeature> ConfigurableTuneFeatures = [];
}

class RISCVTuneProcessorModel<string n, SchedMachineModel m,
                              list<SubtargetFeature> tunef = [],
                              list<SubtargetFeature> f = []>
    : ProcessorModel<n, m, f, tunef> {
  list<RISCVTuneFeature> ConfigurableTuneFeatures = [];
}

defvar GenericTuneFeatures = [TuneOptimizedNF2SegmentLoadStore,
                              TuneOptimizedNF3SegmentLoadStore,
                              TuneOptimizedNF4SegmentLoadStore,
                              TuneEnableSelectOptimize];

// `generic-rv32`, and `generic-rv64` are expected to target
// in-order application processors designed for general-purpose computing.
def GENERIC_RV32 : RISCVProcessorModel<"generic-rv32",
                                       SpacemitX60Model,
                                       [Feature32Bit,
                                        FeatureStdExtI],
                                       GenericTuneFeatures>,
                   GenericTuneInfo;
def GENERIC_RV64 : RISCVProcessorModel<"generic-rv64",
                                       SpacemitX60Model,
                                       [Feature64Bit,
                                        FeatureStdExtI],
                                       GenericTuneFeatures>,
                   GenericTuneInfo;
// Support generic for compatibility with other targets. The triple will be used
// to change to the appropriate rv32/rv64 version.
def GENERIC : RISCVTuneProcessorModel<"generic", NoSchedModel>, GenericTuneInfo;
// `generic-ooo` is expected to target out-of-order application processors designed
// for general-purpose computing.
def GENERIC_OOO : RISCVTuneProcessorModel<"generic-ooo", GenericOOOModel>,
                  GenericTuneInfo;

// clang-format off
def MIPS_P8700 : RISCVProcessorModel<"mips-p8700",
                                     MIPSP8700Model,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC,
                                      FeatureStdExtZba,
                                      FeatureStdExtZbb,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtZicsr,
                                      FeatureVendorXMIPSCMov,
                                      FeatureVendorXMIPSLSP,
                                      FeatureVendorXMIPSCBOP,
                                      FeatureVendorXMIPSEXECTL],
                                     [TuneMIPSP8700]>;

def ROCKET_RV32 : RISCVProcessorModel<"rocket-rv32",
                                      RocketModel,
                                      [Feature32Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZicsr]>;
def ROCKET_RV64 : RISCVProcessorModel<"rocket-rv64",
                                      RocketModel,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZicsr]>;
def ROCKET : RISCVTuneProcessorModel<"rocket",
                                     RocketModel>;

defvar SiFive7TuneFeatures = [TuneSiFive7, TuneNoDefaultUnroll,
                              TuneShortForwardBranchIALU,
                              TunePostRAScheduler];
def SIFIVE_7 : RISCVTuneProcessorModel<"sifive-7-series",
                                       SiFive7Model, SiFive7TuneFeatures>;

def SIFIVE_E20 : RISCVProcessorModel<"sifive-e20",
                                     RocketModel,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtC]>;

def SIFIVE_E21 : RISCVProcessorModel<"sifive-e21",
                                     RocketModel,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtC]>;

def SIFIVE_E24 : RISCVProcessorModel<"sifive-e24",
                                     RocketModel,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtC]>;

def SIFIVE_E31 : RISCVProcessorModel<"sifive-e31",
                                     RocketModel,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtC]>;

def SIFIVE_E34 : RISCVProcessorModel<"sifive-e34",
                                     RocketModel,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtC]>;

def SIFIVE_E76 : RISCVProcessorModel<"sifive-e76",
                                     SiFive7Model,
                                     [Feature32Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtC],
                                     SiFive7TuneFeatures>;

def SIFIVE_S21 : RISCVProcessorModel<"sifive-s21",
                                     RocketModel,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtC]>;

def SIFIVE_S51 : RISCVProcessorModel<"sifive-s51",
                                     RocketModel,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtC]>;

def SIFIVE_S54 : RISCVProcessorModel<"sifive-s54",
                                      RocketModel,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC]>;

def SIFIVE_S76 : RISCVProcessorModel<"sifive-s76",
                                     SiFive7Model,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC,
                                      FeatureStdExtZihintpause],
                                     SiFive7TuneFeatures>;

def SIFIVE_U54 : RISCVProcessorModel<"sifive-u54",
                                     RocketModel,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC]>;

def SIFIVE_U74 : RISCVProcessorModel<"sifive-u74",
                                     SiFive7Model,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC],
                                     SiFive7TuneFeatures>;

defvar SiFiveIntelligenceTuneFeatures = !listconcat(SiFive7TuneFeatures,
                                                    [TuneDLenFactor2,
                                                     TuneOptimizedZeroStrideLoad,
                                                     TuneOptimizedNF2SegmentLoadStore,
                                                     TuneVLDependentLatency]);
def SIFIVE_X280 : RISCVProcessorModel<"sifive-x280", SiFive7Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtV,
                                       FeatureStdExtZvl512b,
                                       FeatureStdExtZfh,
                                       FeatureStdExtZvfh,
                                       FeatureStdExtZba,
                                       FeatureStdExtZbb],
                                      SiFiveIntelligenceTuneFeatures> {
  let ConfigurableTuneFeatures = [TuneHasSingleElementVecFP64];
}

def SIFIVE_X390 : RISCVProcessorModel<"sifive-x390",
                                      SiFiveX390Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtB,
                                       FeatureStdExtV,
                                       FeatureStdExtZic64b,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZiccamoa,
                                       FeatureStdExtZiccif,
                                       FeatureStdExtZiccrse,
                                       FeatureStdExtZicfilp,
                                       FeatureStdExtZicfiss,
                                       FeatureStdExtZicntr,
                                       FeatureStdExtZicond,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZimop,
                                       FeatureStdExtZa64rs,
                                       FeatureStdExtZawrs,
                                       FeatureStdExtZfa,
                                       FeatureStdExtZfh,
                                       FeatureStdExtZcb,
                                       FeatureStdExtZcmop,
                                       FeatureStdExtZkr,
                                       FeatureStdExtZkt,
                                       FeatureStdExtZvbb,
                                       FeatureStdExtZvfbfmin,
                                       FeatureStdExtZvfbfwma,
                                       FeatureStdExtZvfh,
                                       FeatureStdExtZvkt,
                                       FeatureStdExtZvl1024b,
                                       FeatureVendorXSiFivecdiscarddlone,
                                       FeatureVendorXSiFivecflushdlone],
                                      !listconcat(SiFiveIntelligenceTuneFeatures,
                                                  [TuneHasSingleElementVecFP64])> {
  let ConfigurableTuneFeatures = [TuneHasSingleElementVecFP64];
}

def SIFIVE_X160 : RISCVProcessorModel<"sifive-x160",
                                      SiFiveX100Model,
                                      [Feature32Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtC,
                                       FeatureStdExtB,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZicond,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZimop,
                                       FeatureStdExtZawrs,
                                       FeatureStdExtZfa,
                                       FeatureStdExtZfbfmin,
                                       FeatureStdExtZfh,
                                       FeatureStdExtZcb,
                                       FeatureStdExtZce,
                                       FeatureStdExtZcf,
                                       FeatureStdExtZcmop,
                                       FeatureStdExtZcmp,
                                       FeatureStdExtZcmt,
                                       FeatureStdExtZkt,
                                       FeatureStdExtZvbb,
                                       FeatureStdExtZve32f,
                                       FeatureStdExtZve32x,
                                       FeatureStdExtZvfbfmin,
                                       FeatureStdExtZvfbfwma,
                                       FeatureStdExtZvfh,
                                       FeatureStdExtZvkt,
                                       FeatureStdExtZvl128b,
                                       FeatureVendorXSfcease,
                                       FeatureStdExtZicfilp,
                                       FeatureStdExtZvdot4a8i,
                                       FeatureStdExtZvfbfa],
                                       SiFiveIntelligenceTuneFeatures>;

def SIFIVE_X180 : RISCVProcessorModel<"sifive-x180",
                                      SiFiveX100Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtB,
                                       FeatureStdExtV,
                                       FeatureStdExtZic64b,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZiccamoa,
                                       FeatureStdExtZiccif,
                                       FeatureStdExtZiccrse,
                                       FeatureStdExtZicond,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZimop,
                                       FeatureStdExtZa64rs,
                                       FeatureStdExtZawrs,
                                       FeatureStdExtZfa,
                                       FeatureStdExtZfbfmin,
                                       FeatureStdExtZfh,
                                       FeatureStdExtZcb,
                                       FeatureStdExtZcd,
                                       FeatureStdExtZcmop,
                                       FeatureStdExtZkt,
                                       FeatureStdExtZvbb,
                                       FeatureStdExtZvfbfmin,
                                       FeatureStdExtZvfbfwma,
                                       FeatureStdExtZvfh,
                                       FeatureStdExtZvkb,
                                       FeatureStdExtZvkt,
                                       FeatureStdExtZvl128b,
                                       FeatureVendorXSfcease,
                                       FeatureVendorXSfvfbfexp16e,
                                       FeatureVendorXSfvfexp16e,
                                       FeatureVendorXSfvfexp32e,
                                       FeatureVendorXSfvfexpa,
                                       FeatureVendorXSiFivecflushdlone,
                                       FeatureStdExtZicfilp,
                                       FeatureStdExtZvdot4a8i,
                                       FeatureStdExtZvfbfa],
                                       SiFiveIntelligenceTuneFeatures>;

defvar SiFiveP400TuneFeatures = [TuneNoDefaultUnroll,
                                 TuneConditionalCompressedMoveFusion,
                                 TuneLUIADDIFusion,
                                 TuneAUIPCADDIFusion,
                                 TunePostRAScheduler,
                                 TuneAvoidVXRM];

def SIFIVE_P450 : RISCVProcessorModel<"sifive-p450", SiFiveP400Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtZicsr,
                                       FeatureStdExtZiccif,
                                       FeatureStdExtZiccrse,
                                       FeatureStdExtZiccamoa,
                                       FeatureStdExtZicclsm,
                                       FeatureStdExtZa64rs,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtB,
                                       FeatureStdExtZic64b,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZfhmin,
                                       FeatureStdExtZkt,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureUnalignedScalarMem,
                                       FeatureUnalignedVectorMem],
                                      SiFiveP400TuneFeatures>;

def SIFIVE_P470 : RISCVProcessorModel<"sifive-p470", SiFiveP400Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtZicsr,
                                       FeatureStdExtZiccif,
                                       FeatureStdExtZiccrse,
                                       FeatureStdExtZiccamoa,
                                       FeatureStdExtZicclsm,
                                       FeatureStdExtZa64rs,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtB,
                                       FeatureStdExtZic64b,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZfhmin,
                                       FeatureStdExtZkt,
                                       FeatureStdExtV,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureStdExtZvl128b,
                                       FeatureStdExtZvbb,
                                       FeatureStdExtZvknc,
                                       FeatureStdExtZvkng,
                                       FeatureStdExtZvksc,
                                       FeatureStdExtZvksg,
                                       FeatureVendorXSiFivecdiscarddlone,
                                       FeatureVendorXSiFivecflushdlone,
                                       FeatureUnalignedScalarMem,
                                       FeatureUnalignedVectorMem],
                                      !listconcat(SiFiveP400TuneFeatures,
                                                  [TuneNoSinkSplatOperands,
                                                   TuneVXRMPipelineFlush])>;

defvar SiFiveP500TuneFeatures = [TuneNoDefaultUnroll,
                                 TuneEnableSelectOptimize,
                                 TuneConditionalCompressedMoveFusion,
                                 TuneLUIADDIFusion,
                                 TuneAUIPCADDIFusion,
                                 TunePostRAScheduler,
                                 TuneAvoidVXRM];

def SIFIVE_P550 : RISCVProcessorModel<"sifive-p550", SiFiveP500Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtZba,
                                       FeatureStdExtZbb],
                                      SiFiveP500TuneFeatures> {
  let MVendorID = 0x489;
  let MArchID = 0x8000000000000008;
  let MImpID = 0x6220425;
}

def SIFIVE_P670 : RISCVProcessorModel<"sifive-p670", SiFiveP600Model,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtM,
                                       FeatureStdExtA,
                                       FeatureStdExtF,
                                       FeatureStdExtD,
                                       FeatureStdExtC,
                                       FeatureStdExtZicsr,
                                       FeatureStdExtZiccif,
                                       FeatureStdExtZiccrse,
                                       FeatureStdExtZiccamoa,
                                       FeatureStdExtZicclsm,
                                       FeatureStdExtZa64rs,
                                       FeatureStdExtZihpm,
                                       FeatureStdExtZihintpause,
                                       FeatureStdExtB,
                                       FeatureStdExtZic64b,
                                       FeatureStdExtZicbom,
                                       FeatureStdExtZicbop,
                                       FeatureStdExtZicboz,
                                       FeatureStdExtZfhmin,
                                       FeatureStdExtZkt,
                                       FeatureStdExtV,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZihintntl,
                                       FeatureStdExtZvl128b,
                                       FeatureStdExtZvbb,
                                       FeatureStdExtZvknc,
                                       FeatureStdExtZvkng,
                                       FeatureStdExtZvksc,
                                       FeatureStdExtZvksg,
                                       FeatureUnalignedScalarMem,
                                       FeatureUnalignedVectorMem],
                                      [TuneNoDefaultUnroll,
                                       TuneConditionalCompressedMoveFusion,
                                       TuneLUIADDIFusion,
                                       TuneAUIPCADDIFusion,
                                       TuneNoSinkSplatOperands,
                                       TuneVXRMPipelineFlush,
                                       TunePostRAScheduler,
                                       TuneAvoidVXRM]>;

def SIFIVE_P870_D : RISCVProcessorModel<"sifive-p870-d", SiFiveP800Model,
                                       !listconcat(RVA23U64Features,
                                       [FeatureStdExtZama16b,
                                        FeatureStdExtZfh,
                                        FeatureStdExtZifencei,
                                        FeatureStdExtZkr,
                                        FeatureStdExtZvdot4a8i,
                                        FeatureStdExtZvfbfmin,
                                        FeatureStdExtZvfbfwma,
                                        FeatureStdExtZvfh,
                                        FeatureStdExtZvknc,
                                        FeatureStdExtZvkng,
                                        FeatureStdExtZvksc,
                                        FeatureStdExtZvksg,
                                        FeatureStdExtZvl128b,
                                        FeatureUnalignedScalarMem,
                                        FeatureUnalignedVectorMem,
                                        FeatureFixSiFiveMAL9174]),
                                       [TuneNoDefaultUnroll,
                                        TuneLUIADDIFusion,
                                        TuneAUIPCADDIFusion,
                                        TuneNoSinkSplatOperands,
                                        TuneVXRMPipelineFlush,
                                        TunePostRAScheduler,
                                        TuneAvoidVXRM]> {
  let MVendorID = 0x489;
  let MArchID = 0x8000000000000109;
  let MImpID = 0x14250606;
}

def SYNTACORE_SCR1_BASE : RISCVProcessorModel<"syntacore-scr1-base",
                                              SyntacoreSCR1Model,
                                              [Feature32Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll]>;

def SYNTACORE_SCR1_MAX : RISCVProcessorModel<"syntacore-scr1-max",
                                             SyntacoreSCR1Model,
                                             [Feature32Bit,
                                              FeatureStdExtI,
                                              FeatureStdExtZicsr,
                                              FeatureStdExtZifencei,
                                              FeatureStdExtM,
                                              FeatureStdExtC],
                                             [TuneNoDefaultUnroll]>;

def SYNTACORE_SCR3_RV32 : RISCVProcessorModel<"syntacore-scr3-rv32",
                                              SyntacoreSCR3RV32Model,
                                              [Feature32Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR3_RV64 : RISCVProcessorModel<"syntacore-scr3-rv64",
                                              SyntacoreSCR3RV64Model,
                                              [Feature64Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtA,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR4_RV32 : RISCVProcessorModel<"syntacore-scr4-rv32",
                                              SyntacoreSCR4RV32Model,
                                              [Feature32Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtF,
                                               FeatureStdExtD,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR4_RV64 : RISCVProcessorModel<"syntacore-scr4-rv64",
                                              SyntacoreSCR4RV64Model,
                                              [Feature64Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtA,
                                               FeatureStdExtF,
                                               FeatureStdExtD,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR5_RV32 : RISCVProcessorModel<"syntacore-scr5-rv32",
                                              SyntacoreSCR5RV32Model,
                                              [Feature32Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtA,
                                               FeatureStdExtF,
                                               FeatureStdExtD,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR5_RV64 : RISCVProcessorModel<"syntacore-scr5-rv64",
                                              SyntacoreSCR5RV64Model,
                                              [Feature64Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtA,
                                               FeatureStdExtF,
                                               FeatureStdExtD,
                                               FeatureStdExtC],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

def SYNTACORE_SCR7 : RISCVProcessorModel<"syntacore-scr7",
                                              SyntacoreSCR7Model,
                                              [Feature64Bit,
                                               FeatureStdExtI,
                                               FeatureStdExtZicsr,
                                               FeatureStdExtZifencei,
                                               FeatureStdExtM,
                                               FeatureStdExtA,
                                               FeatureStdExtF,
                                               FeatureStdExtD,
                                               FeatureStdExtC,
                                               FeatureStdExtV,
                                               FeatureStdExtZba,
                                               FeatureStdExtZbb,
                                               FeatureStdExtZbc,
                                               FeatureStdExtZbs,
                                               FeatureStdExtZkn],
                                              [TuneNoDefaultUnroll, TunePostRAScheduler]>;

defvar TTAscalonXGFeatures = !listconcat(RVA23S64Features,
                                         [FeatureStdExtSmaia,
                                          FeatureStdExtSmmpm,
                                          FeatureStdExtSmnpm,
                                          FeatureStdExtSmrnmi,
                                          FeatureStdExtSmstateen,
                                          FeatureStdExtSsaia,
                                          FeatureStdExtSsstrict,
                                          FeatureStdExtZfbfmin,
                                          FeatureStdExtZfh,
                                          FeatureStdExtZkr,
                                          FeatureStdExtZvbc,
                                          FeatureStdExtZvfbfmin,
                                          FeatureStdExtZvfbfwma,
                                          FeatureStdExtZvfh,
                                          FeatureStdExtZvl256b,
                                          FeatureUnalignedScalarMem,
                                          FeatureUnalignedVectorMem]);

defvar TTAscalonTuneFeatures = [TuneNoDefaultUnroll,
                                TuneNLogNVRGather,
                                TuneOptimizedNF2SegmentLoadStore,
                                TuneOptimizedNF3SegmentLoadStore,
                                TuneOptimizedNF4SegmentLoadStore,
                                TuneOptimizedNF5SegmentLoadStore,
                                TuneOptimizedNF6SegmentLoadStore,
                                TuneOptimizedNF7SegmentLoadStore,
                                TuneOptimizedNF8SegmentLoadStore,
                                TuneOptimizedZeroStrideLoad,
                                TunePostRAScheduler];

def TENSTORRENT_ASCALON_X : RISCVProcessorModel<"tt-ascalon-x",
                                                TTAscalonXModel,
                                                !listconcat(TTAscalonXGFeatures,
                                                            [FeatureStdExtZvkng]),
                                                TTAscalonTuneFeatures>;

def TENSTORRENT_ASCALON_XG : RISCVProcessorModel<"tt-ascalon-xg",
                                                 TTAscalonXGModel,
                                                 TTAscalonXGFeatures,
                                                 TTAscalonTuneFeatures>;

// VeeR EH1 raises the minimum jump-table size: a jump-table dispatch costs
// 4 to 10 cycles more than a predicted branch tree, and branch trees stay
// ahead up to about 10 cases even when the switch value is random.
class VeeREH1TuneInfo : RISCVTuneInfo {
  let MinimumJumpTableEntries = 10;
}

// VeeR EH1 has no data cache and a single load/store unit, so clustering
// loads gains no locality and only adds register pressure. Store clustering
// stays on: disabling it measured neutral. Misaligned loads and stores to
// idempotent memory are split by the core without a trap. A branch over a
// move is a real branch, so selects keep their branchless lowerings and only
// the late select expansion is used.
def CHIPSALLIANCE_VEER_EH1 : RISCVProcessorModel<"chipsalliance-veer-eh1",
                                                 VeeREH1Model,
                                                 [Feature32Bit,
                                                  FeatureStdExtI,
                                                  FeatureStdExtZicsr,
                                                  FeatureStdExtZifencei,
                                                  FeatureStdExtM,
                                                  FeatureStdExtC,
                                                  FeatureUnalignedScalarMem],
                                                 [TuneNoDefaultUnroll,
                                                  TuneDisableMISchedLoadClustering,
                                                  TunePostRAScheduler,
                                                  TuneLateSelectExpansion]>,
                             VeeREH1TuneInfo;

def XIANGSHAN_NANHU : RISCVProcessorModel<"xiangshan-nanhu",
                                          XiangShanNanHuModel,
                                          [Feature64Bit,
                                           FeatureStdExtI,
                                           FeatureStdExtZicsr,
                                           FeatureStdExtZifencei,
                                           FeatureStdExtM,
                                           FeatureStdExtA,
                                           FeatureStdExtF,
                                           FeatureStdExtD,
                                           FeatureStdExtC,
                                           FeatureStdExtZba,
                                           FeatureStdExtZbb,
                                           FeatureStdExtZbc,
                                           FeatureStdExtZbs,
                                           FeatureStdExtZkn,
                                           FeatureStdExtZksed,
                                           FeatureStdExtZksh,
                                           FeatureStdExtSvinval,
                                           FeatureStdExtZicbom,
                                           FeatureStdExtZicboz],
                                           [TuneNoDefaultUnroll,
                                            TuneZExtHFusion,
                                            TuneZExtWFusion,
                                            TuneShiftedZExtWFusion]>;

def XIANGSHAN_KUNMINGHU : RISCVProcessorModel<"xiangshan-kunminghu",
                                              XiangShanKunMingHuModel,
                                              !listconcat(RVA23S64Features,
                                              [FeatureStdExtZacas,
                                               FeatureStdExtZbc,
                                               FeatureStdExtZfh,
                                               FeatureStdExtZkn,
                                               FeatureStdExtZks,
                                               FeatureStdExtZvfh,
                                               FeatureStdExtSmaia,
                                               FeatureStdExtSmcsrind,
                                               FeatureStdExtSmdbltrp,
                                               FeatureStdExtSmmpm,
                                               FeatureStdExtSmnpm,
                                               FeatureStdExtSmrnmi,
                                               FeatureStdExtSmstateen,
                                               FeatureStdExtSsaia,
                                               FeatureStdExtSscsrind,
                                               FeatureStdExtSsdbltrp,
                                               FeatureStdExtSspm,
                                               FeatureStdExtSsstrict,
                                               FeatureStdExtZvl128b]),
                                              [TuneNoDefaultUnroll,
                                               TuneZExtHFusion,
                                               TuneZExtWFusion,
                                               TuneShiftedZExtWFusion]>;

def SPACEMIT_A100 : RISCVProcessorModel<"spacemit-a100",
                                        SpacemitX60Model,
                                        !listconcat(
                                        !listremove(RVA23S64Features,
                                        [FeatureStdExtSha]),
                                        [FeatureStdExtSmepmp,
                                         FeatureStdExtSmnpm,
                                         FeatureStdExtSmstateen,
                                         FeatureStdExtSspm,
                                         FeatureStdExtZbc,
                                         FeatureStdExtZbkc,
                                         FeatureStdExtZfbfmin,
                                         FeatureStdExtZfh,
                                         FeatureStdExtZvbc,
                                         FeatureStdExtZvfbfwma,
                                         FeatureStdExtZvfh,
                                         FeatureStdExtZvkng,
                                         FeatureStdExtZvknha,
                                         FeatureStdExtZvksc,
                                         FeatureStdExtZvksg,
                                         FeatureStdExtZvl1024b,
                                         FeatureUnalignedScalarMem,
                                         FeatureVendorXSMTVDotII]),
                                        [TuneDLenFactor2,
                                         TuneOptimizedNF2SegmentLoadStore,
                                         TuneOptimizedNF3SegmentLoadStore,
                                         TuneOptimizedNF4SegmentLoadStore,
                                         TuneVXRMPipelineFlush,
                                         TunePreferAscendingLoadStore]> {
  let MVendorID = 0x710;
  let MArchID = 0x8000000041000002;
  let MImpID =  0x10000000d5686200;
}

def SPACEMIT_X60 : RISCVProcessorModel<"spacemit-x60",
                                       SpacemitX60Model,
                                       !listconcat(RVA22S64Features,
                                       [FeatureStdExtV,
                                        FeatureStdExtSscofpmf,
                                        FeatureStdExtSstc,
                                        FeatureStdExtSvnapot,
                                        FeatureStdExtZbc,
                                        FeatureStdExtZbkc,
                                        FeatureStdExtZfh,
                                        FeatureStdExtZicond,
                                        FeatureStdExtZvfh,
                                        FeatureStdExtZvkt,
                                        FeatureStdExtZvl256b,
                                        FeatureVendorXSMTVDot,
                                        FeatureUnalignedScalarMem]),
                                       [TuneDLenFactor2,
                                        TuneOptimizedNF2SegmentLoadStore,
                                        TuneOptimizedNF3SegmentLoadStore,
                                        TuneOptimizedNF4SegmentLoadStore,
                                        TuneEnableSelectOptimize,
                                        TuneVXRMPipelineFlush,
                                        TunePreferAscendingLoadStore,
                                        TuneNoDefaultUnroll]> {
  let MVendorID = 0x710;
  let MArchID = 0x8000000058000001;
  let MImpID = 0x1000000049772200;
}

def SPACEMIT_X100 : RISCVProcessorModel<"spacemit-x100",
                                        SpacemitX100Model,
                                        !listconcat(RVA23S64Features,
                                        [FeatureStdExtSmepmp,
                                         FeatureStdExtSmnpm,
                                         FeatureStdExtSmstateen,
                                         FeatureStdExtSspm,
                                         FeatureStdExtZbc,
                                         FeatureStdExtZbkc,
                                         FeatureStdExtZfbfmin,
                                         FeatureStdExtZfh,
                                         FeatureStdExtZvbc,
                                         FeatureStdExtZvfbfwma,
                                         FeatureStdExtZvfh,
                                         FeatureStdExtZvkng,
                                         FeatureStdExtZvknha,
                                         FeatureStdExtZvksc,
                                         FeatureStdExtZvksg,
                                         FeatureStdExtZvl256b,
                                         FeatureVendorXSMTVDot,
                                         FeatureUnalignedScalarMem,
                                         FeatureUnalignedVectorMem]),
                                        [TuneDLenFactor2,
                                         TuneOptimizedNF2SegmentLoadStore,
                                         TuneOptimizedNF3SegmentLoadStore,
                                         TuneOptimizedNF4SegmentLoadStore,
                                         TuneVXRMPipelineFlush,
                                         TuneNoDefaultUnroll,
                                         TuneFusionLogicRegReg,
                                         TuneFusionLogicRegImm,
                                         TuneFusionLogicImmReg,
                                         TuneFusionMulAdd,
                                         TuneFusionAddMem,
                                         TuneFusionShiftBitExtract]> {
  let MVendorID = 0x710;
  let MArchID = 0x8000000058000002;
  let MImpID = 0x33d8a600;
}

def RP2350_HAZARD3 : RISCVProcessorModel<"rp2350-hazard3",
                                         NoSchedModel,
                                         [Feature32Bit,
                                          FeatureStdExtI,
                                          FeatureStdExtM,
                                          FeatureStdExtA,
                                          FeatureStdExtC,
                                          FeatureStdExtZicsr,
                                          FeatureStdExtZifencei,
                                          FeatureStdExtZba,
                                          FeatureStdExtZbb,
                                          FeatureStdExtZbs,
                                          FeatureStdExtZbkb,
                                          FeatureStdExtZcb,
                                          FeatureStdExtZcmp]>;

def ANDES_A25 : RISCVProcessorModel<"andes-a25",
                                    NoSchedModel,
                                    [Feature32Bit,
                                     FeatureStdExtI,
                                     FeatureStdExtZicsr,
                                     FeatureStdExtZifencei,
                                     FeatureStdExtM,
                                     FeatureStdExtA,
                                     FeatureStdExtF,
                                     FeatureStdExtD,
                                     FeatureStdExtC,
                                     FeatureVendorXAndesPerf]>;

def ANDES_AX25 : RISCVProcessorModel<"andes-ax25",
                                     NoSchedModel,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC,
                                      FeatureVendorXAndesPerf]>;

defvar Andes45TuneFeatures = [TuneAndes45,
                              TuneNoDefaultUnroll,
                              TuneShortForwardBranchIALU,
                              TunePostRAScheduler];

def ANDES_45 : RISCVTuneProcessorModel<"andes-45-series",
                                       Andes45Model, Andes45TuneFeatures>;

def ANDES_N45 : RISCVProcessorModel<"andes-n45",
                                    Andes45Model,
                                    [Feature32Bit,
                                     FeatureStdExtI,
                                     FeatureStdExtZicsr,
                                     FeatureStdExtZifencei,
                                     FeatureStdExtM,
                                     FeatureStdExtA,
                                     FeatureStdExtF,
                                     FeatureStdExtD,
                                     FeatureStdExtC,
                                     FeatureVendorXAndesPerf,
                                     FeatureUnalignedScalarMem],
                                    Andes45TuneFeatures>;

def ANDES_NX45 : RISCVProcessorModel<"andes-nx45",
                                     Andes45Model,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC,
                                      FeatureVendorXAndesPerf,
                                      FeatureUnalignedScalarMem],
                                     Andes45TuneFeatures>;

def ANDES_A45 : RISCVProcessorModel<"andes-a45",
                                    Andes45Model,
                                    [Feature32Bit,
                                     FeatureStdExtI,
                                     FeatureStdExtZicsr,
                                     FeatureStdExtZifencei,
                                     FeatureStdExtM,
                                     FeatureStdExtA,
                                     FeatureStdExtF,
                                     FeatureStdExtD,
                                     FeatureStdExtC,
                                     FeatureVendorXAndesPerf,
                                     FeatureUnalignedScalarMem],
                                    Andes45TuneFeatures>;

def ANDES_AX45 : RISCVProcessorModel<"andes-ax45",
                                     Andes45Model,
                                     [Feature64Bit,
                                      FeatureStdExtI,
                                      FeatureStdExtZicsr,
                                      FeatureStdExtZifencei,
                                      FeatureStdExtM,
                                      FeatureStdExtA,
                                      FeatureStdExtF,
                                      FeatureStdExtD,
                                      FeatureStdExtC,
                                      FeatureVendorXAndesPerf,
                                      FeatureUnalignedScalarMem],
                                     Andes45TuneFeatures>;

def ANDES_AX45MPV : RISCVProcessorModel<"andes-ax45mpv",
                                        Andes45Model,
                                        [Feature64Bit,
                                         FeatureStdExtI,
                                         FeatureStdExtZicsr,
                                         FeatureStdExtZifencei,
                                         FeatureStdExtM,
                                         FeatureStdExtA,
                                         FeatureStdExtF,
                                         FeatureStdExtD,
                                         FeatureStdExtC,
                                         FeatureStdExtV,
                                         FeatureVendorXAndesPerf,
                                         FeatureUnalignedScalarMem],
                                        Andes45TuneFeatures>;

def ESPERANTO_SOC1 : RISCVProcessorModel<"et-soc1",
                                         NoSchedModel,
                                         [Feature64Bit,
                                          FeatureStdExtM,
                                          FeatureStdExtF,
                                          FeatureStdExtC,
                                          FeatureVendorXAIFET]>;

def AINEKKO_ERBIUM : RISCVProcessorModel<"an-erbium",
                                         NoSchedModel,
                                         [Feature64Bit,
                                          FeatureStdExtM,
                                          FeatureStdExtF,
                                          FeatureStdExtC,
                                          FeatureVendorXAIFET]>;

// XuanTie C-series basic functional support, under vendor canonical names.

// Shared XuanTie vendor extension sets.
defvar XuanTieXTHeadFeatures = [FeatureVendorXTHeadBa,
                                FeatureVendorXTHeadBb,
                                FeatureVendorXTHeadBs,
                                FeatureVendorXTHeadCmo,
                                FeatureVendorXTHeadCondMov,
                                FeatureVendorXTHeadFMemIdx,
                                FeatureVendorXTHeadMac,
                                FeatureVendorXTHeadMemIdx,
                                FeatureVendorXTHeadMemPair,
                                FeatureVendorXTHeadSync];
defvar XuanTieVFeatures = [FeatureStdExtV,
                           FeatureStdExtZvfbfmin,
                           FeatureStdExtZvfbfwma,
                           FeatureStdExtZvfh,
                           FeatureVendorXTHeadVdot];

// XuanTie C906 series.
defvar XuanTieC906Features = !listconcat([FeatureStdExtI,
                                          Feature64Bit,
                                          FeatureStdExtM,
                                          FeatureStdExtA,
                                          FeatureStdExtC,
                                          FeatureUnalignedScalarMem],
                                         XuanTieXTHeadFeatures);

def XUANTIE_C9061T : RISCVProcessorModel<"xt-c9061t",
                                         NoSchedModel,
                                         XuanTieC906Features>;

def XUANTIE_C9061FDT : RISCVProcessorModel<"xt-c9061fdt",
                                           NoSchedModel,
                                           !listconcat(XuanTieC906Features,
                                                       [FeatureStdExtF,
                                                        FeatureStdExtD,
                                                        FeatureStdExtZfh])>;

// XuanTie C907 series.
// C907 implements the RVA22U64 platform except Zicclsm. The integer-only
// configuration is the baseline; F/D and half-precision are added on top.
defvar XuanTieC907Features = !listconcat(
    !listremove(RVA22U64Features, [FeatureStdExtZicclsm,
                                   FeatureStdExtF,
                                   FeatureStdExtD,
                                   FeatureStdExtZfhmin]),
    [FeatureStdExtZihintntl,
     FeatureStdExtZawrs,
     FeatureStdExtZicond,
     FeatureStdExtZcb,
     FeatureStdExtZbc,
     FeatureStdExtSvinval,
     FeatureStdExtSvpbmt,
     FeatureStdExtSvnapot,
     FeatureStdExtSscofpmf,
     FeatureStdExtSstc,
     FeatureUnalignedScalarMem],
    XuanTieXTHeadFeatures);
defvar XuanTieC907FDFeatures = !listconcat(XuanTieC907Features,
                                           [FeatureStdExtF,
                                            FeatureStdExtD,
                                            FeatureStdExtZfhmin,
                                            FeatureStdExtZfa,
                                            FeatureStdExtZfbfmin,
                                            FeatureStdExtZfh,
                                            FeatureStdExtZcd]);
defvar XuanTieC907FDVFeatures = !listconcat(
    XuanTieC907FDFeatures,
    !listremove(XuanTieVFeatures, [FeatureVendorXTHeadVdot]));
defvar XuanTieC907RV32Features = !listconcat(
    !listremove(XuanTieC907Features, [Feature64Bit]), [Feature32Bit]);
defvar XuanTieC907FDRV32Features = !listconcat(
    !listremove(XuanTieC907FDFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC907FDVRV32Features = !listconcat(
    !listremove(XuanTieC907FDVFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);

def XUANTIE_C9071T : RISCVProcessorModel<"xt-c9071t",
                                         NoSchedModel,
                                         XuanTieC907Features>;

def XUANTIE_C9071FDT : RISCVProcessorModel<"xt-c9071fdt",
                                           NoSchedModel,
                                           XuanTieC907FDFeatures>;

def XUANTIE_C9071FDVT : RISCVProcessorModel<"xt-c9071fdvt",
                                            NoSchedModel,
                                            XuanTieC907FDVFeatures>;

def XUANTIE_C9071T_RV32 : RISCVProcessorModel<"xt-c9071t-rv32",
                                              NoSchedModel,
                                              XuanTieC907RV32Features>;

def XUANTIE_C9071FDT_RV32 : RISCVProcessorModel<"xt-c9071fdt-rv32",
                                                NoSchedModel,
                                                XuanTieC907FDRV32Features>;

def XUANTIE_C9071FDVT_RV32 : RISCVProcessorModel<"xt-c9071fdvt-rv32",
                                                 NoSchedModel,
                                                 XuanTieC907FDVRV32Features>;

// XuanTie C908 series.
defvar XuanTieVectorCryptoFeatures = [FeatureStdExtZvbc32e,
                                      FeatureStdExtZvkgs,
                                      FeatureStdExtZvknc,
                                      FeatureStdExtZvkng,
                                      FeatureStdExtZvksc,
                                      FeatureStdExtZvksg];
// C908 implements the RVA22U64 platform except Zicclsm. The integer-only
// configuration is the baseline; F/D and half-precision are added on top.
defvar XuanTieC908Features = !listconcat(
    !listremove(RVA22U64Features, [FeatureStdExtZicclsm,
                                   FeatureStdExtF,
                                   FeatureStdExtD,
                                   FeatureStdExtZfhmin]),
    [FeatureStdExtZcb,
     FeatureStdExtZbc,
     FeatureStdExtSvinval,
     FeatureStdExtSvpbmt,
     FeatureUnalignedScalarMem],
    XuanTieXTHeadFeatures);
defvar XuanTieC908FDFeatures = !listconcat(XuanTieC908Features,
                                           [FeatureStdExtF,
                                            FeatureStdExtD,
                                            FeatureStdExtZfhmin,
                                            FeatureStdExtZfh]);
defvar XuanTieC908VFeatures = !listconcat(XuanTieC908FDFeatures,
                                          XuanTieVFeatures);
defvar XuanTieC908V2PrivFeatures = [FeatureStdExtSmaia,
                                    FeatureStdExtSmcsrind,
                                    FeatureStdExtSsaia,
                                    FeatureStdExtSscofpmf,
                                    FeatureStdExtSscsrind,
                                    FeatureStdExtSvvptc];
defvar XuanTieC908V2Features = !listconcat(XuanTieC908FDFeatures,
                                           [FeatureStdExtZfbfmin,
                                            FeatureStdExtZcd],
                                           XuanTieC908V2PrivFeatures);
defvar XuanTieC908V2VFeatures = !listconcat(XuanTieC908V2Features,
                                            XuanTieVFeatures);
defvar XuanTieC908V2VKFeatures = !listconcat(XuanTieC908V2VFeatures,
                                             XuanTieVectorCryptoFeatures,
                                             [FeatureStdExtZvbb]);
defvar XuanTieC908IV2Features = !listconcat(XuanTieC908Features,
                                            XuanTieC908V2PrivFeatures);
defvar XuanTieC908V2CPFeatures = !listremove(XuanTieC908V2Features,
                                             XuanTieXTHeadFeatures);
defvar XuanTieC908V2VCPFeatures = !listconcat(
    XuanTieC908V2CPFeatures,
    !listremove(XuanTieVFeatures, [FeatureVendorXTHeadVdot]));
defvar XuanTieC908V2VKCPFeatures = !listconcat(XuanTieC908V2VCPFeatures,
                                               XuanTieVectorCryptoFeatures,
                                               [FeatureStdExtZvbb]);
defvar XuanTieC908FDRV32Features = !listconcat(
    !listremove(XuanTieC908FDFeatures, [Feature64Bit]), [Feature32Bit]);
defvar XuanTieC908VRV32Features = !listconcat(
    !listremove(XuanTieC908VFeatures, [Feature64Bit]), [Feature32Bit]);
defvar XuanTieC908V2CPRV32Features = !listconcat(
    !listremove(XuanTieC908V2CPFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC908V2RV32Features = !listconcat(
    !listremove(XuanTieC908V2Features, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC908V2VCPRV32Features = !listconcat(
    !listremove(XuanTieC908V2VCPFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC908V2VKCPRV32Features = !listconcat(
    !listremove(XuanTieC908V2VKCPFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC908V2VRV32Features = !listconcat(
    !listremove(XuanTieC908V2VFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
defvar XuanTieC908V2VKRV32Features = !listconcat(
    !listremove(XuanTieC908V2VKFeatures, [Feature64Bit]),
    [Feature32Bit, FeatureStdExtZcf]);
// XuanTie C908X series.
defvar XuanTieC908XFeatures = !listconcat(XuanTieC908VFeatures,
                                          [FeatureStdExtZcd,
                                           FeatureStdExtSscofpmf,
                                           FeatureStdExtZvl512b]);

def XUANTIE_C9081T : RISCVProcessorModel<"xt-c9081t",
                                         NoSchedModel,
                                         XuanTieC908Features>;

def XUANTIE_C9081FDT : RISCVProcessorModel<"xt-c9081fdt",
                                           NoSchedModel,
                                           XuanTieC908FDFeatures>;

def XUANTIE_C9081FDVT : RISCVProcessorModel<"xt-c9081fdvt",
                                            NoSchedModel,
                                            XuanTieC908VFeatures>;

def XUANTIE_C9082FDT : RISCVProcessorModel<"xt-c9082fdt",
                                           NoSchedModel,
                                           XuanTieC908V2Features>;

def XUANTIE_C9082FDVT : RISCVProcessorModel<"xt-c9082fdvt",
                                            NoSchedModel,
                                            XuanTieC908V2VFeatures>;

def XUANTIE_C9082FDVKT : RISCVProcessorModel<"xt-c9082fdvkt",
                                             NoSchedModel,
                                             XuanTieC908V2VKFeatures>;

def XUANTIE_C9082T : RISCVProcessorModel<"xt-c9082t",
                                         NoSchedModel,
                                         XuanTieC908IV2Features>;

def XUANTIE_C9082FD : RISCVProcessorModel<"xt-c9082fd",
                                          NoSchedModel,
                                          XuanTieC908V2CPFeatures>;

def XUANTIE_C9082FDV : RISCVProcessorModel<"xt-c9082fdv",
                                           NoSchedModel,
                                           XuanTieC908V2VCPFeatures>;

def XUANTIE_C9082FDVK : RISCVProcessorModel<"xt-c9082fdvk",
                                            NoSchedModel,
                                            XuanTieC908V2VKCPFeatures>;

def XUANTIE_C9082 : RISCVProcessorModel<"xt-c9082",
                                        NoSchedModel,
                                        !listremove(XuanTieC908IV2Features,
                                                    XuanTieXTHeadFeatures)>;

def XUANTIE_C9081FDT_RV32 : RISCVProcessorModel<"xt-c9081fdt-rv32",
                                                NoSchedModel,
                                                XuanTieC908FDRV32Features>;

def XUANTIE_C9081FDVT_RV32 : RISCVProcessorModel<"xt-c9081fdvt-rv32",
                                                 NoSchedModel,
                                                 XuanTieC908VRV32Features>;

def XUANTIE_C9082FD_RV32 : RISCVProcessorModel<"xt-c9082fd-rv32",
                                               NoSchedModel,
                                               XuanTieC908V2CPRV32Features>;

def XUANTIE_C9082FDT_RV32 : RISCVProcessorModel<"xt-c9082fdt-rv32",
                                                NoSchedModel,
                                                XuanTieC908V2RV32Features>;

def XUANTIE_C9082FDV_RV32 : RISCVProcessorModel<"xt-c9082fdv-rv32",
                                                NoSchedModel,
                                                XuanTieC908V2VCPRV32Features>;

def XUANTIE_C9082FDVK_RV32 : RISCVProcessorModel<"xt-c9082fdvk-rv32",
                                                 NoSchedModel,
                                                 XuanTieC908V2VKCPRV32Features>;

def XUANTIE_C9082FDVT_RV32 : RISCVProcessorModel<"xt-c9082fdvt-rv32",
                                                 NoSchedModel,
                                                 XuanTieC908V2VRV32Features>;

def XUANTIE_C9082FDVKT_RV32 : RISCVProcessorModel<"xt-c9082fdvkt-rv32",
                                                  NoSchedModel,
                                                  XuanTieC908V2VKRV32Features>;

def XUANTIE_C908X1FDV : RISCVProcessorModel<"xt-c908x1fdv",
                                            NoSchedModel,
                                            !listremove(
                                              XuanTieC908XFeatures,
                                              !listconcat(
                                                XuanTieXTHeadFeatures,
                                                [FeatureVendorXTHeadVdot]))>;

def XUANTIE_C908X1FDVT : RISCVProcessorModel<"xt-c908x1fdvt",
                                             NoSchedModel,
                                             XuanTieC908XFeatures>;

// XuanTie C910/C920 series.
defvar XuanTieC920Features = !listconcat(RVB23S64Features,
                                         [FeatureStdExtZfbfmin,
                                          FeatureStdExtZfh,
                                          FeatureStdExtZca,
                                          FeatureStdExtZcd,
                                          FeatureStdExtZbc,
                                          FeatureUnalignedScalarMem]);

def XUANTIE_C9101FDT : RISCVProcessorModel<"xt-c9101fdt",
                                           GenericOOOModel,
                                           !listconcat(XuanTieC920Features,
                                                       XuanTieXTHeadFeatures),
                                           [TunePostRAScheduler]>;

def XUANTIE_C9202FDT : RISCVProcessorModel<"xt-c9202fdt",
                                           GenericOOOModel,
                                           !listconcat(XuanTieC920Features,
                                                       XuanTieXTHeadFeatures),
                                           [TunePostRAScheduler]>;

def XUANTIE_C9202FDVT : RISCVProcessorModel<"xt-c9202fdvt",
                                            GenericOOOModel,
                                            !listconcat(
                                              !listremove(XuanTieC920Features,
                                                          [FeatureStdExtZicclsm]),
                                              XuanTieXTHeadFeatures,
                                              XuanTieVFeatures),
                                            [TunePostRAScheduler]>;

def XUANTIE_C9203FD : RISCVProcessorModel<"xt-c9203fd",
                                          GenericOOOModel,
                                          XuanTieC920Features,
                                          [TunePostRAScheduler]>;

// coprocessor exts omitted; ISA identical to c910v3 (not added).
def XUANTIE_C9203FDT : RISCVProcessorModel<"xt-c9203fdt",
                                           GenericOOOModel,
                                           !listconcat(XuanTieC920Features,
                                                       XuanTieXTHeadFeatures),
                                           [TunePostRAScheduler]>;

// vendor CP vector form has no xtheadvdot.
def XUANTIE_C9203FDV : RISCVProcessorModel<"xt-c9203fdv",
                                           GenericOOOModel,
                                           !listconcat(
                                             !listremove(XuanTieC920Features,
                                                         [FeatureStdExtZicclsm]),
                                             !listremove(XuanTieVFeatures,
                                                         [FeatureVendorXTHeadVdot])),
                                           [TunePostRAScheduler]>;

// coprocessor exts omitted; ISA identical to c920v3 (not added).
def XUANTIE_C9203FDVT : RISCVProcessorModel<"xt-c9203fdvt",
                                            GenericOOOModel,
                                            !listconcat(
                                              !listremove(XuanTieC920Features,
                                                          [FeatureStdExtZicclsm]),
                                              XuanTieXTHeadFeatures,
                                              XuanTieVFeatures),
                                            [TunePostRAScheduler]>;

// Deprecated compatibility names for xt-c9202fdt and xt-c9202fdvt.
def : ProcessorAlias<"xt-c910v2", "xt-c9202fdt">;
def : ProcessorAlias<"xt-c920v2", "xt-c9202fdvt">;

defvar XuanTieC950Features = !listconcat(RVA23S64Features,
                                         [FeatureStdExtZabha,
                                          FeatureStdExtZacas,
                                          FeatureStdExtZama16b,
                                          FeatureStdExtZfh,
                                          FeatureStdExtZbc,
                                          FeatureStdExtZkr,
                                          FeatureStdExtZiccamoc,
                                          FeatureStdExtZicfilp,
                                          FeatureStdExtZicfiss,
                                          FeatureStdExtZalasr,
                                          FeatureUnalignedScalarMem,
                                          FeatureStdExtZvfh,
                                          FeatureStdExtZvfbfwma,
                                          FeatureVendorXTHeadVdot,
                                          FeatureStdExtZvl256b]);

// XuanTie C925/C930 series.
defvar XuanTieC925BaseFeatures =
    !listconcat(!listremove(XuanTieC950Features,
                            !listconcat(XuanTieVFeatures,
                                        [FeatureStdExtZvfhmin,
                                         FeatureStdExtZvbb,
                                         FeatureStdExtZvkt,
                                         FeatureStdExtZvl256b])),
                [FeatureStdExtZfbfmin]);
defvar XuanTieC925VFeatures = !listconcat(XuanTieVFeatures,
                                          [FeatureStdExtZvbb,
                                           FeatureStdExtZvkt]);
def XUANTIE_C9251FDT : RISCVProcessorModel<"xt-c9251fdt",
                                           GenericOOOModel,
                                           XuanTieC925BaseFeatures,
                                           [TunePostRAScheduler]>;

def XUANTIE_C9251FDVT : RISCVProcessorModel<"xt-c9251fdvt",
                                            GenericOOOModel,
                                            !listconcat(
                                                XuanTieC925BaseFeatures,
                                                XuanTieC925VFeatures),
                                            [TunePostRAScheduler]>;

def XUANTIE_C9251FDVKT : RISCVProcessorModel<"xt-c9251fdvkt",
                                             GenericOOOModel,
                                             !listconcat(
                                                 XuanTieC925BaseFeatures,
                                                 XuanTieC925VFeatures,
                                                 XuanTieVectorCryptoFeatures),
                                             [TunePostRAScheduler]>;

// ISA identical to xt-c9251fdt (vendor feature lists equal).
def XUANTIE_C9301FDT : RISCVProcessorModel<"xt-c9301fdt",
                                           GenericOOOModel,
                                           XuanTieC925BaseFeatures,
                                           [TunePostRAScheduler]>;

def XUANTIE_C9301FDVKT : RISCVProcessorModel<"xt-c9301fdvkt",
                                             GenericOOOModel,
                                             !listconcat(
                                                 XuanTieC950Features,
                                                 XuanTieVectorCryptoFeatures),
                                             [TunePostRAScheduler]>;

// XuanTie C950 series.
def XUANTIE_C9501FDVT : RISCVProcessorModel<"xt-c9501fdvt",
                                            GenericOOOModel,
                                            XuanTieC950Features,
                                            [TunePostRAScheduler]>;

def XUANTIE_C9501FDVKT : RISCVProcessorModel<"xt-c9501fdvkt",
                                             GenericOOOModel,
                                             !listconcat(XuanTieC950Features,
                                                         [FeatureStdExtZvbc32e,
                                                          FeatureStdExtZvkgs,
                                                          FeatureStdExtZvknc,
                                                          FeatureStdExtZvkng,
                                                          FeatureStdExtZvksc,
                                                          FeatureStdExtZvksg]),
                                             [TunePostRAScheduler]>;

def GAISLER_GR765 : RISCVProcessorModel<"gaisler-gr765",
                                        GaislerGR765Model,
                                        [Feature64Bit,
                                         FeatureStdExtI,
                                         FeatureStdExtZifencei,
                                         FeatureStdExtZicsr,
                                         FeatureStdExtZicntr,
                                         FeatureStdExtZihpm,
                                         FeatureStdExtM,
                                         FeatureStdExtA,
                                         FeatureStdExtF,
                                         FeatureStdExtD,
                                         FeatureStdExtC,
                                         FeatureStdExtB,
                                         FeatureStdExtZbc,
                                         FeatureStdExtZcb,
                                         FeatureStdExtZcmop,
                                         FeatureStdExtZfa,
                                         FeatureStdExtZfbfmin,
                                         FeatureStdExtZfh,
                                         FeatureStdExtZfhmin,
                                         FeatureStdExtZic64b,
                                         FeatureStdExtZicbom,
                                         FeatureStdExtZicfiss,
                                         FeatureStdExtZicond,
                                         FeatureStdExtZimop,
                                         FeatureStdExtZkn,
                                         FeatureStdExtZkt],
                                        [TunePostRAScheduler]>;

// clang-format on
