// RUN: llvm-tblgen -gen-riscv-target-def -I %p/../../include %s | FileCheck %s
// RUN: not llvm-tblgen -gen-riscv-target-def -DDUPLICATE -I %p/../../include %s 2>&1 | FileCheck %s --check-prefix=DUPLICATE
// RUN: not llvm-tblgen -gen-riscv-target-def -DBAD_ALIAS -I %p/../../include %s 2>&1 | FileCheck %s --check-prefix=BAD-ALIAS
// RUN: not llvm-tblgen -gen-riscv-target-def -DDUPLICATE_PROCESSOR -I %p/../../include %s 2>&1 | FileCheck %s --check-prefix=DUP-PROC
// RUN: not llvm-tblgen -gen-riscv-target-def -DDUPLICATE_ALIAS -I %p/../../include %s 2>&1 | FileCheck %s --check-prefix=DUP-ALIAS

include "llvm/Target/Target.td"

class RISCVExtension<string name, int major, int minor, string desc,
                     list<SubtargetFeature> implies = [],
                     string fieldname = !subst("Feature", "Has", NAME),
                     string value = "true">
    : SubtargetFeature<name, fieldname, value, desc, implies> {
  int MajorVersion = major;
  int MinorVersion = minor;
  bit Experimental = false;
}

class RISCVExtensionBitmask<bits<3> groupID, int bitPos> {
  int GroupID = groupID;
  int BitPos = bitPos;
}

class RISCVExperimentalExtension<string name, int major, int minor, string desc,
                                 list<RISCVExtension> implies = [],
                                 string fieldname = !subst("Feature", "Has", NAME),
                                 string value = "true">
    : RISCVExtension<"experimental-"#name, major, minor, desc, implies,
                     fieldname, value> {
  let Experimental = true;
}

class RISCVTuneFeature<string name, string pos_directive, string neg_directive,
                       string field_name, string value, string description,
                       list<RISCVTuneFeature> implied_features = []>
    : SubtargetFeature<name, field_name, value, description> {
  let Implies = implied_features;

  string PositiveDirectiveName = pos_directive;
  string NegativeDirectiveName = neg_directive;
}
class RISCVSimpleTuneFeature<string name, string field_name, string value,
                             string description,
                             list<RISCVTuneFeature> implied_features = []>
    : RISCVTuneFeature<name, name, "no-"#name, field_name, value, description,
                       implied_features>;

def FeatureStdExtI
    : RISCVExtension<"i", 2, 1,
                     "'I' (Base Integer Instruction Set)">,
      RISCVExtensionBitmask<0, 8>;

def FeatureStdExtZicsr
    : RISCVExtension<"zicsr", 2, 0,
                     "'zicsr' (CSRs)">;

def FeatureStdExtZifencei
    : RISCVExtension<"zifencei", 2, 0,
                     "'Zifencei' (fence.i)">;

def FeatureStdExtF
    : RISCVExtension<"f", 2, 2,
                     "'F' (Single-Precision Floating-Point)",
                     [FeatureStdExtZicsr]>,
      RISCVExtensionBitmask<0, 5>;

def FeatureStdExtZidummy
    : RISCVExperimentalExtension<"zidummy", 0, 1,
                                 "Dummy">;

def Feature32Bit
    : SubtargetFeature<"32bit", "IsRV32", "true", "Implements RV32">;
def Feature64Bit
    : SubtargetFeature<"64bit", "IsRV64", "true", "Implements RV64">;

// Dummy feature that isn't an extension.
def FeatureDummy
    : SubtargetFeature<"dummy", "Dummy", "true", "Dummy">;

class RISCVProfile<string name, list<SubtargetFeature> features>
    : SubtargetFeature<name, "Is" # NAME, "true",
                       "RISC-V " # name # " profile", features> {
  bit Experimental = false;
}
class RISCVExperimentalProfile<string name, list<SubtargetFeature> features>
    : RISCVProfile<"experimental-"#name, features> {
  let Experimental = true;
}

def RVI20U32 : RISCVProfile<"rvi20u32", [Feature32Bit, FeatureStdExtI]>;
def RVI20U64 : RISCVProfile<"rvi20u64", [Feature64Bit, FeatureStdExtI]>;
def ProfileDummy : RISCVProfile<"dummy", [Feature64Bit, FeatureStdExtI,
                                          FeatureStdExtF, FeatureStdExtZidummy]>;
def RVI99U64 : RISCVExperimentalProfile<"rvi99u64", [Feature64Bit, FeatureStdExtI]>;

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

class RISCVTuneProcessorModel<string n,
                              SchedMachineModel m,
                              list<SubtargetFeature> tunef = [],
                              list<SubtargetFeature> f = []>
    : ProcessorModel<n, m, f, tunef> {
  list<RISCVTuneFeature> ConfigurableTuneFeatures = [];
}

def GENERIC_RV32 : RISCVProcessorModel<"generic-rv32",
                                       NoSchedModel,
                                       [Feature32Bit,
                                        FeatureStdExtI]>;
def GENERIC_RV64 : RISCVProcessorModel<"generic-rv64",
                                       NoSchedModel,
                                       [Feature64Bit,
                                        FeatureStdExtI]>;
def GENERIC : RISCVTuneProcessorModel<"generic", NoSchedModel>;


def ROCKET_RV32 : RISCVProcessorModel<"rocket-rv32",
                                      NoSchedModel,
                                      [Feature32Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZicsr,
                                       FeatureStdExtZidummy,
                                       FeatureDummy]>;
def ROCKET_RV64 : RISCVProcessorModel<"rocket-rv64",
                                      NoSchedModel,
                                      [Feature64Bit,
                                       FeatureStdExtI,
                                       FeatureStdExtZifencei,
                                       FeatureStdExtZicsr,
                                       FeatureStdExtZidummy,
                                       FeatureDummy]>;
def ROCKET : RISCVTuneProcessorModel<"rocket",
                                     NoSchedModel>;

def : ProcessorAlias<"alias-of-rocket-rv64", "rocket-rv64">;
def : ProcessorAlias<"alias-of-generic-rv32", "generic-rv32">;

// CHECK:      #ifdef GET_SUPPORTED_EXTENSIONS
// CHECK-NEXT: #undef GET_SUPPORTED_EXTENSIONS

// CHECK:      static const RISCVSupportedExtension SupportedExtensions[] = {
// CHECK-NEXT:     {{{[0-9]+}} /*f*/, {2, 2}},
// CHECK-NEXT:     {{{[0-9]+}} /*i*/, {2, 1}},
// CHECK-NEXT:     {{{[0-9]+}} /*zicsr*/, {2, 0}},
// CHECK-NEXT:     {{{[0-9]+}} /*zifencei*/, {2, 0}},
// CHECK-NEXT: };

// CHECK:      static const RISCVSupportedExtension SupportedExperimentalExtensions[] = {
// CHECK-NEXT:     {{{[0-9]+}} /*zidummy*/, {0, 1}},
// CHECK-NEXT: };

// CHECK:      #endif // GET_SUPPORTED_EXTENSIONS

// CHECK:      #ifdef GET_IMPLIED_EXTENSIONS
// CHECK-NEXT: #undef GET_IMPLIED_EXTENSIONS

// CHECK:      static constexpr ImpliedExtsEntry ImpliedExts[] = {
// CHECK-NEXT:       {{{[0-9]+}} /*f*/, {{[0-9]+}} /*zicsr*/},
// CHECK-NEXT: };

// CHECK:      #endif // GET_IMPLIED_EXTENSIONS

// CHECK: #ifdef GET_RISCVExtensionBitmaskTable_IMPL
// CHECK-EMPTY:
// CHECK-NEXT: static const RISCVExtensionBitmask ExtensionBitmask[]={
// CHECK-NEXT:     {{{[0-9]+}} /*f*/, 0, 5ULL},
// CHECK-NEXT:     {{{[0-9]+}} /*i*/, 0, 8ULL},
// CHECK-NEXT: };
// CHECK-EMPTY:
// CHECK-NEXT: #undef GET_RISCVExtensionBitmaskTable_IMPL
// CHECK-NEXT: #endif // GET_RISCVExtensionBitmaskTable_IMPL

// CHECK:      #ifdef GET_SUPPORTED_PROFILES
// CHECK-NEXT: #undef GET_SUPPORTED_PROFILES

// CHECK:      static constexpr RISCVProfile SupportedProfiles[] = {
// CHECK-NEXT:     {"dummy","rv64i2p1_f2p2_zidummy0p1"},
// CHECK-NEXT:     {"rvi20u32","rv32i2p1"},
// CHECK-NEXT:     {"rvi20u64","rv64i2p1"},
// CHECK-NEXT: };

// CHECK:      static constexpr RISCVProfile SupportedExperimentalProfiles[] = {
// CHECK-NEXT:     {"rvi99u64","rv64i2p1"},
// CHECK-NEXT: };

// CHECK:      #endif // GET_SUPPORTED_PROFILES

// CHECK:      #ifndef PROC
// CHECK-NEXT: #define PROC(ENUM, NAME, DEFAULT_MARCH, FAST_SCALAR_UNALIGN, FAST_VECTOR_UNALIGN, MVENDORID, MARCHID, MIMPID)
// CHECK-NEXT: #endif

// CHECK:      PROC(GENERIC_RV32, {"generic-rv32"}, {"rv32i2p1"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
// CHECK-NEXT: PROC(GENERIC_RV64, {"generic-rv64"}, {"rv64i2p1"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
// CHECK-NEXT: PROC(ROCKET_RV32, {"rocket-rv32"}, {"rv32i2p1_zicsr2p0_zidummy0p1_zifencei2p0"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)
// CHECK-NEXT: PROC(ROCKET_RV64, {"rocket-rv64"}, {"rv64i2p1_zicsr2p0_zidummy0p1_zifencei2p0"}, 0, 0, 0x00000000, 0x0000000000000000, 0x0000000000000000)

// CHECK: #undef PROC

// CHECK:      #ifndef TUNE_PROC
// CHECK-NEXT: #define TUNE_PROC(ENUM, NAME)
// CHECK-NEXT: #endif

// CHECK: TUNE_PROC(GENERIC, "generic")
// CHECK-NEXT: TUNE_PROC(ROCKET, "rocket")

// CHECK: #undef TUNE_PROC

// CHECK:      #ifdef GET_CPU_ALIASES
// CHECK-NEXT: #undef GET_CPU_ALIASES
// CHECK-EMPTY:
// CHECK-NEXT: static constexpr std::array<RISCVCPUAlias, 2> CPUAliases = {{[{][{]}}
// CHECK-NEXT:     {"alias-of-generic-rv32", "generic-rv32"},
// CHECK-NEXT:     {"alias-of-rocket-rv64", "rocket-rv64"},
// CHECK-NEXT: }};
// CHECK-EMPTY:
// CHECK-NEXT: #endif // GET_CPU_ALIASES

#ifdef DUPLICATE
def TuneFeatureBar : RISCVTuneFeature<"bar", "abc", "def", "HasBar", "true", "TBA">;

def TuneFeatureFoo : RISCVTuneFeature<"foo", "xyz", "abc", "HasFoo", "true", "TBA">;

// DUPLICATE: error: RISC-V tune feature negative directive 'abc' was already defined
// DUPLICATE-NEXT: def TuneFeatureFoo
// DUPLICATE: note: Previously defined here
// DUPLICATE-NEXT: def TuneFeatureBar
#endif

#ifdef BAD_ALIAS
// BAD-ALIAS: error: Alias 'bad-alias' references a non-existent RISCVProcessorModel 'missing-cpu'
def : ProcessorAlias<"bad-alias", "missing-cpu">;
#endif

#ifdef DUPLICATE_PROCESSOR
// DUP-PROC: error: Alias 'rocket-rv32' duplicates an existing RISCVProcessorModel
def : ProcessorAlias<"rocket-rv32", "generic-rv32">;
#endif

#ifdef DUPLICATE_ALIAS
def DupAliasA : ProcessorAlias<"dup-alias", "generic-rv32">;
// DUP-ALIAS: error: Alias 'dup-alias' duplicates an existing ProcessorAlias
def DupAliasB : ProcessorAlias<"dup-alias", "rocket-rv32">;
#endif
