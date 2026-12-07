//===--------- llvm/unittests/Target/AMDGPU/AMDGPUUnitTests.cpp -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUUnitTests.h"
#include "AMDGPUGenSubtargetInfo.inc"
#include "AMDGPUTargetMachine.h"
#include "GCNSubtarget.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "gtest/gtest.h"

using namespace llvm;

static void initializeAMDGPUTarget() {
  LLVMInitializeAMDGPUTargetInfo();
  LLVMInitializeAMDGPUTarget();
  LLVMInitializeAMDGPUTargetMC();
}

void AMDGPUTestBase::SetUpTestSuite() { initializeAMDGPUTarget(); }

void AMDGPUCodeGenTestBase::SetUpTestSuite() { initializeAMDGPUTarget(); }

std::unique_ptr<GCNTargetMachine>
createAMDGPUTargetMachine(const Triple &TT, StringRef CPU, StringRef FS) {
  std::string Error;
  const Target *T = TargetRegistry::lookupTarget(TT, Error);
  if (!T)
    return nullptr;

  TargetOptions Options;
  return std::unique_ptr<GCNTargetMachine>(
      static_cast<GCNTargetMachine *>(T->createTargetMachine(
          TT, CPU, FS, Options, std::nullopt, std::nullopt)));
}

static cl::opt<bool> PrintCpuRegLimits(
    "print-cpu-reg-limits", cl::NotHidden, cl::init(false),
    cl::desc("force printing per AMDGPU CPU register limits"));

static bool checkMinMax(std::stringstream &OS, unsigned Occ, unsigned MinOcc,
                        unsigned MaxOcc,
                        std::function<unsigned(unsigned)> GetOcc,
                        std::function<unsigned(unsigned)> GetMinGPRs,
                        std::function<unsigned(unsigned)> GetMaxGPRs,
                        bool AllowUnreachable = false) {
  bool MinValid = true, MaxValid = true, RangeValid = true;
  unsigned MinGPRs = GetMinGPRs(Occ);
  unsigned MaxGPRs = GetMaxGPRs(Occ);
  unsigned RealOcc;

  bool Unreachable = MinGPRs >= MaxGPRs;
  if (Unreachable)
    RangeValid = false;
  else {
    RealOcc = GetOcc(MinGPRs);
    for (unsigned NumRegs = MinGPRs + 1; NumRegs <= MaxGPRs; ++NumRegs) {
      if (RealOcc != GetOcc(NumRegs)) {
        RangeValid = false;
        break;
      }
    }
  }

  if (RangeValid && RealOcc > MinOcc && RealOcc <= MaxOcc) {
    if (MinGPRs > 0 && GetOcc(MinGPRs - 1) <= RealOcc)
      MinValid = false;

    if (GetOcc(MaxGPRs + 1) >= RealOcc)
      MaxValid = false;
  }

  std::stringstream MinStr;
  MinStr << (MinValid ? ' ' : '<') << ' ' << std::setw(3) << MinGPRs << " (O"
         << GetOcc(MinGPRs) << ") " << (RangeValid ? ' ' : 'R');

  OS << std::left << std::setw(15) << MinStr.str() << std::setw(3) << MaxGPRs
     << " (O" << GetOcc(MaxGPRs) << ')' << (MaxValid ? "" : " >");

  // A coarse resource (SGPRs before GFX10) cannot realize every occupancy
  // level: an empty [min, max] window just means this level is unreachable,
  // which is not a min/max inconsistency.
  if (Unreachable && AllowUnreachable)
    return true;

  return MinValid && MaxValid && RangeValid;
}

static const std::pair<StringRef, StringRef> EmptyFS = {"", ""},
                                             W32FS = {"+wavefrontsize32",
                                                      "w32"},
                                             W64FS = {"+wavefrontsize64",
                                                      "w64"};

using TestFuncTy = function_ref<bool(std::stringstream &, unsigned,
                                     const GCNSubtarget &, bool)>;

static bool testAndRecord(std::stringstream &Table, const GCNSubtarget &ST,
                          TestFuncTy test, unsigned DynamicVGPRBlockSize) {
  bool Success = true;
  unsigned MaxOcc = ST.getMaxWavesPerEU();
  for (unsigned Occ = MaxOcc; Occ > 0; --Occ) {
    Table << std::right << std::setw(3) << Occ << "    ";
    Success = test(Table, Occ, ST, DynamicVGPRBlockSize) && Success;
    Table << '\n';
  }
  return Success;
}

static void testGPRLimits(const char *RegName, bool TestW32W64,
                          TestFuncTy test) {
  std::map<std::string, SmallVector<std::string>> TablePerCPUs;
  for (unsigned SubArch = Triple::FirstAMDGPUSubArch;
       SubArch <= Triple::LastAMDGPUSubArch; ++SubArch) {
    auto SubArchType = static_cast<Triple::SubArchType>(SubArch);
    StringRef CanonCPUName = AMDGPU::getArchNameFromSubArch(SubArchType);

    Triple TT(Triple::amdgpu, SubArchType);

    auto *FS = &EmptyFS;
    while (true) {
      auto TM = createAMDGPUTargetMachine(TT, /*CPU=*/"", FS->first);
      if (!TM)
        break;

      GCNSubtarget ST(TM->getTargetTriple(), std::string(TM->getTargetCPU()),
                      std::string(TM->getTargetFeatureString()), *TM);

      if (TestW32W64 &&
          ST.getFeatureBits().test(AMDGPU::FeatureWavefrontSize32))
        FS = &W32FS;

      std::stringstream Table;
      bool Success = testAndRecord(Table, ST, test, /*DynamicVGPRBlockSize=*/0);
      if (!Success || PrintCpuRegLimits)
        TablePerCPUs[Table.str()].push_back((CanonCPUName + FS->second).str());

      if (FS != &W32FS)
        break;

      FS = &W64FS;
    }
  }
  std::stringstream OS;
  for (auto &P : TablePerCPUs) {
    for (auto &CPUName : P.second)
      OS << ' ' << CPUName;
    OS << ":\nOcc    Min" << RegName << "        Max" << RegName << '\n'
       << P.first << '\n';
  }
  auto ErrStr = OS.str();
  EXPECT_TRUE(ErrStr.empty()) << ErrStr;
}

static void testDynamicVGPRLimits(llvm::Triple::SubArchType SubArch,
                                  StringRef FS, TestFuncTy test) {
  Triple TT(Triple::amdgpu, SubArch);
  auto TM = createAMDGPUTargetMachine(TT, /*CPU=*/"", FS);
  ASSERT_TRUE(TM) << "No target machine";

  GCNSubtarget ST(TT, TM->getTargetCPU(), FS, *TM);

  StringRef ArchName = AMDGPU::getArchNameFromSubArch(SubArch);
  auto testWithBlockSize = [&](unsigned DynamicVGPRBlockSize) {
    std::stringstream Table;
    bool Success = testAndRecord(Table, ST, test, DynamicVGPRBlockSize);
    EXPECT_TRUE(Success && !PrintCpuRegLimits)
        << ArchName << " dynamic VGPR block size " << DynamicVGPRBlockSize
        << ":\nOcc    MinVGPR        MaxVGPR\n"
        << Table.str() << '\n';
    // In dVGPR mode, max VGPR limits do not depend on occupancy:
    EXPECT_EQ(ST.getMaxNumVGPRs(1, DynamicVGPRBlockSize),
              ST.getMaxNumVGPRs(ST.getMaxWavesPerEU(), DynamicVGPRBlockSize));
    EXPECT_EQ(ST.getMinNumVGPRs(1, DynamicVGPRBlockSize), 0u);
    EXPECT_EQ(ST.getMinNumVGPRs(ST.getMaxWavesPerEU(), DynamicVGPRBlockSize),
              0u);
  };

  testWithBlockSize(16);
  testWithBlockSize(32);
}

TEST_F(AMDGPUTestBase, TestVGPRLimitsPerOccupancy) {
  auto test = [](std::stringstream &OS, unsigned Occ, const GCNSubtarget &ST,
                 unsigned DynamicVGPRBlockSize) {
    unsigned MaxVGPRNum = ST.getAddressableNumVGPRs(DynamicVGPRBlockSize);
    return checkMinMax(
        OS, Occ, ST.getOccupancyWithNumVGPRs(MaxVGPRNum, DynamicVGPRBlockSize),
        ST.getMaxWavesPerEU(),
        [&](unsigned NumGPRs) {
          return ST.getOccupancyWithNumVGPRs(NumGPRs, DynamicVGPRBlockSize);
        },
        [&](unsigned Occ) {
          return ST.getMinNumVGPRs(Occ, DynamicVGPRBlockSize);
        },
        [&](unsigned Occ) {
          return ST.getMaxNumVGPRs(Occ, DynamicVGPRBlockSize);
        });
  };

  testGPRLimits("VGPR", true, test);

  testDynamicVGPRLimits(Triple::AMDGPUSubArch1200, "+wavefrontsize32", test);
}

TEST_F(AMDGPUTestBase, TestSGPRLimitsPerOccupancy) {
  auto test = [](std::stringstream &OS, unsigned Occ, const GCNSubtarget &ST,
                 unsigned /*DynamicVGPRBlockSize*/) {
    unsigned MaxSGPRNum = ST.getAddressableNumSGPRs();
    return checkMinMax(
        OS, Occ, ST.getOccupancyWithNumSGPRs(MaxSGPRNum), ST.getMaxWavesPerEU(),
        [&](unsigned NumGPRs) { return ST.getOccupancyWithNumSGPRs(NumGPRs); },
        [&](unsigned Occ) { return ST.getMinNumSGPRs(Occ); },
        [&](unsigned Occ) {
          return ST.getMaxNumSGPRs(Occ, /*Addressable=*/true);
        },
        /*AllowUnreachable=*/true);
  };

  testGPRLimits("SGPR", false, test);
}

// Pre-RA SGPR pressure can exceed what a wave can allocate. The excess is
// spilled, so it must not lower the occupancy estimate further.
TEST_F(AMDGPUTestBase, TestSGPROccupancySaturates) {
  for (unsigned SubArch = Triple::FirstAMDGPUSubArch;
       SubArch <= Triple::LastAMDGPUSubArch; ++SubArch) {
    auto SubArchType = static_cast<Triple::SubArchType>(SubArch);
    auto TM = createAMDGPUTargetMachine(Triple(Triple::amdgpu, SubArchType),
                                        /*CPU=*/"", /*FS=*/"");
    if (!TM)
      continue;
    GCNSubtarget ST(TM->getTargetTriple(), std::string(TM->getTargetCPU()),
                    std::string(TM->getTargetFeatureString()), *TM);
    StringRef ArchName = AMDGPU::getArchNameFromSubArch(SubArchType);

    unsigned MaxNumSGPRs = ST.getMaxNumSGPRs(1, /*Addressable=*/false);
    unsigned Occ = ST.getOccupancyWithNumSGPRs(MaxNumSGPRs);
    for (unsigned NumSGPRs : {MaxNumSGPRs + 1, 2 * MaxNumSGPRs, 1024u})
      EXPECT_EQ(Occ, ST.getOccupancyWithNumSGPRs(NumSGPRs))
          << ArchName << " with " << NumSGPRs << " SGPRs";
  }
}

static void testAbsoluteLimits(llvm::Triple::SubArchType SubArch, StringRef FS,
                               unsigned DynamicVGPRBlockSize,
                               unsigned ExpectedMinOcc, unsigned ExpectedMaxOcc,
                               unsigned ExpectedMaxVGPRs) {
  Triple TT(Triple::amdgpu, SubArch);
  auto TM = createAMDGPUTargetMachine(TT, /*CPU=*/"", FS);
  ASSERT_TRUE(TM) << "No target machine";

  GCNSubtarget ST(TT, TM->getTargetCPU(), FS, *TM);

  StringRef ArchName = AMDGPU::getArchNameFromSubArch(SubArch);

  // Test function without attributes.
  LLVMContext Context;
  Module M("", Context);
  Function *Func =
      Function::Create(FunctionType::get(Type::getVoidTy(Context), false),
                       GlobalValue::ExternalLinkage, "testFunc", &M);
  Func->setCallingConv(CallingConv::AMDGPU_CS_Chain);
  Func->addFnAttr("amdgpu-flat-work-group-size", "1,32");

  std::string DVGPRBlockSize = std::to_string(DynamicVGPRBlockSize);
  if (DynamicVGPRBlockSize)
    Func->addFnAttr("amdgpu-dynamic-vgpr-block-size", DVGPRBlockSize);

  auto Range = ST.getWavesPerEU(*Func);
  EXPECT_EQ(ExpectedMinOcc, Range.first) << ArchName << ' ' << FS;
  EXPECT_EQ(ExpectedMaxOcc, Range.second) << ArchName << ' ' << FS;
  EXPECT_EQ(ExpectedMaxVGPRs, ST.getMaxNumVGPRs(*Func))
      << ArchName << ' ' << FS;
  EXPECT_EQ(ExpectedMaxVGPRs, ST.getAddressableNumVGPRs(DynamicVGPRBlockSize))
      << ArchName << ' ' << FS;

  // Function with requested 'amdgpu-waves-per-eu' in a valid range.
  Func->addFnAttr("amdgpu-waves-per-eu", "10,12");
  Range = ST.getWavesPerEU(*Func);
  EXPECT_EQ(10u, Range.first) << ArchName << ' ' << FS;
  EXPECT_EQ(12u, Range.second) << ArchName << ' ' << FS;
}

TEST_F(AMDGPUTestBase, TestOccupancyAbsoluteLimits) {
  // SubArch, Features, DynamicVGPRBlockSize; Expected MinOcc, MaxOcc, MaxVGPRs
  testAbsoluteLimits(Triple::AMDGPUSubArch1200, "+wavefrontsize32", 0, 1, 16,
                     256);
  testAbsoluteLimits(Triple::AMDGPUSubArch1200, "+wavefrontsize32", 16, 1, 16,
                     128);
  testAbsoluteLimits(Triple::AMDGPUSubArch1200, "+wavefrontsize32", 32, 1, 16,
                     256);
}

static const char *printSubReg(const TargetRegisterInfo &TRI, unsigned SubReg) {
  return SubReg ? TRI.getSubRegIndexName(SubReg) : "<none>";
}

TEST_F(AMDGPUTestBase, TestReverseComposeSubRegIndices) {
  auto TM = createAMDGPUTargetMachine(Triple("amdgpu9.00-amd-"), "", "");
  if (!TM)
    return;
  GCNSubtarget ST(TM->getTargetTriple(), std::string(TM->getTargetCPU()),
                  std::string(TM->getTargetFeatureString()), *TM);

  const SIRegisterInfo *TRI = ST.getRegisterInfo();

#define EXPECT_SUBREG_EQ(A, B, Expect)                                         \
  do {                                                                         \
    unsigned Reversed = TRI->reverseComposeSubRegIndices(A, B);                \
    EXPECT_EQ(Reversed, Expect)                                                \
        << printSubReg(*TRI, A) << ", " << printSubReg(*TRI, B) << " => "      \
        << printSubReg(*TRI, Reversed) << ", *" << printSubReg(*TRI, Expect);  \
  } while (0);

  EXPECT_SUBREG_EQ(AMDGPU::NoSubRegister, AMDGPU::sub0, AMDGPU::sub0);
  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::NoSubRegister, AMDGPU::sub0);

  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::sub0, AMDGPU::sub0);

  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::sub1, AMDGPU::sub1);
  EXPECT_SUBREG_EQ(AMDGPU::sub1, AMDGPU::sub0, AMDGPU::NoSubRegister);

  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1, AMDGPU::sub0, AMDGPU::sub0);
  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::sub0_sub1, AMDGPU::sub0_sub1);

  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1_sub2_sub3, AMDGPU::sub0_sub1,
                   AMDGPU::sub0_sub1);
  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1, AMDGPU::sub0_sub1_sub2_sub3,
                   AMDGPU::sub0_sub1_sub2_sub3);

  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1_sub2_sub3, AMDGPU::sub1_sub2,
                   AMDGPU::sub1_sub2);
  EXPECT_SUBREG_EQ(AMDGPU::sub1_sub2, AMDGPU::sub0_sub1_sub2_sub3,
                   AMDGPU::NoSubRegister);

  EXPECT_SUBREG_EQ(AMDGPU::sub1_sub2_sub3, AMDGPU::sub0_sub1_sub2_sub3,
                   AMDGPU::NoSubRegister);
  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1_sub2_sub3, AMDGPU::sub1_sub2_sub3,
                   AMDGPU::sub1_sub2_sub3);

  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::sub30, AMDGPU::NoSubRegister);
  EXPECT_SUBREG_EQ(AMDGPU::sub30, AMDGPU::sub0, AMDGPU::NoSubRegister);

  EXPECT_SUBREG_EQ(AMDGPU::sub0, AMDGPU::sub31, AMDGPU::NoSubRegister);
  EXPECT_SUBREG_EQ(AMDGPU::sub31, AMDGPU::sub0, AMDGPU::NoSubRegister);

  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1, AMDGPU::sub30, AMDGPU::NoSubRegister);
  EXPECT_SUBREG_EQ(AMDGPU::sub30, AMDGPU::sub0_sub1, AMDGPU::NoSubRegister);

  EXPECT_SUBREG_EQ(AMDGPU::sub0_sub1, AMDGPU::sub30_sub31,
                   AMDGPU::NoSubRegister);
  EXPECT_SUBREG_EQ(AMDGPU::sub30_sub31, AMDGPU::sub0_sub1,
                   AMDGPU::NoSubRegister);

  for (unsigned SubIdx0 = 1, LastSubReg = TRI->getNumSubRegIndices();
       SubIdx0 != LastSubReg; ++SubIdx0) {
    for (unsigned SubIdx1 = 1; SubIdx1 != LastSubReg; ++SubIdx1) {
      if (unsigned ForwardCompose =
              TRI->composeSubRegIndices(SubIdx0, SubIdx1)) {
        unsigned ReverseComposed =
            TRI->reverseComposeSubRegIndices(SubIdx0, ForwardCompose);
        EXPECT_EQ(ReverseComposed, SubIdx1);
      }

      if (unsigned ReverseCompose =
              TRI->reverseComposeSubRegIndices(SubIdx0, SubIdx1)) {
        unsigned Recompose = TRI->composeSubRegIndices(SubIdx0, ReverseCompose);
        EXPECT_EQ(Recompose, SubIdx1);
      }
    }
  }
}

TEST_F(AMDGPUTestBase, TestDefaultDepCtrEncodingPerSubtarget) {
  auto TM1010 = createAMDGPUTargetMachine(
      Triple(Triple::amdgpu, Triple::AMDGPUSubArch1010), "", "");
  auto TM1030 = createAMDGPUTargetMachine(
      Triple(Triple::amdgpu, Triple::AMDGPUSubArch1030), "", "");
  if (!TM1010 || !TM1030)
    return;
  const MCSubtargetInfo &STI1010 = TM1010->getMCSubtargetInfo();
  const MCSubtargetInfo &STI1030 = TM1030->getMCSubtargetInfo();

  EXPECT_EQ(AMDGPU::DepCtr::getDefaultDepCtrEncoding(STI1010), 0xff1f);
  EXPECT_EQ(AMDGPU::DepCtr::getDefaultDepCtrEncoding(STI1030), 0xff9f);
  EXPECT_EQ(AMDGPU::DepCtr::getDefaultDepCtrEncoding(STI1010), 0xff1f);
}

TEST_F(AMDGPUTestBase, TestGetNamedOperandIdx) {
  std::unique_ptr<const GCNTargetMachine> TM =
      createAMDGPUTargetMachine(Triple("amdgpu9.00-amd-"), "", "");
  if (!TM)
    return;
  const MCInstrInfo *MCII = TM->getMCInstrInfo();

  for (unsigned Opcode = 0, E = MCII->getNumOpcodes(); Opcode != E; ++Opcode) {
    const MCInstrDesc &Desc = MCII->get(Opcode);
    for (unsigned Idx = 0; Idx < Desc.getNumOperands(); ++Idx) {
      AMDGPU::OpName OpName = AMDGPU::getOperandIdxName(Opcode, Idx);
      if (OpName == AMDGPU::OpName::NUM_OPERAND_NAMES)
        continue;
      int16_t RetrievedIdx = AMDGPU::getNamedOperandIdx(Opcode, OpName);
      EXPECT_EQ(Idx, static_cast<unsigned>(RetrievedIdx))
          << "Opcode " << Opcode << " (" << MCII->getName(Opcode) << ')';
    }
  }
}
