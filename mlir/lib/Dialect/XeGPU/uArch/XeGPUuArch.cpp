//===- XeGPUuArch.cpp - Chip name to XeGPU uArch mapping ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/XeGPU/uArch/uArchCommon.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/TargetParser/IntelGPUTargetParser.h"

using namespace mlir::xegpu::uArch;

constexpr unsigned kXeHPCIpMajor = 12;
constexpr unsigned kPVCIpMinor = 60;
constexpr unsigned kPVCVgIpMinor = 61;
constexpr unsigned kXe2IpMajor = 20;
constexpr unsigned kXe3IpMajor = 30;
constexpr unsigned kXe3pIpMajor = 35;

constexpr int kXeSubgroupSize = 16;
constexpr unsigned kXeGeneralPackedFormatBitSize = 32;

namespace {
// Shared instruction descriptors across Xe-HPC / Xe2 / Xe3 / Xe3p.
struct InstructionDescriptors {
  SubgroupMatrixMultiplyAcc dpas{16, 32};
  SubgroupScaledMatrixMultiplyAcc dpasMx{16, 32};
  Subgroup2DBlockLoadInstruction loadNd;
  Subgroup2DBlockStoreInstruction storeNd;
  Subgroup2DBlockPrefetchInstruction prefetchNd;
  StoreScatterInstruction storeScatter;
  LoadGatherInstruction loadGather;

  llvm::SmallVector<const Instruction *, 7> getBaseInstructions() const {
    return {&dpas, &loadNd, &storeNd, &prefetchNd, &storeScatter, &loadGather};
  }
};
} // namespace

static const InstructionDescriptors &getInstructionDescriptors() {
  static const InstructionDescriptors insts;
  return insts;
}

namespace {
// The base profile covers Xe-HPC (PVC), Xe2 (BMG, LNL), and Xe3 (PTL, WCL,
// NVL-S/U), which share identical XeGPU instruction support and 2D block IO
// restrictions. Xe3p (IP 35.x: NVL-P, CRI) adds scaled DPAS and relaxes 2D
// block IO alignment/size restrictions to 4 bytes.
enum class Profile { Unsupported, Base, Xe3p };
} // namespace

static constexpr Profile getProfile(unsigned major, unsigned minor) {
  if (major == kXe3pIpMajor)
    return Profile::Xe3p;
  if (major == kXe2IpMajor || major == kXe3IpMajor ||
      (major == kXeHPCIpMajor &&
       (minor == kPVCIpMinor || minor == kPVCVgIpMinor)))
    return Profile::Base;
  return Profile::Unsupported;
}

// `parserName` is a static IntelGPUTargetParser.def literal ("xe-bmg-g21"); the
// chip name is its ocloc spelling ("bmg-g21").
static uArch makeUArch(llvm::StringRef parserName, Profile profile) {
  assert(parserName.starts_with("xe-") && "unexpected IntelGPU target name");
  const auto &insts = getInstructionDescriptors();
  auto instructions = insts.getBaseInstructions();
  BlockIOMemoryRestrictions restrictions{/*baseAddressAlignmentBytes=*/64,
                                         /*minBaseWidthBytes=*/32,
                                         /*baseWidthAlignmentBytes=*/4,
                                         /*minBasePitchBytes=*/32,
                                         /*basePitchAlignmentBytes=*/16};
  if (profile == Profile::Xe3p) {
    instructions.push_back(&insts.dpasMx);
    restrictions = {/*baseAddressAlignmentBytes=*/4, /*minBaseWidthBytes=*/4,
                    /*baseWidthAlignmentBytes=*/4, /*minBasePitchBytes=*/4,
                    /*basePitchAlignmentBytes=*/4};
  }
  return uArch(parserName.drop_front(3), kXeSubgroupSize,
               kXeGeneralPackedFormatBitSize, restrictions, instructions);
}

static const uArch *getUArchForGPUKind(llvm::IntelGPU::GPUKind kind) {
  switch (kind) {
#define INTEL_GPU(NAME, KIND, MAJOR, MINOR, IGCA_TARGET, IGCA_FEATURE_SETS)    \
  case llvm::IntelGPU::GK_##KIND: {                                            \
    constexpr Profile profile = getProfile(MAJOR, MINOR);                      \
    if (profile == Profile::Unsupported)                                       \
      return nullptr;                                                          \
    static const uArch instance = makeUArch(NAME, profile);                    \
    return &instance;                                                          \
  }
#include "llvm/TargetParser/IntelGPUTargetParser.def"
  // Compatibility targets have no IP version; map supported families
  // explicitly rather than via IGCA target numbers (IGCA 60 spans Xe3 & Xe3p).
  case llvm::IntelGPU::GK_XE_BMG: {
    static const uArch instance = makeUArch("xe-bmg", Profile::Base);
    return &instance;
  }
  case llvm::IntelGPU::GK_XE_PTL: {
    static const uArch instance = makeUArch("xe-ptl", Profile::Base);
    return &instance;
  }
  default:
    return nullptr;
  }
}

const uArch *mlir::xegpu::uArch::getUArch(llvm::StringRef chipName) {
  llvm::SmallString<32> name("xe-");
  for (char c : chipName)
    name.push_back(c == '_' ? '-' : llvm::toLower(c));
  // ocloc accepts "lnl", whereas IntelGPUTargetParser.def only defines
  // "xe-lnl-m".
  if (name == "xe-lnl")
    name = "xe-lnl-m";
  return getUArchForGPUKind(llvm::IntelGPU::parseArch(name));
}

const uArch *mlir::xegpu::uArch::getUArch(uint32_t ipVersion) {
  return getUArchForGPUKind(
      llvm::IntelGPU::parseArch(llvm::IntelGPU::getArchName(ipVersion)));
}
