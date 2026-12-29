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
  SubgroupScaledMatrixMultiplyAcc fp8MMA{16, 32, /*fp4=*/false};
  SubgroupScaledMatrixMultiplyAcc fp4MMA{16, 32, /*fp4=*/true};
  Subgroup2DBlockLoadInstruction loadNd;
  Subgroup2DBlockStoreInstruction storeNd;
  Subgroup2DBlockPrefetchInstruction prefetchNd;
  Subgroup1DBlockLoadInstruction blockLoad1D;
  StoreScatterInstruction storeScatter;
  LoadGatherInstruction loadGather;
};

struct Capabilities {
  const SubgroupMatrixMultiplyAcc *dpas;
  const SubgroupScaledMatrixMultiplyAcc *scaledMMA;
  BlockIOMemoryRestrictions blockIO;
};

// The Base family covers Xe-HPC (PVC), Xe2 (BMG, LNL), and Xe3 (PTL, WCL,
// NVL-S/U), which share default XeGPU instruction support and 2D block IO
// restrictions. Xe3p (IP 35.x: NVL-P, CRI) adds scaled DPAS and relaxes 2D
// block IO alignment/size restrictions to 4 bytes.
enum class Family { Unsupported, Base, Xe3p };
} // namespace

static const InstructionDescriptors &getDescriptors() {
  static const InstructionDescriptors insts;
  return insts;
}

static constexpr Family getFamily(unsigned major, unsigned minor) {
  if (major == kXe3pIpMajor)
    return Family::Xe3p;
  if (major == kXe2IpMajor || major == kXe3IpMajor ||
      (major == kXeHPCIpMajor &&
       (minor == kPVCIpMinor || minor == kPVCVgIpMinor)))
    return Family::Base;
  return Family::Unsupported;
}

static Capabilities getCapabilities(llvm::IntelGPU::GPUKind kind,
                                    Family family) {
  assert(family != Family::Unsupported && "expected supported family");
  const auto &desc = getDescriptors();
  Capabilities caps = family == Family::Xe3p
                          ? Capabilities{&desc.dpas,
                                         &desc.fp4MMA,
                                         {/*baseAddressAlignmentBytes=*/4,
                                          /*minBaseWidthBytes=*/4,
                                          /*baseWidthAlignmentBytes=*/4,
                                          /*minBasePitchBytes=*/4,
                                          /*basePitchAlignmentBytes=*/4}}
                          : Capabilities{&desc.dpas,
                                         nullptr,
                                         {/*baseAddressAlignmentBytes=*/64,
                                          /*minBaseWidthBytes=*/32,
                                          /*baseWidthAlignmentBytes=*/4,
                                          /*minBasePitchBytes=*/32,
                                          /*basePitchAlignmentBytes=*/16}};

  switch (kind) {
  case llvm::IntelGPU::GK_XE_PVC_VG:
    caps.dpas = nullptr; // IGC supportDpasInstruction()
    break;
  case llvm::IntelGPU::GK_XE_NVL_P:
    caps.scaledMMA = &desc.fp8MMA; // IGC hasFP4DPAS()
    break;
  default:
    break;
  }
  return caps;
}

// `parserName` is a static IntelGPUTargetParser.def literal ("xe-bmg-g21"); the
// chip name is its ocloc spelling ("bmg-g21").
static uArch makeUArch(llvm::IntelGPU::GPUKind kind, llvm::StringRef parserName,
                       Family family) {
  assert(parserName.starts_with("xe-") && "unexpected IntelGPU target name");
  const auto &desc = getDescriptors();
  Capabilities caps = getCapabilities(kind, family);
  llvm::SmallVector<const Instruction *, 8> instructions{
      &desc.loadNd,      &desc.storeNd,      &desc.prefetchNd,
      &desc.blockLoad1D, &desc.storeScatter, &desc.loadGather};
  if (caps.dpas)
    instructions.push_back(caps.dpas);
  if (caps.scaledMMA)
    instructions.push_back(caps.scaledMMA);
  return uArch(parserName.drop_front(3), kXeSubgroupSize,
               kXeGeneralPackedFormatBitSize, caps.blockIO, instructions);
}

const uArch *mlir::xegpu::uArch::getUArch(llvm::IntelGPU::GPUKind kind) {
  switch (kind) {
#define INTEL_GPU(NAME, KIND, MAJOR, MINOR, IGCA_TARGET, IGCA_FEATURE_SETS)    \
  case llvm::IntelGPU::GK_##KIND: {                                            \
    constexpr Family family = getFamily(MAJOR, MINOR);                         \
    if (family == Family::Unsupported)                                         \
      return nullptr;                                                          \
    static const uArch instance =                                              \
        makeUArch(llvm::IntelGPU::GK_##KIND, NAME, family);                    \
    return &instance;                                                          \
  }
#include "llvm/TargetParser/IntelGPUTargetParser.def"
  // Compatibility targets have no IP version; map supported families
  // explicitly rather than via IGCA target numbers (IGCA 60 spans Xe3 & Xe3p).
  case llvm::IntelGPU::GK_XE_BMG: {
    static const uArch instance =
        makeUArch(llvm::IntelGPU::GK_XE_BMG, "xe-bmg", Family::Base);
    return &instance;
  }
  case llvm::IntelGPU::GK_XE_PTL: {
    static const uArch instance =
        makeUArch(llvm::IntelGPU::GK_XE_PTL, "xe-ptl", Family::Base);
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
  return getUArch(llvm::IntelGPU::parseArch(name));
}

const uArch *mlir::xegpu::uArch::getUArch(uint32_t ipVersion) {
  return getUArch(
      llvm::IntelGPU::parseArch(llvm::IntelGPU::getArchName(ipVersion)));
}
