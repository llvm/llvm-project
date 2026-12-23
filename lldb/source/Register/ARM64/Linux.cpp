//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM64/Linux.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/ARM64/Schema.h"
#include "lldb/Register/RegisterTypeFlags.h"
#include "llvm/ADT/STLExtras.h"

#include <algorithm>
#include <cassert>
#include <iterator>

namespace reg_ids = lldb_private::registers::arm64::id;

using namespace lldb_private;

namespace {
namespace OSLayout = registers::arm64::linux_;
using SVEFormat = OSLayout::SVEFormat;
} // namespace

registers::arm64::TypeFeatures
lldb_private::registers::arm64::linux_::DecodeRegisterFeatures(
    uint64_t hwcap, uint64_t hwcap2) {
  registers::arm64::TypeFeatures features;
  features.fp16 = (hwcap & (1ULL << 9)) && (hwcap & (1ULL << 10));
  features.dit = hwcap & (1ULL << 24);
  features.ssbs = hwcap & (1ULL << 28);
  features.gcs = hwcap & (1ULL << 32);
  features.bti = hwcap2 & (1ULL << 17);
  features.mte = hwcap2 & (1ULL << 18);
  features.afp = hwcap2 & (1ULL << 20);
  features.sme = hwcap2 & (1ULL << 23);
  features.ebf16 = hwcap2 & (1ULL << 32);
  features.fpmr = hwcap2 & (1ULL << 48);
  features.poe = hwcap2 & (1ULL << 63);

  return features;
}

namespace {

llvm::Expected<RegisterSchema::SP>
BuildSchema(Flags features, uint32_t sve_vq, uint32_t za_vq,
            const registers::arm64::TypeFeatures *type_features,
            uint64_t hwcap3, const RegisterSchema *previous = nullptr) {
  auto cpu_or_error = registers::arm64::CreateSchema(
      registers::arm64::Config{features, sve_vq, za_vq, type_features});
  if (!cpu_or_error)
    return cpu_or_error.takeError();
  auto &cpu = *cpu_or_error;
  std::vector<RegisterDescriptor> regs(cpu->GetRegisters().begin(),
                                       cpu->GetRegisters().end());
  std::vector<RegisterGroup> groups(cpu->GetGroups().begin(),
                                    cpu->GetGroups().end());
  RegisterSchema::OwnedTypes types(cpu->GetOwnedTypes().begin(),
                                   cpu->GetOwnedTypes().end());

  auto add = [&](RegisterID id, const char *name, const char *group_name,
                 const char *short_name, const RegisterType *type = nullptr) {
    RegisterDescriptor reg;
    reg.id = id;
    reg.name = name;
    reg.byte_size = 8;
    reg.encoding = lldb::eEncodingUint;
    reg.format = lldb::eFormatHex;
    reg.type = type;

    auto group = llvm::find_if(groups, [&](const auto &group) {
      return group.short_name == short_name;
    });
    if (group == groups.end()) {
      groups.push_back({group_name, short_name, {}});
      group = std::prev(groups.end());
    }

    group->registers.push_back(id);
    regs.push_back(std::move(reg));
  };

  if (features.AnySet(registers::arm64::eRegsetMaskPAuth)) {
    add(registers::arm64::pauth::DataMask, "data_mask",
        "Pointer Authentication Registers", "pauth");
    add(registers::arm64::pauth::CodeMask, "code_mask",
        "Pointer Authentication Registers", "pauth");
  }

  if (features.AnySet(registers::arm64::eRegsetMaskMTE)) {
    const RegisterType *type = nullptr;

    if (type_features && type_features->mte) {
      auto tcf = std::make_shared<RegisterTypeEnum>(
          "tcf_enum", RegisterTypeEnum::Enumerators{{0, "TCF_NONE"},
                                                    {1, "TCF_SYNC"},
                                                    {2, "TCF_ASYNC"},
                                                    {3, "TCF_ASYMM"}});
      std::vector<RegisterTypeFlags::Field> fields;
      if (hwcap3 & (1ULL << 1))
        fields.push_back({"STORE_ONLY", 19});

      fields.insert(fields.end(), {{"TAGS", 3, 18},
                                   {"TCF", 1, 2, tcf.get()},
                                   {"TAGGED_ADDR_ENABLE", 0}});

      auto control =
          std::make_shared<RegisterTypeFlags>("mte_ctrl_flags", 8, fields);
      type = control.get();
      types.push_back(std::move(tcf));
      types.push_back(std::move(control));
    }

    add(OSLayout::id::MTE_CTRL, "mte_ctrl", "MTE Control Register", "mte",
        type);
  }

  if (features.AnySet(registers::arm64::eRegsetMaskGCS)) {
    const RegisterType *type = nullptr;

    if (type_features && type_features->gcs) {
      auto control = std::make_shared<RegisterTypeFlags>(
          "gcs_features_flags", 8,
          std::vector<RegisterTypeFlags::Field>{
              {"PUSH", 2}, {"WRITE", 1}, {"ENABLE", 0}});
      type = control.get();
      types.push_back(std::move(control));
    }

    add(OSLayout::id::GCS_FEATURES_ENABLED, "gcs_features_enabled",
        "Guarded Control Stack Registers", "gcs", type);
    add(OSLayout::id::GCS_FEATURES_LOCKED, "gcs_features_locked",
        "Guarded Control Stack Registers", "gcs", type);
  }

  // Keep the established Linux presentation order while identities remain
  // stable.
  llvm::sort(regs, [](const auto &a, const auto &b) { return a.id < b.id; });

  for (size_t i = 0; i < regs.size(); ++i)
    regs[i].numbers[lldb::eRegisterKindLLDB] = i;

  for (auto &group : groups)
    llvm::sort(group.registers);

  llvm::sort(groups, [](const auto &a, const auto &b) {
    return a.registers.front() < b.registers.front();
  });

  if (previous) {
    // Vector-length changes preserve immutable scalar type nodes and their
    // UIDs.
    types.assign(previous->GetOwnedTypes().begin(),
                 previous->GetOwnedTypes().end());

    for (auto &reg : regs)
      if (const auto *old = previous->Find(reg.id))
        reg.type = old->type;
  }

  return RegisterSchema::Create(std::move(regs), std::move(groups),
                                std::move(types));
}

} // namespace

llvm::Expected<RegisterLayout>
registers::arm64::linux_::CreateLayout(const OSLayout::Config &config,
                                       const RegisterSchema *previous) {
  if (!registers::arm64::Config::VectorSizeIsValid(config.sve_vq) ||
      !registers::arm64::Config::VectorSizeIsValid(config.za_vq))
    return llvm::createStringError("invalid Arm vector length");

  auto type_features = DecodeRegisterFeatures(config.hwcap, config.hwcap2);
  auto description_or_error =
      BuildSchema(config.features, config.sve_vq, config.za_vq, &type_features,
                  config.hwcap3, previous);
  if (!description_or_error)
    return description_or_error.takeError();
  auto &description = *description_or_error;
  RegisterLayoutBuilder builder(description, config.order);
  const SVEState state =
      config.features.AnySet(registers::arm64::eRegsetMaskSVE |
                             registers::arm64::eRegsetMaskSSVE)
          ? config.sve_state
          : SVEState::Disabled;
  const uint32_t sve_vq = std::max(1u, config.sve_vq);

  const bool full = state == OSLayout::SVEState::Full ||
                    state == OSLayout::SVEState::Streaming;
  const bool sve_fp = state == OSLayout::SVEState::FPSIMD;

  for (auto entry :
       {RegisterBufferSpec{OSLayout::buffer::GPR, GPRSize},
        {OSLayout::buffer::FPR, FPRSize},
        {OSLayout::buffer::SVE,
         SVEFormat::PTraceSize(sve_vq, full ? SVEFormat::ptrace_regs_sve
                                            : SVEFormat::ptrace_regs_fpsimd)},
        {OSLayout::buffer::PAC, sizeof(OSLayout::PAuthMasks)},
        {OSLayout::buffer::MTE, sizeof(OSLayout::MTEControl)},
        {OSLayout::buffer::TLS, sizeof(OSLayout::TLSRegisters)},
        {OSLayout::buffer::SMEControl, sizeof(OSLayout::SMERegisters)},
        {OSLayout::buffer::ZT, sizeof(OSLayout::ZTRegister)},
        {OSLayout::buffer::FPMR, sizeof(OSLayout::FPMRRegister)},
        {OSLayout::buffer::GCS, sizeof(OSLayout::GCSRegisters)},
        {OSLayout::buffer::POE, sizeof(OSLayout::POERegister)}})
    builder.AddBuffer(entry.id, entry.byte_size);

  if (auto *za = description->Find(reg_ids::ZA))
    builder.AddBuffer(OSLayout::buffer::ZA,
                      sizeof(SVEFormat::user_za_header) + za->byte_size);

  const auto get_location =
      [&](const RegisterDescriptor &reg) -> std::optional<RegisterLocation> {
    const auto stored = [&](RegisterBufferID buffer, uint32_t offset,
                            uint32_t size = 0) {
      return RegisterLocation::InBuffer(buffer, offset,
                                        size ? size : reg.byte_size,
                                        size && size < reg.byte_size);
    };
    const auto zero = [&] {
      return RegisterLocation::Constant(std::vector<uint8_t>(reg.byte_size));
    };

    if (reg.id <= RegisterID{reg_ids::gpr_cpsr})
      return stored(OSLayout::buffer::GPR, static_cast<uint32_t>(reg.id) * 8);
    if (reg.id <= RegisterID{reg_ids::gpr_w28})
      return stored(OSLayout::buffer::GPR,
                    (static_cast<uint32_t>(reg.id) - reg_ids::gpr_w0) * 8 +
                        (config.order == lldb::eByteOrderBig ? 4 : 0));
    if (reg.id <= RegisterID{reg_ids::fpu_fpcr}) {
      RegisterBufferID buffer =
          full || sve_fp ? OSLayout::buffer::SVE : OSLayout::buffer::FPR;
      uint32_t offset;
      if (reg.id == RegisterID{reg_ids::fpu_fpsr})
        offset = full ? SVEFormat::PTraceFPSROffset(sve_vq)
                      : (sve_fp ? 16 : 0) + 512;
      else if (reg.id == RegisterID{reg_ids::fpu_fpcr})
        offset = full ? SVEFormat::PTraceFPCROffset(sve_vq)
                      : (sve_fp ? 16 : 0) + 516;
      else {
        uint32_t i = reg.id >= RegisterID{reg_ids::fpu_d0}
                         ? static_cast<uint32_t>(reg.id) - reg_ids::fpu_d0
                     : reg.id >= RegisterID{reg_ids::fpu_s0}
                         ? static_cast<uint32_t>(reg.id) - reg_ids::fpu_s0
                         : static_cast<uint32_t>(reg.id) - reg_ids::fpu_v0;
        offset = full ? SVEFormat::PTraceZRegOffset(sve_vq, i)
                      : (sve_fp ? 16 : 0) + i * 16;
        if (!full && config.order == lldb::eByteOrderBig)
          offset += 16 - reg.byte_size;
      }

      return stored(buffer, offset);
    }
    if (reg.id == RegisterID{reg_ids::sve_vg}) {
      std::vector<uint8_t> bytes(8);
      uint64_t vg = state == OSLayout::SVEState::Disabled ? 0 : sve_vq * 2;

      for (uint32_t i = 0; i < 8; ++i)
        bytes[config.order == lldb::eByteOrderBig ? 7 - i : i] = vg >> (8 * i);

      return RegisterLocation::Constant(std::move(bytes));
    }
    if (reg.id <= RegisterID{reg_ids::sve_z31}) {
      uint32_t i = static_cast<uint32_t>(reg.id) - reg_ids::sve_z0;
      return stored(full || sve_fp ? OSLayout::buffer::SVE
                                   : OSLayout::buffer::FPR,
                    full ? SVEFormat::PTraceZRegOffset(sve_vq, i)
                         : (sve_fp ? 16 : 0) + i * 16,
                    full ? 0 : 16);
    }
    if (reg.id <= RegisterID{reg_ids::sve_ffr}) {
      if (full)
        return stored(
            OSLayout::buffer::SVE,
            reg.id == RegisterID{reg_ids::sve_ffr}
                ? SVEFormat::PTraceFFROffset(sve_vq)
                : SVEFormat::PTracePRegOffset(
                      sve_vq, static_cast<uint32_t>(reg.id) - reg_ids::sve_p0));
      return zero();
    }
    if (reg.id == pauth::DataMask)
      return stored(OSLayout::buffer::PAC, 0);
    if (reg.id == pauth::CodeMask)
      return stored(OSLayout::buffer::PAC, 8);
    if (reg.id == id::MTE_CTRL)
      return stored(OSLayout::buffer::MTE, 0);
    if (reg.id == reg_ids::TPIDR)
      return stored(OSLayout::buffer::TLS, 0);
    if (reg.id == reg_ids::TPIDR2)
      return stored(OSLayout::buffer::TLS, 8);
    if (reg.id == reg_ids::SVCR)
      return stored(OSLayout::buffer::SMEControl, 0);
    if (reg.id == reg_ids::SVG)
      return stored(OSLayout::buffer::SMEControl, 8);
    if (reg.id == reg_ids::ZA)
      return stored(OSLayout::buffer::ZA, sizeof(SVEFormat::user_za_header));
    if (reg.id == reg_ids::ZT0)
      return stored(OSLayout::buffer::ZT, 0);
    if (reg.id == reg_ids::FPMR)
      return stored(OSLayout::buffer::FPMR, 0);
    if (reg.id == id::GCS_FEATURES_ENABLED)
      return stored(OSLayout::buffer::GCS, 0);
    if (reg.id == id::GCS_FEATURES_LOCKED)
      return stored(OSLayout::buffer::GCS, 8);
    if (reg.id == reg_ids::GCSPR_EL0)
      return stored(OSLayout::buffer::GCS, 16);
    if (reg.id == reg_ids::POR_EL0)
      return stored(OSLayout::buffer::POE, 0);

    return std::nullopt;
  };

  builder.AddRegisterLocations(get_location);

  return std::move(builder).Build();
}
