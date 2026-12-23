//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextELFCore_arm64.h"
#include "lldb/Register/ARM64/Buffers.h"
#include "lldb/Register/ARM64/FreeBSD.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/ARM64/Linux.h"
#include "lldb/Register/ARM64/OpenBSD.h"
#include "lldb/Register/ARM64/Schema.h"
#include "llvm/Support/Endian.h"

#include "Plugins/Process/Utility/AuxVector.h"
#include "Plugins/Process/elf-core/ProcessElfCore.h"
#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Target/Thread.h"

#include <algorithm>
#include <cstddef>
#include <memory>

namespace reg_ids = lldb_private::registers::arm64::id;
using namespace lldb_private;

namespace {
namespace OSLayout = registers::arm64::linux_;
using SVEFormat = OSLayout::SVEFormat;
} // namespace

namespace {
// NetBSD and OpenBSD append TPIDR to the general-register core note. Their
// floating-point notes differ in the order of FPCR and FPSR.
struct BSDArm64GPR {
  uint64_t x[31];
  uint64_t sp;
  uint64_t pc;
  uint64_t spsr;
  uint64_t tpidr;
};
struct alignas(16) NetBSDArm64FPR {
  uint8_t v[32][16];
  uint32_t fpcr;
  uint32_t fpsr;
};
static_assert(sizeof(BSDArm64GPR) == 280);
static_assert(sizeof(NetBSDArm64FPR) == 528);

template <typename FPR>
llvm::Expected<RegisterLayout>
CreateRegisterLayoutBSD_arm64(const ArchSpec &arch) {
  auto description = llvm::cantFail(
      registers::arm64::CreateSchema(registers::arm64::Config{0}));
  RegisterLayoutBuilder layout_builder(description, arch.GetByteOrder());
  layout_builder.AddBuffer(registers::arm64::buffer::GPR, sizeof(BSDArm64GPR));
  layout_builder.AddBuffer(registers::arm64::buffer::FPR, sizeof(FPR));

  const bool big_endian = arch.GetByteOrder() == lldb::eByteOrderBig;

  for (const auto &reg : description->GetRegisters()) {
    RegisterBufferID buffer = reg.id <= RegisterID{reg_ids::gpr_w28}
                                  ? registers::arm64::buffer::GPR
                                  : registers::arm64::buffer::FPR;
    uint32_t offset;
    if (reg.id <= RegisterID{reg_ids::gpr_cpsr})
      offset = static_cast<uint32_t>(reg.id) * 8 +
               (reg.id == RegisterID{reg_ids::gpr_cpsr} && big_endian ? 4 : 0);
    else if (reg.id <= RegisterID{reg_ids::gpr_w28})
      offset = (static_cast<uint32_t>(reg.id) - reg_ids::gpr_w0) * 8 +
               (big_endian ? 4 : 0);
    else if (reg.id == RegisterID{reg_ids::fpu_fpsr})
      offset = offsetof(FPR, fpsr);
    else if (reg.id == RegisterID{reg_ids::fpu_fpcr})
      offset = offsetof(FPR, fpcr);
    else {
      uint32_t i = reg.id >= RegisterID{reg_ids::fpu_d0}
                       ? static_cast<uint32_t>(reg.id) - reg_ids::fpu_d0
                   : reg.id >= RegisterID{reg_ids::fpu_s0}
                       ? static_cast<uint32_t>(reg.id) - reg_ids::fpu_s0
                       : static_cast<uint32_t>(reg.id) - reg_ids::fpu_v0;
      offset = i * 16 + (big_endian ? 16 - reg.byte_size : 0);
    }

    auto location = RegisterLocation::InBuffer(buffer, offset, reg.byte_size);
    layout_builder.AddLocation(reg.id, std::move(location));
  }

  return std::move(layout_builder).Build();
}
} // namespace

llvm::Expected<std::unique_ptr<RegisterContextELFCore_arm64>>
RegisterContextELFCore_arm64::Create(Thread &thread, const ArchSpec &arch,
                                     const DataExtractor &gpregset,
                                     llvm::ArrayRef<CoreNote> notes) {

  std::optional<OSLayout::Config> config;

  auto select_layout = [&]() -> llvm::Expected<RegisterLayout> {
    switch (arch.GetTriple().getOS()) {
    case llvm::Triple::FreeBSD: {
      auto &process = static_cast<ProcessElfCore &>(*thread.GetProcess());
      AuxVector auxv(process.GetAuxvData());
      return registers::arm64::freebsd::CreateLayout(
          {arch.GetByteOrder(),
           auxv.GetAuxValue(AuxVector::AUXV_FREEBSD_AT_HWCAP).value_or(0),
           auxv.GetAuxValue(AuxVector::AUXV_AT_HWCAP2).value_or(0)});
    }
    case llvm::Triple::NetBSD:
      return CreateRegisterLayoutBSD_arm64<NetBSDArm64FPR>(arch);
    case llvm::Triple::OpenBSD:
      return registers::arm64::openbsd::CreateLayout(
          {gpregset.GetByteSize() >= sizeof(BSDArm64GPR),
           getRegset(notes, arch.GetTriple(), AARCH64_PAC_Desc).GetByteSize() >=
               16});
    case llvm::Triple::Linux: {
      Flags opt_regsets = registers::arm64::eRegsetMaskDefault;

      DataExtractor ssve_data =
          getRegset(notes, arch.GetTriple(), AARCH64_SSVE_Desc);
      if (ssve_data.GetByteSize() >= sizeof(SVEFormat::user_sve_header))
        opt_regsets.Set(registers::arm64::eRegsetMaskSSVE);

      DataExtractor sve_data =
          getRegset(notes, arch.GetTriple(), AARCH64_SVE_Desc);
      if (sve_data.GetByteSize() >= sizeof(SVEFormat::user_sve_header))
        opt_regsets.Set(registers::arm64::eRegsetMaskSVE);

      // Pointer Authentication register set data is based on struct
      // user_pac_mask declared in ptrace.h. See reference implementation
      // in Linux kernel source at arch/arm64/include/uapi/asm/ptrace.h.
      DataExtractor pac_data =
          getRegset(notes, arch.GetTriple(), AARCH64_PAC_Desc);
      if (pac_data.GetByteSize() >= sizeof(OSLayout::PAuthMasks))
        opt_regsets.Set(registers::arm64::eRegsetMaskPAuth);

      DataExtractor tls_data =
          getRegset(notes, arch.GetTriple(), AARCH64_TLS_Desc);
      // A valid note will always contain at least one register, "tpidr". It may
      // expand in future.
      if (tls_data.GetByteSize() >= sizeof(OSLayout::TLSRegisters::tpidr))
        opt_regsets.Set(registers::arm64::eRegsetMaskTLS);

      DataExtractor za_data =
          getRegset(notes, arch.GetTriple(), AARCH64_ZA_Desc);
      // Nothing if ZA is not present, just the header if it is disabled.
      if (za_data.GetByteSize() >= sizeof(SVEFormat::user_za_header))
        opt_regsets.Set(registers::arm64::eRegsetMaskZA);

      DataExtractor mte_data =
          getRegset(notes, arch.GetTriple(), AARCH64_MTE_Desc);
      if (mte_data.GetByteSize() >= sizeof(OSLayout::MTEControl))
        opt_regsets.Set(registers::arm64::eRegsetMaskMTE);

      DataExtractor zt_data =
          getRegset(notes, arch.GetTriple(), AARCH64_ZT_Desc);
      // Although ZT0 can be in a disabled state like ZA can, the kernel reports
      // its content as 0s in that state. Therefore even a disabled ZT0 will
      // have a note containing those 0s. ZT0 is a 512 bit / 64 byte register.
      if (zt_data.GetByteSize() >= sizeof(OSLayout::ZTRegister))
        opt_regsets.Set(registers::arm64::eRegsetMaskZT);

      DataExtractor fpmr_data =
          getRegset(notes, arch.GetTriple(), AARCH64_FPMR_Desc);
      if (fpmr_data.GetByteSize() >= sizeof(OSLayout::FPMRRegister))
        opt_regsets.Set(registers::arm64::eRegsetMaskFPMR);

      DataExtractor gcs_data =
          getRegset(notes, arch.GetTriple(), AARCH64_GCS_Desc);
      if (gcs_data.GetByteSize() >= sizeof(OSLayout::GCSRegisters))
        opt_regsets.Set(registers::arm64::eRegsetMaskGCS);

      DataExtractor poe_data =
          getRegset(notes, arch.GetTriple(), AARCH64_POE_Desc);
      if (poe_data.GetByteSize() >= sizeof(OSLayout::POERegister))
        opt_regsets.Set(registers::arm64::eRegsetMaskPOE);

      auto &process = static_cast<ProcessElfCore &>(*thread.GetProcess());
      AuxVector auxv(process.GetAuxvData());
      config.emplace();
      config->order = arch.GetByteOrder();
      config->features = opt_regsets;
      config->hwcap = auxv.GetAuxValue(AuxVector::AUXV_AT_HWCAP).value_or(0);
      config->hwcap2 = auxv.GetAuxValue(AuxVector::AUXV_AT_HWCAP2).value_or(0);
      config->hwcap3 = auxv.GetAuxValue(AuxVector::AUXV_AT_HWCAP3).value_or(0);
      return registers::arm64::linux_::CreateLayout(*config);
    }
    default:
      return llvm::createStringError(
          "unsupported OS for AArch64 ELF registers");
    }
  };
  auto layout = select_layout();
  if (!layout)
    return layout.takeError();
  auto context = std::unique_ptr<RegisterContextELFCore_arm64>(
      new RegisterContextELFCore_arm64(thread, std::move(*layout), gpregset,
                                       notes, std::move(config)));
  if (auto error = context->ConfigureRegisterContext())
    return std::move(error);
  return context;
}

RegisterContextELFCore_arm64::RegisterContextELFCore_arm64(
    Thread &thread, RegisterLayout layout, const DataExtractor &gpregset,
    llvm::ArrayRef<CoreNote> notes, std::optional<OSLayout::Config> config)
    : ThreadRegisterContext(thread, 0, std::move(layout)),
      m_register_config(std::move(config)) {
  ::memset(&m_sme_pseudo_regs, 0, sizeof(m_sme_pseudo_regs));

  m_gpr_data.SetData(std::make_shared<DataBufferHeap>(gpregset.GetDataStart(),
                                                      gpregset.GetByteSize()));
  m_gpr_data.SetByteOrder(gpregset.GetByteOrder());

  const llvm::Triple &target_triple = GetTargetArchitecture().GetTriple();
  m_fpr_data = getRegset(notes, target_triple, FPR_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskSSVE))) {
    m_sve_data = getRegset(notes, target_triple, AARCH64_SSVE_Desc);
    lldb::offset_t flags_offset = 12;
    uint16_t flags = m_sve_data.GetU32(&flags_offset);
    if ((flags & SVEFormat::ptrace_regs_mask) == SVEFormat::ptrace_regs_sve)
      m_sve_state = OSLayout::SVEState::Streaming;
  }

  if (m_sve_state != OSLayout::SVEState::Streaming &&
      (m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskSVE)))
    m_sve_data = getRegset(notes, target_triple, AARCH64_SVE_Desc);

  if (GetSchema()->FindGroup("pauth"))
    m_pac_data = getRegset(notes, target_triple, AARCH64_PAC_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskTLS)))
    m_tls_data = getRegset(notes, target_triple, AARCH64_TLS_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskZA)))
    m_za_data = getRegset(notes, target_triple, AARCH64_ZA_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskMTE)))
    m_mte_data = getRegset(notes, target_triple, AARCH64_MTE_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskZT)))
    m_zt_data = getRegset(notes, target_triple, AARCH64_ZT_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskFPMR)))
    m_fpmr_data = getRegset(notes, target_triple, AARCH64_FPMR_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskGCS)))
    m_gcs_data = getRegset(notes, target_triple, AARCH64_GCS_Desc);

  if ((m_register_config &&
       m_register_config->features.AnySet(registers::arm64::eRegsetMaskPOE)))
    m_poe_data = getRegset(notes, target_triple, AARCH64_POE_Desc);

}

RegisterContextELFCore_arm64::~RegisterContextELFCore_arm64() = default;

llvm::Error RegisterContextELFCore_arm64::ConfigureRegisterContext() {
  if (m_sve_data.GetByteSize() > sizeof(SVEFormat::user_sve_header)) {
    uint64_t sve_header_field_offset = 8;
    m_sve_vector_length = m_sve_data.GetU16(&sve_header_field_offset);

    if (m_sve_state != OSLayout::SVEState::Streaming) {
      sve_header_field_offset = 12;
      uint16_t sve_header_flags_field =
          m_sve_data.GetU16(&sve_header_field_offset);
      if ((sve_header_flags_field & SVEFormat::ptrace_regs_mask) ==
          SVEFormat::ptrace_regs_fpsimd)
        m_sve_state = OSLayout::SVEState::FPSIMD;
      else if ((sve_header_flags_field & SVEFormat::ptrace_regs_mask) ==
               SVEFormat::ptrace_regs_sve)
        m_sve_state = OSLayout::SVEState::Full;
    }

    if (!SVEFormat::vl_valid(m_sve_vector_length)) {
      m_sve_state = OSLayout::SVEState::Disabled;
      m_sve_vector_length = 0;
    }
  } else
    m_sve_state = OSLayout::SVEState::Disabled;

  if (m_register_config && m_sve_state != OSLayout::SVEState::Disabled) {
    const uint32_t vq = SVEFormat::vq_from_vl(m_sve_vector_length);
    if (registers::arm64::Config::VectorSizeIsValid(vq))
      m_register_config->sve_vq = std::max(1u, vq);
  }

  if (m_sve_state == OSLayout::SVEState::Streaming)
    m_sme_pseudo_regs.ctrl_reg |= 1;

  if (m_za_data.GetByteSize() >= sizeof(SVEFormat::user_za_header)) {
    lldb::offset_t vlen_offset = 8;
    uint16_t svl = m_za_data.GetU16(&vlen_offset);
    m_sme_pseudo_regs.svg_reg = svl / 8;
    if (m_register_config &&
        m_register_config->features.AnySet(registers::arm64::eRegsetMaskSSVE) &&
        registers::arm64::Config::VectorSizeIsValid(svl / 16))
      m_register_config->za_vq = svl / 16;

    // If there is register data then ZA is active. The size of the note may be
    // misleading here so we use the size field of the embedded header.
    lldb::offset_t size_offset = 0;
    uint32_t size = m_za_data.GetU32(&size_offset);
    if (size > sizeof(SVEFormat::user_za_header))
      m_sme_pseudo_regs.ctrl_reg |= 1 << 1;
  }

  if (m_register_config) {
    m_register_config->sve_state = m_sve_state;
    auto layout = registers::arm64::linux_::CreateLayout(*m_register_config,
                                                         GetSchema().get());
    if (!layout)
      return layout.takeError();
    SetRegisterLayout(std::move(*layout));
  }
  return llvm::Error::success();
}

llvm::Expected<RegisterValue>
RegisterContextELFCore_arm64::ReadRegister(RegisterID id) {
  auto description = GetSchema();
  const auto *reg_info = description ? description->Find(id) : nullptr;
  if (!reg_info)
    return llvm::createStringError("unknown register ID");

  RegisterValue value;
  if (!reg_info)
    return llvm::createStringError("register value is unavailable");

  const auto *reg = GetSchema()->Find(reg_info->id);
  if (!reg)
    return llvm::createStringError("register value is unavailable");

  std::vector<uint8_t> inactive_za;
  llvm::ArrayRef<uint8_t> za(m_za_data.GetDataStart(), m_za_data.GetByteSize());
  if (reg->name == "za") {
    if (m_za_data.GetByteSize() < sizeof(SVEFormat::user_za_header))
      return llvm::createStringError("register value is unavailable");

    lldb::offset_t offset = 0;
    if (m_za_data.GetU32(&offset) == sizeof(SVEFormat::user_za_header)) {
      inactive_za.resize(sizeof(SVEFormat::user_za_header) + reg->byte_size, 0);
      za = inactive_za;
    }
  }

  uint8_t pseudo[sizeof(OSLayout::SMERegisters)];
  auto order = GetTargetArchitecture().GetByteOrder() == lldb::eByteOrderBig
                   ? llvm::endianness::big
                   : llvm::endianness::little;
  llvm::support::endian::write64(pseudo, m_sme_pseudo_regs.ctrl_reg, order);
  llvm::support::endian::write64(pseudo +
                                     offsetof(OSLayout::SMERegisters, svg_reg),
                                 m_sme_pseudo_regs.svg_reg, order);

  auto result = ReadMappedRegister(
      reg->id, {{OSLayout::buffer::GPR,
                 {m_gpr_data.GetDataStart(), m_gpr_data.GetByteSize()}},
                {OSLayout::buffer::FPR,
                 {m_fpr_data.GetDataStart(), m_fpr_data.GetByteSize()}},
                {OSLayout::buffer::SVE,
                 {m_sve_data.GetDataStart(), m_sve_data.GetByteSize()}},
                {OSLayout::buffer::PAC,
                 {m_pac_data.GetDataStart(), m_pac_data.GetByteSize()}},
                {OSLayout::buffer::MTE,
                 {m_mte_data.GetDataStart(), m_mte_data.GetByteSize()}},
                {OSLayout::buffer::TLS,
                 {m_tls_data.GetDataStart(), m_tls_data.GetByteSize()}},
                {OSLayout::buffer::ZT,
                 {m_zt_data.GetDataStart(), m_zt_data.GetByteSize()}},
                {OSLayout::buffer::FPMR,
                 {m_fpmr_data.GetDataStart(), m_fpmr_data.GetByteSize()}},
                {OSLayout::buffer::GCS,
                 {m_gcs_data.GetDataStart(), m_gcs_data.GetByteSize()}},
                {OSLayout::buffer::POE,
                 {m_poe_data.GetDataStart(), m_poe_data.GetByteSize()}},
                {OSLayout::buffer::SMEControl, pseudo},
                {OSLayout::buffer::ZA, za}});

  return result;
}

bool RegisterContextELFCore_arm64::ReadAllRegisterValues(
    lldb::WritableDataBufferSP &data_sp) {
  return false;
}

llvm::Error
RegisterContextELFCore_arm64::WriteRegister(RegisterID id,
                                            const RegisterValue &value) {
  return llvm::createStringError("register write is unavailable");
}

bool RegisterContextELFCore_arm64::WriteAllRegisterValues(
    const lldb::DataBufferSP &data_sp) {
  return false;
}

bool RegisterContextELFCore_arm64::HardwareSingleStep(bool enable) {
  return false;
}
