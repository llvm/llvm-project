//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextOpenBSDCore_powerpc.h"

#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Utility/Status.h"

#include <array>

namespace reg_ids = lldb_private::registers::ppc64::id;

using namespace lldb_private;

template <uint32_t First, uint32_t Count>
static constexpr std::array<uint32_t, Count + 1> MakeRegNums() {
  std::array<uint32_t, Count + 1> regs{};
  for (uint32_t i = 0; i < Count; ++i)
    regs[i] = First + i;
  regs[Count] = LLDB_INVALID_REGNUM;
  return regs;
}

static constexpr auto g_gpr_regnums =
    MakeRegNums<reg_ids::k_first_gpr, reg_ids::k_num_gpr_registers>();
static constexpr auto g_fpr_regnums =
    MakeRegNums<reg_ids::k_first_fpr, reg_ids::k_num_fpr_registers>();
static constexpr auto g_vmx_regnums =
    MakeRegNums<reg_ids::k_first_vmx, reg_ids::k_num_vmx_registers>();
static constexpr auto g_vsx_regnums =
    MakeRegNums<reg_ids::k_first_vsx, reg_ids::k_num_vsx_registers>();

// OpenBSD/powerpc has no AltiVec state in its core files, so only the first
// two sets are provided there.
static const RegisterSet g_reg_sets[] = {
    {"General Purpose Registers", "gpr", reg_ids::k_num_gpr_registers,
     g_gpr_regnums.data()},
    {"Floating Point Registers", "fpr", reg_ids::k_num_fpr_registers,
     g_fpr_regnums.data()},
    {"AltiVec/VMX Registers", "vmx", reg_ids::k_num_vmx_registers,
     g_vmx_regnums.data()},
    {"VSX Registers", "vsx", reg_ids::k_num_vsx_registers,
     g_vsx_regnums.data()},
};

RegisterContextOpenBSDCore_powerpc::RegisterContextOpenBSDCore_powerpc(
    Thread &thread, RegisterInfoInterface *register_info,
    const DataExtractor &gpregset, llvm::ArrayRef<CoreNote> notes)
    : ThreadRegisterContext(thread, 0), m_register_info_up(register_info),
      m_gpr(gpregset) {
  m_fpr = getRegset(notes, register_info->GetTargetArchitecture().GetTriple(),
                    FPR_Desc);
}

bool RegisterContextOpenBSDCore_powerpc::Is64Bit() const {
  // OpenBSD/powerpc64 is only big endian.
  return m_register_info_up->GetTargetArchitecture().GetMachine() ==
         llvm::Triple::ppc64;
}

size_t RegisterContextOpenBSDCore_powerpc::GetRegisterCount() {
  // The GPRs and FPRs come first in the register numbering.
  return Is64Bit()
             ? reg_ids::k_num_registers
             : reg_ids::k_num_gpr_registers + reg_ids::k_num_fpr_registers;
}

const RegisterInfo *
RegisterContextOpenBSDCore_powerpc::GetRegisterInfoAtIndex(size_t reg) {
  if (reg < GetRegisterCount())
    return &m_register_info_up->GetRegisterInfo()[reg];
  return nullptr;
}

size_t RegisterContextOpenBSDCore_powerpc::GetRegisterSetCount() {
  // OpenBSD/powerpc has no AltiVec state in its core files, so only the first
  // two sets are provided there.
  return Is64Bit() ? std::size(g_reg_sets) : 2;
}

const RegisterSet *
RegisterContextOpenBSDCore_powerpc::GetRegisterSet(size_t set) {
  if (set < GetRegisterSetCount())
    return &g_reg_sets[set];
  return nullptr;
}

namespace {
/// Where a register is kept in struct reg or struct fpreg.
struct RegisterLocation {
  bool in_fpregs;
  lldb::offset_t offset;
  /// The size in the core file, which can differ from the register size.
  size_t size;
};
} // namespace

static std::optional<RegisterLocation> GetRegisterLocation64(uint32_t reg) {
  // struct reg: r0-r31, lr, cr, xer, ctr, pc and ps, 64 bits each.
  if (reg >= reg_ids::gpr_r0 && reg <= reg_ids::gpr_r31)
    return RegisterLocation{false, (reg - reg_ids::gpr_r0) * 8, 8};

  // struct fpreg: vs0-vs63, 128 bits each, then fpscr, vscr and vrsave, 64
  // bits each. f0-f31 are the first doublewords of vs0-vs31, and vr0-vr31
  // are vs32-vs63.
  if (reg >= reg_ids::fpr_f0 && reg <= reg_ids::fpr_f31)
    return RegisterLocation{true, (reg - reg_ids::fpr_f0) * 16, 8};
  if (reg >= reg_ids::vmx_vr0 && reg <= reg_ids::vmx_vr31)
    return RegisterLocation{true, (32 + reg - reg_ids::vmx_vr0) * 16, 16};
  if (reg >= reg_ids::vsx_vs0 && reg <= reg_ids::vsx_vs63)
    return RegisterLocation{true, (reg - reg_ids::vsx_vs0) * 16, 16};

  switch (reg) {
  case reg_ids::gpr_lr:
    return RegisterLocation{false, 32 * 8, 8};
  case reg_ids::gpr_cr:
    return RegisterLocation{false, 33 * 8, 8};
  case reg_ids::gpr_xer:
    return RegisterLocation{false, 34 * 8, 8};
  case reg_ids::gpr_ctr:
    return RegisterLocation{false, 35 * 8, 8};
  case reg_ids::gpr_pc:
    return RegisterLocation{false, 36 * 8, 8};
  case reg_ids::gpr_msr:
    return RegisterLocation{false, 37 * 8, 8};
  case reg_ids::fpr_fpscr:
    return RegisterLocation{true, 64 * 16, 8};
  case reg_ids::vmx_vscr:
    return RegisterLocation{true, 64 * 16 + 8, 8};
  case reg_ids::vmx_vrsave:
    return RegisterLocation{true, 64 * 16 + 16, 8};
  }
  return std::nullopt;
}

static std::optional<RegisterLocation> GetRegisterLocation32(uint32_t reg) {
  // struct reg: r0-r31, 32 bits each, f0-f31, 64 bits each, then pc, ps, cr,
  // lr, ctr, xer and mq, 32 bits each.
  if (reg >= reg_ids::gpr_r0 && reg <= reg_ids::gpr_r31)
    return RegisterLocation{false, (reg - reg_ids::gpr_r0) * 4, 4};

  // struct fpreg: f0-f31, 64 bits each, then a 32-bit fpscr.
  if (reg >= reg_ids::fpr_f0 && reg <= reg_ids::fpr_f31)
    return RegisterLocation{true, (reg - reg_ids::fpr_f0) * 8, 8};

  const lldb::offset_t specials = 32 * 4 + 32 * 8;
  switch (reg) {
  case reg_ids::gpr_pc:
    return RegisterLocation{false, specials, 4};
  case reg_ids::gpr_msr:
    return RegisterLocation{false, specials + 4, 4};
  case reg_ids::gpr_cr:
    return RegisterLocation{false, specials + 8, 4};
  case reg_ids::gpr_lr:
    return RegisterLocation{false, specials + 12, 4};
  case reg_ids::gpr_ctr:
    return RegisterLocation{false, specials + 16, 4};
  case reg_ids::gpr_xer:
    return RegisterLocation{false, specials + 20, 4};
  case reg_ids::fpr_fpscr:
    return RegisterLocation{true, 32 * 8, 4};
  }
  return std::nullopt;
}

bool RegisterContextOpenBSDCore_powerpc::ReadRegister(
    const RegisterInfo *reg_info, RegisterValue &value) {
  const uint32_t reg = reg_info->kinds[lldb::eRegisterKindLLDB];
  std::optional<RegisterLocation> loc =
      Is64Bit() ? GetRegisterLocation64(reg) : GetRegisterLocation32(reg);
  if (!loc)
    return false;

  const DataExtractor &data = loc->in_fpregs ? m_fpr : m_gpr;
  if (!data.ValidOffsetForDataOfSize(loc->offset, loc->size))
    return false;

  // fpscr on powerpc, and vscr and vrsave on powerpc64, have a different size
  // in the core file than in the register infos.
  if (loc->size != reg_info->byte_size) {
    lldb::offset_t offset = loc->offset;
    return value.SetUInt(data.GetMaxU64(&offset, loc->size),
                         reg_info->byte_size);
  }

  Status error;
  value.SetFromMemoryData(*reg_info, data.GetDataStart() + loc->offset,
                          reg_info->byte_size, data.GetByteOrder(), error);
  return error.Success();
}
