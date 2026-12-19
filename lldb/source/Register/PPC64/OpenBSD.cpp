//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/OpenBSD.h"
#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;
namespace reg_ids = lldb_private::registers::ppc64::id;
namespace {
struct SavedField {
  bool in_fpregs;
  lldb::offset_t offset;
  /// The size in the core file, which can differ from the register size.
  size_t size;
};

static std::optional<SavedField> GetSavedField64(uint32_t reg) {
  // struct reg: r0-r31, lr, cr, xer, ctr, pc and ps, 64 bits each.
  if (reg >= reg_ids::gpr_r0 && reg <= reg_ids::gpr_r31)
    return SavedField{false, (reg - reg_ids::gpr_r0) * 8, 8};

  // struct fpreg: vs0-vs63, 128 bits each, then fpscr, vscr and vrsave, 64
  // bits each. f0-f31 are the first doublewords of vs0-vs31, and vr0-vr31
  // are vs32-vs63.
  if (reg >= reg_ids::fpr_f0 && reg <= reg_ids::fpr_f31)
    return SavedField{true, (reg - reg_ids::fpr_f0) * 16, 8};
  if (reg >= reg_ids::vmx_vr0 && reg <= reg_ids::vmx_vr31)
    return SavedField{true, (32 + reg - reg_ids::vmx_vr0) * 16, 16};
  if (reg >= reg_ids::vsx_vs0 && reg <= reg_ids::vsx_vs63)
    return SavedField{true, (reg - reg_ids::vsx_vs0) * 16, 16};

  switch (reg) {
  case reg_ids::gpr_lr:
    return SavedField{false, 32 * 8, 8};
  case reg_ids::gpr_cr:
    return SavedField{false, 33 * 8, 8};
  case reg_ids::gpr_xer:
    return SavedField{false, 34 * 8, 8};
  case reg_ids::gpr_ctr:
    return SavedField{false, 35 * 8, 8};
  case reg_ids::gpr_pc:
    return SavedField{false, 36 * 8, 8};
  case reg_ids::gpr_msr:
    return SavedField{false, 37 * 8, 8};
  case reg_ids::fpr_fpscr:
    return SavedField{true, 64 * 16, 8};
  case reg_ids::vmx_vscr:
    return SavedField{true, 64 * 16 + 8, 8};
  case reg_ids::vmx_vrsave:
    return SavedField{true, 64 * 16 + 16, 8};
  }
  return std::nullopt;
}

static std::optional<SavedField> GetSavedField32(uint32_t reg) {
  // struct reg: r0-r31, 32 bits each, f0-f31, 64 bits each, then pc, ps, cr,
  // lr, ctr, xer and mq, 32 bits each.
  if (reg >= reg_ids::gpr_r0 && reg <= reg_ids::gpr_r31)
    return SavedField{false, (reg - reg_ids::gpr_r0) * 4, 4};

  // struct fpreg: f0-f31, 64 bits each, then a 32-bit fpscr.
  if (reg >= reg_ids::fpr_f0 && reg <= reg_ids::fpr_f31)
    return SavedField{true, (reg - reg_ids::fpr_f0) * 8, 8};

  const lldb::offset_t specials = 32 * 4 + 32 * 8;
  switch (reg) {
  case reg_ids::gpr_pc:
    return SavedField{false, specials, 4};
  case reg_ids::gpr_msr:
    return SavedField{false, specials + 4, 4};
  case reg_ids::gpr_cr:
    return SavedField{false, specials + 8, 4};
  case reg_ids::gpr_lr:
    return SavedField{false, specials + 12, 4};
  case reg_ids::gpr_ctr:
    return SavedField{false, specials + 16, 4};
  case reg_ids::gpr_xer:
    return SavedField{false, specials + 20, 4};
  case reg_ids::fpr_fpscr:
    return SavedField{true, 32 * 8, 4};
  }
  return std::nullopt;
}

} // namespace

llvm::Expected<RegisterLayout>
registers::ppc64::openbsd::CreateLayout(bool is_64) {
  auto cpu_or_error = registers::ppc64::CreateSchema(
      {lldb::eByteOrderBig, registers::ppc64::Numbering::ELF});
  if (!cpu_or_error)
    return cpu_or_error.takeError();
  auto &cpu = *cpu_or_error;
  auto selected = cpu->GetGroups().take_front(is_64 ? 4 : 2);
  auto values = SelectRegisterDefinitions(cpu->GetRegisters(), selected);
  if (!is_64)
    for (auto &reg : values)
      if (reg.id < RegisterID{reg_ids::k_first_fpr})
        reg.byte_size = 4;
  auto schema_or_error = RegisterSchema::Create(
      std::move(values), {selected.begin(), selected.end()});
  if (!schema_or_error)
    return schema_or_error.takeError();
  auto &schema = *schema_or_error;

  RegisterLayoutBuilder layout_builder(schema, lldb::eByteOrderBig);
  layout_builder.AddBuffer(buffer::GPR,
                           is_64 ? 38 * 8 : 32 * 4 + 32 * 8 + 7 * 4);
  layout_builder.AddBuffer(buffer::FPR, is_64 ? 64 * 16 + 24 : 32 * 8 + 4);
  for (const auto &reg : schema->GetRegisters()) {
    auto field = is_64 ? GetSavedField64(static_cast<uint32_t>(reg.id))
                       : GetSavedField32(static_cast<uint32_t>(reg.id));
    if (!field)
      continue;
    // VSCR and VRSAVE use the low word of a 64-bit slot. PPC32 saves
    // only the low word of FPSCR. Both formats are big endian.
    auto width = std::min<size_t>(field->size, reg.byte_size);
    auto location = RegisterLocation::Split(
        {{field->in_fpregs ? buffer::FPR : buffer::GPR,
          field->offset + field->size - width, uint32_t(width),
          uint32_t(reg.byte_size - width)}},
        width < reg.byte_size);
    layout_builder.AddLocation(reg.id, std::move(location));
  }
  return std::move(layout_builder).Build();
}
