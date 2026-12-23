//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../X86/Native.h"
#include "lldb/Register/X86_32/Linux.h"
#include "lldb/Register/X86_32/Schema.h"
#include "lldb/Register/X86_64/Linux.h"

#include "lldb/Register/X86_32/ID.h"
#include "llvm/Support/ErrorHandling.h"
#include <cassert>
#include <cstddef>

namespace reg_ids = lldb_private::registers::x86_32::id;

using namespace lldb_private;
using namespace lldb_private::registers::x86;

namespace {

struct GPR {
  uint32_t ebx;
  uint32_t ecx;
  uint32_t edx;
  uint32_t esi;
  uint32_t edi;
  uint32_t ebp;
  uint32_t eax;
  uint32_t ds;
  uint32_t es;
  uint32_t fs;
  uint32_t gs;
  uint32_t orig_eax;
  uint32_t eip;
  uint32_t cs;
  uint32_t eflags;
  uint32_t esp;
  uint32_t ss;
};

std::optional<RegisterByteMapping> GetGPRField(RegisterID id) {
  switch (static_cast<uint32_t>(id)) {
  case reg_ids::ebx:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, ebx),
                               sizeof(GPR::ebx)};
  case reg_ids::ecx:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, ecx),
                               sizeof(GPR::ecx)};
  case reg_ids::edx:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, edx),
                               sizeof(GPR::edx)};
  case reg_ids::esi:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, esi),
                               sizeof(GPR::esi)};
  case reg_ids::edi:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, edi),
                               sizeof(GPR::edi)};
  case reg_ids::ebp:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, ebp),
                               sizeof(GPR::ebp)};
  case reg_ids::eax:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, eax),
                               sizeof(GPR::eax)};
  case reg_ids::ds:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, ds),
                               sizeof(GPR::ds)};
  case reg_ids::es:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, es),
                               sizeof(GPR::es)};
  case reg_ids::fs:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, fs),
                               sizeof(GPR::fs)};
  case reg_ids::gs:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, gs),
                               sizeof(GPR::gs)};
  case reg_ids::eip:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, eip),
                               sizeof(GPR::eip)};
  case reg_ids::cs:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, cs),
                               sizeof(GPR::cs)};
  case reg_ids::eflags:
    return RegisterByteMapping{registers::x86::buffer::GPR,
                               offsetof(GPR, eflags), sizeof(GPR::eflags)};
  case reg_ids::esp:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, esp),
                               sizeof(GPR::esp)};
  case reg_ids::ss:
    return RegisterByteMapping{registers::x86::buffer::GPR, offsetof(GPR, ss),
                               sizeof(GPR::ss)};
  default:
    return std::nullopt;
  }
}

} // namespace

llvm::Expected<RegisterLayout>
registers::x86_32::linux_::CreateLayout(const Config &options) {
  const bool compat = options.mode == GPRMode::Compat64;
  const auto get_field = [compat](RegisterID id) {
    return compat ? registers::x86_64::linux_::GetGPRField(GetX86_64GPR(id))
                  : GetGPRField(id);
  };
  const uint32_t gpr_size =
      compat ? registers::x86_64::linux_::GPRSize : GPRSize;
  static_assert(sizeof(GPR) == GPRSize);
  const uint32_t debug_slot_size = compat ? 8 : 4;
  auto schema = registers::x86_32::CreateSchema(
      registers::x86_32::Config{},
      GetGPRWidths(reg_ids::k_num_registers, get_field));
  if (!schema)
    return schema.takeError();
  if (options.native) {
    schema = BuildLinuxSchema(**schema, *options.native, id::GS_BASE);
    if (!schema)
      return schema.takeError();
  }
  RegisterLayoutBuilder builder(*schema, lldb::eByteOrderLittle);

  builder.AddBuffer(buffer::GPR, gpr_size);
  for (const auto &buffer : GetHardwareBufferSpecs(debug_slot_size))
    builder.AddBuffer(buffer.id, buffer.byte_size);

  const auto get_location = [&](const RegisterDescriptor &reg) {
    return GetRegisterLocation(reg, get_field, false, debug_slot_size,
                               options.tag_word);
  };
  builder.AddRegisterLocations(get_location);
  return std::move(builder).Build();
}

uint32_t registers::x86_32::linux_::GetOriginalSyscallNumberOffset() {
  return offsetof(GPR, orig_eax);
}
