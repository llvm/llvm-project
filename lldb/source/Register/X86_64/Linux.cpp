//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../X86/Native.h"
#include "lldb/Register/X86_64/Linux.h"
#include "lldb/Register/X86_64/Schema.h"

#include "lldb/Register/X86_64/ID.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstddef>

namespace reg_ids = lldb_private::registers::x86_64::id;

using namespace lldb_private;
using namespace lldb_private::registers::x86;

namespace {

struct GPR {
  uint64_t r15;
  uint64_t r14;
  uint64_t r13;
  uint64_t r12;
  uint64_t rbp;
  uint64_t rbx;
  uint64_t r11;
  uint64_t r10;
  uint64_t r9;
  uint64_t r8;
  uint64_t rax;
  uint64_t rcx;
  uint64_t rdx;
  uint64_t rsi;
  uint64_t rdi;
  uint64_t orig_rax;
  uint64_t rip;
  uint64_t cs;
  uint64_t rflags;
  uint64_t rsp;
  uint64_t ss;
  uint64_t fs_base;
  uint64_t gs_base;
  uint64_t ds;
  uint64_t es;
  uint64_t fs;
  uint64_t gs;
};

} // namespace

std::optional<RegisterByteMapping>
registers::x86_64::linux_::GetGPRField(RegisterID id) {
  switch (static_cast<uint32_t>(id)) {
  case reg_ids::r15:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r15),
                               sizeof(GPR::r15)};
  case reg_ids::r14:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r14),
                               sizeof(GPR::r14)};
  case reg_ids::r13:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r13),
                               sizeof(GPR::r13)};
  case reg_ids::r12:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r12),
                               sizeof(GPR::r12)};
  case reg_ids::rbp:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rbp),
                               sizeof(GPR::rbp)};
  case reg_ids::rbx:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rbx),
                               sizeof(GPR::rbx)};
  case reg_ids::r11:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r11),
                               sizeof(GPR::r11)};
  case reg_ids::r10:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r10),
                               sizeof(GPR::r10)};
  case reg_ids::r9:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r9), sizeof(GPR::r9)};
  case reg_ids::r8:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, r8), sizeof(GPR::r8)};
  case reg_ids::rax:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rax),
                               sizeof(GPR::rax)};
  case reg_ids::rcx:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rcx),
                               sizeof(GPR::rcx)};
  case reg_ids::rdx:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rdx),
                               sizeof(GPR::rdx)};
  case reg_ids::rsi:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rsi),
                               sizeof(GPR::rsi)};
  case reg_ids::rdi:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rdi),
                               sizeof(GPR::rdi)};
  case reg_ids::rip:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rip),
                               sizeof(GPR::rip)};
  case reg_ids::cs:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, cs), sizeof(GPR::cs)};
  case reg_ids::rflags:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rflags),
                               sizeof(GPR::rflags)};
  case reg_ids::rsp:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, rsp),
                               sizeof(GPR::rsp)};
  case reg_ids::ss:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, ss), sizeof(GPR::ss)};
  case reg_ids::fs_base:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, fs_base),
                               sizeof(GPR::fs_base)};
  case reg_ids::gs_base:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, gs_base),
                               sizeof(GPR::gs_base)};
  case reg_ids::ds:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, ds), sizeof(GPR::ds)};
  case reg_ids::es:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, es), sizeof(GPR::es)};
  case reg_ids::fs:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, fs), sizeof(GPR::fs)};
  case reg_ids::gs:
    return RegisterByteMapping{buffer::GPR, offsetof(GPR, gs), sizeof(GPR::gs)};
  default:
    return std::nullopt;
  }
}

llvm::Expected<RegisterLayout>
registers::x86_64::linux_::CreateLayout(const Config &options) {
  static_assert(sizeof(GPR) == GPRSize);
  const uint32_t debug_slot_size = 8;
  registers::x86_64::Config config;
  config.segment_bases = true;
  auto schema = registers::x86_64::CreateSchema(
      config, GetGPRWidths(reg_ids::k_num_registers, GetGPRField));
  if (!schema)
    return schema.takeError();
  if (options.native) {
    schema = BuildLinuxSchema(**schema, *options.native);
    if (!schema)
      return schema.takeError();
  }
  RegisterLayoutBuilder builder(*schema, lldb::eByteOrderLittle);

  builder.AddBuffer(buffer::GPR, GPRSize);
  for (const auto &buffer : GetHardwareBufferSpecs(debug_slot_size))
    builder.AddBuffer(buffer.id, buffer.byte_size);

  const auto get_location = [&](const RegisterDescriptor &reg) {
    return GetRegisterLocation(reg, GetGPRField, true, debug_slot_size,
                               options.tag_word);
  };
  builder.AddRegisterLocations(get_location);
  return std::move(builder).Build();
}

uint32_t registers::x86_64::linux_::GetOriginalSyscallNumberOffset() {
  return offsetof(GPR, orig_rax);
}
