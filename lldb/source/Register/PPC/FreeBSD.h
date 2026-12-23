//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_PPC_FREEBSD_H
#define LLDB_SOURCE_REGISTER_PPC_FREEBSD_H

#include "lldb/Register/PPC64/ID.h"
#include "lldb/Register/PPC32/ID.h"
#include "lldb/Register/PPC64/FreeBSD.h"

namespace lldb_private::registers::ppc::freebsd {
/// The two FreeBSD formats have the same slot order but distinct IDs.
/// The tracer's slot width is independent of the inferior's register width.
template <unsigned WordSize>
inline llvm::Expected<RegisterLayout>
MapPowerPC(RegisterSchema::SP schema, lldb::ByteOrder order, uint32_t slot_size,
           bool vmx, bool vsx) {
  namespace p32 = registers::ppc32::id;
  namespace p64 = registers::ppc64::id;
  namespace format = registers::ppc64::freebsd;
  static_assert(WordSize == 4 || WordSize == 8);
  constexpr bool wide = WordSize == 8;
  RegisterLayoutBuilder builder(schema, order);
  builder.AddBuffer(buffer::GPR, 37 * slot_size);
  builder.AddBuffer(buffer::FPR, format::FPRSize);
  if (vmx)
    builder.AddBuffer(buffer::VMX, format::VMXSize);
  if (vsx)
    builder.AddBuffer(buffer::VSX, format::VSXSize);
  auto map_gpr = [&](RegisterID id, unsigned slot) {
    unsigned offset = slot * slot_size;
    if (order == lldb::eByteOrderBig)
      offset += slot_size - WordSize;
    builder.Map(id, buffer::GPR, offset);
  };
  for (unsigned i = 0; i < 32; ++i) {
    map_gpr(wide ? p64::R(i) : p32::R(i), i);
    builder.Map(wide ? p64::F(i) : p32::F(i), buffer::FPR, i * 8);
    if (vmx)
      builder.Map(wide ? p64::VR(i) : p32::VR(i), buffer::VMX, i * 16);
    if (vsx) {
      builder.MapBytes(p64::VS(i), {buffer::FPR, i * 8, 8, 8});
      builder.MapBytes(p64::VS(i), {buffer::VSX, i * 8, 8, 0});
      if (vmx)
        builder.Map(p64::VS(i + 32), buffer::VMX, i * 16);
    }
  }
  map_gpr(wide ? p64::LR : p32::LR, 32);
  map_gpr(wide ? p64::CR : p32::CR, 33);
  map_gpr(wide ? p64::XER : p32::XER, 34);
  map_gpr(wide ? p64::CTR : p32::CTR, 35);
  map_gpr(wide ? p64::PC : p32::PC, 36);
  builder.Map(wide ? p64::FPSCR : p32::FPSCR, buffer::FPR, 32 * 8);
  if (vmx) {
    builder.Map(wide ? p64::VRSAVE : p32::VRSAVE, buffer::VMX, 520);
    builder.Map(wide ? p64::VSCR : p32::VSCR, buffer::VMX, 524);
  }
  return std::move(builder).Build();
}
} // namespace lldb_private::registers::ppc::freebsd

#endif
