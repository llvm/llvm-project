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

using namespace lldb_private;

llvm::Expected<RegisterLayout> registers::ppc64::openbsd::CreateLayout() {
  auto schema = CreateSchema({lldb::eByteOrderBig, Numbering::ELF});
  if (!schema)
    return schema.takeError();
  RegisterLayoutBuilder builder(*schema, lldb::eByteOrderBig);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  // struct fpreg holds 64 VSX slots. FPRs alias the high doublewords
  // of VS0..31 and VMX registers alias VS32..63.
  for (unsigned i = 0; i < 32; ++i) {
    builder.Map(id::R(i), buffer::GPR, i * 8);
    builder.Map(id::F(i), buffer::FPR, i * 16);
    builder.Map(id::VR(i), buffer::FPR, (i + 32) * 16);
  }
  for (unsigned i = 0; i < 64; ++i)
    builder.Map(id::VS(i), buffer::FPR, i * 16);
  builder.Map(id::LR, buffer::GPR, 32 * 8);
  builder.Map(id::CR, buffer::GPR, 33 * 8);
  builder.Map(id::XER, buffer::GPR, 34 * 8);
  builder.Map(id::CTR, buffer::GPR, 35 * 8);
  builder.Map(id::PC, buffer::GPR, 36 * 8);
  builder.Map(id::MSR, buffer::GPR, 37 * 8);
  builder.Map(id::FPSCR, buffer::FPR, 64 * 16);
  // VSCR and VRSAVE occupy the low words of big-endian 64-bit slots.
  builder.Map(id::VSCR, buffer::FPR, 64 * 16 + 12);
  builder.Map(id::VRSAVE, buffer::FPR, 64 * 16 + 20);
  return std::move(builder).Build();
}
