//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM64/FreeBSD.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/ARM64/Schema.h"



using namespace lldb_private;

// FreeBSD's arm64 HWCAP ABI explicitly assigns the same bit positions as Linux:
// freebsd-src/sys/arm64/include/elf.h. Keep decoding at the OS layout boundary.
registers::arm64::TypeFeatures
lldb_private::registers::arm64::freebsd::DecodeRegisterFeatures(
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

llvm::Expected<RegisterLayout>
registers::arm64::freebsd::CreateLayout(const Config &config) {
  auto features = DecodeRegisterFeatures(config.hwcap, config.hwcap2);
  auto description_or_error = registers::arm64::CreateSchema(
      registers::arm64::Config{0, 0, 0, &features});
  if (!description_or_error)
    return description_or_error.takeError();
  auto &description = *description_or_error;
  RegisterLayoutBuilder builder(description, config.order);

  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  for (unsigned i = 0; i < 31; ++i)
    builder.Map(id::X(i), buffer::GPR, i * 8);
  builder.Map(id::SP, buffer::GPR, 31 * 8);
  builder.Map(id::PC, buffer::GPR, 32 * 8);

  const bool big = config.order == lldb::eByteOrderBig;
  builder.Map(id::CPSR, buffer::GPR, 33 * 8 + (big ? 4 : 0));
  // W, D and S inherit their byte ranges from X and V.
  for (unsigned i = 0; i < 32; ++i)
    builder.Map(id::V(i), buffer::FPR, i * 16);
  builder.Map(id::FPSR, buffer::FPR, 512);
  builder.Map(id::FPCR, buffer::FPR, 516);
  return std::move(builder).Build();
}
