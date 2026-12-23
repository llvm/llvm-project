//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextELFCore_riscv32.h"

#include "ELFCoreRegisterContext.h"
#include "Plugins/Register/Core/ThreadRegisterContextCore.h"
#include "lldb/Core/Debugger.h"
#include "lldb/Core/Module.h"
#include "lldb/Register/RISCV/Buffers.h"
#include "lldb/Register/RISCV/Schema.h"
#include "lldb/Target/Target.h"
#include "lldb/Target/Thread.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/TargetParser/SubtargetFeature.h"

using namespace lldb_private;
namespace rv = lldb_private::registers::riscv;
namespace id = rv::id;

namespace {
namespace buffer {
using registers::riscv::buffer::FPR;
using registers::riscv::buffer::GPR;
constexpr RegisterBufferID CSR{2};
} // namespace buffer

// ObjectFileELF records the ISA extensions from the executable's attributes.
llvm::SmallVector<std::string> GetExtensions(Thread &thread) {
  auto target = thread.CalculateTarget();
  auto module = target ? target->GetExecutableModule() : nullptr;
  if (!module)
    return {};

  llvm::SmallVector<std::string> extensions;
  const auto &features = module->GetArchitecture().GetSubtargetFeatures();
  for (const auto &feature : features.getFeatures())
    if (!feature.empty() && llvm::SubtargetFeatures::isEnabled(feature))
      extensions.push_back(llvm::SubtargetFeatures::StripFlag(feature).str());
  return extensions;
}

struct SavedCSR {
  uint32_t value_offset;
  bool duplicate = false;
};

// NT_CSREGMAP contains (address, value) pairs. Keep the first occurrence
// of each CSR in note order. Report duplicates once the ISA names are known.
llvm::MapVector<uint32_t, SavedCSR> ReadCSRMap(const DataExtractor &note) {
  llvm::MapVector<uint32_t, SavedCSR> csrs;
  constexpr uint32_t count = id::csr_last - id::csr_first + 1;
  lldb::offset_t offset = 0;
  while (note.BytesLeft(offset) >= 2 * sizeof(uint32_t)) {
    const uint32_t address = note.GetU32(&offset);
    const uint32_t value_offset = offset;
    offset += sizeof(uint32_t);
    if (address >= count)
      continue;
    if (csrs.size() == count) {
      Debugger::ReportWarning(llvm::formatv(
          "parsed the permissible number of CSRs {0:x} but NT_CSREGMAP has "
          "more; skipping the remaining CSRs",
          count));
      break;
    }
    auto [it, inserted] = csrs.try_emplace(address, SavedCSR{value_offset});
    if (!inserted)
      it->second.duplicate = true;
  }
  return csrs;
}
} // namespace

llvm::Expected<std::unique_ptr<ThreadRegisterContext>>
lldb_private::CreateRISCV32CoreContext(Thread &thread, const ArchSpec &arch,
                                       const DataExtractor &gpregset,
                                       llvm::ArrayRef<CoreNote> notes) {
  const auto &triple = arch.GetTriple();
  if (triple.getOS() != llvm::Triple::UnknownOS)
    return llvm::createStringError("unsupported OS for RISC-V32 ELF registers");

  DataExtractor fpregset = getRegset(notes, triple, FPR_Desc);
  DataExtractor csregset = getRegset(notes, triple, RISCV32_CSREGMAP_Desc);
  csregset.SetByteOrder(arch.GetByteOrder());
  auto csrs = ReadCSRMap(csregset);
  auto addresses = llvm::to_vector(llvm::make_first_range(csrs));
  auto extensions = GetExtensions(thread);
  const bool has_fp = fpregset.GetByteSize() >= sizeof(uint64_t);
  rv::Config config{rv::XLEN::RV32,
                    has_fp ? rv::eRegsetMaskFP : rv::eRegsetMaskDefault,
                    addresses, extensions};
  config.presentation = rv::Presentation::BareMetal;
  config.include_gpr = gpregset.GetByteSize() >= sizeof(uint32_t);
  auto schema = rv::CreateSchema(config);
  if (!schema)
    return schema.takeError();

  RegisterLayoutBuilder builder(*schema, arch.GetByteOrder());
  llvm::SmallVector<ELFCoreRegisterContext::Buffer, 3> buffers;
  if (config.include_gpr) {
    builder.AddBuffer(buffer::GPR, 32 * 4);
    builder.Map(id::PC, buffer::GPR, 0);
    for (unsigned i = 1; i < 32; ++i)
      builder.Map(id::X(i), buffer::GPR, i * 4);
    buffers.push_back({buffer::GPR, gpregset});
  }
  if (has_fp) {
    // This format saves 32 doubles in NT_FPREGSET and fcsr in NT_CSREGMAP.
    builder.AddBuffer(buffer::FPR, 32 * 8);
    for (unsigned i = 0; i < 32; ++i)
      builder.Map(id::F(i), buffer::FPR, i * 8);
    buffers.push_back({buffer::FPR, fpregset});
  }
  if (!csrs.empty()) {
    builder.AddBuffer(buffer::CSR, csregset.GetByteSize());
    for (const auto &[address, csr] : csrs) {
      const RegisterID reg = id::CSR(address);
      if (csr.duplicate)
        Debugger::ReportWarning(llvm::formatv(
            "encountered a duplicate CSR while parsing NT_CSREGMAP: {0}; "
            "skipping",
            (*schema)->Find(reg)->name));
      builder.Map(reg, buffer::CSR, csr.value_offset);
    }
    buffers.push_back({buffer::CSR, csregset});
  }
  auto layout = std::move(builder).Build();
  if (!layout)
    return layout.takeError();
  auto values =
      std::make_unique<ELFCoreRegisterContext>(std::move(*layout), buffers);
  return std::make_unique<ThreadRegisterContextCore>(thread, std::move(values));
}
