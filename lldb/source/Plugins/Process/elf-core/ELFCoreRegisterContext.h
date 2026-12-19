//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_ELFCOREREGISTERCONTEXT_H
#define LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_ELFCOREREGISTERCONTEXT_H

#include "lldb/Register/RegisterContext.h"
#include "lldb/Register/RegisterLayout.h"
#include "lldb/Utility/DataBufferHeap.h"
#include "lldb/Utility/DataExtractor.h"

namespace lldb_private {
/// Values for one core thread. Retain the note backing storage or copy a
/// borrowed range when its extractor has no owner.
class ELFCoreRegisterContext final : public RegisterContext {
public:
  struct Buffer {
    RegisterBufferID id;
    const DataExtractor &data;
  };

  ELFCoreRegisterContext(RegisterLayout layout, llvm::ArrayRef<Buffer> buffers)
      : m_layout(std::move(layout)) {
    for (const auto &[id, data] : buffers) {
      if (!data.GetByteSize())
        continue;
      if (auto owner = data.GetSharedDataBuffer()) {
        m_owners.push_back(std::move(owner));
        m_buffers.push_back({id, data.GetData()});
      } else {
        auto copy = std::make_shared<DataBufferHeap>(data.GetDataStart(),
                                                     data.GetByteSize());
        m_buffers.push_back({id, copy->GetData()});
        m_owners.push_back(std::move(copy));
      }
    }
  }

  RegisterSchema::SP GetSchema() const override { return m_layout.GetSchema(); }
  llvm::Expected<RegisterValue> ReadRegister(RegisterID id) override {
    return m_layout.Read(id, m_buffers);
  }
  llvm::Error WriteRegister(RegisterID, const RegisterValue &) override {
    return llvm::createStringError("cannot write registers in a core file");
  }
  void InvalidateAllRegisters() override {}

private:
  RegisterLayout m_layout;
  std::vector<lldb::DataBufferSP> m_owners;
  std::vector<RegisterBuffer> m_buffers;
};
} // namespace lldb_private
#endif
