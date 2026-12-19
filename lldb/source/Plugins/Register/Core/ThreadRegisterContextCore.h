//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_PLUGINS_REGISTER_CORE_THREADREGISTERCONTEXTCORE_H
#define LLDB_PLUGINS_REGISTER_CORE_THREADREGISTERCONTEXTCORE_H

#include "lldb/Register/RegisterContext.h"
#include "lldb/Target/ThreadRegisterContext.h"

namespace lldb_private {
/// Supply immutable core values to a debugger thread.
class ThreadRegisterContextCore final : public ThreadRegisterContext {
public:
  ThreadRegisterContextCore(Thread &thread,
                            std::unique_ptr<RegisterContext> values)
      : ThreadRegisterContext(thread, 0), m_values(std::move(values)) {}

  RegisterSchema::SP GetSchema() const override {
    return m_values->GetSchema();
  }
  void InvalidateAllRegisters() override { m_values->InvalidateAllRegisters(); }
  using ThreadRegisterContext::ReadRegister;
  llvm::Expected<RegisterValue> ReadRegister(RegisterID id) override {
    return m_values->ReadRegister(id);
  }

  llvm::Error WriteRegister(RegisterID id,
                            const RegisterValue &value) override {
    return m_values->WriteRegister(id, value);
  }

private:
  std::unique_ptr<RegisterContext> m_values;
};
} // namespace lldb_private
#endif
