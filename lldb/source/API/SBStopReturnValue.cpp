//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/API/SBStopReturnValue.h"
#include "Utils.h"
#include "lldb/API/SBValue.h"
#include "lldb/Target/Thread.h"
#include "lldb/Utility/Instrumentation.h"

using namespace lldb;
using namespace lldb_private;

class StopReturnValueImpl {
public:
  ThreadPlanReturnValue m_return_value;
};

SBStopReturnValue::SBStopReturnValue()
    : m_opaque_up(std::make_unique<StopReturnValueImpl>()) {
  LLDB_INSTRUMENT_VA(this);
}

SBStopReturnValue::SBStopReturnValue(const ValueObjectSP &valobj_sp,
                                     bool is_thrown_error)
    : SBStopReturnValue() {
  if (!valobj_sp)
    return;
  if (is_thrown_error)
    m_opaque_up->m_return_value = ThrownError{valobj_sp};
  else
    m_opaque_up->m_return_value = ReturnedValue{valobj_sp};
}

SBStopReturnValue::SBStopReturnValue(const SBStopReturnValue &rhs) {
  LLDB_INSTRUMENT_VA(this, rhs);

  m_opaque_up = clone(rhs.m_opaque_up);
}

SBStopReturnValue::~SBStopReturnValue() = default;

const SBStopReturnValue &
SBStopReturnValue::operator=(const SBStopReturnValue &rhs) {
  LLDB_INSTRUMENT_VA(this, rhs);

  if (this != &rhs)
    m_opaque_up = clone(rhs.m_opaque_up);
  return *this;
}

bool SBStopReturnValue::IsValid() const {
  LLDB_INSTRUMENT_VA(this);
  return this->operator bool();
}

SBStopReturnValue::operator bool() const {
  LLDB_INSTRUMENT_VA(this);

  return !std::holds_alternative<std::monostate>(m_opaque_up->m_return_value);
}

SBValue SBStopReturnValue::GetValue() const {
  LLDB_INSTRUMENT_VA(this);

  if (auto *returned =
          std::get_if<ReturnedValue>(&m_opaque_up->m_return_value))
    return SBValue(returned->valobj_sp);
  if (auto *thrown = std::get_if<ThrownError>(&m_opaque_up->m_return_value))
    return SBValue(thrown->valobj_sp);
  return SBValue();
}

bool SBStopReturnValue::IsThrownError() const {
  LLDB_INSTRUMENT_VA(this);

  return std::holds_alternative<ThrownError>(m_opaque_up->m_return_value);
}
