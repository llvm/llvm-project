//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_API_SBSTOPRETURNVALUE_H
#define LLDB_API_SBSTOPRETURNVALUE_H

#include "lldb/API/SBDefines.h"

class StopReturnValueImpl;

namespace lldb {

/// What the function a thread stepped out of returned or threw.
class LLDB_API SBStopReturnValue {
public:
  SBStopReturnValue();

  SBStopReturnValue(const lldb::SBStopReturnValue &rhs);

  ~SBStopReturnValue();

  const SBStopReturnValue &operator=(const lldb::SBStopReturnValue &rhs);

  /// False if the thread didn't stop because it stepped out of a function, or
  /// if the function neither returned nor threw a value LLDB could find.
  explicit operator bool() const;

  bool IsValid() const;

  /// Get the value the function returned or threw.
  ///
  /// If LLDB found the value but couldn't reconstruct it, the error is
  /// reported by the returned value's SBValue::GetError.
  SBValue GetValue() const;

  /// Return true if the value is an error the function threw rather than a
  /// value it returned.
  bool IsThrownError() const;

private:
  friend class SBThread;

  SBStopReturnValue(const lldb::ValueObjectSP &valobj_sp, bool is_thrown_error);

  // This unique pointer is made in the constructor and is always valid.
  std::unique_ptr<StopReturnValueImpl> m_opaque_up;
};

} // namespace lldb

#endif // LLDB_API_SBSTOPRETURNVALUE_H
