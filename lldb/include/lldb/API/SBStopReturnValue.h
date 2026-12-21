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

/// The value a function produced when the user stepped out of it, either a
/// normal return value or an error return.
///
/// Error returns are for languages where a function hands an error back to
/// its caller through a channel separate from its normal return value, such
/// as Swift's `throws`. They are not C++ or Objective-C exceptions: an
/// exception that unwinds through a function is not reported as that
/// function's error return.
///
/// LLDB currently only gathers this when the user explicitly steps out of a
/// function (e.g. with `thread step-out`). It is not gathered when a step-in
/// or step-over leaves a function.
class LLDB_API SBStopReturnValue {
public:
  SBStopReturnValue();

  SBStopReturnValue(const lldb::SBStopReturnValue &rhs);

  ~SBStopReturnValue();

  const SBStopReturnValue &operator=(const lldb::SBStopReturnValue &rhs);

  /// False if the thread didn't stop because the user stepped out of a
  /// function, or if LLDB couldn't find the function's return value or error
  /// return.
  explicit operator bool() const;

  bool IsValid() const;

  /// Get the function's return value or error return.
  ///
  /// If LLDB found the value but couldn't reconstruct it, the error is
  /// reported by the returned value's SBValue::GetError.
  SBValue GetValue() const;

  /// Return true if the value is an error return rather than a normal return
  /// value.
  bool IsErrorReturn() const;

private:
  friend class SBThread;

  SBStopReturnValue(const lldb::ValueObjectSP &valobj_sp, bool is_error_return);

  // This unique pointer is made in the constructor and is always valid.
  std::unique_ptr<StopReturnValueImpl> m_opaque_up;
};

} // namespace lldb

#endif // LLDB_API_SBSTOPRETURNVALUE_H
