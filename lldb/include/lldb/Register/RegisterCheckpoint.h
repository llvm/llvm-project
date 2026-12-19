//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_REGISTERCHECKPOINT_H
#define LLDB_REGISTER_REGISTERCHECKPOINT_H

#include "llvm/ADT/FunctionExtras.h"
#include "llvm/Support/Error.h"
#include <memory>

namespace lldb_private {
/// An opaque restore operation. The backend captures any saved configuration
/// together with its bytes or remote handle. Destroying it does not restore.
class RegisterCheckpoint {
public:
  RegisterCheckpoint(RegisterCheckpoint &&) = default;
  RegisterCheckpoint &operator=(RegisterCheckpoint &&) = default;

private:
  friend class RegisterContext;
  RegisterCheckpoint(std::weak_ptr<const void> owner,
                     llvm::unique_function<llvm::Error()> restore)
      : m_owner(std::move(owner)), m_restore(std::move(restore)) {}
  std::weak_ptr<const void> m_owner;
  llvm::unique_function<llvm::Error()> m_restore;
};
} // namespace lldb_private
#endif
