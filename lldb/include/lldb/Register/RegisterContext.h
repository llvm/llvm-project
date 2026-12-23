//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Storage-independent access to the register values of an execution context.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_REGISTERCONTEXT_H
#define LLDB_REGISTER_REGISTERCONTEXT_H

#include "lldb/Register/RegisterCheckpoint.h"
#include "lldb/Register/RegisterSchema.h"
#include "lldb/Register/RegisterValue.h"

namespace lldb_private {

/// Access to logical register values without prescribing a saved-state format.
///
/// Implementations acquire state from a process, remote stub, or saved image
/// and provide an immutable RegisterSchema. The schema owns ordinary lookups.
/// Acquisition, cache policy, frame selection and native APIs remain in the
/// implementation. Access by RegisterID must not be
/// confused with enumeration by a description or user-visible table index.
class RegisterContext {
public:
  RegisterContext() = default;
  RegisterContext(const RegisterContext &) = delete;
  RegisterContext &operator=(const RegisterContext &) = delete;
  virtual ~RegisterContext() = default;

  /// Return the current immutable metadata, or nullptr while it is unavailable.
  /// If the register configuration changes, publish a replacement description.
  virtual std::shared_ptr<const RegisterSchema> GetSchema() const = 0;

  /// Retain a snapshot for lookups that treat missing metadata as an empty
  /// register file. Use GetSchema() when absence itself is significant.
  RegisterSchema::SP GetSchemaOrEmpty() const;

  /// Most sources resolve numbers from their immutable description. Virtual
  /// machines may also resolve an encoded, lazily described value identity.
  virtual llvm::Expected<RegisterID>
  ResolveRegisterNumber(lldb::RegisterKind kind, uint32_t number) const;

  /// Read a logical value, reporting unknown, unavailable, or inaccessible
  /// state as an error. The returned value must own any bytes acquired by the
  /// backend.
  virtual llvm::Expected<RegisterValue> ReadRegister(RegisterID id) = 0;

  /// Write a logical value and report backend or encoding failures.
  /// Implementations are responsible for invalidating dependent cached values.
  virtual llvm::Error WriteRegister(RegisterID id,
                                    const RegisterValue &value) = 0;

  /// Read and convert to an unsigned scalar, returning the supplied fallback
  /// when reading or conversion fails.
  uint64_t ReadRegisterAsUnsigned(RegisterID id, uint64_t fail_value);

  /// Encode an unsigned scalar at the described width, then delegate the write.
  /// Unknown IDs, unsupported widths, and backend failures are errors.
  llvm::Error WriteRegisterFromUnsigned(RegisterID id, uint64_t value);

  /// Discard cached state so subsequent reads reacquire it. The default
  /// implementation has no cache to invalidate.
  virtual void InvalidateAllRegisters() {}

  virtual llvm::Expected<RegisterCheckpoint> SaveCheckpoint() {
    return llvm::createStringError("register checkpoints are unavailable");
  }

  bool OwnsCheckpoint(const RegisterCheckpoint &checkpoint) const {
    auto owner = checkpoint.m_owner.lock();
    return owner && owner == m_identity && checkpoint.m_restore;
  }

  /// Only the capturing context can invoke a restore. A successful restore
  /// consumes the checkpoint. Failed restores may be retried by the caller.
  llvm::Error RestoreCheckpoint(RegisterCheckpoint &checkpoint) {
    if (!OwnsCheckpoint(checkpoint))
      return llvm::createStringError("invalid or foreign register checkpoint");
    if (auto error = checkpoint.m_restore())
      return error;
    checkpoint.m_restore = nullptr;
    return llvm::Error::success();
  }

protected:
  RegisterCheckpoint
  CreateCheckpoint(llvm::unique_function<llvm::Error()> restore) {
    if (!m_identity)
      m_identity = std::make_shared<char>();
    return RegisterCheckpoint(m_identity, std::move(restore));
  }

private:
  // Allocate an identity only for backends that actually save registers.
  std::shared_ptr<const void> m_identity;
};
} // namespace lldb_private
#endif
