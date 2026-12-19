//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Owning register metadata, logical identities, and external numbering maps.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_REGISTERSCHEMA_H
#define LLDB_REGISTER_REGISTERSCHEMA_H

#include "lldb/Register/RegisterType.h"
#include "lldb/lldb-defines.h"
#include "lldb/lldb-enumerations.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lldb_private {

/// A logical register identity scoped to one description, independent of an
/// exposed table index, external register number, or storage offset.
enum class RegisterID : uint32_t { Invalid = LLDB_INVALID_REGNUM };

/// Metadata for one logical register, independent of where its bytes are saved.
///
/// Relationships contain RegisterIDs from the same description, not array
/// indices. A single value_registers parent describes an alias slice; multiple
/// parents describe an ordered composite. Type pointers are borrowed from type
/// nodes retained by the owning description.
struct RegisterDescriptor {
  using Numbering = std::array<uint32_t, lldb::kNumRegisterKinds>;
  RegisterID id = RegisterID::Invalid;
  std::string name;
  std::string alt_name;
  uint32_t byte_size = 0;
  lldb::Encoding encoding = lldb::eEncodingUint;
  lldb::Format format = lldb::eFormatHex;

  /// External numbers indexed by RegisterKind; absent mappings use
  /// LLDB_INVALID_REGNUM. These numbers are distinct from the logical ID.
  Numbering numbers;
  std::vector<RegisterID> value_registers;

  /// Other cached values that become stale when this register is written.
  std::vector<RegisterID> invalidate_registers;

  /// Least-significant byte position within a single parent logical value.
  uint32_t value_byte_offset = 0;
  const RegisterType *type = nullptr;

  /// Writing this value clears the remaining high bytes of its parent.
  RegisterID zero_extend_parent = RegisterID::Invalid;

  /// Little-endian bytes of an architectural constant. Empty for ordinary
  /// registers; zero registers need no saved-state buffer.
  std::vector<uint8_t> constant_value;

  RegisterDescriptor() { numbers.fill(LLDB_INVALID_REGNUM); }
  RegisterDescriptor(RegisterID id, llvm::StringRef name, const char *alt_name,
                     uint32_t byte_size, lldb::Encoding encoding,
                     lldb::Format format)
      : id(id), name(name.str()), alt_name(alt_name ? alt_name : ""),
        byte_size(byte_size), encoding(encoding), format(format) {
    numbers.fill(LLDB_INVALID_REGNUM);
  }

  RegisterDescriptor(RegisterID id, llvm::StringRef name, const char *alt_name,
                     uint32_t byte_size, lldb::Encoding encoding,
                     lldb::Format format, Numbering numbers,
                     llvm::ArrayRef<RegisterID> value_registers = {},
                     llvm::ArrayRef<RegisterID> invalidate_registers = {},
                     const RegisterType *type = nullptr)
      : id(id), name(name.str()), alt_name(alt_name ? alt_name : ""),
        byte_size(byte_size), encoding(encoding), format(format),
        numbers(numbers),
        value_registers(value_registers.begin(), value_registers.end()),
        invalidate_registers(invalidate_registers.begin(),
                             invalidate_registers.end()),
        type(type) {}
};

/// A named presentation group of logical register IDs. Group membership and
/// order are independent of physical buffer placement.
struct RegisterGroup {
  std::string name;
  std::string short_name;
  std::vector<RegisterID> registers;
};

/// Finalized, owning metadata shared by layouts and register contexts.
///
/// An architecture describes names, logical identities, numbering, types, and
/// value relationships here. OS and file-format offsets belong in
/// RegisterLayout; process access belongs in a RegisterContext implementation.
/// Borrowed views and descriptor pointers remain valid while this description
/// is unchanged.
///
/// Create() validates the input and builds lookup maps before publication. Keep
/// the finalized object shared and const when exposing it to consumers.
class RegisterSchema final {
public:
  using SP = std::shared_ptr<const RegisterSchema>;
  static llvm::Expected<SP>
  Create(std::vector<RegisterDescriptor> registers,
         std::vector<RegisterGroup> groups = {},
         std::vector<std::shared_ptr<const RegisterType>> types = {}) {
    auto schema =
        Build(std::move(registers), std::move(groups), std::move(types));
    if (!schema)
      return schema.takeError();
    return std::make_shared<const RegisterSchema>(std::move(*schema));
  }

  /// Own every type node referenced by a description, including enum fields.
  using OwnedTypes = std::vector<std::shared_ptr<const RegisterType>>;

  /// Validate and take ownership of registers, groups, and referenced type
  /// nodes. Reject invalid sizes, duplicate IDs, missing relationships, cycles,
  /// and invalid group members. When names or external numbers are shared by
  /// aliases, lookup preserves the first matching register in input order.
  static llvm::Expected<RegisterSchema>
  Build(std::vector<RegisterDescriptor> registers,
        std::vector<RegisterGroup> groups = {}, OwnedTypes types = {});

  llvm::ArrayRef<RegisterDescriptor> GetRegisters() const {
    return m_registers;
  }

  llvm::ArrayRef<RegisterGroup> GetGroups() const { return m_groups; }
  llvm::ArrayRef<std::shared_ptr<const RegisterType>> GetOwnedTypes() const {
    return m_owned_types;
  }

  llvm::ArrayRef<RegisterID> GetUserRegisters() const {
    return m_user_registers;
  }

  /// Copy the metadata with a new user-visible order or subset of registers.
  /// IDs and storage order are preserved. Unknown or repeated IDs are errors.
  llvm::Expected<RegisterSchema>
  WithUserRegisters(llvm::ArrayRef<RegisterID> order) const;

  /// Return a descriptor by its stored table index, or nullptr when out of
  /// range.
  const RegisterDescriptor *GetRegisterAtIndex(size_t index) const {
    return index < m_registers.size() ? &m_registers[index] : nullptr;
  }

  /// Look up the ID at a user-visible position, which can differ from the
  /// descriptor's storage order.
  const RegisterDescriptor *GetUserRegisterAtIndex(size_t index) const {
    return index < m_user_registers.size() ? Find(m_user_registers[index])
                                           : nullptr;
  }

  /// Inverse of GetUserRegisterAtIndex. Hidden registers have no user index.
  std::optional<size_t> GetUserRegisterIndex(RegisterID id) const;

  /// Return a presentation group, or nullptr when the index is out of range.
  const RegisterGroup *GetGroupAtIndex(size_t index) const {
    return index < m_groups.size() ? &m_groups[index] : nullptr;
  }

  /// Look up a logical ID; return nullptr if it is not in this description.
  const RegisterDescriptor *Find(RegisterID id) const;

  /// Find an exact, case-sensitive name, then an alternate name. Return nullptr
  /// if neither lookup succeeds.
  const RegisterDescriptor *Find(llvm::StringRef name) const;

  /// Resolve external numbering to a logical value, never a table index.
  const RegisterDescriptor *FindByNumber(lldb::RegisterKind kind,
                                         uint32_t number) const;

  /// Return the logical ID or LLDB_INVALID_REGNUM for an unmapped number.
  RegisterID FindIDByNumber(lldb::RegisterKind kind, uint32_t number) const {
    const auto *reg = FindByNumber(kind, number);
    return reg ? reg->id : RegisterID::Invalid;
  }

  /// Debugger name lookup: generic roles take precedence over aliases, then
  /// names and alternate names are compared without regard to case.
  const RegisterDescriptor *FindByName(llvm::StringRef name,
                                       size_t start_index = 0) const;

  /// Index in GetRegisters(), independent of the user-visible order.
  std::optional<size_t> GetIndex(RegisterID id) const;

  /// Convert through a logical register identity. Return LLDB_INVALID_REGNUM
  /// when either numbering scheme or the requested mapping is unavailable.
  uint32_t ConvertNumber(lldb::RegisterKind source_kind, uint32_t number,
                         lldb::RegisterKind target_kind) const;

  /// Find a group by its exact short name, or return nullptr.
  const RegisterGroup *FindGroup(llvm::StringRef short_name) const;

  /// Return the first presentation group containing the ID, or nullptr.
  const RegisterGroup *FindGroupForRegister(RegisterID id) const;
  bool IsInGroup(RegisterID id, llvm::StringRef short_name) const;

private:
  RegisterSchema() = default;
  OwnedTypes m_owned_types;
  std::vector<RegisterDescriptor> m_registers;
  std::vector<RegisterGroup> m_groups;
  std::vector<RegisterID> m_user_registers;
  // Only needed when the presentation differs from descriptor order.
  std::vector<uint32_t> m_user_indices;
  // Empty when Build verified that every ID equals its descriptor index.
  llvm::DenseMap<RegisterID, size_t> m_ids;
  std::map<std::string, size_t, std::less<>> m_names;
  std::array<llvm::DenseMap<uint32_t, size_t>, lldb::kNumRegisterKinds>
      m_numbers;
};

/// A number is meaningful only with its numbering scheme. Conversion and name
/// lookup are queries of a description, never state retained from a Thread.
struct RegisterNumber {
  lldb::RegisterKind kind = lldb::kNumRegisterKinds;
  uint32_t number = LLDB_INVALID_REGNUM;

  RegisterNumber() = default;
  RegisterNumber(lldb::RegisterKind kind, uint32_t number)
      : kind(kind), number(number) {}

  /// Check the number and kind sentinels, without consulting target metadata. A
  /// structurally valid number can still be absent from a description.
  bool IsValid() const {
    return kind < lldb::kNumRegisterKinds && number != LLDB_INVALID_REGNUM;
  }

  /// Find the logical register in a description, or return nullptr if unmapped.
  const RegisterDescriptor *Resolve(const RegisterSchema &description) const {
    return description.FindByNumber(kind, number);
  }

  /// Convert to another numbering scheme, returning LLDB_INVALID_REGNUM if
  /// either the source number or the target mapping is unavailable.
  uint32_t GetAsKind(const RegisterSchema &description,
                     lldb::RegisterKind target) const {
    return description.ConvertNumber(kind, number, target);
  }

  /// Return a borrowed primary name, or an empty view if resolution fails.
  llvm::StringRef GetName(const RegisterSchema &description) const {
    const auto *reg = Resolve(description);
    return reg ? reg->name : llvm::StringRef();
  }

  /// Return true only when both numbers resolve to the same logical ID. Two
  /// unresolved numbers are not considered the same register.
  bool RefersToSameRegister(const RegisterSchema &description,
                            RegisterNumber other) const {
    const auto *reg = Resolve(description);
    const auto *rhs = other.Resolve(description);
    return reg && rhs && reg->id == rhs->id;
  }
};

} // namespace lldb_private

#endif
