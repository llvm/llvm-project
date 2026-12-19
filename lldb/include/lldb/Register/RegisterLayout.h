//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Mappings between logical register values and concrete saved-register
/// buffers.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_REGISTERLAYOUT_H
#define LLDB_REGISTER_REGISTERLAYOUT_H

#include "lldb/Register/RegisterSchema.h"
#include "lldb/Register/RegisterValue.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <map>
#include <optional>
#include <utility>
#include <variant>

namespace lldb_private {

/// A buffer identity scoped to one layout, not a register number or byte
/// offset.
enum class RegisterBufferID : uint32_t {};

/// Layouts for a single flat register image use this one buffer.
constexpr RegisterBufferID RegisterImageBuffer{0};

/// The declared byte extent of one independently acquired storage buffer.
struct RegisterBufferSpec {
  RegisterBufferID id;
  uint64_t byte_size;
};

/// A contiguous range of buffer bytes contributing to an encoded register
/// value. value_offset indexes the encoded value in layout byte order, rather
/// than a least-significant-byte offset.
struct RegisterByteMapping {
  RegisterBufferID buffer;
  uint64_t byte_offset;
  uint32_t byte_size;
  uint32_t value_offset = 0;
};

/// A borrowed read-only buffer image. The caller owns the supplied bytes.
struct RegisterBuffer {
  RegisterBufferID buffer;
  llvm::ArrayRef<uint8_t> bytes;
};

/// A borrowed writable buffer image. Writes modify the caller-owned bytes.
struct MutableRegisterBuffer {
  RegisterBufferID buffer;
  llvm::MutableArrayRef<uint8_t> bytes;
};

/// A conversion between a saved representation and logical register bytes.
/// Instances have static lifetime. Their identity is part of the saved format.
/// The layout validates the declared input ranges before invoking either
/// function. A write preserves bytes outside the encoded value's storage.
struct RegisterConversion {
  uint32_t byte_size;
  llvm::Error (*read)(llvm::ArrayRef<RegisterBuffer>, lldb::ByteOrder,
                      llvm::MutableArrayRef<uint8_t>);
  llvm::Error (*write)(llvm::ArrayRef<uint8_t>, lldb::ByteOrder,
                       llvm::ArrayRef<MutableRegisterBuffer>);
};

/// One saved representation of a logical value. Direct mappings may span
/// buffers and optionally zero-fill inactive lanes. A conversion declares
/// its inputs separately because they need not correspond to output bytes.
class RegisterLocation {
public:
  static RegisterLocation Unavailable() {
    return RegisterLocation(std::monostate{});
  }

  /// Bytes are already in the saved format's byte order.
  static RegisterLocation Constant(std::vector<uint8_t> bytes) {
    return RegisterLocation(std::move(bytes));
  }

  static RegisterLocation InBuffer(RegisterBufferID buffer, uint64_t offset,
                                   uint32_t size, bool zero_fill = false) {
    return Split({{buffer, offset, size}}, zero_fill);
  }

  static RegisterLocation Split(std::vector<RegisterByteMapping> mappings,
                                bool zero_fill = false) {
    return RegisterLocation(Direct{std::move(mappings), zero_fill});
  }

  /// The conversion must have static lifetime. Input ranges may overlap.
  static RegisterLocation Converted(const RegisterConversion &conversion,
                                    std::vector<RegisterByteMapping> inputs) {
    return RegisterLocation(Conversion{&conversion, std::move(inputs)});
  }
  static RegisterLocation Converted(RegisterConversion &&,
                                    std::vector<RegisterByteMapping>) = delete;

  bool IsUnavailable() const {
    return std::holds_alternative<std::monostate>(m_storage);
  }
  bool IsStored() const {
    return std::holds_alternative<Direct>(m_storage) ||
           std::holds_alternative<Conversion>(m_storage);
  }
  const std::vector<uint8_t> *GetConstant() const {
    return std::get_if<std::vector<uint8_t>>(&m_storage);
  }
  bool IsZeroFilled() const {
    const auto *direct = std::get_if<Direct>(&m_storage);
    return direct && direct->zero_fill;
  }
  const RegisterConversion *GetConversion() const {
    const auto *converted = std::get_if<Conversion>(&m_storage);
    return converted ? converted->operation : nullptr;
  }
  llvm::ArrayRef<RegisterByteMapping> GetMappings() const {
    if (const auto *direct = std::get_if<Direct>(&m_storage))
      return direct->mappings;
    return {};
  }
  /// Ranges that must be available before reading or writing.
  llvm::ArrayRef<RegisterByteMapping> GetRequiredRanges() const {
    if (const auto *converted = std::get_if<Conversion>(&m_storage))
      return converted->inputs;
    return GetMappings();
  }

private:
  struct Direct {
    std::vector<RegisterByteMapping> mappings;
    bool zero_fill;
  };
  struct Conversion {
    const RegisterConversion *operation;
    std::vector<RegisterByteMapping> inputs;
  };
  using Storage =
      std::variant<std::monostate, std::vector<uint8_t>, Direct, Conversion>;
  explicit RegisterLocation(Storage storage) : m_storage(std::move(storage)) {}
  Storage m_storage;
};

/// A concrete saved-register format bound to an immutable description.
///
/// A layout maps logical IDs to buffers and mappings; it neither acquires
/// native state nor owns the buffers supplied to Read() and Write(). To support
/// a new OS or file format, declare its buffer extents and register locations,
/// then use RegisterLayoutBuilder::Build to publish a validated layout.
class RegisterLayout final {
public:
  enum class Access { Read, Write };
  /// Return the stored location for an ID, or nullptr if it is unmapped.
  const RegisterLocation *Find(RegisterID id) const;

  /// Return a buffer declaration, or nullptr if the buffer is unknown.
  const RegisterBufferSpec *FindBuffer(RegisterBufferID id) const;
  size_t GetBufferSize(RegisterBufferID id) const {
    const auto *buffer = FindBuffer(id);
    return buffer ? buffer->byte_size : 0;
  }

  lldb::ByteOrder GetByteOrder() const { return m_byte_order; }

  /// Apply a new presentation to the same saved bytes. Revalidate the
  /// mapping before publishing a new snapshot.
  llvm::Expected<RegisterLayout> WithSchema(RegisterSchema::SP schema) const;

  std::shared_ptr<const RegisterSchema> GetSchema() const { return m_schema; }

  /// Whether opaque bytes still describe the same logical values and mapping.
  /// Type ownership and presentation alone do not change a saved format.
  bool HasSameStorage(const RegisterLayout &other) const;

  /// List distinct buffers needed to read or write this value. Constants need
  /// no read buffers and reject writes. A zero-extending alias may require its
  /// parent buffer for a write. Converted values require their declared input
  /// buffers. Unknown or unavailable IDs are errors.
  llvm::Expected<llvm::SmallVector<RegisterBufferID, 2>>
  GetRequiredBuffers(RegisterID id, Access access) const;

  /// Assemble and decode a logical value from borrowed buffer images. Return an
  /// error for unavailable values, invalid buffer extents, missing data, or
  /// unsupported encoding. The returned value owns its bytes.
  llvm::Expected<RegisterValue>
  Read(RegisterID id, llvm::ArrayRef<RegisterBuffer> buffers) const;

  /// Populate a saved image from bytes already in layout byte order. This
  /// records an observed value without applying architectural write effects.
  llvm::Error
  StoreRegisterBytes(RegisterID id, llvm::ArrayRef<uint8_t> bytes,
                     llvm::ArrayRef<MutableRegisterBuffer> buffers) const;

  /// Encode a value into borrowed writable buffer images. Preserve unrelated
  /// bytes, apply declared parent zero-extension, and reject nonzero writes to
  /// inactive zero-filled lanes. Constants are read-only; missing buffers or
  /// invalid value encodings are errors.
  llvm::Error Write(RegisterID id, const RegisterValue &value,
                    llvm::ArrayRef<MutableRegisterBuffer> buffers) const;

private:
  friend class RegisterLayoutBuilder;
  RegisterLayout(RegisterSchema::SP schema, lldb::ByteOrder order)
      : m_schema(std::move(schema)), m_byte_order(order),
        m_locations(m_schema ? m_schema->GetRegisters().size() : 0) {}
  llvm::Error ResolveAliases();
  llvm::Error Validate() const;
  const RegisterLocation *FindAtIndex(size_t index) const {
    const auto &slot = m_locations[index];
    return slot ? &*slot : nullptr;
  }
  std::shared_ptr<const RegisterSchema> m_schema;
  lldb::ByteOrder m_byte_order = lldb::eByteOrderInvalid;
  llvm::DenseMap<RegisterBufferID, RegisterBufferSpec> m_buffers;
  // Indexed by descriptor position. A missing mapping is distinct from
  // an explicit Unavailable location, which suppresses alias inference.
  std::vector<std::optional<RegisterLocation>> m_locations;
};

/// Map whole registers with Map or supply all ranges of a split value with
/// MapBytes. Aliases inherit their parent's placement. Omitted registers are
/// unavailable unless the schema defines a constant value.
class RegisterLayoutBuilder {
public:
  RegisterLayoutBuilder(RegisterSchema::SP schema, lldb::ByteOrder order)
      : m_layout(std::move(schema), order) {}
  void AddBuffer(RegisterBufferID id, uint64_t size);
  /// Specify an explicit encoded location, including conversions, zero-fill
  /// and unavailable registers. Build diagnoses conflicting declarations.
  void AddLocation(RegisterID id, RegisterLocation location);
  void AddRegisterLocations(llvm::function_ref<std::optional<RegisterLocation>(
                                const RegisterDescriptor &)>
                                get_location);
  /// Inspect an explicit location while composing another register.
  const RegisterLocation *Find(RegisterID id) const {
    return m_layout.Find(id);
  }
  void Map(RegisterID id, RegisterBufferID buffer, uint32_t offset);
  /// Count the value offset from the least significant byte. AddLocation
  /// accepts ranges in encoded byte order.
  void MapBytes(RegisterID id, RegisterByteMapping mapping);
  llvm::Expected<RegisterLayout> Build() &&;

private:
  std::map<RegisterID, std::vector<RegisterByteMapping>> m_mappings;
  RegisterLayout m_layout;
  bool m_invalid_buffer = false;
  bool m_invalid_location = false;
};
} // namespace lldb_private

#endif
