//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Semantic types used to interpret register values and describe them in XML.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_REGISTERTYPE_H
#define LLDB_REGISTER_REGISTERTYPE_H

#include "lldb/lldb-enumerations.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace lldb_private {

class Stream;
class Log;

/// Semantic interpretation of a register value, independent of its storage.
///
/// The XML ID names a type within a target description; GetUID() identifies
/// this particular object for host-side caches. Dependencies and composite
/// child types are borrowed and must outlive the types that reference them.
class RegisterType {
public:
  enum RegisterTypeKind {
    eRegisterTypeKindFlags,
    eRegisterTypeKindEnum,
    eRegisterTypeKindBuiltin,
    eRegisterTypeKindVector,
    eRegisterTypeKindUnion,
  };

  RegisterTypeKind getKind() const { return m_kind; }

  RegisterType(RegisterTypeKind kind, std::string id);
  RegisterType(const RegisterType &) = delete;
  RegisterType &operator=(const RegisterType &) = delete;
  RegisterType(RegisterType &&) = delete;
  RegisterType &operator=(RegisterType &&) = delete;

  /// Emit dependencies before this definition, escaping XML attribute values.
  ///
  /// \p previously_emitted is shared across one target description and
  /// suppresses duplicate definitions by XML ID, not by host-side object
  /// identity.
  virtual void ToXML(Stream &strm,
                     std::unordered_set<std::string> &previously_emitted,
                     const RegisterType *user = nullptr) const;

  /// Print a string escaped for use as an XML attribute value.
  static void PrintXMLAttributeValue(Stream &strm, llvm::StringRef value);

  virtual ~RegisterType() = default;

  /// Output the register type as an XML element. That is, "<foo ...>" until the
  /// closing </foo>, including any child types in between. For example the
  /// flags in a register flag set.
  virtual void ToXMLElement(Stream &strm,
                            const RegisterType *user = nullptr) const = 0;

  /// Return the target-description identifier used for XML type references.
  const std::string &GetID() const { return m_id; }

  /// Return an identifier unique among all RegisterType instances constructed
  /// during the lifetime of the LLDB host process. The identifier is not
  /// reused after this instance is destroyed.
  uint64_t GetUID() const { return m_uid; }

  /// Return this type's fixed size in bytes, if it has one. No byte size means
  /// it depends on the target.
  virtual std::optional<uint64_t> GetByteSize() const { return std::nullopt; }

  llvm::ArrayRef<const RegisterType *> GetDependencies() const {
    return m_dependencies;
  }

  /// Record borrowed types that must be emitted before this type in target XML.
  /// This does not transfer ownership or extend their lifetimes.
  void SetDependencies(std::vector<const RegisterType *> dependencies) {
    m_dependencies = dependencies;
  }

private:
  const RegisterTypeKind m_kind;
  const std::string m_id;
  const uint64_t m_uid;
  std::vector<const RegisterType *> m_dependencies;
};

/// A register type whose value is interpreted as a structured layout.
class RegisterTypeComposite : public RegisterType {
public:
  static bool classof(const RegisterType *type) {
    return type->getKind() == eRegisterTypeKindVector ||
           type->getKind() == eRegisterTypeKindUnion;
  }

protected:
  RegisterTypeComposite(RegisterTypeKind kind, std::string id);
};

/// A predefined GDB target-description type. Builtin types are referenced by
/// name and are not emitted as XML definitions.
class RegisterTypeBuiltin : public RegisterType {
public:
  /// A missing byte size means the size depends on the target.
  RegisterTypeBuiltin(std::string id, lldb::Encoding encoding,
                      lldb::Format format, std::optional<uint64_t> byte_size);

  lldb::Encoding GetEncoding() const { return m_encoding; }
  lldb::Format GetFormat() const { return m_format; }
  std::optional<uint64_t> GetByteSize() const override { return m_byte_size; }

  void ToXML(Stream &strm, std::unordered_set<std::string> &previously_emitted,
             const RegisterType *user = nullptr) const override;
  void ToXMLElement(Stream &strm,
                    const RegisterType *user = nullptr) const override;

  static bool classof(const RegisterType *type) {
    return type->getKind() == eRegisterTypeKindBuiltin;
  }

private:
  const lldb::Encoding m_encoding;
  const lldb::Format m_format;
  const std::optional<uint64_t> m_byte_size;
};

/// A GDB target-description vector type. The element type must outlive it.
class RegisterTypeVector : public RegisterTypeComposite {
public:
  RegisterTypeVector(std::string id, const RegisterType *element_type,
                     uint32_t count);

  const RegisterType *GetElementType() const { return m_element_type; }
  uint32_t GetCount() const { return m_count; }
  std::optional<uint64_t> GetByteSize() const override;

  /// Check whether this type can describe a register of the supplied byte size.
  /// Target-sized builtin elements are resolved using the enclosing size.
  bool IsByteSizeCompatible(uint64_t byte_size) const;

  void DumpToLog(Log *log) const;

  void ToXMLElement(Stream &strm,
                    const RegisterType *user = nullptr) const override;

  static bool classof(const RegisterType *type) {
    return type->getKind() == eRegisterTypeKindVector;
  }

private:
  const RegisterType *m_element_type;
  const uint32_t m_count;
};

/// A GDB target-description union type. Each field is an alternative view of
/// the same register data. Referenced field types must outlive the union.
class RegisterTypeUnion : public RegisterTypeComposite {
public:
  /// One alternative interpretation of a union value; the type is borrowed.
  class Field {
  public:
    Field(std::string name, const RegisterType *type);

    const std::string &GetName() const { return m_name; }
    const RegisterType *GetType() const { return m_type; }

  private:
    const std::string m_name;
    const RegisterType *m_type;
  };

  RegisterTypeUnion(std::string id, std::vector<Field> fields);

  const std::vector<Field> &GetFields() const { return m_fields; }
  std::optional<uint64_t> GetByteSize() const override;
  bool IsByteSizeCompatible(uint64_t byte_size) const;

  void DumpToLog(Log *log) const;

  void ToXMLElement(Stream &strm,
                    const RegisterType *user = nullptr) const override;

  static bool classof(const RegisterType *type) {
    return type->getKind() == eRegisterTypeKindUnion;
  }

private:
  const std::vector<Field> m_fields;
};

} // namespace lldb_private

#endif // LLDB_REGISTER_REGISTERTYPE_H
