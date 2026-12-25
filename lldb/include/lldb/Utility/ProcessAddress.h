//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_UTILITY_PROCESSADDRESS_H
#define LLDB_UTILITY_PROCESSADDRESS_H

#include "lldb/lldb-defines.h"
#include "lldb/lldb-types.h"
#include "llvm/Support/FormatVariadic.h"
#include <optional>
#include <utility>

namespace lldb_private {

/// An address in a process, qualified by an address space.
class ProcessAddress {
  lldb::addr_t m_value = LLDB_INVALID_ADDRESS;
  lldb::addr_space_t m_addr_space = LLDB_DEFAULT_ADDRESS_SPACE_ID;
  /// If this has a value, then this is a thread specific address.
  std::optional<lldb::tid_t> m_tid;

public:
  /// An invalid address in the default address space.
  ProcessAddress() = default;

  /// Implicit so existing lldb::addr_t call sites keep working.
  ProcessAddress(lldb::addr_t load_addr) : m_value(load_addr) {}

  ProcessAddress(lldb::addr_t addr, lldb::addr_space_t addr_space,
                 std::optional<lldb::tid_t> tid = std::nullopt)
      : m_value(addr), m_addr_space(addr_space), m_tid(tid) {}

  bool IsInDefaultAddressSpace() const {
    return m_addr_space == LLDB_DEFAULT_ADDRESS_SPACE_ID;
  }

  lldb::addr_t GetValue() const { return m_value; }

  lldb::addr_space_t GetAddressSpace() const { return m_addr_space; }

  std::optional<lldb::tid_t> GetThreadID() const { return m_tid; }

  /// The address \a offset bytes further into the same address space.
  ProcessAddress operator+(lldb::addr_t offset) const {
    return ProcessAddress(m_value + offset, m_addr_space, m_tid);
  }

  /// The address \a offset bytes back in the same address space.
  ProcessAddress operator-(lldb::addr_t offset) const {
    return ProcessAddress(m_value - offset, m_addr_space, m_tid);
  }

  /// The address space and the address, without the thread. As a key, it keeps
  /// the addresses of one address space adjacent and sorted by address.
  std::pair<lldb::addr_space_t, lldb::addr_t> GetSpaceAndValue() const {
    return {m_addr_space, m_value};
  }

  /// The address that GetSpaceAndValue returned \a space_and_value for.
  static ProcessAddress CreateFromSpaceAndValue(
      const std::pair<lldb::addr_space_t, lldb::addr_t> &space_and_value) {
    return ProcessAddress(space_and_value.second, space_and_value.first);
  }

  friend bool operator==(const ProcessAddress &lhs, const ProcessAddress &rhs) {
    return lhs.m_value == rhs.m_value && lhs.m_addr_space == rhs.m_addr_space &&
           lhs.m_tid == rhs.m_tid;
  }

  friend bool operator!=(const ProcessAddress &lhs, const ProcessAddress &rhs) {
    return !(lhs == rhs);
  }
};

} // namespace lldb_private

namespace llvm {
/// Prints the address in hex. Addresses outside the default address space or
/// specific to a thread are printed as <as:1, tid:0x2, 0x1234>. The address
/// space is omitted if it is the default and the thread ID if there is none.
template <> struct format_provider<lldb_private::ProcessAddress> {
  static void format(const lldb_private::ProcessAddress &addr, raw_ostream &OS,
                     StringRef Style) {
    const std::optional<lldb::tid_t> tid = addr.GetThreadID();
    if (addr.IsInDefaultAddressSpace() && !tid) {
      OS << formatv("{0:x}", addr.GetValue());
      return;
    }
    OS << '<';
    if (!addr.IsInDefaultAddressSpace())
      OS << formatv("as:{0}, ", addr.GetAddressSpace());
    if (tid)
      OS << formatv("tid:{0:x}, ", *tid);
    OS << formatv("{0:x}>", addr.GetValue());
  }
};
} // namespace llvm

#endif // LLDB_UTILITY_PROCESSADDRESS_H
