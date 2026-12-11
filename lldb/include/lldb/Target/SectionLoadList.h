//===-- SectionLoadList.h -----------------------------------------------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_TARGET_SECTIONLOADLIST_H
#define LLDB_TARGET_SECTIONLOADLIST_H

#include <map>
#include <mutex>
#include <utility>

#include "lldb/Core/Section.h"
#include "lldb/Utility/ProcessAddress.h"
#include "lldb/lldb-public.h"
#include "llvm/ADT/DenseMap.h"

namespace lldb_private {

class SectionLoadList {
public:
  // Constructors and Destructors
  SectionLoadList() = default;

  SectionLoadList(const SectionLoadList &rhs);

  ~SectionLoadList() {
    // Call clear since this takes a lock and clears the section load list in
    // case another thread is currently using this section load list
    Clear();
  }

  void operator=(const SectionLoadList &rhs);

  bool IsEmpty() const;

  void Clear();

  /// The address \a section_sp was loaded at, or LLDB_INVALID_ADDRESS in the
  /// default address space if it is not loaded. It never has a thread.
  ProcessAddress GetSectionLoadAddress(const lldb::SectionSP &section_sp) const;

  /// Sections are looked up by address space and address. The thread of
  /// \a load_addr plays no part.
  bool ResolveLoadAddress(const ProcessAddress &load_addr, Address &so_addr,
                          bool allow_section_end = false) const;

  bool SetSectionLoadAddress(const lldb::SectionSP &section_sp,
                             const ProcessAddress &load_addr,
                             bool warn_multiple = false);

  // The old load address should be specified when unloading to ensure we get
  // the correct instance of the section as a shared library could be loaded at
  // more than one location.
  bool SetSectionUnloaded(const lldb::SectionSP &section_sp,
                          const ProcessAddress &load_addr);

  // Unload all instances of a section. This function can be used on systems
  // that don't support multiple copies of the same shared library to be loaded
  // at the same time.
  size_t SetSectionUnloaded(const lldb::SectionSP &section_sp);

  void Dump(Stream &s, Target *target);

protected:
  /// Where a section is loaded, as ProcessAddress::GetSpaceAndValue returns
  /// it. A section is loaded for every thread, so the thread of a
  /// ProcessAddress is not kept.
  typedef std::pair<lldb::addr_space_t, lldb::addr_t> LoadAddress;
  typedef std::map<LoadAddress, lldb::SectionSP> addr_to_sect_collection;
  typedef llvm::DenseMap<const Section *, LoadAddress> sect_to_addr_collection;
  addr_to_sect_collection m_addr_to_sect;
  sect_to_addr_collection m_sect_to_addr;
  mutable std::recursive_mutex m_mutex;
};

} // namespace lldb_private

#endif // LLDB_TARGET_SECTIONLOADLIST_H
