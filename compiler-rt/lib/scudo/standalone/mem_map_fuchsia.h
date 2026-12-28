//===-- mem_map_fuchsia.h ---------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef SCUDO_MEM_MAP_FUCHSIA_H_
#define SCUDO_MEM_MAP_FUCHSIA_H_

#include "mem_map_base.h"

#if SCUDO_FUCHSIA

#include <stdint.h>

namespace scudo {

class MemMapFuchsia final : public MemMapBase<MemMapFuchsia> {
public:
  constexpr MemMapFuchsia() = default;

  // Impls for base functions.
  bool mapImpl(uptr Addr, uptr Size, const char *Name, uptr Flags);
  void unmapImpl(uptr Addr, uptr Size);
  bool remapImpl(uptr Addr, uptr Size, const char *Name, uptr Flags);
  void setMemoryPermissionImpl(uptr Addr, uptr Size, uptr Flags);
  void releasePagesToOSImpl(uptr From, uptr Size) {
    return releaseAndZeroPagesToOSImpl(From, Size);
  }
  void releaseAndZeroPagesToOSImpl(uptr From, uptr Size);
  uptr getBaseImpl() { return MapBase; }
  uptr getCapacityImpl() { return MapCapacity; }
  s64 getResidentPagesImpl(uptr From, uptr Size);

private:
  friend class ReservedMemoryFuchsia;

  // Used by ReservedMemoryFuchsia::dispatch.
  MemMapFuchsia(uptr Base, uptr Capacity, bool OwnsVmo);

  // Virtual memory base address and size of the mapping subrange still in use.
  // unmapImpl() can shrink this range, either at the beginning or at the end.
  uptr MapBase = 0;
  uptr MapCapacity = 0;

  // True when this MemMap is the sole owner of its backing VMO (standalone
  // mapImpl() or whole-reservation dispatch), so unmapping all of MapCapacity
  // drops the last kernel reference without a prior decommit.
  bool OwnsVmo = false;
};

class ReservedMemoryFuchsia final
    : public ReservedMemory<ReservedMemoryFuchsia, MemMapFuchsia> {
public:
  constexpr ReservedMemoryFuchsia() = default;

  bool createImpl(uptr Addr, uptr Size, const char *Name, uptr Flags);
  bool createAlignedImpl(uptr Addr, uptr Size, uptr Alignment, const char *Name,
                         uptr Flags);
  void releaseImpl();
  MemMapT dispatchImpl(uptr Addr, uptr Size);
  uptr getBaseImpl() { return Base; }
  uptr getCapacityImpl() { return Capacity; }

private:
  uptr Base = 0;
  uptr Capacity = 0;
};

} // namespace scudo

#endif // SCUDO_FUCHSIA

#endif // SCUDO_MEM_MAP_FUCHSIA_H_
