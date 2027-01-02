//===-- report.cpp ----------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "report.h"

#include "atomic_helpers.h"
#include "chunk.h"
#include "string_utils.h"

#ifndef __STDC_FORMAT_MACROS
// Ensure PRIu64 macro is available
#define __STDC_FORMAT_MACROS 1
#endif
#include <inttypes.h>
#include <stdarg.h>

namespace scudo {

class ScopedErrorReport {
public:
  ScopedErrorReport() : Message() { Message.append("Scudo ERROR: "); }
  FORMAT(2, 3) void append(const char *Format, ...) {
    va_list Args;
    va_start(Args, Format);
    Message.vappend(Format, Args);
    va_end(Args);
  }
  NORETURN ~ScopedErrorReport() { reportRawError(Message.data()); }

private:
  ScopedString Message;
};

inline void NORETURN trap() { __builtin_trap(); }

// This could potentially be called recursively if a CHECK fails in the reports.
void NORETURN reportCheckFailed(const char *File, int Line,
                                const char *Condition, u64 Value1, u64 Value2) {
  static atomic_u32 NumberOfCalls;
  if (atomic_fetch_add(&NumberOfCalls, 1, memory_order_relaxed) > 2) {
    // TODO(kostyak): maybe sleep here?
    trap();
  }
  ScopedErrorReport Report;
  Report.append("CHECK failed @ %s:%d %s ((u64)op1=%" PRIu64
                ", (u64)op2=%" PRIu64 ")\n",
                File, Line, Condition, Value1, Value2);
}

// Generic string fatal error message.
void NORETURN reportError(const char *Message) {
  ScopedErrorReport Report;
  Report.append("%s\n", Message);
}

// Generic fatal error message without ScopedString.
void NORETURN reportRawError(const char *Message) {
  outputRaw(Message);
  setAbortMessage(Message);
  die();
}

void NORETURN reportInvalidFlag(const char *FlagType, const char *Value) {
  ScopedErrorReport Report;
  Report.append("invalid value for %s option: '%s'\n", FlagType, Value);
}

// The checksum of a chunk header is invalid. This could be caused by an
// {over,under}write of the header, a pointer that is not an actual chunk.
void NORETURN reportHeaderCorruption(void *Header, const void *Ptr) {
  ScopedErrorReport Report;
  Report.append("corrupted chunk header at address %p", Ptr);
  if (*static_cast<Chunk::PackedHeader *>(Header) == 0U) {
    // Header all zero, which could indicate that this might be a pointer that
    // has been double freed but the memory has been released to the kernel.
    Report.append(": chunk header is zero and might indicate memory corruption "
                  "or a double free\n");
  } else {
    Report.append(": most likely due to memory corruption\n");
  }
}

// The checksum of the header of a Secondary block is invalid. This could be
// caused by an {over,under}write of the header.
void NORETURN reportSecondaryHeaderCorruption(const void *Ptr) {
  ScopedErrorReport Report;
  Report.append("corrupted secondary header at address %p: most likely due to "
                "memory corruption\n",
                Ptr);
}

// The allocator was compiled with parameters that conflict with field size
// requirements.
void NORETURN reportSanityCheckError(const char *Field) {
  ScopedErrorReport Report;
  Report.append("maximum possible %s doesn't fit in header\n", Field);
}

// We enforce a maximum alignment, to keep fields smaller and generally prevent
// integer overflows, or unexpected corner cases.
void NORETURN reportAlignmentTooBig(uptr Alignment, uptr MaxAlignment) {
  ScopedErrorReport Report;
  Report.append("invalid allocation alignment: %zu exceeds maximum supported "
                "alignment of %zu\n",
                Alignment, MaxAlignment);
}

// See above, we also enforce a maximum size.
void NORETURN reportAllocationSizeTooBig(uptr UserSize, uptr TotalSize,
                                         uptr MaxSize) {
  ScopedErrorReport Report;
  Report.append("requested allocation size %zu (%zu after adjustments) exceeds "
                "maximum supported size of %zu\n",
                UserSize, TotalSize, MaxSize);
}

void NORETURN reportOutOfBatchClass() {
  ScopedErrorReport Report;
  Report.append("Unable to allocate a batch object\n");
}

void NORETURN reportOutOfMemory(uptr RequestedSize) {
  ScopedErrorReport Report;
  Report.append("out of memory trying to allocate %zu bytes\n", RequestedSize);
}

static const char *stringifyAction(AllocatorAction Action) {
  switch (Action) {
  case AllocatorAction::Recycling:
    return "recycling";
  case AllocatorAction::Deallocating:
    return "deallocating";
  case AllocatorAction::Reallocating:
    return "reallocating";
  case AllocatorAction::Sizing:
    return "sizing";
  }
  return "<invalid action>";
}

static const char *stringifyOrigin(u8 Origin) {
  switch (Chunk::originBaseType(Origin)) {
  case Chunk::Origin::Malloc:
    return "malloc";
  case Chunk::Origin::New:
    return "new";
  case Chunk::Origin::NewArray:
    return "new[]";
  case Chunk::Origin::Memalign:
    return "memalign";
  default:
    return "<invalid origin>";
  }
}

static const char *stringifyOriginFlags(u8 Origin) {
  bool Sized = Chunk::originSized(Origin);
  bool Aligned = Chunk::originAligned(Origin);
  if (Sized && Aligned)
    return "sized aligned ";
  else if (Sized)
    return "sized ";
  else if (Aligned)
    return "aligned ";
  return "";
}

// The chunk is not in a state congruent with the operation we want to perform.
// This is usually the case with a double-free, a realloc of a freed pointer.
void NORETURN reportInvalidChunkState(AllocatorAction Action, const void *Ptr) {
  ScopedErrorReport Report;
  Report.append("invalid chunk state when %s address %p\n",
                stringifyAction(Action), Ptr);
}

void NORETURN reportMisalignedPointer(AllocatorAction Action, const void *Ptr) {
  ScopedErrorReport Report;
  Report.append("misaligned pointer when %s address %p\n",
                stringifyAction(Action), Ptr);
}

// The deallocation function used is at odds with the one used to allocate the
// chunk (eg: new[]/delete or malloc/delete, and so on).
void NORETURN reportDeallocTypeMismatch(AllocatorAction Action, const void *Ptr,
                                        u8 AllocOrigin, u8 DeallocOrigin) {
  ScopedErrorReport Report;
  Report.append("allocation type mismatch when %s address %p (%s%s vs %s%s)\n",
                stringifyAction(Action), Ptr, stringifyOriginFlags(AllocOrigin),
                stringifyOrigin(AllocOrigin),
                stringifyOriginFlags(DeallocOrigin),
                stringifyOrigin(DeallocOrigin));
}

// The size specified to the delete operator does not match the one that was
// passed to new when allocating the chunk.
void NORETURN reportDeleteSizeMismatch(const void *Ptr, uptr Size,
                                       uptr ExpectedSize,
                                       uptr ExpectedUsableSize) {
  ScopedErrorReport Report;
  Report.append("invalid sized delete when deallocating address %p (%zu vs ",
                Ptr, Size);
  if (ExpectedUsableSize == 0)
    Report.append("%zu", ExpectedSize);
  else
    Report.append("[%zu,%zu]", ExpectedSize, ExpectedUsableSize);
  Report.append(")\n");
}

void NORETURN reportDeleteAlignmentMismatch(const void *Ptr, uptr Alignment) {
  ScopedErrorReport Report;
  Report.append("invalid aligned delete when deallocating address %p (%zu bit "
                "align vs %zu bit align)\n",
                Ptr,
                getLeastSignificantSetBitIndex(reinterpret_cast<uptr>(Ptr)),
                getLeastSignificantSetBitIndex(Alignment));
}

void NORETURN reportAlignmentNotPowerOfTwo(uptr Alignment) {
  ScopedErrorReport Report;
  Report.append(
      "invalid allocation alignment: %zu, alignment must be a power of two\n",
      Alignment);
}

void NORETURN reportCallocOverflow(uptr Count, uptr Size) {
  ScopedErrorReport Report;
  Report.append("calloc parameters overflow: count * size (%zu * %zu) cannot "
                "be represented with type size_t\n",
                Count, Size);
}

void NORETURN reportReallocarrayOverflow(uptr Count, uptr Size) {
  ScopedErrorReport Report;
  Report.append("reallocarray parameters overflow: count * size (%zu * %zu) "
                "cannot be represented with type size_t\n",
                Count, Size);
}

void NORETURN reportInvalidPosixMemalignAlignment(uptr Alignment) {
  ScopedErrorReport Report;
  Report.append(
      "invalid alignment requested in posix_memalign: %zu, alignment must be a "
      "power of two and a multiple of sizeof(void *) == %zu\n",
      Alignment, sizeof(void *));
}

void NORETURN reportPvallocOverflow(uptr Size) {
  ScopedErrorReport Report;
  Report.append("pvalloc parameters overflow: size %zu rounded up to system "
                "page size %zu cannot be represented in type size_t\n",
                Size, getPageSizeCached());
}

void NORETURN reportInvalidAlignedAllocAlignment(uptr Alignment, uptr Size) {
  ScopedErrorReport Report;
  Report.append("invalid alignment requested in aligned_alloc: %zu, alignment "
                "must be a power of two and the requested size %zu must be a "
                "multiple of alignment\n",
                Alignment, Size);
}

} // namespace scudo
