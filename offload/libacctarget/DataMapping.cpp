//===- DataMapping.cpp - OpenACC data mapping ----------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// DataMapping.h includes the flang-rt descriptor, which has to come before
// AccPrint.h, see there.
#include "DataMapping.h"

#include "APITypes.h"
#include "AccPrint.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "Logger.h"
#include "OpenMP/Mapping.h"
#include "PluginManager.h"
#include "RuntimeState.h"
#include "Shared/Debug.h"
#include "SourceInfo.h"
#include "device.h"
#include "omptarget.h"
#include "openacc.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string.h>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>
using namespace llvm::acc::target;
using namespace llvm::acc::target::debug;

using llvm::SmallVector;

namespace {
enum class CopyOutType { Always, OnDelete, Never };

// TODO hook up to some env var
bool Pedantic = true;

#define STR_AND_VAL(X) #X << " " << X
#define STR_AND_VALI(X) #X << " " << (int64_t)X
#define OPT_STR_AND_VAL(X) #X << " " << (X ? std::to_string(*X) : "(nil)")
#define SOPT_STR_AND_VAL(X) #X << " " << (X ? X : "(nil)")

struct DescMappingInfoTy {
  // The size of the descriptor
  size_t DescriptorSize = 0;
  // The offset in the host descriptor where the pointer to the raw memory is
  // stored.
  size_t RawMemoryPtrOffset = 0;
};

struct MemMappingInfoTy {
  void *RawMemoryPtr = nullptr;
  void *RawMemoryBasePtr = nullptr;
  std::optional<uint64_t> RawMemorySize = std::nullopt;
  std::optional<NonContigDescTy> CopyDesc = std::nullopt;

  ptrdiff_t getBaseDelta() {
    ptrdiff_t Delta = reinterpret_cast<intptr_t>(RawMemoryPtr) -
                      reinterpret_cast<intptr_t>(RawMemoryBasePtr);
    return Delta;
  }
  void verify() { assert(RawMemoryPtr); }
  void dump(llvm::raw_ostream &OS) {
    OS << "MemMappingInfoTy:\n";
    // clang-format off
    OS
        << " " << STR_AND_VAL(RawMemoryPtr)
        << " " << STR_AND_VAL(RawMemoryBasePtr)
        << " " << OPT_STR_AND_VAL(RawMemorySize)
        << " " << !!CopyDesc
        << "\n";
    // clang-format on
  }
};

struct AccArrayDim {
  long Offset;
  long Stride;
  long Size;
  long Extent;
};

struct ArrayInfo {
  std::vector<AccArrayDim> Dims;
  // The size of the raw memory allocation.
  std::optional<uint64_t> RawMemorySize = {};
  // The address of the host memory to be copied.
  void *RawMemoryAddr = nullptr;
  // Size of the array element.
  int64_t ElementSize = 0;

  void setPtr(void *Ptr) { RawMemoryAddr = Ptr; }

  std::optional<int64_t> getElementCountInDim(unsigned I) {
    // Prefer the `size` instead of `extent`. This is due to cases like this:
    //
    // real a0(100)
    // call acc_copyin(a0(1:99))
    // !$acc present(a0(1:99))
    //
    // Where the `acc_copyin` will allocate space for 99 elements because we
    // parse the flang descriptor which only contains information on the size
    // (99), but then if we use the `extent` from the `acc present`, we would
    // require 100 elements, which is larger than the previously allocated
    // memory. Thus, we use the `size`.

    if (Dims[I].Size != -1) {
      return Dims[I].Size;
    }
    if (Dims[I].Extent != -1) {
      return Dims[I].Extent;
    }

    return std::nullopt;
  }

  void computeSizeFromDims(ident_t *Loc) {
    if (Dims.size() == 0) {
      RawMemorySize = ElementSize;
      return;
    }

    // The memory spans from the first element to the end of the last one. A
    // dimension whose stride exceeds the element size leaves a gap after its
    // final element, and that gap belongs to whatever contains this array, so
    // charging a full stride for the last element would claim memory the array
    // does not occupy.
    uint64_t Span = ElementSize;
    for (unsigned I = 0; I < Dims.size(); I++) {
      if (Dims[I].Stride < 0) {
        REPORT_FATAL() << Loc << ": Unsupported negative stride";
      }

      std::optional<int64_t> Count = getElementCountInDim(I);
      if (!Count) {
        RawMemorySize = std::nullopt;
        ODBG(ADT_Descriptor) << "Unknown element count in dimension " << I
                             << ", cannot compute RawMemorySize";
        return;
      }
      if (*Count == 0) {
        RawMemorySize = 0;
        ODBG(ADT_Descriptor) << "Empty dimension " << I;
        return;
      }

      Span += (*Count - 1) * Dims[I].Stride * ElementSize;
    }

    RawMemorySize = Span;
    ODBG(ADT_Descriptor) << "Computed " << OPT_STR_AND_VAL(RawMemorySize);
  }

  void normalize() {
    normalizeStrides();
    normalizeOffsets();
  }

  bool hasNormalizedStrides() {
    for (std::size_t i = 0; i < Dims.size(); i++) {
      if (Dims[i].Stride < 0) {
        return false;
      }
    }
    return true;
  }

  void normalizeStrides() {
    FUNC_LOGGER();
    ODBG_IF([&]() { dump(llvm::dbgs()); });

    if (hasNormalizedStrides()) {
      ODBG(ADT_Descriptor) << "No normalization needed.";
      return;
    }
    ODBG(ADT_Descriptor) << "Descriptor needs normalization.";

    // The runtime cannot map negative stride arrays.  So we must find the base
    // address of the host pointer and then invert the descriptor so that the
    // strides in all dimensions are positive. The base pointer delta will be
    // used to attach the adjusted device pointer to the array descriptor - that
    // is, the F18 descriptor will contain the end address of the array because
    // that is what the compiler assumes.
    int64_t baseHostPtrDeltaInBytes = 0;
    for (std::size_t i = 0; i < Dims.size(); i++) {
      if (Dims[i].Stride < 0) {
        Dims[i].Stride = -Dims[i].Stride;
        Dims[i].Offset = Dims[i].Extent - Dims[i].Size - Dims[i].Offset;

        // For each negative stride, skip to previously accounted array.
        baseHostPtrDeltaInBytes += Dims[i].Stride * (Dims[i].Extent - 1);
      }
    }

    baseHostPtrDeltaInBytes *= ElementSize;

    RawMemoryAddr =
        reinterpret_cast<char *>(RawMemoryAddr) - baseHostPtrDeltaInBytes;

    ODBG(ADT_Descriptor) << "Normalized:";
    ODBG_IF([&]() { dump(llvm::dbgs()); });
  }

  bool hasNormalizedOffsets() {
    for (std::size_t i = 0; i < Dims.size(); i++) {
      if (Dims[i].Offset != 0) {
        return false;
      }
    }
    return true;
  }

  void normalizeOffsets() {
    FUNC_LOGGER();
    ODBG_IF([&]() { dump(llvm::dbgs()); });
    assert(hasNormalizedStrides());

    if (hasNormalizedOffsets()) {
      ODBG(ADT_Descriptor) << "No normalization needed.";
      return;
    }
    ODBG(ADT_Descriptor) << "Descriptor needs normalization.";

    int64_t baseHostPtrDeltaInBytes = 0;
    for (auto &Dim : Dims) {
      if (Dim.Offset != 0) {
        baseHostPtrDeltaInBytes += Dim.Offset * Dim.Stride;
        Dim.Offset = 0;
      }
    }

    baseHostPtrDeltaInBytes *= ElementSize;

    RawMemoryAddr =
        reinterpret_cast<char *>(RawMemoryAddr) + baseHostPtrDeltaInBytes;

    ODBG(ADT_Descriptor) << "Normalized:";
    ODBG_IF([&]() { dump(llvm::dbgs()); });
  }

  void verify() {
    assert(ElementSize > 0);
    for (unsigned I = 0; I < Dims.size() - 1; I++) {
      assert(Dims[I].Stride < Dims[I + 1].Stride &&
             "Expected dimensions to be sorted");
    }
  }

  void dump(llvm::raw_ostream &OS) {
    OS << "ArrayInfo:\n";
    for (unsigned I = 0; I < Dims.size(); I++) {
      // clang-format off
      OS << "      Dim " << I
        << "\t" << STR_AND_VAL(Dims[I].Offset)
        << "\t" << STR_AND_VAL(Dims[I].Size)
        << "\t" << STR_AND_VAL(Dims[I].Stride)
        << "\t" << STR_AND_VAL(Dims[I].Extent)
        << "\n";
      // clang-format on
    }
    // clang-format off
    OS << "    "
        << " " << STR_AND_VAL(RawMemoryAddr)
        << " " << OPT_STR_AND_VAL(RawMemorySize)
        << " " << STR_AND_VAL(ElementSize)
        << "\n";
    // clang-format on
  };

  /// See the llvm-project/offload/test/offloading/non_contiguous_update.cpp
  /// test for examples.
  std::optional<NonContigDescTy> generateNonContigCopyDesc(ident_t *Loc) {
    NonContigDescTy CopyDesc;
    CopyDesc.Dims.reserve(Dims.size() + 1);

    for (int I = Dims.size() - 1; I >= 0; I--) {
      auto const &Dim = Dims[I];
      if (Dim.Size < 0) {
        ODBG(ADT_Descriptor)
            << "Dim size missing, cannot build copy descriptor";
        return std::nullopt;
      }
      CopyDesc.Dims.push_back({});
      auto &LastDim = CopyDesc.Dims.back();
      LastDim.Count = Dim.Size;
      LastDim.Stride = Dim.Stride * ElementSize;
      LastDim.Offset = Dim.Offset * LastDim.Stride;
    }

    CopyDesc.Dims.push_back({});
    auto &LastDim = CopyDesc.Dims.back();
    LastDim.Count = ElementSize;
    LastDim.Offset = 0;
    LastDim.Stride = 1;

    return CopyDesc;
  }
};

struct MaterializedMemRefDesc {
  void *allocatedPtr;
  void *alignedPtr;
  uint64_t offset;
  int64_t elementSize;
  unsigned char rank;
  const uint64_t *sizes;
  const uint64_t *strides;
};

void dump(const MaterializedMemRefDesc &Desc, llvm::raw_ostream &OS) {
  // clang-format off
  OS
      << " " << STR_AND_VAL(Desc.allocatedPtr)
      << " " << STR_AND_VAL(Desc.alignedPtr)
      << " " << STR_AND_VAL(Desc.offset)
      << " " << STR_AND_VAL(Desc.elementSize)
      << " " << STR_AND_VALI(Desc.rank)
      << "\n";
  for (unsigned I = 0; I < Desc.rank; I++) {
    OS << "Dim " << I
        << " " << STR_AND_VAL(Desc.sizes[I])
        << " " << STR_AND_VAL(Desc.strides[I])
        << "\n";
  }
  // clang-format on
}

void dump(const AccDataDescOpenACC &Desc, llvm::raw_ostream &OS) {
  // clang-format off
  OS
      << " " << STR_AND_VAL(Desc.Base.Version)
      << " " << STR_AND_VALI(Desc.Rank)
      << " " << STR_AND_VAL(Desc.ElementSize)
      << "\n";
  for (unsigned I = 0; I < Desc.Rank; I++) {
    OS << "Dim " << I
        << " " << STR_AND_VAL(Desc.LowerBounds[I])
        << " " << STR_AND_VAL(Desc.UpperBounds[I])
        << " " << STR_AND_VAL(Desc.Extents[I])
        << " " << STR_AND_VAL(Desc.StridesInBytes[I])
        << " " << STR_AND_VAL(Desc.StartIndices[I])
        << "\n";
  }
  // clang-format on
}

template <class... Ts> struct overloads : Ts... {
  using Ts::operator()...;
};
template <class... Ts> overloads(Ts...) -> overloads<Ts...>;

std::string mapTypeToString(int64_t Type) {
  std::stringstream SS;

  if (Type & TGT_ACC_MAPTYPE_TO)
    SS << "TO ";
  if (Type & TGT_ACC_MAPTYPE_FROM)
    SS << "FROM ";
  if (Type & TGT_ACC_MAPTYPE_FINALIZE)
    SS << "DELETE ";
  if (Type & TGT_ACC_MAPTYPE_PTR_AND_OBJ)
    SS << "PTR_AND_OBJ ";
  if (Type & TGT_ACC_MAPTYPE_RETURN_PARAM)
    SS << "RETURN_PARAM ";
  if (Type & TGT_ACC_MAPTYPE_PRIVATE)
    SS << "PRIVATE ";
  if (Type & TGT_ACC_MAPTYPE_LITERAL)
    SS << "LITERAL ";
  if (Type & TGT_ACC_MAPTYPE_IMPLICIT)
    SS << "IMPLICIT ";
  if (Type & TGT_ACC_MAPTYPE_DEVPTR)
    SS << "DEVPTR ";
  if (Type & TGT_ACC_MAPTYPE_MANAGED_DEVPTR)
    SS << "MANAGED_DEVPTR ";
  if (Type & TGT_ACC_MAPTYPE_NO_CREATE)
    SS << "NO_CREATE ";
  if (Type & TGT_ACC_MAPTYPE_GANG_PRIVATE)
    SS << "GANG_PRIVATE ";
  if (Type & TGT_ACC_MAPTYPE_WORKER_PRIVATE)
    SS << "WORKER_PRIVATE ";
  if (Type & TGT_ACC_MAPTYPE_VECTOR_PRIVATE)
    SS << "VECTOR_PRIVATE ";
  if (Type & TGT_ACC_MAPTYPE_INIT_ZERO)
    SS << "INIT_ZERO ";
  if (Type & TGT_ACC_MAPTYPE_DEVICE_RESIDENT)
    SS << "DEVICE_RESIDENT ";
  if (Type & TGT_ACC_MAPTYPE_IF_PRESENT)
    SS << "IF_PRESENT ";
  if (Type & TGT_ACC_MAPTYPE_PRESENT)
    SS << "PRESENT ";
  if (Type & TGT_ACC_MAPTYPE_DESCRIPTOR)
    SS << "DESCRIPTOR ";
  if (Type & TGT_ACC_MAPTYPE_REDUCTION)
    SS << "REDUCTION ";

  std::string Str = SS.str();
  if (Str.empty())
    return "(none)";
  else
    // Remove trailing space.
    Str.resize(Str.size() - 1);

  return Str;
}

struct PostProcessingInfo {
  /// The target pointer information.
  TargetPointerResultTy TPR;
  int64_t DataSize;
  bool ShouldRestoreShadow;
  bool ShouldDelete;
};

[[nodiscard]] int postProcessUnmapArg(DeviceTy *Device,
                                      PostProcessingInfo *Info) {
  // This will make sure we delete it when we exit the function.
  std::unique_ptr<PostProcessingInfo> InfoDeleter(Info);

  int Ret = OFFLOAD_SUCCESS;

  assert(!Info->TPR.isHostPointer());

  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      Device->getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();

  // We cannot use a lock guard because we may end up delete the mutex.
  // We also explicitly unlocked the entry after it was put in the EntriesInfo
  // so it can be reused.
  Info->TPR.getEntry()->lock();
  auto *Entry = Info->TPR.getEntry();

  // Any data-end post-processor may delete, but only the last
  // DataEndThreadCount holder with a zero refcount actually does. A
  // non-deleting data-end (e.g. present around an async kernel) and a
  // deleting one (outer data region) can be queued on different AsyncInfo
  // objects and complete in either order.
  bool DelEntry = true;
  const bool IsNotLastUser = Entry->decDataEndThreadCount() != 0;
  if (Entry->getTotalRefCount() != 0 || IsNotLastUser) {
    ODBG(ADT_Mapping) << "Deferring delete: IsNotLastUser=" << IsNotLastUser
                      << " TotalRefCount=" << Entry->getTotalRefCount();
    // The thread is not in charge of deletion anymore. Give up access
    // to the HDTT map and unset the deletion flag.
    HDTTMap.destroy();
    DelEntry = false;
  }

  if (Info->ShouldRestoreShadow) {
    Entry->foreachShadowPointerInfo([&](const ShadowPtrInfoTy &ShadowPtr) {
      ODBG(ADT_Mapping) << "Restoring host shadow "
                        << (void *)ShadowPtr.HstPtrAddr
                        << " to its original content (" << ShadowPtr.PtrSize
                        << " bytes)";
      std::memcpy(ShadowPtr.HstPtrAddr, ShadowPtr.HstPtrContent.data(),
                  ShadowPtr.PtrSize);
      return OFFLOAD_SUCCESS;
    });
  }

  // Give up the lock as we either don't need it anymore (e.g., done with
  // TPR), or erase TPR.
  Info->TPR.setEntry(nullptr);

  if (!DelEntry)
    return Ret;

  Ret = Device->getMappingInfo().eraseMapEntry(HDTTMap, Entry, Info->DataSize);
  // Entry is already remove from the map, we can unlock it now.
  HDTTMap.destroy();
  Ret |= Device->getMappingInfo().deallocTgtPtrAndEntry(Entry, Info->DataSize);
  if (Ret != OFFLOAD_SUCCESS)
    REPORT_FATAL() << "Deallocating data from device failed.";

  return OFFLOAD_SUCCESS;
}

template <typename SizeTy>
void handleSingleDataEnd(ident_t *Loc, void *ArgBasePtr, void *ArgPtr,
                         SizeTy ArgSize, bool ForceDelete, bool IsNoCreate,
                         CopyOutType CopyType, RefCountingType MapType,
                         AsyncInfoTy &AsyncInfo, DeviceTy &Device) {
  int64_t DataSize;
  if constexpr (std::is_same<SizeTy, int64_t>::value) {
    DataSize = ArgSize;
  } else if constexpr (std::is_same<SizeTy, NonContigDescTy &>::value) {
    DataSize = ArgSize.getAllocSize();
  } else {
    static_assert(false);
  }

  FUNC_LOGGER();
  TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
      ArgPtr, DataSize, /*UpdateRefCount=*/true,
      /*HasHoldModifier=*/MapType == RefCountingType::Structured, IsNoCreate,
      ForceDelete,
      /*FromDataEnd=*/true);
  if (!TPR.isPresent()) {
    ODBG(ADT_Mapping) << "Mapping does not exist: "
                      << (IsNoCreate ? "is no_create" : "error");
    if (Pedantic && !IsNoCreate)
      REPORT_FATAL() << "Device mapping does not exist at " << Loc;
    return;
  }

  void *HstPtrBegin = ArgPtr;
  void *TgtPtrBegin = TPR.TargetPointer;
  ODBG(ADT_Mapping) << "There are " << DataSize
                    << " bytes allocated at target address " << TgtPtrBegin
                    << " - is" << (TPR.Flags.IsLast ? "" : " not") << " last";

  bool ShouldDelete = ForceDelete || TPR.Flags.IsLast;
  bool ShouldCopyOut = CopyType == CopyOutType::Always ||
                       (CopyType == CopyOutType::OnDelete && ShouldDelete);
  if (ShouldCopyOut) {
    ODBG(ADT_Mapping) << "Moving " << DataSize << " bytes (tgt:" << TgtPtrBegin
                      << ") -> (hst:" << HstPtrBegin << ")";
    int Ret;
    if constexpr (std::is_same<SizeTy, int64_t>::value) {
      Ret = Device.retrieveData(HstPtrBegin, TgtPtrBegin, DataSize, AsyncInfo,
                                TPR.getEntry());
    } else if constexpr (std::is_same<SizeTy, NonContigDescTy &>::value) {
      Ret = Device.retrieveNonContigData(HstPtrBegin, TgtPtrBegin, ArgSize,
                                         AsyncInfo, TPR.getEntry());
    }
    if (Ret != OFFLOAD_SUCCESS)
      REPORT_FATAL() << "Failed to transfer data from device at " << Loc;
  }

  ODBG(ADT_Mapping) << "Queueing up post processing";

  // TODO We may want to have a more intricate system for queueing up post
  // processing. In OpenACC, we could potentially queue up a lot of stream
  // operations before syncing, and we only execute these post processing
  // functions after we sync. This would leave a lot of deallocation and
  // unmapping queued for post processing but never happening because the
  // operations in the stream are continuing to execute while we add more post
  // processing funcitons which we never execute.
  //
  // One option here is to enqueue a host call in the stream, however, for
  // example, for CUDA, having cuFree's etc in a function executed in the stream
  // is not supported (the context in that thread is invalid for calling cuda
  // functions). Instead, we can have the host call "notify" that we can execute
  // specific post processing functions, and we execute them at some point
  // during execution on the normal threads.
  auto *PostProcessingPtr = new PostProcessingInfo{std::move(TPR), DataSize,
                                                   ShouldCopyOut, ShouldDelete};
  PostProcessingPtr->TPR.getEntry()->unlock();
  AsyncInfo.addPostProcessingFunction([=, Device = &Device]() -> int {
    return postProcessUnmapArg(Device, PostProcessingPtr);
  });
}

struct DescAndMemMappingInfoTy {
  DescMappingInfoTy Desc;
  std::optional<MemMappingInfoTy> Memory;
};

/// Whether a descriptor's storage is part of a larger mapped object, as a
/// derived-type member descriptor is part of its parent.
///
/// Such a descriptor is placed on the device by the parent's own mapping, which
/// also owns its lifetime, so it must be neither reference counted nor copied
/// on its own account: a reference would put a clause naming only the member in
/// charge of part of the parent's lifetime, and a copy would overwrite the
/// device descriptor with a host pointer.
///
/// A descriptor that owns its mapping, as a local allocatable or pointer
/// usually does, is reference counted as any other mapping. The two are
/// indistinguishable when the parent holds nothing but the one descriptor, in
/// which case the descriptor is treated as owning the mapping.
/// A lookup can also report a neighbouring mapping, which two descriptors
/// sitting next to each other on the stack routinely produce, so the descriptor
/// must be found wholly inside the entry and not merely overlapping it.
bool isDescriptorInLargerMapping(const HostDataToTargetTy *Entry,
                                 void *DescriptorAddr, int64_t DescriptorSize) {
  if (!Entry)
    return false;
  auto Begin = reinterpret_cast<uintptr_t>(DescriptorAddr);
  auto End = Begin + static_cast<uintptr_t>(DescriptorSize);
  if (Entry->HstPtrBegin > Begin || Entry->HstPtrEnd < End)
    return false;
  return Entry->HstPtrBegin < Begin || Entry->HstPtrEnd > End;
}

struct ArgDescriptorsTy {

  const Fortran::runtime::Descriptor *Flang = nullptr;
  std::optional<MaterializedMemRefDesc> MemRef = std::nullopt;
  const AccDataDescOpenACC *Acc = nullptr;

  bool isNone() { return !Flang && !MemRef && !Acc; }

  void verify() {
    assert(!(Flang && MemRef));
    assert(!isNone());
  }

  void dump(llvm::raw_ostream &OS) {
    OS << "ArgDescriptorsTy:\n";
    OS << "Flang:\n";
    if (Flang) {
      OS << reinterpret_cast<const CFI_cdesc_t *>(Flang) << "\n";
    } else {
      OS << "(nil)\n";
    }
    OS << "MemRef:\n";
    if (MemRef) {
      ::dump(*MemRef, OS);
    } else {
      OS << "(nil)\n";
    }
    OS << "Acc:\n";
    if (Acc) {
      ::dump(*Acc, OS);
    } else {
      OS << "(nil)\n";
    }
  }

  void collectAccBounds(ident_t *Loc, ArrayInfo &AI) {
    assert(Acc);
    if (AI.ElementSize <= 0) {
      REPORT_FATAL() << Loc << ": Invalid element size";
    }

    AI.Dims.reserve(Acc->Rank);
    for (std::size_t I = 0; I < Acc->Rank; I++) {
      AI.Dims.push_back({});
      auto &ThisDim = AI.Dims.back();
      long SizeFactor = 1;
      if (Acc->StridesInBytes[I] % AI.ElementSize != 0) {
        if (I == 0) {
          // `stride` in AccArrayDim is meant to be multiplied by elementsize.
          // But the stride of a sliced descriptor array might not be divisible
          // by the current element size. So, reduce elementsize.
          SizeFactor =
              AI.ElementSize / std::gcd(AI.ElementSize, Acc->StridesInBytes[I]);
          AI.ElementSize /= SizeFactor;
        } else {
          REPORT_FATAL() << Loc << ": Invalid array stride";
        }
      }
      ThisDim.Offset = Acc->LowerBounds[I];
      ThisDim.Stride = Acc->StridesInBytes[I] / AI.ElementSize;
      ThisDim.Size =
          SizeFactor * (Acc->UpperBounds[I] - Acc->LowerBounds[I] + 1);

      // TODO do we need this for offload? Can we always take Acc's extents?
#if 0
      if (Flang && Flang->GetDimension(i).Extent() != -1) {
        // The extent of the OpenACC descriptor is the user-specified extent.
        // But we need to pass the actual array extents.
        ThisDim.extent = Flang->GetDimension(i).Extent();
      } else {
        ThisDim.extent = Acc->Extents[i];
      }
#else
      ThisDim.Extent = Acc->Extents[I];
#endif
    }
  }

  void collectFlangBounds(ident_t *Loc, ArrayInfo &AI) {
    assert(Flang);
    if (AI.ElementSize <= 0) {
      REPORT_FATAL() << Loc << ": Invalid element size";
    }

    AI.Dims.reserve(Flang->rank());
    AI.ElementSize = Flang->ElementBytes();
    for (int I = 0; I < Flang->rank(); I++) {
      AI.Dims.push_back({});
      auto &ThisDim = AI.Dims.back();
      auto &FlangDim = Flang->GetDimension(I);
      long SizeFactor = 1;
      if (FlangDim.ByteStride() % AI.ElementSize != 0) {
        if (I == 0) {
          SizeFactor =
              AI.ElementSize / std::gcd(AI.ElementSize, FlangDim.ByteStride());
          AI.ElementSize /= SizeFactor;
        } else {
          REPORT_FATAL() << Loc << ": Invalid array stride";
        }
      }
      ThisDim.Offset = 0;
      ThisDim.Stride = FlangDim.ByteStride() / AI.ElementSize;
      ThisDim.Size = SizeFactor * FlangDim.Extent();
    }
  }

  using LiteralArg = void *;
  using ArgMappingInfoTy =
      std::variant<DescAndMemMappingInfoTy, MemMappingInfoTy, LiteralArg>;
  using ArgMappingInfosTy = std::vector<ArgMappingInfoTy>;

  ArgMappingInfosTy getMappingInfos(ident_t *Loc, void *Ptr) {
    if (Flang) {
      auto DMI = DescMappingInfoTy{Flang->SizeInBytes(),
                                   offsetof(CFI_cdesc_t, base_addr)};
      if (!Flang->IsAllocated()) {
        ODBG() << "Is not allocated - nothing to map.";
        ArgMappingInfosTy MIs;
        MIs.emplace_back(DescAndMemMappingInfoTy{DMI, std::nullopt});
        return MIs;
      }

      ArrayInfo AI;
      AI.ElementSize = Flang->ElementBytes();
      if (AI.ElementSize == 0 && Acc) {
        AI.ElementSize = Acc->ElementSize;
      }
      AI.setPtr(Flang->OffsetElement(0));

      if (Acc) {
        collectAccBounds(Loc, AI);
      } else {
        collectFlangBounds(Loc, AI);
      }
      AI.normalize();
      AI.computeSizeFromDims(Loc);

      auto MMI = MemMappingInfoTy{};
      MMI.RawMemoryPtr = AI.RawMemoryAddr;
      MMI.RawMemoryBasePtr = Flang->OffsetElement(0);
      MMI.RawMemorySize = AI.RawMemorySize;
      MMI.CopyDesc = AI.generateNonContigCopyDesc(Loc);

      ArgMappingInfosTy MIs;
      MIs.emplace_back(DescAndMemMappingInfoTy{DMI, std::move(MMI)});
      return MIs;
    } else if (MemRef) {
      if (Acc) {
        REPORT_FATAL() << Loc << ": Unsupported: MemRef with OpenACC bounds";
      }

      ArgMappingInfosTy MIs;

      uint64_t Extent = 1LL;
      for (ssize_t I = (ssize_t)MemRef->rank - 1; I >= 0; I--) {
        Extent *= MemRef->sizes[I];
        if (Extent != MemRef->strides[I] * MemRef->sizes[I]) {
          REPORT_FATAL() << Loc << ": Invalid memref descriptor";
        }
      }
      Extent *= MemRef->elementSize;

      {
        auto MMI = MemMappingInfoTy{};
        MMI.RawMemoryPtr = MemRef->allocatedPtr;
        MMI.RawMemoryBasePtr = MemRef->allocatedPtr;
        MMI.RawMemorySize = Extent;
        MIs.push_back(std::move(MMI));
      }
      {
        auto MMI = MemMappingInfoTy{};
        MMI.RawMemoryPtr = MemRef->alignedPtr;
        MMI.RawMemoryBasePtr = MemRef->allocatedPtr;
        MMI.RawMemorySize = Extent;
        MIs.push_back(std::move(MMI));
      }

      MIs.push_back(reinterpret_cast<void *>(MemRef->offset));

      for (size_t I = 0; I < MemRef->rank; I++) {
        MIs.push_back(reinterpret_cast<void *>(MemRef->sizes[I]));
        MIs.push_back(reinterpret_cast<void *>(MemRef->strides[I]));
      }

      return MIs;
    } else if (Acc) {
      ArrayInfo AI;
      AI.ElementSize = Acc->ElementSize;
      AI.setPtr(Ptr);
      collectAccBounds(Loc, AI);
      AI.normalize();
      AI.computeSizeFromDims(Loc);

      auto MMI = MemMappingInfoTy{};
      MMI.RawMemoryPtr = AI.RawMemoryAddr;
      MMI.RawMemoryBasePtr = Ptr;
      MMI.RawMemorySize = AI.RawMemorySize;
      MMI.CopyDesc = AI.generateNonContigCopyDesc(Loc);

      ArgMappingInfosTy MIs;
      MIs.push_back(std::move(MMI));
      return MIs;
    } else {
      REPORT_FATAL() << Loc << ": Unknown case.";
      abort();
    }
  }

  void dataBeginPrivate(ident_t *Loc, void *ArgPtr, int64_t ArgSize,
                        bool HasFlagTo, DeviceTy &Device,
                        AsyncInfoTy &AsyncInfo,
                        MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                        KernelArgsMappingInfoTy &KI) {
    assert(!MemRef);

    if (Flang) {
      assert(ArgPtr);
      // The kernel receives a descriptor, so the private copy is a private
      // descriptor whose base address points at a private copy of the payload.
      ArrayInfo AI;
      AI.ElementSize = Flang->ElementBytes();
      AI.setPtr(Flang->raw().base_addr);
      collectFlangBounds(Loc, AI);
      AI.normalize();
      AI.computeSizeFromDims(Loc);

      void *PrivateMemory = nullptr;
      if (AI.RawMemorySize && *AI.RawMemorySize) {
        PrivateMemory =
            Device.allocData(*AI.RawMemorySize, nullptr, TARGET_ALLOC_DEVICE);
        ODBG(ADT_Mapping) << "Flang private: dataSize=" << *AI.RawMemorySize
                          << " hostData=" << AI.RawMemoryAddr << " at "
                          << PrivateMemory;
        if (HasFlagTo)
          Device.submitData(PrivateMemory, AI.RawMemoryAddr, *AI.RawMemorySize,
                            AsyncInfo, /*Entry=*/nullptr, &HDTTMap);
      }

      size_t DescSize = Flang->SizeInBytes();
      void *DevDesc = Device.allocData(DescSize, nullptr, TARGET_ALLOC_DEVICE);
      Device.submitData(DevDesc,
                        const_cast<void *>(static_cast<const void *>(Flang)),
                        DescSize, AsyncInfo, /*Entry=*/nullptr, &HDTTMap);

      if (PrivateMemory) {
        // Normalization can move the start of the payload away from the
        // descriptor's own base address, so shift the device address by the
        // same amount rather than pointing at the payload's first byte.
        ptrdiff_t Offset = reinterpret_cast<intptr_t>(Flang->raw().base_addr) -
                           reinterpret_cast<intptr_t>(AI.RawMemoryAddr);
        void *&Buf = AsyncInfo.getVoidPtrLocation();
        Buf = static_cast<char *>(PrivateMemory) + Offset;
        Device.submitData(
            static_cast<char *>(DevDesc) + offsetof(CFI_cdesc_t, base_addr),
            &Buf, sizeof(void *), AsyncInfo, /*Entry=*/nullptr, &HDTTMap);
        KI.addLaunchAlloc(PrivateMemory);
      }

      KI.addArg(DevDesc);
      KI.addLaunchAlloc(DevDesc);
    } else if (Acc) {
      assert(ArgPtr);
      ArrayInfo AI;
      AI.ElementSize = Acc->ElementSize;
      AI.setPtr(ArgPtr);
      collectAccBounds(Loc, AI);
      AI.normalize();
      AI.computeSizeFromDims(Loc);

      assert(AI.RawMemorySize);
      size_t DataSize = *AI.RawMemorySize;
      void *HostData = AI.RawMemoryAddr;
      ptrdiff_t Offset = reinterpret_cast<intptr_t>(HostData) -
                         reinterpret_cast<intptr_t>(ArgPtr);

      ODBG(ADT_Mapping) << "ACC firstprivate (partial): dataSize=" << DataSize
                        << " hostData=" << HostData << " (base=" << ArgPtr
                        << ")";

      void *PrivateMemory =
          Device.allocData(DataSize, nullptr, TARGET_ALLOC_DEVICE);
      Device.submitData(PrivateMemory, HostData, DataSize, AsyncInfo,
                        /*Entry=*/nullptr, &HDTTMap);
      KI.addArg(static_cast<char *>(PrivateMemory) - Offset);
      KI.addLaunchAlloc(PrivateMemory);
    } else {
      REPORT_FATAL() << Loc << ": Unknown descriptor type for private variable";
    }
  }

  void dataBeginDevPtr(ident_t *Loc, DeviceTy &Device, AsyncInfoTy &AsyncInfo,
                       MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                       KernelArgsMappingInfoTy &KI) {
    assert(Flang && !MemRef);
    size_t DescSize = Flang->SizeInBytes();
    void *DevDesc = Device.allocData(DescSize, nullptr, TARGET_ALLOC_DEVICE);
    Device.submitData(DevDesc,
                      const_cast<void *>(static_cast<const void *>(Flang)),
                      DescSize, AsyncInfo, /*Entry=*/nullptr, &HDTTMap);
    KI.addArg(DevDesc);
    KI.addLaunchAlloc(DevDesc);
  }

  void dataBegin(ident_t *Loc, void *ArgPtr, void *DescriptorAddr,
                 void *&ParentAllocation, bool IsPtrAndObj, bool MapDescriptor,
                 char *ArgName, bool HasFlagTo, bool IsNoCreate,
                 RefCountingType MapType, AsyncInfoTy &AsyncInfo,
                 DeviceTy &Device, MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
                 KernelArgsMappingInfoTy *KI) {
    auto AddArg = [&](TargetPointerResultTy &TPR, void *TgtArg, void *HstArg) {
      if (KI) {
        if (TPR.isPresent()) {
          KI->addArg(TgtArg);
        } else {
          assert(IsNoCreate);
          KI->addArg(HstArg);
        }
      }
    };
    auto MapWithDesc = [&](MemMappingInfoTy &MemInfo, void *BasePtr,
                           bool IsParam) -> void * {
      assert(MemInfo.CopyDesc);
      ODBG() << "Will use non-contig copy.";

      TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
          HDTTMap, MemInfo.RawMemoryPtr, MemInfo.RawMemoryBasePtr, 0,
          &*MemInfo.CopyDesc, ArgName, HasFlagTo,
          /*HasFlagAlways=*/false, /*IsImplicit=*/false,
          /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
          /*HasPresentModifier=*/false,
          /*HasHoldModifier=*/MapType == RefCountingType::Structured,
          IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
          /*ReleaseHDTTMap=*/false);
      if (IsParam)
        AddArg(TPR,
               reinterpret_cast<void *>(
                   (reinterpret_cast<intptr_t>(TPR.TargetPointer) -
                    MemInfo.getBaseDelta())),
               MemInfo.RawMemoryPtr);
      return TPR.TargetPointer;
    };

    auto MapInfos = getMappingInfos(Loc, ArgPtr);
    auto MemCase = [&](MemMappingInfoTy &MemInfo) {
      if (MemInfo.RawMemorySize) {
        if (MemInfo.CopyDesc) {
          MapWithDesc(MemInfo, MemInfo.RawMemoryBasePtr, true);
        } else {
          TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
              HDTTMap, MemInfo.RawMemoryPtr, MemInfo.RawMemoryBasePtr, 0,
              (int64_t)*MemInfo.RawMemorySize, ArgName, HasFlagTo,
              /*HasFlagAlways=*/false, /*IsImplicit=*/false,
              /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
              /*HasPresentModifier=*/false,
              /*HasHoldModifier=*/MapType == RefCountingType::Structured,
              IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
              /*ReleaseHDTTMap=*/false);
          AddArg(TPR, TPR.TargetPointer, MemInfo.RawMemoryPtr);
        }
      } else {
        TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
            HDTTMap, MemInfo.RawMemoryPtr, MemInfo.RawMemoryBasePtr, 0,
            (int64_t)*MemInfo.RawMemorySize, ArgName, HasFlagTo,
            /*HasFlagAlways=*/false, /*IsImplicit=*/false,
            /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
            /*HasPresentModifier=*/true,
            /*HasHoldModifier=*/MapType == RefCountingType::Structured,
            IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
            /*ReleaseHDTTMap=*/false);
        AddArg(TPR, TPR.TargetPointer, MemInfo.RawMemoryPtr);
      }
    };
    auto DescAndMemCase = [&](DescAndMemMappingInfoTy &MapInfo) {
      if (!MapDescriptor) {
        ODBG() << "Mapping mem only";
        if (MapInfo.Memory)
          MemCase(*MapInfo.Memory);
        return;
      }

      ODBG() << "Mapping desc and mem";
      auto &DescInfo = MapInfo.Desc;

      void *DescTgtPtr = nullptr;
      if (!ParentAllocation)
        ParentAllocation = DescriptorAddr;

      // Scoped so the probe releases the entry before it is mapped below.
      bool DescInLargerMapping;
      {
        LookupResult LR = Device.getMappingInfo().lookupMapping(
            HDTTMap, DescriptorAddr, DescInfo.DescriptorSize);
        DescInLargerMapping = isDescriptorInLargerMapping(
            LR.TPR.getEntry(), DescriptorAddr, DescInfo.DescriptorSize);
      }

      {
        // Always copy the descriptor to device. It is needed regardless of the
        // user-specified TO/FROM, and regardless of whether no_create is on or
        // not as the no_create can refer to the raw memory in the descriptor.
        // A descriptor that belongs to a larger mapping is only looked up here,
        // to get an address to attach through.
        TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
            HDTTMap, DescriptorAddr, DescriptorAddr, 0,
            (int64_t)DescInfo.DescriptorSize, ArgName,
            /*HasFlagTo=*/!DescInLargerMapping,
            /*HasFlagAlways=*/false, /*IsImplicit=*/false,
            /*UpdateRefCount=*/!DescInLargerMapping, /*HasCloseModifier=*/false,
            /*HasPresentModifier=*/false,
            /*HasHoldModifier=*/MapType == RefCountingType::Structured,
            /*IsNoCreate=*/false, AsyncInfo, /*OwnedTPR=*/nullptr,
            /*ReleaseHDTTMap=*/false);
        DescTgtPtr = TPR.TargetPointer;
        AddArg(TPR, DescTgtPtr, DescriptorAddr);
      }

      void *MemTgtPtr = nullptr;
      if (MapInfo.Memory) {
        auto &MemInfo = *MapInfo.Memory;
        void *BasePtr =
            static_cast<char *>(DescriptorAddr) + DescInfo.RawMemoryPtrOffset;
        if (MemInfo.RawMemorySize) {
          if (MemInfo.CopyDesc) {
            MemTgtPtr = MapWithDesc(MemInfo, BasePtr, false);
          } else {
            TargetPointerResultTy TPR =
                Device.getMappingInfo().getTargetPointer(
                    HDTTMap, MemInfo.RawMemoryPtr, BasePtr, 0,
                    (int64_t)*MemInfo.RawMemorySize, ArgName, HasFlagTo,
                    /*HasFlagAlways=*/false, /*IsImplicit=*/false,
                    /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
                    /*HasPresentModifier=*/false,
                    /*HasHoldModifier=*/MapType == RefCountingType::Structured,
                    IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
                    /*ReleaseHDTTMap=*/false);
            MemTgtPtr = TPR.TargetPointer;
          }
        } else {
          TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
              HDTTMap, MemInfo.RawMemoryPtr, BasePtr, 0,
              (int64_t)*MemInfo.RawMemorySize, ArgName, HasFlagTo,
              /*HasFlagAlways=*/false, /*IsImplicit=*/false,
              /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
              /*HasPresentModifier=*/true,
              /*HasHoldModifier=*/MapType == RefCountingType::Structured,
              IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
              /*ReleaseHDTTMap=*/false);
          MemTgtPtr = TPR.TargetPointer;
        }

        if (MemTgtPtr && DescTgtPtr) {
          LookupResult DescLR = Device.getMappingInfo().lookupMapping(
              HDTTMap, DescriptorAddr, DescInfo.DescriptorSize);
          auto *DescEntry = DescLR.TPR.getEntry();
          if (DescEntry) {
            uintptr_t TgtDescBase =
                DescEntry->TgtPtrBegin +
                (reinterpret_cast<uintptr_t>(DescriptorAddr) -
                 DescEntry->HstPtrBegin);
            void **TgtPtrAddr = reinterpret_cast<void **>(
                TgtDescBase + DescInfo.RawMemoryPtrOffset);
            void **HstPtrAddr = reinterpret_cast<void **>(
                reinterpret_cast<uintptr_t>(DescriptorAddr) +
                DescInfo.RawMemoryPtrOffset);

            void *HstBaseAddr = *HstPtrAddr;
            void *TgtPteeBase = reinterpret_cast<void *>(
                reinterpret_cast<uintptr_t>(MemTgtPtr) +
                (reinterpret_cast<uintptr_t>(HstBaseAddr) -
                 reinterpret_cast<uintptr_t>(MemInfo.RawMemoryPtr)));

            if (DescEntry->addShadowPointer(
                    ShadowPtrInfoTy{HstPtrAddr, TgtPtrAddr, TgtPteeBase,
                                    static_cast<int64_t>(sizeof(void *))})) {
              ODBG() << "DescAndMemCase attach: device field " << TgtPtrAddr
                     << " -> " << TgtPteeBase;
              void *&Buf = AsyncInfo.getVoidPtrLocation();
              Buf = TgtPteeBase;
              Device.submitData(TgtPtrAddr, &Buf, sizeof(void *), AsyncInfo,
                                DescEntry, &HDTTMap);
              DescEntry->addEventIfNecessary(Device, AsyncInfo);
            }
          }
        }
      }
    };
    auto LiteralCase = [&](void *Literal) {
      if (KI)
        KI->addArg(Literal);
    };
    for (auto &MapInfo : MapInfos) {
      std::visit(overloads{DescAndMemCase, MemCase, LiteralCase}, MapInfo);
    }
  }

  void dataEnd(ident_t *Loc, void *ArgPtr, void *DescriptorAddr,
               void *ParentAllocation, int64_t ArgType, bool MapDescriptor,
               bool ForceDelete, bool IsNoCreate, CopyOutType CopyType,
               RefCountingType MapType, AsyncInfoTy &AsyncInfo,
               DeviceTy &Device) {
    auto MapWithDesc = [&](MemMappingInfoTy &MemInfo, void *BasePtr) {
      if (MemInfo.CopyDesc) {
        ODBG(ADT_Mapping) << "Will use non-contig copy.";

        handleSingleDataEnd<NonContigDescTy &>(
            Loc, BasePtr, MemInfo.RawMemoryPtr, *MemInfo.CopyDesc, ForceDelete,
            IsNoCreate, CopyType, MapType, AsyncInfo, Device);
      }
    };

    auto MapInfos = getMappingInfos(Loc, ArgPtr);
    auto MemCase = [&](MemMappingInfoTy &MemInfo) {
      if (MemInfo.RawMemorySize) {
        if (MemInfo.CopyDesc) {
          MapWithDesc(MemInfo, MemInfo.RawMemoryBasePtr);
        } else {
          handleSingleDataEnd<int64_t>(
              Loc, MemInfo.RawMemoryBasePtr, MemInfo.RawMemoryPtr,
              *MemInfo.RawMemorySize, ForceDelete, IsNoCreate, CopyType,
              MapType, AsyncInfo, Device);
        }
      } else {
        handleSingleDataEnd<int64_t>(
            Loc, MemInfo.RawMemoryBasePtr, MemInfo.RawMemoryPtr, 0, ForceDelete,
            IsNoCreate, CopyType, MapType, AsyncInfo, Device);
      }
    };
    auto DescAndMemCase = [&](DescAndMemMappingInfoTy &MapInfo) {
      auto &DescInfo = MapInfo.Desc;

      if (!MapDescriptor) {
        if (MapInfo.Memory)
          MemCase(*MapInfo.Memory);
        return;
      }

      if (!ParentAllocation) {
        ParentAllocation = DescriptorAddr;
      }

      // Mirrors dataBegin: a descriptor belonging to a larger mapping took no
      // reference, so there is none to release. Releasing one would act on the
      // enclosing object's entry, and a `finalize` would reset its count and
      // end its data lifetime even though the clause named only the member.
      // Scoped so the probe releases the entry before it is released below.
      bool DescInLargerMapping;
      {
        TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
            DescriptorAddr, DescInfo.DescriptorSize, /*UpdateRefCount=*/false,
            /*UseHoldRefCount=*/false);
        DescInLargerMapping = isDescriptorInLargerMapping(
            TPR.getEntry(), DescriptorAddr, DescInfo.DescriptorSize);
      }

      if (!DescInLargerMapping)
        handleSingleDataEnd<int64_t>(
            Loc, DescriptorAddr, DescriptorAddr, DescInfo.DescriptorSize,
            ForceDelete, IsNoCreate, CopyType, MapType, AsyncInfo, Device);

      if (MapInfo.Memory) {
        auto &MemInfo = *MapInfo.Memory;
        void *BasePtr =
            static_cast<char *>(DescriptorAddr) + DescInfo.RawMemoryPtrOffset;
        if (MemInfo.RawMemorySize) {
          if (MemInfo.CopyDesc) {
            MapWithDesc(MemInfo, BasePtr);
          } else {
            handleSingleDataEnd<int64_t>(
                Loc, BasePtr, MemInfo.RawMemoryPtr, *MemInfo.RawMemorySize,
                ForceDelete, IsNoCreate, CopyType, MapType, AsyncInfo, Device);
          }
        } else {
          handleSingleDataEnd<int64_t>(Loc, BasePtr, MemInfo.RawMemoryPtr, 0,
                                       ForceDelete, IsNoCreate, CopyType,
                                       MapType, AsyncInfo, Device);
        }
      }
    };
    auto LiteralCase = [&](void *Literal) {};
    for (auto &MapInfo : MapInfos) {
      std::visit(overloads{DescAndMemCase, MemCase, LiteralCase}, MapInfo);
    }
  }

  void dataUpdate(ident_t *Loc, void *ArgPtr, int64_t ArgType,
                  AsyncInfoTy &AsyncInfo, DeviceTy &Device) {
    const bool HasFlagTo = ArgType & TGT_ACC_MAPTYPE_TO;
    const bool HasFlagFrom = ArgType & TGT_ACC_MAPTYPE_FROM;

    auto LookupMapping = [&](void *HstPtr,
                             int64_t Size) -> TargetPointerResultTy {
      TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
          HstPtr, Size, /*UpdateRefCount=*/false, /*UseHoldRefCount=*/false,
          /*MustContain=*/true);
      if (!TPR.isPresent()) {
        if (ArgType & TGT_ACC_MAPTYPE_IF_PRESENT) {
          ODBG(ADT_Mapping) << "Not present, if_present - skipping update.";
          return TPR;
        }
        REPORT_FATAL() << "Device mapping does not exist for update at " << Loc;
      }
      return TPR;
    };

    auto DoContiguousUpdate = [&](void *HstPtr, int64_t Size) {
      TargetPointerResultTy TPR = LookupMapping(HstPtr, Size);
      if (!TPR.isPresent())
        return;
      void *TgtPtr = TPR.TargetPointer;
      if (HasFlagTo) {
        ODBG(ADT_Mapping) << "Update TO: " << Size << " bytes hst:" << HstPtr
                          << " -> tgt:" << TgtPtr;
        Device.submitData(TgtPtr, HstPtr, Size, AsyncInfo, TPR.getEntry());
      }
      if (HasFlagFrom) {
        ODBG(ADT_Mapping) << "Update FROM: " << Size << " bytes tgt:" << TgtPtr
                          << " -> hst:" << HstPtr;
        Device.retrieveData(HstPtr, TgtPtr, Size, AsyncInfo, TPR.getEntry());
      }
    };

    auto DoNonContigUpdate = [&](MemMappingInfoTy &MemInfo) {
      ODBG(ADT_Mapping) << "Will use non-contig update.";

      int64_t AllocSize = MemInfo.CopyDesc->getAllocSize();

      TargetPointerResultTy TPR =
          LookupMapping(MemInfo.RawMemoryPtr, AllocSize);
      if (!TPR.isPresent())
        return;
      void *TgtPtr = TPR.TargetPointer;
      if (HasFlagTo) {
        ODBG(ADT_Mapping) << "Non-contig update TO: hst:"
                          << MemInfo.RawMemoryPtr << " -> tgt:" << TgtPtr;
        Device.submitNonContigData(TgtPtr, MemInfo.RawMemoryPtr,
                                   *MemInfo.CopyDesc, AsyncInfo,
                                   TPR.getEntry());
      }
      if (HasFlagFrom) {
        ODBG(ADT_Mapping) << "Non-contig update FROM: tgt:" << TgtPtr
                          << " -> hst:" << MemInfo.RawMemoryPtr;
        Device.retrieveNonContigData(MemInfo.RawMemoryPtr, TgtPtr,
                                     *MemInfo.CopyDesc, AsyncInfo,
                                     TPR.getEntry());
      }
    };

    auto MapInfos = getMappingInfos(Loc, ArgPtr);
    for (auto &MapInfo : MapInfos) {
      if (auto *DM = std::get_if<DescAndMemMappingInfoTy>(&MapInfo)) {
        if (DM->Memory && DM->Memory->RawMemorySize) {
          if (DM->Memory->CopyDesc) {
            DoNonContigUpdate(*DM->Memory);
          } else {
            DoContiguousUpdate(DM->Memory->RawMemoryPtr,
                               *DM->Memory->RawMemorySize);
          }
        }
      } else if (auto *MM = std::get_if<MemMappingInfoTy>(&MapInfo)) {
        if (MM->RawMemorySize) {
          if (MM->CopyDesc) {
            DoNonContigUpdate(*MM);
          } else {
            DoContiguousUpdate(MM->RawMemoryPtr, *MM->RawMemorySize);
          }
        }
      }
    }
  }
};

const uint64_t *getMemRefSizes(const MemRefDesc *Desc) {
  return &Desc->sizes[0];
}
const uint64_t *getMemRefStrides(const MemRefDesc *Desc, unsigned Rank) {
  return &Desc->sizes[0] + Rank;
}

ArgDescriptorsTy parseArgDescs(ident_t *Loc, const AccDataDesc *ArgDesc) {
  ArgDescriptorsTy Descs;
  if (!ArgDesc)
    return Descs;

  if (ArgDesc->Version & TGT_ACC_DESC_F18) {
    Descs.Flang = reinterpret_cast<decltype(Descs.Flang)>(
        ((const AccDataDescF18 *)ArgDesc)->FortranDescriptor);
  }
  if (ArgDesc->Version & TGT_ACC_DESC_MEMREF) {
    const MemRefDesc *DescMemRef =
        ((const AccDataDescMemRef *)ArgDesc)->MemRefDescriptor;
    Descs.MemRef = MaterializedMemRefDesc{};
    Descs.MemRef->allocatedPtr = DescMemRef->allocatedPtr;
    Descs.MemRef->alignedPtr = DescMemRef->alignedPtr;
    Descs.MemRef->offset = DescMemRef->offset;
    Descs.MemRef->rank = ((const AccDataDescMemRef *)ArgDesc)->Rank;
    Descs.MemRef->sizes = getMemRefSizes(DescMemRef);
    Descs.MemRef->strides = getMemRefStrides(DescMemRef, Descs.MemRef->rank);
    Descs.MemRef->elementSize =
        ((const AccDataDescMemRef *)ArgDesc)->ElementSize;
  }
  if (ArgDesc->Version & TGT_ACC_DESC_OPENACC) {
    int64_t DescPadding = 0;
    if (Descs.Flang) {
      DescPadding = sizeof(CFI_cdesc_t *);
    } else if (Descs.MemRef) {
      REPORT_FATAL() << Loc << ": Unsupported: MemRef with OpenACC bounds";
    } else {
      DescPadding = 0;
    }
    Descs.Acc = reinterpret_cast<const AccDataDescOpenACC *>(
        reinterpret_cast<const char *>(ArgDesc) + DescPadding);
  }
  return Descs;
}

ArgDescriptorsTy parseAndVerifyArgDescs(ident_t *Loc,
                                        const AccDataDesc *ArgDesc) {
  ArgDescriptorsTy Descs = parseArgDescs(Loc, ArgDesc);
  ODBG_IF([&]() { Descs.dump(llvm::dbgs()); });
  Descs.verify();
  return Descs;
}

/// Whether an array descriptor takes part in the mapping of its data, rather
/// than only describing which data to map.
///
/// A mapped descriptor is what lets device code reach the data through it, so
/// it is needed for kernel arguments and for descriptors that sit inside a
/// mapped parent object. Both of those, and structured regions, name the same
/// descriptor again when the mapping ends, so the entry is released there.
///
/// An unstructured mapping has no such counterpart: its data is released by
/// whichever construct or runtime API call later names that data, and that call
/// carries its own descriptor - for a Fortran array section actual argument,
/// one that lives only for the duration of the call. A descriptor mapped here
/// would keep a reference count nothing ever drops, and once its storage is
/// reused the stale entry breaks lookups of whatever now overlaps it.
bool mapsDescriptor(RefCountingType MapType, bool IsPtrAndObj,
                    const KernelArgsMappingInfoTy *KI) {
  return KI || IsPtrAndObj || MapType == RefCountingType::Structured;
}

/// Extent to map for an argument, or zero when only a descriptor can supply it.
/// A `present` argument refers to data that is already mapped, so one byte is
/// enough to find the entry containing it even when the compiler gave neither a
/// size nor a descriptor.
int64_t getMappingSize(int64_t ArgSize, int64_t ArgType,
                       const AccDataDesc *ArgDesc) {
  if (ArgSize == 0 && !ArgDesc && (ArgType & TGT_ACC_MAPTYPE_PRESENT))
    return 1;
  return ArgSize;
}

} // namespace

namespace llvm::acc::target {

bool isPresent(DeviceTy &Device, void *Ptr, size_t Bytes) {
  // OpenACC 3.4, sec. 3.2.25: a size of zero is treated as one.
  TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
      Ptr, Bytes ? Bytes : 1, /*UpdateRefCount=*/false,
      /*UseHoldRefCount=*/false, /*MustContain=*/true);
  return TPR.isPresent();
}

void *getDevicePtr(DeviceTy &Device, void *HostPtr) {
  MappingInfoTy::HDTTMapAccessorTy HDTTMap =
      Device.getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();
  void *DevicePtr = Device.getMappingInfo().getTgtPtrBegin(HDTTMap, HostPtr, 0);
  ODBG(ADT_Runtime) << "DevicePtr: " << DevicePtr;
  return DevicePtr;
}

void *allocDeviceMemory(DeviceTy &Device, size_t Bytes) {
  ODBG(ADT_Runtime) << "Allocating " << Bytes << " bytes on device "
                    << Device.DeviceID;
  if (Bytes == 0)
    return nullptr;
  void *Ptr = Device.allocData(Bytes, nullptr);
  ODBG(ADT_Runtime) << "Device ptr " << Ptr;
  return Ptr;
}

void freeDeviceMemory(DeviceTy &Device, void *DevicePtr) {
  ODBG(ADT_Runtime) << "Address " << DevicePtr << " on device "
                    << Device.DeviceID;
  if (!DevicePtr)
    return;
  if (Device.deleteData(DevicePtr) == OFFLOAD_FAIL)
    REPORT_FATAL() << "Failed to deallocate device ptr. Set "
                      "OFFLOAD_TRACK_ALLOCATION_TRACES=1 to track "
                      "allocations.";
}

void mapArg(ident_t *Loc, void *ArgBasePtr, void *ArgPtr, int64_t ArgSize,
            int64_t ArgType, char *ArgName, AccDataDesc *ArgDesc,
            RefCountingType MapType, AsyncInfoTy &AsyncInfo, DeviceTy &Device,
            MappingInfoTy::HDTTMapAccessorTy &HDTTMap,
            KernelArgsMappingInfoTy *KI) {
  // clang-format off
  ODBG(ADT_Mapping)
      << "targetDataBegin "
      << "ArgName=" << getNameFromMapping(ArgName) << ", "
      << "ArgBasePtr=" << ArgBasePtr << ", "
      << "ArgPtr=" << ArgPtr << ", "
      << "ArgSize=" << ArgSize << ", "
      << "ArgType=" << mapTypeToString(ArgType)
      << " (" << llvm::format_hex(ArgType, 0) << "), "
      << "ArgDesc=" << ArgDesc;
  // clang-format on

  // OpenACC 3.4: `if_present` is only valid on `host_data` and `update`
  // directives.
  assert(!(ArgType & TGT_ACC_MAPTYPE_IF_PRESENT));

  // An absent optional argument or an unallocated allocatable has no storage,
  // so there is nothing to map and a `present` clause naming it is ignored
  // rather than diagnosed. The kernel still needs its argument slot, and the
  // null there is what makes `present()` false on the device. Private and
  // literal arguments are excluded because they have no host counterpart to
  // begin with, so a null pointer there does not indicate absence.
  if (!ArgPtr &&
      !(ArgType & (TGT_ACC_MAPTYPE_PRIVATE | TGT_ACC_MAPTYPE_LITERAL |
                   TGT_ACC_MAPTYPE_DEVPTR))) {
    ODBG(ADT_Mapping) << "Argument is absent - nothing to map.";
    if (KI)
      KI->addArg(nullptr);
    return;
  }

  assert(!!ArgBasePtr == !!(ArgType & TGT_ACC_MAPTYPE_PTR_AND_OBJ));

  bool IsNoCreate = ArgType & TGT_ACC_MAPTYPE_NO_CREATE;
  bool HasPresentModifier = ArgType & TGT_ACC_MAPTYPE_PRESENT;
  auto AddArg = [&](TargetPointerResultTy &TPR, void *TgtArg, void *HstArg) {
    // The mapping layer reports a missing mapping that the present modifier
    // requires, but leaves the result marked as present, with no device
    // address.
    if (HasPresentModifier && !TPR.TargetPointer)
      REPORT_FATAL() << Loc
                     << ": Device mapping does not exist for present argument";
    if (KI) {
      if (TPR.isPresent()) {
        KI->addArg(TgtArg);
      } else if (HasPresentModifier) {
        REPORT_FATAL()
            << Loc << ": Device mapping does not exist for present argument";
      } else {
        assert(IsNoCreate);
        KI->addArg(HstArg);
      }
    }
  };

  if (ArgType & TGT_ACC_MAPTYPE_DEVPTR) {
    if (!KI) {
      ODBG(ADT_Mapping) << "DEVPTR arg in non-kernel context - ignoring.";
      return;
    }
    if (!ArgDesc) {
      void *LiteralValue = *reinterpret_cast<void ***>(ArgPtr);
      ODBG(ADT_Mapping) << "Got literal device pointer: " << LiteralValue;
      KI->addArg(LiteralValue);
      return;
    }
    // DEVPTR with a descriptor. The kernel is compiled to receive a device-side
    // descriptor as a pointer.
    ODBG(ADT_Mapping) << "DEVPTR with descriptor";
    ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDesc);
    Descs.dataBeginDevPtr(Loc, Device, AsyncInfo, HDTTMap, *KI);
    return;
  }

  const bool HasFlagTo = ArgType & TGT_ACC_MAPTYPE_TO;
  if (ArgType & TGT_ACC_MAPTYPE_PRIVATE) {
    assert(KI && "Private arg should only appear on kernels");

    // A firstprivate copy of an absent optional has no source to read from.
    if (HasFlagTo && !ArgPtr) {
      ODBG(ADT_Mapping) << "Absent firstprivate argument - passing null.";
      KI->addArg(nullptr);
      return;
    }

    int64_t BaseAllocSize = ArgSize;

    if (BaseAllocSize <= 0)
      REPORT_FATAL() << "Invalid private variable size";

    int64_t NumPrivate = 1;
    if ((ArgType & TGT_ACC_MAPTYPE_GANG_PRIVATE))
      NumPrivate *= KI->KernelArgs.NumGangs[0] * KI->KernelArgs.NumGangs[1] *
                    KI->KernelArgs.NumGangs[2];
    if ((ArgType & TGT_ACC_MAPTYPE_WORKER_PRIVATE))
      NumPrivate *= KI->KernelArgs.NumWorkers;
    if ((ArgType & TGT_ACC_MAPTYPE_VECTOR_PRIVATE))
      NumPrivate *= KI->KernelArgs.VectorLength;

    if (ArgDesc) {
      if (NumPrivate != 1)
        REPORT_FATAL() << Loc
                       << ": Multi-dim private array variable is invalid";
      ODBG() << "Arg desc on private variable";
      ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDesc);
      Descs.dataBeginPrivate(Loc, ArgPtr, ArgSize, HasFlagTo, Device, AsyncInfo,
                             HDTTMap, *KI);
    } else {
      void *PrivateMemory = Device.allocData(BaseAllocSize * NumPrivate,
                                             nullptr, TARGET_ALLOC_DEFAULT);
      ODBG(ADT_Mapping) << "Allocated private memory with size "
                        << BaseAllocSize << " (" << NumPrivate
                        << " instances) at " << PrivateMemory;

      if (HasFlagTo) {
        if (NumPrivate != 1)
          REPORT_FATAL() << Loc
                         << ": Multi-dim private variable with copy is invalid";

        assert(ArgPtr);
        Device.submitData(PrivateMemory, ArgPtr, ArgSize, AsyncInfo,
                          /*Entry=*/nullptr, &HDTTMap);
      }
      KI->addArg(PrivateMemory);
      KI->addLaunchAlloc(PrivateMemory);
    }

    return;
  }

  if (ArgType & TGT_ACC_MAPTYPE_LITERAL) {
    assert(KI && "Literal arg should only appear on kernels");
    assert(ArgSize && "We need size information to pass in literal args");
    assert(!ArgDesc);
    // Our codegen uses indirection for literal args.
    if (ArgSize <= (int)sizeof(void *)) {
      // If it is possible to type pun to pointer (i.e. the type width is no
      // bigger than a pointer, then pass it in literally.
      void *LiteralValue = *reinterpret_cast<void ***>(ArgPtr);
      KI->addArg(LiteralValue);
      return;
    } else {
      REPORT_FATAL() << "TODO need to move memory to device";
      // KI->addArg(DeviceArgPtr);
      return;
    }
  }

  assert(ArgPtr && "We need to have a pointer for data mapping");

  void *ParentAllocation = nullptr;
  void *DescriptorAddr;
  bool IsPtrAndObj = ArgType & TGT_ACC_MAPTYPE_PTR_AND_OBJ;
  if (IsPtrAndObj) {
    ODBG() << "We got a parent object.";
    assert(ArgBasePtr);
    if (Device.getMappingInfo().getTgtPtrBegin(HDTTMap, ArgBasePtr, 1)) {
      ParentAllocation = ArgBasePtr;
      DescriptorAddr = ArgBasePtr;
    } else {
      // PTR_AND_OBJ but parent not present on device (e.g. enter data copyin
      // of a pointer component without its parent struct). Data is already
      // mapped standalone; skip descriptor attach.
      ODBG() << "Parent not present on device - mapping standalone.";
      IsPtrAndObj = false;
      DescriptorAddr = ArgPtr;
    }
  } else {
    DescriptorAddr = ArgPtr;
  }

  int64_t MappingSize = getMappingSize(ArgSize, ArgType, ArgDesc);
  if (MappingSize > 0) {
    ODBG() << "No descriptor parsing needed; mapping size is " << MappingSize;

    if (IsPtrAndObj) {
      // Map the pointee data, then release entry lock before looking up
      // the parent for pointer attachment.
      void *MemTgtPtr = nullptr;
      {
        TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
            HDTTMap, ArgPtr, ArgPtr, 0, MappingSize, ArgName, HasFlagTo,
            /*HasFlagAlways=*/false, /*IsImplicit=*/false,
            /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
            HasPresentModifier,
            /*HasHoldModifier=*/MapType == RefCountingType::Structured,
            IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
            /*ReleaseHDTTMap=*/false);
        AddArg(TPR, TPR.TargetPointer, ArgPtr);
        if (TPR.isPresent())
          MemTgtPtr = TPR.TargetPointer;
        else
          assert(IsNoCreate);
      }

      // Update the parent's pointer field on device.
      if (MemTgtPtr) {
        LookupResult ParentLR = Device.getMappingInfo().lookupMapping(
            HDTTMap, DescriptorAddr, sizeof(void *));
        if (ParentLR.TPR.getEntry()) {
          void **HstPtrAddr = reinterpret_cast<void **>(DescriptorAddr);
          uintptr_t TgtDescAddr = ParentLR.TPR.getEntry()->TgtPtrBegin +
                                  (reinterpret_cast<uintptr_t>(DescriptorAddr) -
                                   ParentLR.TPR.getEntry()->HstPtrBegin);
          void **TgtPtrAddr = reinterpret_cast<void **>(TgtDescAddr);

          void *HstPteeBase = *HstPtrAddr;
          void *TgtPteeBase = reinterpret_cast<void *>(
              reinterpret_cast<uintptr_t>(MemTgtPtr) -
              (reinterpret_cast<uintptr_t>(ArgPtr) -
               reinterpret_cast<uintptr_t>(HstPteeBase)));

          if (ParentLR.TPR.getEntry()->addShadowPointer(
                  ShadowPtrInfoTy{HstPtrAddr, TgtPtrAddr, TgtPteeBase,
                                  static_cast<int64_t>(sizeof(void *))})) {
            ODBG() << "PTR_AND_OBJ attach: device field " << TgtPtrAddr
                   << " -> " << TgtPteeBase;
            void *&Buf = AsyncInfo.getVoidPtrLocation();
            Buf = TgtPteeBase;
            Device.submitData(TgtPtrAddr, &Buf, sizeof(void *), AsyncInfo,
                              ParentLR.TPR.getEntry(), &HDTTMap);
            ParentLR.TPR.getEntry()->addEventIfNecessary(Device, AsyncInfo);
          }
        }
      }

    } else {
      TargetPointerResultTy TPR = Device.getMappingInfo().getTargetPointer(
          HDTTMap, ArgPtr, ArgPtr, 0, MappingSize, ArgName, HasFlagTo,
          /*HasFlagAlways=*/false, /*IsImplicit=*/false,
          /*UpdateRefCount=*/true, /*HasCloseModifier=*/false,
          HasPresentModifier,
          /*HasHoldModifier=*/MapType == RefCountingType::Structured,
          IsNoCreate, AsyncInfo, /*OwnedTPR=*/nullptr,
          /*ReleaseHDTTMap=*/false);
      AddArg(TPR, TPR.TargetPointer, ArgPtr);
    }
    return;
  }

  ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDesc);
  Descs.dataBegin(Loc, ArgPtr, DescriptorAddr, ParentAllocation, IsPtrAndObj,
                  mapsDescriptor(MapType, IsPtrAndObj, KI), ArgName, HasFlagTo,
                  IsNoCreate, MapType, AsyncInfo, Device, HDTTMap, KI);
}

void unmapArg(ident_t *Loc, void *ArgBasePtr, void *ArgPtr, int64_t ArgSize,
              int64_t ArgType, char *ArgName, AccDataDesc *ArgDesc,
              RefCountingType MapType, AsyncInfoTy &AsyncInfo,
              DeviceTy &Device) {
  // clang-format off
  ODBG(ADT_Mapping)
      << "targetDataEnd "
      << "ArgName=" << getNameFromMapping(ArgName) << ", "
      << "ArgBasePtr=" << ArgBasePtr << ", "
      << "ArgPtr=" << ArgPtr << ", "
      << "ArgSize=" << ArgSize << ", "
      << "ArgType=" << mapTypeToString(ArgType)
      << " (" << llvm::format_hex(ArgType, 0) << "), "
      << "ArgDesc=" << ArgDesc;
  // clang-format on

  // OpenACC 3.4: `if_present` is only valid on `host_data` and `update`
  // directives.
  assert(!(ArgType & TGT_ACC_MAPTYPE_IF_PRESENT));

  // Nothing was mapped for an absent optional or an unallocated allocatable,
  // so there is nothing to release here either.
  if (!ArgPtr &&
      !(ArgType & (TGT_ACC_MAPTYPE_PRIVATE | TGT_ACC_MAPTYPE_LITERAL |
                   TGT_ACC_MAPTYPE_DEVPTR))) {
    ODBG(ADT_Mapping) << "Argument is absent - nothing to release.";
    return;
  }

  assert(!!ArgBasePtr == !!(ArgType & TGT_ACC_MAPTYPE_PTR_AND_OBJ));

  // These types are only for kernel launches
  if ((ArgType & TGT_ACC_MAPTYPE_VECTOR_PRIVATE) ||
      (ArgType & TGT_ACC_MAPTYPE_GANG_PRIVATE) ||
      (ArgType & TGT_ACC_MAPTYPE_WORKER_PRIVATE) ||
      (ArgType & TGT_ACC_MAPTYPE_LITERAL) ||
      (ArgType & TGT_ACC_MAPTYPE_DEVPTR) ||
      (ArgType & TGT_ACC_MAPTYPE_PRIVATE)) {
    ODBG(ADT_Mapping) << "Kernel launch argument - ignoring.";
    return;
  }

  assert(ArgPtr && "We need to have a pointer for data mapping");

  void *ParentAllocation = nullptr;
  void *DescriptorAddr;
  bool IsPtrAndObj = ArgType & TGT_ACC_MAPTYPE_PTR_AND_OBJ;
  if (IsPtrAndObj) {
    ODBG(ADT_Mapping) << "We got a parent object.";
    assert(ArgBasePtr);
    if (isPresent(Device, ArgBasePtr, /*Bytes=*/1)) {
      ParentAllocation = ArgBasePtr;
      DescriptorAddr = ArgBasePtr;
    } else {
      // PTR_AND_OBJ but parent not present on device (e.g. enter data copyin
      // of a pointer component without its parent struct). Data is already
      // mapped standalone; skip descriptor attach.
      ODBG(ADT_Mapping) << "Parent not present on device - mapping standalone.";
      IsPtrAndObj = false;
      DescriptorAddr = ArgPtr;
    }
  } else {
    DescriptorAddr = ArgPtr;
  }

  const bool ForceDelete = ArgType & TGT_ACC_MAPTYPE_FINALIZE;
  const bool HasFlagFrom = ArgType & TGT_ACC_MAPTYPE_FROM;
  const bool IsNoCreate = ArgType & TGT_ACC_MAPTYPE_NO_CREATE;
  CopyOutType CopyType = CopyOutType::Never;
  if (HasFlagFrom)
    CopyType = CopyOutType::OnDelete;
  int64_t MappingSize = getMappingSize(ArgSize, ArgType, ArgDesc);
  if (MappingSize > 0) {
    ODBG(ADT_Mapping) << "No descriptor parsing needed; mapping size is "
                      << MappingSize;

    handleSingleDataEnd<int64_t>(Loc, DescriptorAddr, ArgPtr, MappingSize,
                                 ForceDelete, IsNoCreate, CopyType, MapType,
                                 AsyncInfo, Device);
    return;
  }

  ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDesc);
  Descs.dataEnd(Loc, ArgPtr, DescriptorAddr, ParentAllocation, ArgType,
                mapsDescriptor(MapType, IsPtrAndObj, /*KI=*/nullptr),
                ForceDelete, IsNoCreate, CopyType, MapType, AsyncInfo, Device);
}

static void updateArg(ident_t *Loc, void *ArgBasePtr, void *ArgPtr,
                      int64_t ArgSize, int64_t ArgType, char *ArgName,
                      AccDataDesc *ArgDesc, AsyncInfoTy &AsyncInfo,
                      DeviceTy &Device) {
  // clang-format off
  ODBG(ADT_Mapping)
      << "update "
      << "ArgName=" << getNameFromMapping(ArgName) << ", "
      << "ArgPtr=" << ArgPtr << ", "
      << "ArgSize=" << ArgSize << ", "
      << "ArgType=" << mapTypeToString(ArgType)
      << " (" << llvm::format_hex(ArgType, 0) << "), "
      << "ArgDesc=" << ArgDesc;
  // clang-format on

  if ((ArgType & TGT_ACC_MAPTYPE_LITERAL) ||
      (ArgType & TGT_ACC_MAPTYPE_PRIVATE) || (ArgType & TGT_ACC_MAPTYPE_DEVPTR))
    return;

  if (!ArgPtr)
    return;

  if (ArgSize > 0) {
    TargetPointerResultTy TPR = Device.getMappingInfo().getTgtPtrBegin(
        ArgPtr, ArgSize, /*UpdateRefCount=*/false, /*UseHoldRefCount=*/false,
        /*MustContain=*/true);
    if (!TPR.isPresent()) {
      if (ArgType & TGT_ACC_MAPTYPE_IF_PRESENT) {
        ODBG(ADT_Mapping) << "Not present, if_present - skipping update.";
        return;
      }
      REPORT_FATAL() << "Device mapping does not exist for update at " << Loc;
    }
    void *TgtPtr = TPR.TargetPointer;
    if (ArgType & TGT_ACC_MAPTYPE_TO) {
      ODBG(ADT_Mapping) << "Update TO: " << ArgSize << " bytes hst:" << ArgPtr
                        << " -> tgt:" << TgtPtr;
      Device.submitData(TgtPtr, ArgPtr, ArgSize, AsyncInfo, TPR.getEntry());
    }
    if (ArgType & TGT_ACC_MAPTYPE_FROM) {
      ODBG(ADT_Mapping) << "Update FROM: " << ArgSize << " bytes tgt:" << TgtPtr
                        << " -> hst:" << ArgPtr;
      Device.retrieveData(ArgPtr, TgtPtr, ArgSize, AsyncInfo, TPR.getEntry());
    }
    return;
  }

  ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDesc);
  Descs.dataUpdate(Loc, ArgPtr, ArgType, AsyncInfo, Device);
}

void dataEnter(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
               void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
               int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
               AccDataDesc **ArgDescs, int64_t Async) {
  withDeviceAndQueue(DeviceType, Async,
                     [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
                       {
                         MappingInfoTy::HDTTMapAccessorTy HDTTMap =
                             Device.getMappingInfo()
                                 .HostDataToTargetMap.getExclusiveAccessor();
                         forEachArg(mapArg, /*Increasing=*/true, Loc, ArgNum,
                                    ArgBasePtrs, ArgPtrs, ArgSizes, ArgTypes,
                                    ArgNames, ArgMappers, ArgDescs,
                                    RefCountingType::Dynamic, AsyncInfo, Device,
                                    HDTTMap, /*KI=*/nullptr);
                       }
                       dumpTargetPointerMappings(Loc, Device);
                     });
}

void dataExit(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
              void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
              int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
              AccDataDesc **ArgDescs, int64_t Async) {
  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        forEachArg(unmapArg, /*Increasing=*/false, Loc, ArgNum, ArgBasePtrs,
                   ArgPtrs, ArgSizes, ArgTypes, ArgNames, ArgMappers, ArgDescs,
                   RefCountingType::Dynamic, AsyncInfo, Device);
        dumpTargetPointerMappings(Loc, Device);
      });
}

void dataUpdate(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
                void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
                int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
                AccDataDesc **ArgDescs, int64_t Async) {
  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        forEachArg(updateArg, /*Increasing=*/true, Loc, ArgNum, ArgBasePtrs,
                   ArgPtrs, ArgSizes, ArgTypes, ArgNames, ArgMappers, ArgDescs,
                   AsyncInfo, Device);
      });
}

void copyPresentToHost(ident_t *Loc, int64_t DeviceType, uint32_t ArgNum,
                       void **ArgBasePtrs, void **ArgPtrs, int64_t *ArgSizes,
                       int64_t *ArgTypes, char **ArgNames, void **ArgMappers,
                       AccDataDesc **ArgDescs, void **ArgBufs, int64_t Async) {
  withDeviceAndQueue(
      DeviceType, Async, [&](DeviceTy &Device, AsyncInfoTy &AsyncInfo) {
        MappingInfoTy::HDTTMapAccessorTy HDTTMap =
            Device.getMappingInfo().HostDataToTargetMap.getExclusiveAccessor();

        for (uint32_t I = 0; I < ArgNum; ++I) {
          assert((!ArgMappers || !ArgMappers[I]) &&
                 "we currently do not generate mappers");
          void *Buffer = ArgBufs[I];
          ArgBufs[I] = nullptr;
          if (!Buffer || !ArgPtrs[I] || ArgSizes[I] < 0)
            continue;

          void *HostPtr = ArgPtrs[I];
          if (ArgTypes[I] & TGT_ACC_MAPTYPE_DESCRIPTOR) {
            HostPtr = ArgBasePtrs[I];
          } else if (ArgDescs[I]) {
            ArgDescriptorsTy Descs = parseAndVerifyArgDescs(Loc, ArgDescs[I]);
            ArgDescriptorsTy::ArgMappingInfosTy MappingInfos =
                Descs.getMappingInfos(Loc, ArgPtrs[I]);
            for (ArgDescriptorsTy::ArgMappingInfoTy &MappingInfo :
                 MappingInfos) {
              if (auto *DescAndMem =
                      std::get_if<DescAndMemMappingInfoTy>(&MappingInfo)) {
                if (DescAndMem->Memory) {
                  HostPtr = DescAndMem->Memory->RawMemoryPtr;
                  break;
                }
              } else if (auto *Memory =
                             std::get_if<MemMappingInfoTy>(&MappingInfo)) {
                HostPtr = Memory->RawMemoryPtr;
                break;
              }
            }
          }

          if (!HostPtr)
            continue;

          LookupResult LR = Device.getMappingInfo().lookupMapping(
              HDTTMap, HostPtr, ArgSizes[I]);
          if (!LR.Flags.IsContained)
            continue;

          HostDataToTargetTy *Entry = LR.TPR.getEntry();
          void *TargetPtr = reinterpret_cast<void *>(
              Entry->TgtPtrBegin +
              (reinterpret_cast<uintptr_t>(HostPtr) - Entry->HstPtrBegin));
          if (Device.retrieveData(Buffer, TargetPtr, ArgSizes[I], AsyncInfo,
                                  Entry, &HDTTMap) != OFFLOAD_SUCCESS)
            REPORT_FATAL() << Loc << ": Device-to-host copy failed";

          ArgBufs[I] = Buffer;
        }
      });
}
} // namespace llvm::acc::target
