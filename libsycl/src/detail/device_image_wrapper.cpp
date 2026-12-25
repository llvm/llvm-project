//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <detail/device_image_wrapper.hpp>

#include <detail/context_impl.hpp>
#include <detail/offload/offload_utils.hpp>

#include <llvm/Support/MemoryBuffer.h>

#include <cassert>
#include <tuple>

_LIBSYCL_BEGIN_NAMESPACE_SYCL
namespace detail {

DeviceImageManager::DeviceImageManager(
    std::unique_ptr<llvm::object::OffloadBinary> Bin)
    : MBin(std::move(Bin)), MTargetArch(MBin->getTriple().split('-').first) {
  if (MBin->getImageKind() == llvm::object::IMG_SPIRV)
    return;
  llvm::object::OffloadBinary::OffloadingImage Wrapped;
  Wrapped.TheImageKind = MBin->getImageKind();
  Wrapped.TheOffloadKind = MBin->getOffloadKind();
  Wrapped.Flags = MBin->getFlags();
  // Keep the metadata liboffload may read, e.g. compile and link options. The
  // symbol table is only used by libsycl.
  for (const auto &[Key, Value] : MBin->strings())
    if (Key != "symbols")
      Wrapped.StringData[Key] = Value;
  Wrapped.Image = llvm::MemoryBuffer::getMemBuffer(
      MBin->getImage(), /*BufferName=*/"", /*RequiresNullTerminator=*/false);
  MWrappedImage = llvm::object::OffloadBinary::write(Wrapped);
}

ProgramWrapper::ProgramWrapper(ContextImpl &Context, ol_device_handle_t Device,
                               const DeviceImageManager &DevImage)
    : MContext(Context) {
  assert(MContext.getOLHandleRef() && "Context handle can't be nullptr");
  assert(Device && "Device handle can't be nullptr");

  llvm::StringRef Image = DevImage.getProgramBinary();
  callAndThrow(MContext, olCreateProgram, MContext.getOLHandleRef(), Device,
               Image.data(), Image.size(), &MProgram);
}

ProgramWrapper::~ProgramWrapper() {
  assert(MProgram && "Program handle can't be nullptr");
  std::ignore = olDestroyProgram(MProgram);
  // TODO: define a way to report errors from dtors.
}

ol_symbol_handle_t ProgramWrapper::getKernel(std::string_view KernelName) {
  ol_symbol_handle_t Kernel{};
  callAndThrow(MContext, olGetSymbol, MProgram, KernelName.data(),
               OL_SYMBOL_KIND_KERNEL, &Kernel);
  return Kernel;
}

} // namespace detail
_LIBSYCL_END_NAMESPACE_SYCL
