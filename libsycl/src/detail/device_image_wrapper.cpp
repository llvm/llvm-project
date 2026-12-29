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

#include <cassert>
#include <tuple>

_LIBSYCL_BEGIN_NAMESPACE_SYCL
namespace detail {

ProgramWrapper::ProgramWrapper(ContextImpl &Context, ol_device_handle_t Device,
                               const DeviceImageManager &DevImage)
    : MContext(Context) {
  assert(MContext.getOLHandleRef() && "Context handle can't be nullptr");
  assert(Device && "Device handle can't be nullptr");

  llvm::SmallString<0> ImageStorage;
  llvm::StringRef Image = DevImage.getProgramImage(ImageStorage);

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

llvm::StringRef
DeviceImageManager::getProgramImage(llvm::SmallString<0> &Storage) const {
  llvm::StringRef Image = MBin->getImage();
  llvm::StringRef CompileOpts = MBin->getString("compile-opts");
  if (CompileOpts.empty())
    return Image;

  // olCreateProgram takes no build options, but the Level Zero plugin reads
  // them from an OffloadBinary container.
  llvm::object::OffloadBinary::OffloadingImage Inner;
  Inner.TheImageKind = MBin->getImageKind();
  Inner.TheOffloadKind = MBin->getOffloadKind();
  Inner.StringData["triple"] = MBin->getTriple();
  Inner.StringData["compile-opts"] = CompileOpts;
  Inner.Image = llvm::MemoryBuffer::getMemBuffer(
      Image, /*BufferName=*/"", /*RequiresNullTerminator=*/false);
  Storage = llvm::object::OffloadBinary::write(Inner);
  return Storage;
}

} // namespace detail
_LIBSYCL_END_NAMESPACE_SYCL
