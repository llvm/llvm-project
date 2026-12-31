//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Tests for matching a registered device image against a device: only the
/// architecture component of the image's target triple takes part in it.
///
//===----------------------------------------------------------------------===//

#include <common/device_images.hpp>
#include <common/scoped_binary_registration.hpp>
#include <mock/helpers.hpp>

#include <detail/context_impl.hpp>
#include <detail/device_image_wrapper.hpp>
#include <detail/device_impl.hpp>
#include <detail/program_manager.hpp>

#include <sycl/__impl/device.hpp>
#include <sycl/__impl/exception.hpp>
#include <sycl/__impl/property_list.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <llvm/ADT/StringRef.h>
#include <llvm/Object/OffloadBinary.h>
#include <llvm/Support/MemoryBuffer.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

using namespace sycl;
using namespace ::testing;

namespace {

constexpr llvm::StringRef PISAImageTriple = "pisa-unknown-unknown";

/// Creates a context over a single device, bypassing sycl::context, which
/// exposes a platform's default context only.
std::shared_ptr<detail::ContextImpl> createContext(const device &Device) {
  std::vector<detail::DeviceImpl *> Devices = {detail::getSyclObjImpl(Device)};
  return detail::ContextImpl::create(
      std::move(Devices), detail::defaultAsyncHandler, property_list{});
}

/// Allows the liboffload calls that these tests do not assert on, so that
/// context and program lifetime does not produce uninteresting call warnings.
void allowContextAndProgramLifetimeCalls(mock::MockLiboffload &Mock) {
  EXPECT_CALL(Mock, olCreateContext(_, _, _)).Times(AnyNumber());
  EXPECT_CALL(Mock, olDestroyContext(_)).Times(AnyNumber());
  EXPECT_CALL(Mock, olCreateProgram(_, _, _, _, _)).Times(AnyNumber());
  EXPECT_CALL(Mock, olDestroyProgram(_)).Times(AnyNumber());
  EXPECT_CALL(Mock, olGetSymbol(_, _, _, _)).Times(AnyNumber());
}

ol_symbol_handle_t
getKernel(const std::shared_ptr<detail::ContextImpl> &Context,
          const device &Device, std::string_view KernelName) {
  detail::ProgramAndKernelManager &Manager =
      detail::ProgramAndKernelManager::getInstance();
  return Manager.getOrCreateKernel(Manager.getDeviceKernelInfo(KernelName),
                                   Context, *detail::getSyclObjImpl(Device));
}

/// Expects a kernel to be created from an image with the given \p Triple and
/// \p ImageKind.
void expectKernelCreated(
    llvm::StringRef Triple = sycl::unittests::DefaultImageTriple,
    llvm::object::ImageKind ImageKind = llvm::object::IMG_SPIRV) {
  const std::string KernelName = "kernel";
  sycl::unittests::ScopedKernelRegistration Registration(KernelName, Triple,
                                                         ImageKind);

  const device Device;
  std::shared_ptr<detail::ContextImpl> Context = createContext(Device);

  EXPECT_NE(getKernel(Context, Device, KernelName), nullptr);
}

/// Parses an OffloadBinary that must hold exactly one image. Reports a test
/// failure and returns nullptr otherwise.
std::unique_ptr<llvm::object::OffloadBinary>
parseSingleImage(llvm::StringRef Bytes) {
  auto BinariesOrErr = llvm::object::OffloadBinary::create(
      llvm::MemoryBufferRef(Bytes, "image"));
  if (!BinariesOrErr) {
    ADD_FAILURE() << llvm::toString(BinariesOrErr.takeError());
    return nullptr;
  }
  if (BinariesOrErr->size() != 1) {
    ADD_FAILURE() << "Expected one image, got " << BinariesOrErr->size();
    return nullptr;
  }
  return std::move(BinariesOrErr->front());
}

/// Matches a (data, size) argument pair whose bytes match \p BytesMatcher.
MATCHER_P(ProgramBytes, BytesMatcher, "") {
  const auto &[Data, Size] = arg;
  return ExplainMatchResult(
      BytesMatcher, llvm::StringRef(static_cast<const char *>(Data), Size),
      result_listener);
}

/// Matches a single-entry OffloadBinary holding the dummy PISA image.
MATCHER(IsWrappedPISAImage, "") {
  std::unique_ptr<llvm::object::OffloadBinary> Binary = parseSingleImage(arg);
  return Binary && Binary->getImageKind() == llvm::object::IMG_PISA &&
         Binary->getOffloadKind() == llvm::object::OFK_SYCL &&
         Binary->getTriple() == PISAImageTriple &&
         Binary->getImage() == sycl::unittests::DummyImageData;
}

/// Expects the image bytes passed to liboffload for validation and creation to
/// match \p BytesMatcher.
template <typename MatcherT>
void expectProgramBinary(mock::MockLiboffload &Mock, MatcherT BytesMatcher) {
  EXPECT_CALL(Mock, olIsValidBinary(_, _, _, _))
      .With(Args<1, 2>(ProgramBytes(BytesMatcher)))
      .Times(AtLeast(1));
  EXPECT_CALL(Mock, olCreateProgram(_, _, _, _, _))
      .With(Args<2, 3>(ProgramBytes(BytesMatcher)))
      .Times(1);
}

} // namespace

// An image whose triple carries an extra environment component is still usable.
TEST(ImageCompatibility, ArchitectureAloneSelectsImage) {
  mock::MockWrapper Mock;
  allowContextAndProgramLifetimeCalls(Mock.get());

  expectKernelCreated("spirv64-unknown-unknown-elf");
}

// An image built for another architecture must not be handed to the device.
TEST(ImageCompatibility, ImageForAnotherArchitectureIsRejected) {
  mock::MockWrapper Mock;
  allowContextAndProgramLifetimeCalls(Mock.get());

  const std::string KernelName = "kernel";
  sycl::unittests::ScopedKernelRegistration Registration(
      KernelName, "spirv32-unknown-unknown");

  const device Device;
  std::shared_ptr<detail::ContextImpl> Context = createContext(Device);

  EXPECT_THAT([&]() { getKernel(Context, Device, KernelName); },
              Throws<sycl::exception>(AllOf(
                  Property(&sycl::exception::what,
                           HasSubstr("No compatible image for " + KernelName)),
                  Property(&sycl::exception::code, Eq(sycl::errc::runtime)))));
}

// A PISA image is plain text, so it is handed to liboffload wrapped in a
// single-entry OffloadBinary that carries its image kind.
TEST(ImageCompatibility, PISAImageIsWrapped) {
  mock::MockWrapper Mock;
  allowContextAndProgramLifetimeCalls(Mock.get());

  expectProgramBinary(Mock.get(), IsWrappedPISAImage());

  expectKernelCreated(PISAImageTriple, llvm::object::IMG_PISA);
}

// The wrapper keeps the image metadata that liboffload plugins read, but not
// the symbol table, which only libsycl uses.
TEST(ImageCompatibility, PISAWrapperKeepsMetadata) {
  llvm::object::OffloadBinary::OffloadingImage Image =
      sycl::unittests::createSYCLImage("symbols blob", llvm::object::IMG_PISA,
                                       llvm::object::OFK_SYCL, PISAImageTriple);
  Image.StringData["arch"] = "test-arch";
  Image.StringData["version"] = "1.0";
  Image.StringData["compile-opts"] = "-compile-opt";
  Image.StringData["link-opts"] = "-link-opt";
  llvm::SmallString<0> Bytes = llvm::object::OffloadBinary::write(Image);
  std::unique_ptr<llvm::object::OffloadBinary> Binary = parseSingleImage(Bytes);
  ASSERT_NE(Binary, nullptr);

  detail::DeviceImageManager Manager(std::move(Binary));
  std::unique_ptr<llvm::object::OffloadBinary> Wrapped =
      parseSingleImage(Manager.getProgramBinary());
  ASSERT_NE(Wrapped, nullptr);

  EXPECT_EQ(Wrapped->getTriple(), PISAImageTriple);
  EXPECT_EQ(Wrapped->getArch(), "test-arch");
  EXPECT_EQ(Wrapped->getString("version"), "1.0");
  EXPECT_EQ(Wrapped->getString("compile-opts"), "-compile-opt");
  EXPECT_EQ(Wrapped->getString("link-opts"), "-link-opt");
  EXPECT_FALSE(Wrapped->hasString("symbols"));
}

// liboffload detects SPIR-V by its magic, so the raw image is passed.
TEST(ImageCompatibility, SPIRVImageIsPassedRaw) {
  mock::MockWrapper Mock;
  allowContextAndProgramLifetimeCalls(Mock.get());

  expectProgramBinary(Mock.get(), Eq(sycl::unittests::DummyImageData));

  expectKernelCreated();
}
