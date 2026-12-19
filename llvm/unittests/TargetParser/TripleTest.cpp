//===----------- Triple.cpp - Triple unit tests ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/TargetParser/Triple.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/VersionTuple.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

TEST(TripleTest, BasicParsing) {
  Triple T;

  T = Triple("");
  EXPECT_EQ("", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("-");
  EXPECT_EQ("", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("--");
  EXPECT_EQ("", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("---");
  EXPECT_EQ("", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("----");
  EXPECT_EQ("", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("-", T.getEnvironmentName().str());

  T = Triple("a");
  EXPECT_EQ("a", T.getArchName().str());
  EXPECT_EQ("", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("a-b");
  EXPECT_EQ("a", T.getArchName().str());
  EXPECT_EQ("b", T.getVendorName().str());
  EXPECT_EQ("", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("a-b-c");
  EXPECT_EQ("a", T.getArchName().str());
  EXPECT_EQ("b", T.getVendorName().str());
  EXPECT_EQ("c", T.getOSName().str());
  EXPECT_EQ("", T.getEnvironmentName().str());

  T = Triple("a-b-c-d");
  EXPECT_EQ("a", T.getArchName().str());
  EXPECT_EQ("b", T.getVendorName().str());
  EXPECT_EQ("c", T.getOSName().str());
  EXPECT_EQ("d", T.getEnvironmentName().str());
}

TEST(TripleTest, ParsedIDs) {
  Triple T;

  T = Triple("i386-apple-darwin");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::Apple, T.getVendor());
  EXPECT_EQ(Triple::Darwin, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("i386-pc-elfiamcu");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::ELFIAMCU, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("i386-pc-hurd-gnu");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Hurd, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("i686-pc-linux-gnu");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_FALSE(T.isTime64ABI());

  T = Triple("x86_64-pc-linux-gnu");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("x86_64-pc-linux-musl");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());

  T = Triple("x86_64-pc-linux-muslx32");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslX32, T.getEnvironment());

  T = Triple("x86_64-pc-hurd-gnu");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Hurd, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("arm-unknown-linux-android16");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Android, T.getEnvironment());

  T = Triple("aarch64-unknown-linux-android21");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Android, T.getEnvironment());

  T = Triple("aarch64-unknown-hurd-gnu");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Hurd, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  // PS4 has two spellings for the vendor.
  T = Triple("x86_64-scei-ps4");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::SCEI, T.getVendor());
  EXPECT_EQ(Triple::PS4, T.getOS());

  T = Triple("x86_64-sie-ps4");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::SCEI, T.getVendor());
  EXPECT_EQ(Triple::PS4, T.getOS());

  T = Triple("x86_64-sie-ps5");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::SCEI, T.getVendor());
  EXPECT_EQ(Triple::PS5, T.getOS());

  T = Triple("powerpc-ibm-aix");
  EXPECT_EQ(Triple::ppc, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::AIX, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("powerpc64-ibm-aix");
  EXPECT_EQ(Triple::ppc64, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::AIX, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("powerpc-dunno-notsure");
  EXPECT_EQ(Triple::ppc, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("powerpcspe-unknown-freebsd");
  EXPECT_EQ(Triple::ppc, T.getArch());
  EXPECT_EQ(Triple::PPCSubArch_spe, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::FreeBSD, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("s390x-ibm-zos");
  EXPECT_EQ(Triple::systemz, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::ZOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("s390-ibm-zos");
  EXPECT_EQ(Triple::systemz32, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::ZOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("systemz32-ibm-zos");
  EXPECT_EQ(Triple::systemz32, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::ZOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("systemz-ibm-zos");
  EXPECT_EQ(Triple::systemz, T.getArch());
  EXPECT_EQ(Triple::IBM, T.getVendor());
  EXPECT_EQ(Triple::ZOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("arm-none-none-eabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::EABI, T.getEnvironment());
  EXPECT_FALSE(T.isHardFloatABI());

  T = Triple("arm-none-none-eabihf");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::EABIHF, T.getEnvironment());
  EXPECT_TRUE(T.isHardFloatABI());

  T = Triple("arm-none-linux-musleabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslEABI, T.getEnvironment());
  EXPECT_FALSE(T.isHardFloatABI());

  T = Triple("arm-none-linux-musleabihf");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslEABIHF, T.getEnvironment());
  EXPECT_TRUE(T.isHardFloatABI());

  T = Triple("armv6hl-none-linux-gnueabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUEABI, T.getEnvironment());
  EXPECT_FALSE(T.isTime64ABI());
  EXPECT_FALSE(T.isHardFloatABI());

  T = Triple("armv7hl-none-linux-gnueabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUEABI, T.getEnvironment());
  EXPECT_FALSE(T.isTime64ABI());
  EXPECT_FALSE(T.isHardFloatABI());

  T = Triple("armv7hl-none-linux-gnueabihf");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUEABIHF, T.getEnvironment());
  EXPECT_FALSE(T.isTime64ABI());
  EXPECT_TRUE(T.isHardFloatABI());

  T = Triple("amdil-unknown-unknown");
  EXPECT_EQ(Triple::amdil, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("amdil64-unknown-unknown");
  EXPECT_EQ(Triple::amdil64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("hsail-unknown-unknown");
  EXPECT_EQ(Triple::hsail, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("hsail64-unknown-unknown");
  EXPECT_EQ(Triple::hsail64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("sparcel-unknown-unknown");
  EXPECT_EQ(Triple::sparcel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spir-unknown-unknown");
  EXPECT_EQ(Triple::spir, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spir64-unknown-unknown");
  EXPECT_EQ(Triple::spir64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.0-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v10, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.1-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v11, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.2-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v12, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.3-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v13, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.4-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v14, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv32v1.5-unknown-unknown");
  EXPECT_EQ(Triple::spirv32, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v15, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.0-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v10, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.1-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v11, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.2-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v12, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.3-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v13, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.4-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v14, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv64v1.5-unknown-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v15, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("spirv-unknown-vulkan-pixel");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Pixel, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-vertex");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Vertex, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-geometry");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Geometry, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-library");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Library, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-raygeneration");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::RayGeneration, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-intersection");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Intersection, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-anyhit");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::AnyHit, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-closesthit");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::ClosestHit, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-miss");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Miss, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-callable");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Callable, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-mesh");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Mesh, T.getEnvironment());

  T = Triple("spirv-unknown-vulkan-amplification");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Amplification, T.getEnvironment());

  T = Triple("spirv1.5-unknown-vulkan1.2-compute");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v15, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getVulkanVersion());
  EXPECT_EQ(Triple::Compute, T.getEnvironment());

  T = Triple("spirv1.6-unknown-vulkan1.3-compute");
  EXPECT_EQ(Triple::spirv, T.getArch());
  EXPECT_EQ(Triple::SPIRVSubArch_v16, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Vulkan, T.getOS());
  EXPECT_EQ(VersionTuple(1, 3), T.getVulkanVersion());
  EXPECT_EQ(Triple::Compute, T.getEnvironment());

  T = Triple("dxilv1.0--shadermodel6.0-pixel");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_0, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 0), T.getDXILVersion());
  EXPECT_EQ(Triple::Pixel, T.getEnvironment());

  T = Triple("dxilv1.1--shadermodel6.1-vertex");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_1, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 1), T.getDXILVersion());
  EXPECT_EQ(Triple::Vertex, T.getEnvironment());

  T = Triple("dxilv1.2--shadermodel6.2-geometry");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_2, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 2), T.getDXILVersion());
  EXPECT_EQ(Triple::Geometry, T.getEnvironment());

  T = Triple("dxilv1.3--shadermodel6.3-library");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_3, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 3), T.getDXILVersion());
  EXPECT_EQ(Triple::Library, T.getEnvironment());

  T = Triple("dxilv1.4--shadermodel6.4-hull");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_4, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 4), T.getDXILVersion());
  EXPECT_EQ(Triple::Hull, T.getEnvironment());

  T = Triple("dxilv1.5--shadermodel6.5-domain");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_5, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 5), T.getDXILVersion());
  EXPECT_EQ(Triple::Domain, T.getEnvironment());

  T = Triple("dxilv1.6--shadermodel6.6-compute");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_6, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 6), T.getDXILVersion());
  EXPECT_EQ(Triple::Compute, T.getEnvironment());

  T = Triple("dxilv1.7-unknown-shadermodel6.7-mesh");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_7, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 7), T.getDXILVersion());
  EXPECT_EQ(Triple::Mesh, T.getEnvironment());

  T = Triple("dxilv1.8-unknown-shadermodel6.8-amplification");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_8, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 8), T.getDXILVersion());
  EXPECT_EQ(Triple::Amplification, T.getEnvironment());

  T = Triple("dxilv1.0-unknown-shadermodel1.0-rootsignature");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_0, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 0), T.getDXILVersion());
  EXPECT_EQ(Triple::RootSignature, T.getEnvironment());

  T = Triple("dxilv1.1-unknown-shadermodel1.1-rootsignature");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_1, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 1), T.getDXILVersion());
  EXPECT_EQ(Triple::RootSignature, T.getEnvironment());

  T = Triple("dxilv1.8-unknown-shadermodel6.15-library");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_8, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 8), T.getDXILVersion());

  T = Triple("dxilv1.9-unknown-shadermodel6.15-library");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_9, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 9), T.getDXILVersion());

  T = Triple("dxilv1.10-unknown-shadermodel6.10-library");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_10, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(VersionTuple(1, 10), T.getDXILVersion());

  T = Triple("x86_64-unknown-fuchsia");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Fuchsia, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("x86_64-unknown-hermit");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::HermitCore, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("x86_64-unknown-uefi");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UEFI, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());
  EXPECT_EQ(Triple::COFF, T.getObjectFormat());

  T = Triple("wasm32-unknown-unknown");
  EXPECT_EQ(Triple::wasm32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm32-unknown-wasi");
  EXPECT_EQ(Triple::wasm32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASI, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm32-unknown-wasip1");
  EXPECT_EQ(Triple::wasm32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp1, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm32-unknown-wasip2");
  EXPECT_EQ(Triple::wasm32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp2, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm32-unknown-wasip3");
  EXPECT_EQ(Triple::wasm32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp3, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm64-unknown-unknown");
  EXPECT_EQ(Triple::wasm64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm64-unknown-wasi");
  EXPECT_EQ(Triple::wasm64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASI, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm64-unknown-wasip1");
  EXPECT_EQ(Triple::wasm64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp1, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm64-unknown-wasip2");
  EXPECT_EQ(Triple::wasm64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp2, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("wasm64-unknown-wasip3");
  EXPECT_EQ(Triple::wasm64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::WASIp3, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("avr-unknown-unknown");
  EXPECT_EQ(Triple::avr, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("avr");
  EXPECT_EQ(Triple::avr, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("lanai-unknown-unknown");
  EXPECT_EQ(Triple::lanai, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("lanai");
  EXPECT_EQ(Triple::lanai, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("amdgcn-mesa-mesa3d");
  EXPECT_EQ(Triple::amdgpu, T.getArch());
  EXPECT_EQ(Triple::Mesa, T.getVendor());
  EXPECT_EQ(Triple::Mesa3D, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("amdgpu-mesa-mesa3d");
  EXPECT_EQ(Triple::amdgpu, T.getArch());
  EXPECT_EQ(Triple::Mesa, T.getVendor());
  EXPECT_EQ(Triple::Mesa3D, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("amdgcn-amd-amdhsa");
  EXPECT_EQ(Triple::amdgpu, T.getArch());
  EXPECT_EQ(Triple::AMD, T.getVendor());
  EXPECT_EQ(Triple::AMDHSA, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("amdgcn-amd-amdpal");
  EXPECT_EQ(Triple::amdgpu, T.getArch());
  EXPECT_EQ(Triple::AMD, T.getVendor());
  EXPECT_EQ(Triple::AMDPAL, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("ve-unknown-linux");
  EXPECT_EQ(Triple::ve, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("csky-unknown-unknown");
  EXPECT_EQ(Triple::csky, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("csky-unknown-linux");
  EXPECT_EQ(Triple::csky, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("loongarch32-unknown-unknown");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-gnu");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-gnuf32");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUF32, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-gnuf64");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUF64, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-gnusf");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUSF, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-musl");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-muslf32");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslF32, T.getEnvironment());

  T = Triple("loongarch32-unknown-linux-muslsf");
  EXPECT_EQ(Triple::loongarch32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslSF, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-gnu");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-gnuf32");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUF32, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-gnuf64");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUF64, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-gnusf");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUSF, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-musl");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-muslf32");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslF32, T.getEnvironment());

  T = Triple("loongarch64-unknown-linux-muslsf");
  EXPECT_EQ(Triple::loongarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslSF, T.getEnvironment());

  T = Triple("riscv32-unknown-unknown");
  EXPECT_EQ(Triple::riscv32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("riscv64-meta-unknown-mtia");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::Meta, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::MTIA, T.getEnvironment());

  T = Triple("riscv64-unknown-linux");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("riscv64-unknown-freebsd");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::FreeBSD, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("riscv64-suse-linux");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::SUSE, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("riscv64-unknown-hurd-gnu");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Hurd, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("armv7hl-suse-linux-gnueabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::SUSE, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUEABI, T.getEnvironment());

  T = Triple("i586-pc-haiku");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Haiku, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("x86_64-unknown-haiku");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Haiku, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("mips-mti-linux-gnu");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::MipsTechnologies, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("mipsel-img-linux-gnu");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::ImaginationTechnologies, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("mips64-mti-linux-gnu");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::MipsTechnologies, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("mips64el-img-linux-gnu");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::ImaginationTechnologies, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());

  T = Triple("mips64el-img-linux-gnuabin32");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::ImaginationTechnologies, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());

  T = Triple("mips64el-unknown-linux-gnuabi64");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mips64el");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips64-unknown-linux-gnuabi64");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mips64");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa64r6el-unknown-linux-gnuabi64");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mips64r6el");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsisa64r6el");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa64r6-unknown-linux-gnuabi64");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mips64r6");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsisa64r6");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mips64el-unknown-linux-gnuabin32");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mipsn32el");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips64-unknown-linux-gnuabin32");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mipsn32");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa64r6el-unknown-linux-gnuabin32");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsn32r6el");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa64r6-unknown-linux-gnuabin32");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsn32r6");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNUABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsel-unknown-linux-gnu");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mipsel");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips-unknown-linux-gnu");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  T = Triple("mips");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa32r6el-unknown-linux-gnu");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsr6el");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsisa32r6el");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa32r6-unknown-linux-gnu");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsr6");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());
  T = Triple("mipsisa32r6");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::GNU, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mips64el-unknown-linux-muslabi64");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips64-unknown-linux-muslabi64");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABI64, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa64r6el-unknown-linux-muslabi64");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa64r6-unknown-linux-muslabi64");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABI64, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mips64el-unknown-linux-muslabin32");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips64-unknown-linux-muslabin32");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa64r6el-unknown-linux-muslabin32");
  EXPECT_EQ(Triple::mips64el, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa64r6-unknown-linux-muslabin32");
  EXPECT_EQ(Triple::mips64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::MuslABIN32, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsel-unknown-linux-musl");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mips-unknown-linux-musl");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());

  T = Triple("mipsisa32r6el-unknown-linux-musl");
  EXPECT_EQ(Triple::mipsel, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("mipsisa32r6-unknown-linux-musl");
  EXPECT_EQ(Triple::mips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::Musl, T.getEnvironment());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getSubArch());

  T = Triple("nanomips-unknown-elf");
  EXPECT_EQ(Triple::nanomips, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());
  EXPECT_EQ(Triple::ELF, T.getObjectFormat());

  T = Triple("arm-oe-linux-gnueabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::OpenEmbedded, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUEABI, T.getEnvironment());

  T = Triple("aarch64-oe-linux");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::OpenEmbedded, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());
  EXPECT_TRUE(T.isArch64Bit());

  T = Triple("arm64_32-apple-ios");
  EXPECT_EQ(Triple::aarch64_32, T.getArch());
  EXPECT_EQ(Triple::IOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());
  EXPECT_TRUE(T.isArch32Bit());

  T = Triple("dxil-unknown-shadermodel-pixel");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Pixel, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-vertex");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Vertex, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-geometry");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Geometry, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-hull");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Hull, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-domain");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Domain, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-compute");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Compute, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-library");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Library, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-raygeneration");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::RayGeneration, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-intersection");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Intersection, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-anyhit");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::AnyHit, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-closesthit");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::ClosestHit, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-miss");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Miss, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-callable");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Callable, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-mesh");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Mesh, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxil-unknown-shadermodel-amplification");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  EXPECT_EQ(Triple::Amplification, T.getEnvironment());
  EXPECT_FALSE(T.supportsCOMDAT());

  T = Triple("dxilv1.0-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_0, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.1-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_1, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.2-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_2, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.3-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_3, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.4-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_4, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.5-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_5, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.6-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_6, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.7-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_7, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.8-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_8, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.9-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_9, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxilv1.10-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::DXILSubArch_v1_10, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  // Check specification of unknown SubArch results in
  // unknown architecture.
  T = Triple("dxilv1.999-unknown-unknown");
  EXPECT_EQ(Triple::UnknownArch, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("dxil-unknown-unknown");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getSubArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());

  T = Triple("xtensa");
  EXPECT_EQ(Triple::xtensa, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("xtensa-unknown-unknown");
  EXPECT_EQ(Triple::xtensa, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("arm-unknown-linux-ohos");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::OpenHOS, T.getEnvironment());

  T = Triple("arm-unknown-liteos");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::LiteOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("x86_64-unknown-serenity");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Serenity, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("aarch64-unknown-serenity");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Serenity, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("riscv64-unknown-serenity");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Serenity, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("aarch64-unknown-linux-pauthtest");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::PAuthTest, T.getEnvironment());

  // Gentoo time64 triples
  T = Triple("i686-pc-linux-gnut64");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUT64, T.getEnvironment());
  EXPECT_TRUE(T.isTime64ABI());

  T = Triple("armv5tel-softfloat-linux-gnueabit64");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUEABIT64, T.getEnvironment());
  EXPECT_TRUE(T.isTime64ABI());

  T = Triple("armv7a-unknown-linux-gnueabihft64");
  EXPECT_EQ(Triple::arm, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::GNUEABIHFT64, T.getEnvironment());
  EXPECT_TRUE(T.isTime64ABI());
  EXPECT_TRUE(T.isHardFloatABI());

  T = Triple("x86_64-pc-linux-llvm");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ(Triple::LLVM, T.getEnvironment());

  T = Triple("spirv64-intel-unknown");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::Intel, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T = Triple("aarch64-unknown-managarm-mlibc");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Managarm, T.getOS());
  EXPECT_EQ(Triple::Mlibc, T.getEnvironment());

  T = Triple("x86_64-unknown-managarm-mlibc");
  EXPECT_EQ(Triple::x86_64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Managarm, T.getOS());
  EXPECT_EQ(Triple::Mlibc, T.getEnvironment());

  T = Triple("riscv64-unknown-managarm-mlibc");
  EXPECT_EQ(Triple::riscv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::Managarm, T.getOS());
  EXPECT_EQ(Triple::Mlibc, T.getEnvironment());

  T = Triple("huh");
  EXPECT_EQ(Triple::UnknownArch, T.getArch());

  T = Triple("riscv32-unknown-cheriotrtos");
  EXPECT_EQ(Triple::riscv32, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::CheriotRTOS, T.getOS());

  T = Triple("spirv64-unknown-chipstar");
  EXPECT_EQ(Triple::spirv64, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ChipStar, T.getOS());

  T = Triple("aarch64-nintendo-nn");
  EXPECT_EQ(Triple::aarch64, T.getArch());
  EXPECT_EQ(Triple::Nintendo, T.getVendor());
  EXPECT_EQ(Triple::NintendoOS, T.getOS());
  EXPECT_TRUE(T.isNintendoOS());
}

TEST(TripleTest, EnumConstructor) {
  {
    Triple T(Triple::amdgpu, Triple::NoSubArch, Triple::AMD, Triple::AMDHSA);
    EXPECT_EQ(T.getArch(), Triple::amdgpu);
    EXPECT_EQ(T.getVendor(), Triple::AMD);
    EXPECT_EQ(T.getOS(), Triple::AMDHSA);
    EXPECT_EQ(T.getEnvironment(), Triple::UnknownEnvironment);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "amdgpu-amd-amdhsa");
  }

  {
    Triple T(Triple::amdgpu, Triple::NoSubArch, Triple::AMD, Triple::AMDHSA,
             Triple::LLVM, Triple::ELF);
    EXPECT_EQ(T.getArch(), Triple::amdgpu);
    EXPECT_EQ(T.getVendor(), Triple::AMD);
    EXPECT_EQ(T.getOS(), Triple::AMDHSA);
    EXPECT_EQ(T.getEnvironment(), Triple::LLVM);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "amdgpu-amd-amdhsa-llvm-elf");
  }

  {
    Triple T(Triple::amdgpu, Triple::NoSubArch, Triple::AMD, Triple::AMDHSA,
             Triple::LLVM);
    EXPECT_EQ(T.getArch(), Triple::amdgpu);
    EXPECT_EQ(T.getVendor(), Triple::AMD);
    EXPECT_EQ(T.getOS(), Triple::AMDHSA);
    EXPECT_EQ(T.getEnvironment(), Triple::LLVM);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "amdgpu-amd-amdhsa-llvm");
  }

  {
    Triple T(Triple::arm, Triple::ARMSubArch_v9_7a, Triple::PC, Triple::Linux,
             Triple::GNU, Triple::COFF);
    EXPECT_EQ(T.getArch(), Triple::arm);
    EXPECT_EQ(T.getVendor(), Triple::PC);
    EXPECT_EQ(T.getOS(), Triple::Linux);
    EXPECT_EQ(T.getEnvironment(), Triple::GNU);
    EXPECT_EQ(T.getObjectFormat(), Triple::COFF);
    EXPECT_EQ(T.str(), "arm-pc-linux-gnu-coff");
  }

  {
    Triple T(Triple::arm, Triple::ARMSubArch_v9_7a);
    EXPECT_EQ(T.getArch(), Triple::arm);
    EXPECT_EQ(T.getVendor(), Triple::UnknownVendor);
    EXPECT_EQ(T.getOS(), Triple::UnknownOS);
    EXPECT_EQ(T.getEnvironment(), Triple::UnknownEnvironment);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "arm-unknown-unknown");
  }

  {
    Triple T(Triple::x86_64);
    EXPECT_EQ(T.getArch(), Triple::x86_64);
    EXPECT_EQ(T.getVendor(), Triple::UnknownVendor);
    EXPECT_EQ(T.getOS(), Triple::UnknownOS);
    EXPECT_EQ(T.getEnvironment(), Triple::UnknownEnvironment);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "x86_64-unknown-unknown");
  }

  {
    Triple T(Triple::dxil);
    EXPECT_EQ(T.getArch(), Triple::dxil);
    EXPECT_EQ(T.getVendor(), Triple::UnknownVendor);
    EXPECT_EQ(T.getOS(), Triple::UnknownOS);
    EXPECT_EQ(T.getEnvironment(), Triple::UnknownEnvironment);
    EXPECT_EQ(T.getObjectFormat(), Triple::DXContainer);
    EXPECT_EQ(T.str(), "dxilv1.0-unknown-unknown");
  }

  {
    Triple T(Triple::x86_64, Triple::NoSubArch, Triple::UnknownVendor,
             Triple::UnknownOS, Triple::MSVC);
    EXPECT_EQ(T.getArch(), Triple::x86_64);
    EXPECT_EQ(T.getVendor(), Triple::UnknownVendor);
    EXPECT_EQ(T.getOS(), Triple::UnknownOS);
    EXPECT_EQ(T.getEnvironment(), Triple::MSVC);
    EXPECT_EQ(T.getObjectFormat(), Triple::ELF);
    EXPECT_EQ(T.str(), "x86_64-unknown-unknown-msvc");
  }

  {
    Triple T(Triple::x86, Triple::NoSubArch, Triple::UnknownVendor,
             Triple::Win32);
    EXPECT_EQ(T.getArch(), Triple::x86);
    EXPECT_EQ(T.getVendor(), Triple::UnknownVendor);
    EXPECT_EQ(T.getOS(), Triple::Win32);
    EXPECT_EQ(T.getEnvironment(), Triple::UnknownEnvironment);
    EXPECT_EQ(T.getObjectFormat(), Triple::COFF);
    EXPECT_EQ(T.str(), "i386-unknown-windows");
  }

  {
    Triple T(Triple::x86, Triple::NoSubArch, Triple::PC, Triple::Win32,
             Triple::MSVC);
    EXPECT_EQ(T.getArch(), Triple::x86);
    EXPECT_EQ(T.getVendor(), Triple::PC);
    EXPECT_EQ(T.getOS(), Triple::Win32);
    EXPECT_EQ(T.getEnvironment(), Triple::MSVC);
    EXPECT_EQ(T.getObjectFormat(), Triple::COFF);
    EXPECT_EQ(T.str(), "i386-pc-windows-msvc");
  }
}

static std::string Join(StringRef A, StringRef B, StringRef C) {
  std::string Str = std::string(A);
  Str += '-';
  Str += B;
  Str += '-';
  Str += C;
  return Str;
}

static std::string Join(StringRef A, StringRef B, StringRef C, StringRef D) {
  std::string Str = std::string(A);
  Str += '-';
  Str += B;
  Str += '-';
  Str += C;
  Str += '-';
  Str += D;
  return Str;
}

TEST(TripleTest, DefaultFloatABI) {
  EXPECT_EQ(FloatABI::Hard,
            Triple("arm-none-none-eabihf").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("arm-none-linux-gnueabihf").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("arm-none-linux-gnueabihft64").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("arm-none-linux-musleabihf").getDefaultFloatABI());

  // Non-hard EABI environments are soft, regardless of OS.
  EXPECT_EQ(FloatABI::Soft, Triple("arm-none-none-eabi").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("arm-none-linux-gnueabi").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("arm-none-linux-musleabi").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("arm-none-linux-android").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft, Triple("armv7-apple-ios").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft, Triple("armv7-apple-macosx").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("armv7-unknown-fuchsia").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft, Triple("arm-unknown-openbsd").getDefaultFloatABI());

  // MachO M-profile v7em is hard.
  EXPECT_EQ(FloatABI::Hard,
            Triple("thumbv7em-apple-darwin").getDefaultFloatABI());

  // Windows is hard.
  EXPECT_EQ(FloatABI::Hard,
            Triple("thumbv7-unknown-windows-msvc").getDefaultFloatABI());

  // The AAPCS16 (watchOS) ABI is hard.
  EXPECT_EQ(FloatABI::Hard,
            Triple("thumbv7k-apple-watchos").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard, Triple("thumbv7k-apple-ios").getDefaultFloatABI());

  // The Thumb arch goes through the same ARM logic.
  EXPECT_EQ(FloatABI::Hard,
            Triple("thumbv7-none-linux-gnueabihf").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("thumbv7-none-linux-gnueabi").getDefaultFloatABI());

  // PowerPC, SystemZ and SPARC default to hard float.
  EXPECT_EQ(FloatABI::Hard,
            Triple("powerpc64le-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("s390x-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("sparc-unknown-linux-gnu").getDefaultFloatABI());

  // MIPS defaults to hard float, except on FreeBSD which uses soft float.
  EXPECT_EQ(FloatABI::Hard,
            Triple("mips-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("mips-unknown-freebsd").getDefaultFloatABI());

  // Defaults to soft float.
  EXPECT_EQ(FloatABI::Soft, Triple("avr-unknown-unknown").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("csky-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Soft,
            Triple("msp430-unknown-unknown").getDefaultFloatABI());

  // Targets without a special case default to hard float.
  EXPECT_EQ(FloatABI::Hard,
            Triple("x86_64-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("aarch64-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard,
            Triple("riscv64-unknown-linux-gnu").getDefaultFloatABI());
  EXPECT_EQ(FloatABI::Hard, Triple("amdgpu-amd-amdhsa").getDefaultFloatABI());
}

TEST(TripleTest, DefaultLongDoubleFormat) {
  // PowerPC defaults to IBM double-double, independent of the environment.
  EXPECT_EQ(
      LongDoubleFormat::PPCDoubleDouble,
      Triple("powerpc64le-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc64le-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc64-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpcle-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpcle-unknown-linux").getDefaultLongDoubleFormat());
  // ... except on AIX, FreeBSD, OpenBSD, SPE, and Musl, which use IEEE double.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("powerpc-ibm-aix").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("powerpc64-ibm-aix").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("powerpc64-unknown-freebsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("powerpc64-unknown-openbsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEdouble,
      Triple("powerpcspe-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEdouble,
      Triple("powerpc64-unknown-linux-musl").getDefaultLongDoubleFormat());
  // NetBSD only switches to IEEE double on 32-bit PowerPC.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("powerpc-unknown-netbsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::PPCDoubleDouble,
            Triple("powerpc64-unknown-netbsd").getDefaultLongDoubleFormat());

  // X86 defaults to x87 80-bit extended precision, independent of environment.
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("x86_64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("x86_64-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("i686-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("i686-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("x86_64-apple-macosx").getDefaultLongDoubleFormat());
  // MinGW and Cygwin keep x87 extended precision.
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("x86_64-pc-windows-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::X87DoubleExtended,
            Triple("x86_64-pc-cygwin").getDefaultLongDoubleFormat());
  // Windows-MSVC and UEFI use IEEE double.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("x86_64-pc-windows-msvc").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("i686-pc-windows-msvc").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("x86_64-unknown-uefi").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("i686-unknown-uefi").getDefaultLongDoubleFormat());
  // Android and OHOS use IEEE double on 32-bit and IEEE quad on 64-bit.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("i686-unknown-linux-android").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("x86_64-unknown-linux-android").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("i686-unknown-linux-ohos").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("x86_64-unknown-linux-ohos").getDefaultLongDoubleFormat());

  // AArch64 defaults to IEEE quad, for all AArch64 arch variants, independent
  // of the environment.
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("aarch64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("aarch64-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("aarch64_be-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("aarch64_32-unknown-linux-gnu").getDefaultLongDoubleFormat());
  // ... except on Windows, UEFI and Darwin, which use IEEE double.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("aarch64-pc-windows-msvc").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("aarch64-unknown-uefi").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("arm64-apple-macosx").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("aarch64-unknown-linux-android").getDefaultLongDoubleFormat());

  // ARM/Thumb use IEEE double.
  EXPECT_EQ(
      LongDoubleFormat::IEEEdouble,
      Triple("armv7-unknown-linux-gnueabihf").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEdouble,
      Triple("thumbv7-unknown-linux-gnueabi").getDefaultLongDoubleFormat());

  // SPARC V8 uses IEEE double for bare-metal, NetBSD, and RTEMS targets. Linux,
  // Solaris, and other targets use IEEE quad. SPARC V9 always uses IEEE quad.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("sparc-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("sparc-unknown-netbsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("sparc-unknown-rtems").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("sparc-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("sparcel-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("sparc-unknown-solaris").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("sparcv9-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("sparcv9-unknown-netbsd").getDefaultLongDoubleFormat());

  // Targets that use IEEE quad, independent of the environment.
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("s390x-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("s390x-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("riscv32-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("riscv64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("riscv32be-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("riscv64be-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("loongarch32-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(
      LongDoubleFormat::IEEEquad,
      Triple("loongarch64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("ve-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("wasm32-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("wasm64-unknown-unknown").getDefaultLongDoubleFormat());

  // 64-bit MIPS uses IEEE quad, except on FreeBSD; 32-bit MIPS uses IEEE
  // double. Both are independent of the environment.
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("mips64-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("mips64-unknown-linux").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEquad,
            Triple("mips64el-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("mips64-unknown-freebsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("mips64el-unknown-freebsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("mipsisa64r6-unknown-freebsd").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("mips-unknown-linux-gnu").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("mips-unknown-linux").getDefaultLongDoubleFormat());

  // AVR and 32-bit OpenASIP use IEEE single; the 64-bit tcele64 uses double.
  EXPECT_EQ(LongDoubleFormat::IEEEsingle,
            Triple("avr-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEsingle,
            Triple("tce-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEsingle,
            Triple("tcele-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("tcele64-unknown-unknown").getDefaultLongDoubleFormat());

  // Targets without a special case fall back to IEEE double.
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("msp430-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("amdgpu-unknown-unknown").getDefaultLongDoubleFormat());
  EXPECT_EQ(LongDoubleFormat::IEEEdouble,
            Triple("nvptx64-unknown-unknown").getDefaultLongDoubleFormat());
}

TEST(TripleTest, GetDefaultDebuggerTuning) {
  EXPECT_EQ(DebuggerKind::LLDB,
            Triple("x86_64-apple-darwin").getDefaultDebuggerTuning());
  EXPECT_EQ(DebuggerKind::LLDB,
            Triple("arm64-apple-ios").getDefaultDebuggerTuning());

  EXPECT_EQ(DebuggerKind::SCE,
            Triple("x86_64-scei-ps4").getDefaultDebuggerTuning());
  EXPECT_EQ(DebuggerKind::SCE,
            Triple("x86_64-sie-ps5").getDefaultDebuggerTuning());

  EXPECT_EQ(DebuggerKind::DBX,
            Triple("powerpc64-ibm-aix-xcoff").getDefaultDebuggerTuning());

  EXPECT_EQ(DebuggerKind::Default,
            Triple("s390x-ibm-zos").getDefaultDebuggerTuning());

  EXPECT_EQ(DebuggerKind::GDB,
            Triple("x86_64-pc-linux-gnu").getDefaultDebuggerTuning());
  EXPECT_EQ(DebuggerKind::GDB,
            Triple("x86_64-pc-windows-msvc").getDefaultDebuggerTuning());

  EXPECT_EQ(DebuggerKind::GDB,
            Triple("amdgpu9.00-amd-amdhsa").getDefaultDebuggerTuning());
  EXPECT_EQ(DebuggerKind::GDB, Triple().getDefaultDebuggerTuning());
}

TEST(TripleTest, Normalization) {

  EXPECT_EQ("unknown", Triple::normalize(""));
  EXPECT_EQ("unknown-unknown", Triple::normalize("-"));
  EXPECT_EQ("unknown-unknown-unknown", Triple::normalize("--"));
  EXPECT_EQ("unknown-unknown-unknown-unknown", Triple::normalize("---"));
  EXPECT_EQ("unknown-unknown-unknown-unknown-unknown",
            Triple::normalize("----"));

  EXPECT_EQ("a", Triple::normalize("a"));
  EXPECT_EQ("a-b", Triple::normalize("a-b"));
  EXPECT_EQ("a-b-c", Triple::normalize("a-b-c"));
  EXPECT_EQ("a-b-c-d", Triple::normalize("a-b-c-d"));

  EXPECT_EQ("i386-b-c", Triple::normalize("i386-b-c"));
  EXPECT_EQ("i386-a-c", Triple::normalize("a-i386-c"));
  EXPECT_EQ("i386-a-b", Triple::normalize("a-b-i386"));
  EXPECT_EQ("i386-a-b-c", Triple::normalize("a-b-c-i386"));

  EXPECT_EQ("a-pc-c", Triple::normalize("a-pc-c"));
  EXPECT_EQ("unknown-pc-b-c", Triple::normalize("pc-b-c"));
  EXPECT_EQ("a-pc-b", Triple::normalize("a-b-pc"));
  EXPECT_EQ("a-pc-b-c", Triple::normalize("a-b-c-pc"));

  EXPECT_EQ("a-b-linux", Triple::normalize("a-b-linux"));
  EXPECT_EQ("unknown-unknown-linux-b-c", Triple::normalize("linux-b-c"));
  EXPECT_EQ("a-unknown-linux-c", Triple::normalize("a-linux-c"));

  EXPECT_EQ("i386-pc-a", Triple::normalize("a-pc-i386"));
  EXPECT_EQ("i386-pc-unknown", Triple::normalize("-pc-i386"));
  EXPECT_EQ("unknown-pc-linux-c", Triple::normalize("linux-pc-c"));
  EXPECT_EQ("unknown-pc-linux", Triple::normalize("linux-pc-"));

  EXPECT_EQ("i386", Triple::normalize("i386"));
  EXPECT_EQ("unknown-pc", Triple::normalize("pc"));
  EXPECT_EQ("unknown-unknown-linux", Triple::normalize("linux"));

  EXPECT_EQ("x86_64-unknown-linux-gnu", Triple::normalize("x86_64-gnu-linux"));

  EXPECT_EQ("a-unknown-unknown",
            Triple::normalize("a", Triple::CanonicalForm::THREE_IDENT));
  EXPECT_EQ("a-b-unknown",
            Triple::normalize("a-b", Triple::CanonicalForm::THREE_IDENT));
  EXPECT_EQ("a-b-c",
            Triple::normalize("a-b-c", Triple::CanonicalForm::THREE_IDENT));
  EXPECT_EQ("a-b-c",
            Triple::normalize("a-b-c-d", Triple::CanonicalForm::THREE_IDENT));
  EXPECT_EQ("a-b-c",
            Triple::normalize("a-b-c-d-e", Triple::CanonicalForm::THREE_IDENT));

  EXPECT_EQ("a-unknown-unknown-unknown",
            Triple::normalize("a", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-b-unknown-unknown",
            Triple::normalize("a-b", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-b-c-unknown",
            Triple::normalize("a-b-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-b-c-d",
            Triple::normalize("a-b-c-d", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-b-c-d",
            Triple::normalize("a-b-c-d-e", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("a-unknown-unknown-unknown-unknown",
            Triple::normalize("a", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-b-unknown-unknown-unknown",
            Triple::normalize("a-b", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-b-c-unknown-unknown",
            Triple::normalize("a-b-c", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-b-c-d-unknown",
            Triple::normalize("a-b-c-d", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-b-c-d-e",
            Triple::normalize("a-b-c-d-e", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("i386-b-c-unknown",
            Triple::normalize("i386-b-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("i386-b-c-unknown-unknown",
            Triple::normalize("i386-b-c", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("i386-a-c-unknown",
            Triple::normalize("a-i386-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("i386-a-c-unknown-unknown",
            Triple::normalize("a-i386-c", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("i386-a-b-unknown",
            Triple::normalize("a-b-i386", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("i386-a-b-c",
            Triple::normalize("a-b-c-i386", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("a-pc-c-unknown",
            Triple::normalize("a-pc-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("unknown-pc-b-c",
            Triple::normalize("pc-b-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-pc-b-unknown",
            Triple::normalize("a-b-pc", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-pc-b-c",
            Triple::normalize("a-b-c-pc", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("a-b-linux-unknown",
            Triple::normalize("a-b-linux", Triple::CanonicalForm::FOUR_IDENT));
  // We lose `-c` here as expected.
  EXPECT_EQ("unknown-unknown-linux-b",
            Triple::normalize("linux-b-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("a-unknown-linux-c",
            Triple::normalize("a-linux-c", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("i386-pc-a-unknown",
            Triple::normalize("a-pc-i386", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("i386-pc-unknown-unknown",
            Triple::normalize("-pc-i386", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("unknown-pc-linux-c",
            Triple::normalize("linux-pc-c", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("unknown-pc-linux-unknown",
            Triple::normalize("linux-pc-", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("i386-unknown-unknown-unknown",
            Triple::normalize("i386", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("unknown-pc-unknown-unknown",
            Triple::normalize("pc", Triple::CanonicalForm::FOUR_IDENT));
  EXPECT_EQ("unknown-unknown-linux-unknown",
            Triple::normalize("linux", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ(
      "x86_64-unknown-linux-gnu",
      Triple::normalize("x86_64-gnu-linux", Triple::CanonicalForm::FOUR_IDENT));

  EXPECT_EQ("i386-a-b-unknown-unknown",
            Triple::normalize("a-b-i386", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("i386-a-b-c-unknown",
            Triple::normalize("a-b-c-i386", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("a-pc-c-unknown-unknown",
            Triple::normalize("a-pc-c", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-pc-b-c-unknown",
            Triple::normalize("pc-b-c", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-pc-b-unknown-unknown",
            Triple::normalize("a-b-pc", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-pc-b-c-unknown",
            Triple::normalize("a-b-c-pc", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("a-b-linux-unknown-unknown",
            Triple::normalize("a-b-linux", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-unknown-linux-b-c",
            Triple::normalize("linux-b-c", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("a-unknown-linux-c-unknown",
            Triple::normalize("a-linux-c", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("i386-pc-a-unknown-unknown",
            Triple::normalize("a-pc-i386", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("i386-pc-unknown-unknown-unknown",
            Triple::normalize("-pc-i386", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-pc-linux-c-unknown",
            Triple::normalize("linux-pc-c", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-pc-linux-unknown-unknown",
            Triple::normalize("linux-pc-", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ("i386-unknown-unknown-unknown-unknown",
            Triple::normalize("i386", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-pc-unknown-unknown-unknown",
            Triple::normalize("pc", Triple::CanonicalForm::FIVE_IDENT));
  EXPECT_EQ("unknown-unknown-linux-unknown-unknown",
            Triple::normalize("linux", Triple::CanonicalForm::FIVE_IDENT));

  EXPECT_EQ(
      "x86_64-unknown-linux-gnu-unknown",
      Triple::normalize("x86_64-gnu-linux", Triple::CanonicalForm::FIVE_IDENT));

  // Check that normalizing a permutated set of valid components returns a
  // triple with the unpermuted components.
  //
  // We don't check every possible combination. For the set of architectures A,
  // vendors V, operating systems O, and environments E, that would require |A|
  // * |V| * |O| * |E| * 4! tests. Instead we check every option for any given
  // slot and make sure it gets normalized to the correct position from every
  // permutation. This should cover the core logic while being a tractable
  // number of tests at (|A| + |V| + |O| + |E|) * 4!.
  auto FirstArchType = Triple::ArchType(Triple::UnknownArch + 1);
  auto FirstVendorType = Triple::VendorType(Triple::UnknownVendor + 1);
  auto FirstOSType = Triple::OSType(Triple::UnknownOS + 1);
  auto FirstEnvType = Triple::EnvironmentType(Triple::UnknownEnvironment + 1);
  StringRef InitialC[] = {Triple::getArchTypeName(FirstArchType),
                          Triple::getVendorTypeName(FirstVendorType),
                          Triple::getOSTypeName(FirstOSType),
                          Triple::getEnvironmentTypeName(FirstEnvType)};
  for (int Arch = FirstArchType; Arch <= Triple::LastArchType; ++Arch) {
    StringRef C[] = {InitialC[0], InitialC[1], InitialC[2], InitialC[3]};
    C[0] = Triple::getArchTypeName(Triple::ArchType(Arch));
    std::string E = Join(C[0], C[1], C[2]);
    int I[] = {0, 1, 2};
    do {
      EXPECT_EQ(E, Triple::normalize(Join(C[I[0]], C[I[1]], C[I[2]])));
    } while (std::next_permutation(std::begin(I), std::end(I)));
    std::string F = Join(C[0], C[1], C[2], C[3]);
    int J[] = {0, 1, 2, 3};
    do {
      EXPECT_EQ(F, Triple::normalize(Join(C[J[0]], C[J[1]], C[J[2]], C[J[3]])));
    } while (std::next_permutation(std::begin(J), std::end(J)));
  }
  for (int Vendor = FirstVendorType; Vendor <= Triple::LastVendorType;
       ++Vendor) {
    StringRef C[] = {InitialC[0], InitialC[1], InitialC[2], InitialC[3]};
    C[1] = Triple::getVendorTypeName(Triple::VendorType(Vendor));
    std::string E = Join(C[0], C[1], C[2]);
    int I[] = {0, 1, 2};
    do {
      EXPECT_EQ(E, Triple::normalize(Join(C[I[0]], C[I[1]], C[I[2]])));
    } while (std::next_permutation(std::begin(I), std::end(I)));
    std::string F = Join(C[0], C[1], C[2], C[3]);
    int J[] = {0, 1, 2, 3};
    do {
      EXPECT_EQ(F, Triple::normalize(Join(C[J[0]], C[J[1]], C[J[2]], C[J[3]])));
    } while (std::next_permutation(std::begin(J), std::end(J)));
  }
  for (int OS = FirstOSType; OS <= Triple::LastOSType; ++OS) {
    if (OS == Triple::Win32)
      continue;
    StringRef C[] = {InitialC[0], InitialC[1], InitialC[2], InitialC[3]};
    C[2] = Triple::getOSTypeName(Triple::OSType(OS));
    std::string E = Join(C[0], C[1], C[2]);
    int I[] = {0, 1, 2};
    do {
      EXPECT_EQ(E, Triple::normalize(Join(C[I[0]], C[I[1]], C[I[2]])));
    } while (std::next_permutation(std::begin(I), std::end(I)));
    std::string F = Join(C[0], C[1], C[2], C[3]);
    int J[] = {0, 1, 2, 3};
    do {
      EXPECT_EQ(F, Triple::normalize(Join(C[J[0]], C[J[1]], C[J[2]], C[J[3]])));
    } while (std::next_permutation(std::begin(J), std::end(J)));
  }
  for (int Env = FirstEnvType; Env <= Triple::LastEnvironmentType; ++Env) {
    StringRef C[] = {InitialC[0], InitialC[1], InitialC[2], InitialC[3]};
    C[3] = Triple::getEnvironmentTypeName(Triple::EnvironmentType(Env));
    std::string F = Join(C[0], C[1], C[2], C[3]);
    int J[] = {0, 1, 2, 3};
    do {
      EXPECT_EQ(F, Triple::normalize(Join(C[J[0]], C[J[1]], C[J[2]], C[J[3]])));
    } while (std::next_permutation(std::begin(J), std::end(J)));
  }

  // Various real-world funky triples.  The value returned by GCC's config.sub
  // is given in the comment.
  EXPECT_EQ("i386-unknown-windows-gnu",
            Triple::normalize("i386-mingw32")); // i386-pc-mingw32
  EXPECT_EQ("x86_64-unknown-linux-gnu",
            Triple::normalize("x86_64-linux-gnu")); // x86_64-pc-linux-gnu
  EXPECT_EQ("i486-unknown-linux-gnu",
            Triple::normalize("i486-linux-gnu")); // i486-pc-linux-gnu
  EXPECT_EQ("i386-redhat-linux",
            Triple::normalize("i386-redhat-linux")); // i386-redhat-linux-gnu
  EXPECT_EQ("i686-unknown-linux",
            Triple::normalize("i686-linux")); // i686-pc-linux-gnu
  EXPECT_EQ("arm-unknown-none-eabi",
            Triple::normalize("arm-none-eabi")); // arm-none-eabi
  EXPECT_EQ("ve-unknown-linux",
            Triple::normalize("ve-linux")); // ve-linux
  EXPECT_EQ("wasm32-unknown-wasi",
            Triple::normalize("wasm32-wasi")); // wasm32-unknown-wasi
  EXPECT_EQ("wasm64-unknown-wasi",
            Triple::normalize("wasm64-wasi")); // wasm64-unknown-wasi

  // Firmware should only be allowed for the Apple vendor
  EXPECT_DEATH(Triple::normalize("arm-none-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-unknown-firmware"), "");
  EXPECT_EQ("arm-apple-firmware", Triple::normalize("arm-apple-firmware"));
  EXPECT_DEATH(Triple::normalize("arm-pc-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-scei-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-sie-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-fsl-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-ibm-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-img-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-mti-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-nvidia-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-csr-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-amd-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-mesa-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-suse-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-oe-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-intel-firmware"), "");
  EXPECT_DEATH(Triple::normalize("arm-meta-firmware"), "");
}

TEST(TripleTest, MutateName) {
  Triple T;
  EXPECT_EQ(Triple::UnknownArch, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::UnknownOS, T.getOS());
  EXPECT_EQ(Triple::UnknownEnvironment, T.getEnvironment());

  T.setArchName("i386");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ("i386--", T.getTriple());

  T.setVendorName("pc");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ("i386-pc-", T.getTriple());

  T.setOSName("linux");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ("i386-pc-linux", T.getTriple());

  T.setEnvironmentName("gnu");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Linux, T.getOS());
  EXPECT_EQ("i386-pc-linux-gnu", T.getTriple());

  T.setOSName("freebsd");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::FreeBSD, T.getOS());
  EXPECT_EQ("i386-pc-freebsd-gnu", T.getTriple());

  T.setOSAndEnvironmentName("darwin");
  EXPECT_EQ(Triple::x86, T.getArch());
  EXPECT_EQ(Triple::PC, T.getVendor());
  EXPECT_EQ(Triple::Darwin, T.getOS());
  EXPECT_EQ("i386-pc-darwin", T.getTriple());
}

TEST(TripleTest, BitWidthChecks) {
  Triple T;
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 0U);

  T.setArch(Triple::arm);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::hexagon);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::mips);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::mips64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::msp430);
  EXPECT_TRUE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 16U);

  T.setArch(Triple::ppc);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::ppc64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::x86);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::x86_64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::amdil);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::amdil64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::amdgpu);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::amdgpu);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::hsail);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::hsail64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::spir);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 32U);

  T.setArch(Triple::spir64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(T.getArchPointerBitWidth(), 64U);

  T.setArch(Triple::spirv);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_TRUE(T.isSPIRV());

  T.setArch(Triple::spirv32);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_TRUE(T.isSPIRV());

  T.setArch(Triple::spirv64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_TRUE(T.isSPIRV());

  T.setArch(Triple::sparc);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::sparcel);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::sparcv9);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());

  T.setArch(Triple::wasm32);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::wasm64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());

  T.setArch(Triple::avr);
  EXPECT_TRUE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::lanai);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::riscv32);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_TRUE(T.isRISCV());

  T.setArch(Triple::riscv64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_TRUE(T.isRISCV());

  T.setArch(Triple::csky);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_TRUE(T.isCSKY());

  T.setArch(Triple::loongarch32);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_TRUE(T.isLoongArch());
  EXPECT_TRUE(T.isLoongArch32());

  T.setArch(Triple::loongarch64);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_TRUE(T.isLoongArch());
  EXPECT_TRUE(T.isLoongArch64());

  T.setArch(Triple::dxil);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  EXPECT_TRUE(T.isDXIL());

  T.setArch(Triple::xtensa);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());

  T.setArch(Triple::nanomips);
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
}

TEST(TripleTest, PISAIsGPU) {
  Triple T("pisa");
  EXPECT_TRUE(T.isPISA());
  EXPECT_TRUE(T.isGPU());
}

TEST(TripleTest, BitWidthArchVariants) {
  Triple T;
  EXPECT_EQ(Triple::UnknownArch, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::UnknownArch);
  EXPECT_EQ(Triple::UnknownArch, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::mips);
  EXPECT_EQ(Triple::mips, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mips, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mipsel);
  EXPECT_EQ(Triple::mipsel, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mipsel, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mipsel, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::ppc);
  EXPECT_EQ(Triple::ppc, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::ppc64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::nvptx);
  EXPECT_EQ(Triple::nvptx, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::nvptx64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::sparc);
  EXPECT_EQ(Triple::sparc, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::sparcv9, T.get64BitArchVariant().getArch());

  T.setArch(Triple::x86);
  EXPECT_EQ(Triple::x86, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::x86_64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::mips64);
  EXPECT_EQ(Triple::mips, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mips64, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mips64el);
  EXPECT_EQ(Triple::mipsel, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::mips64el, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mipsel, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get32BitArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.get64BitArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.get64BitArchVariant().getSubArch());

  T.setArch(Triple::ppc64);
  EXPECT_EQ(Triple::ppc, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::ppc64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::nvptx64);
  EXPECT_EQ(Triple::nvptx, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::nvptx64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::sparcv9);
  EXPECT_EQ(Triple::sparc, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::sparcv9, T.get64BitArchVariant().getArch());

  T.setArch(Triple::x86_64);
  EXPECT_EQ(Triple::x86, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::x86_64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::amdil);
  EXPECT_EQ(Triple::amdil, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::amdil64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::amdil64);
  EXPECT_EQ(Triple::amdil, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::amdil64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::hsail);
  EXPECT_EQ(Triple::hsail, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::hsail64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::hsail64);
  EXPECT_EQ(Triple::hsail, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::hsail64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::spir);
  EXPECT_EQ(Triple::spir, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::spir64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::spir64);
  EXPECT_EQ(Triple::spir, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::spir64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::spirv);
  EXPECT_EQ(Triple::spirv32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::spirv64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::spirv32);
  EXPECT_EQ(Triple::spirv32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::spirv64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::spirv64);
  EXPECT_EQ(Triple::spirv32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::spirv64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::wasm32);
  EXPECT_EQ(Triple::wasm32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::wasm64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::wasm64);
  EXPECT_EQ(Triple::wasm32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::wasm64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::riscv32);
  EXPECT_EQ(Triple::riscv32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::riscv64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::riscv64);
  EXPECT_EQ(Triple::riscv32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::riscv64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::csky);
  EXPECT_EQ(Triple::csky, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::loongarch32);
  EXPECT_EQ(Triple::loongarch32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::loongarch64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::loongarch64);
  EXPECT_EQ(Triple::loongarch32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::loongarch64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::thumbeb);
  EXPECT_EQ(Triple::thumbeb, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64_be, T.get64BitArchVariant().getArch());

  T.setArch(Triple::thumb);
  EXPECT_EQ(Triple::thumb, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::aarch64);
  EXPECT_EQ(Triple::arm, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::aarch64_be);
  EXPECT_EQ(Triple::armeb, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64_be, T.get64BitArchVariant().getArch());

  T.setArch(Triple::renderscript32);
  EXPECT_EQ(Triple::renderscript32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::renderscript64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::renderscript64);
  EXPECT_EQ(Triple::renderscript32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::renderscript64, T.get64BitArchVariant().getArch());

  T.setArch(Triple::armeb);
  EXPECT_EQ(Triple::armeb, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64_be, T.get64BitArchVariant().getArch());

  T.setArch(Triple::arm);
  EXPECT_EQ(Triple::arm, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64, T.get64BitArchVariant().getArch());

  T = Triple("s390x-ibm-zos");
  EXPECT_EQ(Triple::systemz32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::systemz, T.get64BitArchVariant().getArch());

  T = Triple("s390x-ibm-linux");
  EXPECT_EQ(Triple::UnknownArch, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::systemz, T.get64BitArchVariant().getArch());

  T = Triple("s390-ibm-zos");
  EXPECT_EQ(Triple::systemz32, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::systemz, T.get64BitArchVariant().getArch());

  T.setArch(Triple::xcore);
  EXPECT_EQ(Triple::xcore, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::dxil);
  EXPECT_EQ(Triple::dxil, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::xtensa);
  EXPECT_EQ(Triple::xtensa, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());

  T.setArch(Triple::nanomips);
  EXPECT_EQ(Triple::nanomips, T.get32BitArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.get64BitArchVariant().getArch());
}

TEST(TripleTest, EndianArchVariants) {
  Triple T;
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::UnknownArch);
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::aarch64_be);
  EXPECT_EQ(Triple::aarch64_be, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::aarch64);
  EXPECT_EQ(Triple::aarch64_be, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::aarch64, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::armeb);
  EXPECT_EQ(Triple::armeb, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::arm);
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::arm, T.getLittleEndianArchVariant().getArch());
  T = Triple("arm");
  EXPECT_TRUE(T.isLittleEndian());
  T = Triple("thumb");
  EXPECT_TRUE(T.isLittleEndian());
  T = Triple("armeb");
  EXPECT_FALSE(T.isLittleEndian());
  T = Triple("thumbeb");
  EXPECT_FALSE(T.isLittleEndian());

  T.setArch(Triple::bpfeb);
  EXPECT_EQ(Triple::bpfeb, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::bpfel, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::bpfel);
  EXPECT_EQ(Triple::bpfeb, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::bpfel, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::mips64);
  EXPECT_EQ(Triple::mips64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mips64, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6,
            T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mips64el);
  EXPECT_EQ(Triple::mips64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mips64el, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mips64el, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6,
            T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mips);
  EXPECT_EQ(Triple::mips, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mipsel, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mips, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mipsel, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6,
            T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mipsel);
  EXPECT_EQ(Triple::mips, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mipsel, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::NoSubArch, T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::mipsel, Triple::MipsSubArch_r6);
  EXPECT_EQ(Triple::mips, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6, T.getBigEndianArchVariant().getSubArch());
  EXPECT_EQ(Triple::mipsel, T.getLittleEndianArchVariant().getArch());
  EXPECT_EQ(Triple::MipsSubArch_r6,
            T.getLittleEndianArchVariant().getSubArch());

  T.setArch(Triple::nanomips);
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::nanomips, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::ppc);
  EXPECT_EQ(Triple::ppc, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::ppcle, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::ppc64);
  EXPECT_EQ(Triple::ppc64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::ppc64le, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::ppc64le);
  EXPECT_EQ(Triple::ppc64, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::ppc64le, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::sparc);
  EXPECT_EQ(Triple::sparc, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::sparcel, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::sparcel);
  EXPECT_EQ(Triple::sparc, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::sparcel, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::thumb);
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::thumb, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::thumbeb);
  EXPECT_EQ(Triple::thumbeb, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::lanai);
  EXPECT_EQ(Triple::lanai, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::UnknownArch, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::tcele);
  EXPECT_EQ(Triple::tce, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::tcele, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::tce);
  EXPECT_EQ(Triple::tce, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::tcele, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::csky);
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::csky, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::loongarch32);
  EXPECT_TRUE(T.isLittleEndian());
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::loongarch32, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::loongarch64);
  EXPECT_TRUE(T.isLittleEndian());
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::loongarch64, T.getLittleEndianArchVariant().getArch());

  T.setArch(Triple::dxil);
  EXPECT_TRUE(T.isLittleEndian());
  EXPECT_EQ(Triple::UnknownArch, T.getBigEndianArchVariant().getArch());
  EXPECT_EQ(Triple::dxil, T.getLittleEndianArchVariant().getArch());
}

TEST(TripleTest, XROS) {
  Triple T;
  VersionTuple Version;

  T = Triple("arm64-apple-xros");
  EXPECT_TRUE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isSimulatorEnvironment());
  EXPECT_EQ(T.getOSName(), "xros");
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(0), Version);

  T = Triple("arm64-apple-visionos1.2");
  EXPECT_TRUE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isSimulatorEnvironment());
  EXPECT_EQ(T.getOSName(), "visionos1.2");
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(1, 2), Version);

  T = Triple("arm64-apple-xros1-simulator");
  EXPECT_TRUE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isSimulatorEnvironment());
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(1), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(17), Version);
}

TEST(TripleTest, BridgeOS) {
  Triple T;
  VersionTuple Version;

  T = Triple("arm64-apple-bridgeos");
  EXPECT_TRUE(T.isBridgeOS());
  EXPECT_FALSE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isSimulatorEnvironment());
  EXPECT_EQ(T.getOSName(), "bridgeos");
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(0), Version);

  T = Triple("arm64-apple-bridgeos1.0");
  EXPECT_TRUE(T.isBridgeOS());
  EXPECT_FALSE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isSimulatorEnvironment());
  EXPECT_EQ(T.getOSName(), "bridgeos1.0");
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(1), Version);

  T = Triple("arm64-apple-bridgeos9.0");
  EXPECT_TRUE(T.isBridgeOS());
  EXPECT_FALSE(T.isXROS());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isSimulatorEnvironment());
  EXPECT_EQ(T.getOSName(), "bridgeos9.0");
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(9), Version);
}

TEST(TripleTest, getOSVersion) {
  Triple T;
  VersionTuple Version;

  T = Triple("i386-apple-darwin9");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 5), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(5), Version);

  T = Triple("x86_64-apple-darwin9");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 5), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(5), Version);

  T = Triple("x86_64-apple-macosx");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 4), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(5), Version);

  T = Triple("x86_64-apple-macosx10.7");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 7), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(5), Version);

  T = Triple("x86_64-apple-macos11.0");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(11, 0), Version);

  T = Triple("arm64-apple-macosx11.5.8");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(11, 5, 8), Version);

  // 10.16 forms a valid triple, even though it's not
  // a version of a macOS.
  T = Triple("x86_64-apple-macos10.16");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 16), Version);

  // 16 forms a valid triple, even though it's not
  // a version of a macOS.
  T = Triple("x86_64-apple-macos16.0");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(16, 0), Version);

  T = Triple("arm64-apple-macosx26.1");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(26, 1), Version);

  // 19.0 forms a valid triple, even though it's not
  // a version of a iOS.
  T = Triple("arm64-apple-ios19.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getiOSVersion();
  EXPECT_EQ(VersionTuple(19, 0), T.getOSVersion());

  T = Triple("arm64-apple-ios27.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(27, 0), T.getiOSVersion());

  T = Triple("arm64-apple-watchos12.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isWatchOS());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(26, 0), T.getiOSVersion());

  T = Triple("arm64-apple-visionos3.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isXROS());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(26, 0), T.getiOSVersion());

  T = Triple("arm64-apple-darwin25");
  EXPECT_TRUE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(26), Version);

  T = Triple("x86_64-apple-darwin26");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(27), Version);

  T = Triple("x86_64-apple-darwin27");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(27), Version);

  T = Triple("x86_64-apple-darwin30");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(30), Version);

  // Check invalid ranges are remapped.
  T = Triple("arm64-apple-visionos6.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isXROS());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(29, 0), T.getiOSVersion());

  T = Triple("arm64-apple-watchos14.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isWatchOS());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(28, 0), T.getiOSVersion());

  T = Triple("arm64-apple-ios21.1");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_FALSE(T.isArch32Bit());
  EXPECT_TRUE(T.isArch64Bit());
  EXPECT_EQ(VersionTuple(28, 1), T.getiOSVersion());

  T = Triple("x86_64-apple-darwin20");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(11), Version);

  // For darwin triples on macOS 11, only compare the major version.
  T = Triple("x86_64-apple-darwin20.2");
  EXPECT_TRUE(T.isMacOSX());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(11), Version);

  T = Triple("armv7-apple-ios");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 4), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(5), Version);

  T = Triple("armv7-apple-ios7.0");
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_TRUE(T.isiOS());
  EXPECT_FALSE(T.isArch16Bit());
  EXPECT_TRUE(T.isArch32Bit());
  EXPECT_FALSE(T.isArch64Bit());
  T.getMacOSXVersion(Version);
  EXPECT_EQ(VersionTuple(10, 4), Version);
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(7, 0), Version);
  EXPECT_FALSE(T.isSimulatorEnvironment());

  T = Triple("x86_64-apple-ios10.3-simulator");
  EXPECT_TRUE(T.isiOS());
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(10, 3), Version);
  EXPECT_TRUE(T.isSimulatorEnvironment());
  EXPECT_FALSE(T.isMacCatalystEnvironment());

  T = Triple("x86_64-apple-ios13.0-macabi");
  EXPECT_TRUE(T.isiOS());
  Version = T.getiOSVersion();
  EXPECT_EQ(VersionTuple(13, 0), Version);
  EXPECT_TRUE(T.getEnvironment() == Triple::MacABI);
  EXPECT_TRUE(T.isMacCatalystEnvironment());
  EXPECT_FALSE(T.isSimulatorEnvironment());

  T = Triple("x86_64-apple-driverkit20.1.0");
  EXPECT_TRUE(T.isDriverKit());
  EXPECT_TRUE(T.isOSDarwin());
  EXPECT_FALSE(T.isMacOSX());
  EXPECT_FALSE(T.isiOS());
  Version = T.getDriverKitVersion();
  EXPECT_EQ(VersionTuple(20, 1), Version);

  T = Triple("x86_64-apple-driverkit20");
  Version = T.getDriverKitVersion();
  EXPECT_EQ(VersionTuple(20, 0), Version);

  // DriverKit version should default to 19.0.
  T = Triple("x86_64-apple-driverkit");
  Version = T.getDriverKitVersion();
  EXPECT_EQ(VersionTuple(19, 0), Version);

  T = Triple("arm64-apple-driverkit27");
  Version = T.getDriverKitVersion();
  EXPECT_EQ(VersionTuple(27), Version);

  T = Triple("dxil-unknown-shadermodel6.6-pixel");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(6, 6), Version);
  EXPECT_EQ(Triple::Pixel, T.getEnvironment());

  T = Triple("dxil-unknown-shadermodel6.0-pixel");
  EXPECT_EQ(Triple::dxil, T.getArch());
  EXPECT_EQ(Triple::UnknownVendor, T.getVendor());
  EXPECT_EQ(Triple::ShaderModel, T.getOS());
  Version = T.getOSVersion();
  EXPECT_EQ(VersionTuple(6, 0), Version);
  EXPECT_EQ(Triple::Pixel, T.getEnvironment());
}

TEST(TripleTest, getEnvironmentVersion) {
  Triple T;
  VersionTuple Version;

  T = Triple("arm-unknown-linux-android16");
  EXPECT_TRUE(T.isAndroid());
  Version = T.getEnvironmentVersion();
  EXPECT_EQ(VersionTuple(16), Version);
  EXPECT_EQ(Triple::Android, T.getEnvironment());

  T = Triple("aarch64-unknown-linux-android21");
  EXPECT_TRUE(T.isAndroid());
  Version = T.getEnvironmentVersion();
  EXPECT_EQ(VersionTuple(21), Version);
  EXPECT_EQ(Triple::Android, T.getEnvironment());
}

TEST(TripleTest, isMacOSVersionLT) {
  Triple T = Triple("x86_64-apple-macos11");
  EXPECT_TRUE(T.isMacOSXVersionLT(11, 1, 0));
  EXPECT_FALSE(T.isMacOSXVersionLT(10, 15, 0));

  T = Triple("x86_64-apple-darwin20");
  EXPECT_TRUE(T.isMacOSXVersionLT(11, 1, 0));
  EXPECT_FALSE(T.isMacOSXVersionLT(11, 0, 0));
  EXPECT_FALSE(T.isMacOSXVersionLT(10, 15, 0));
}

TEST(TripleTest, isMacOSVersionGE) {
  Triple T = Triple("x86_64-apple-macos11");
  EXPECT_FALSE(T.isMacOSXVersionGE(11, 1, 0));
  EXPECT_TRUE(T.isMacOSXVersionGE(10, 15, 0));

  T = Triple("x86_64-apple-darwin20");
  EXPECT_FALSE(T.isMacOSXVersionGE(11, 1, 0));
  EXPECT_TRUE(T.isMacOSXVersionGE(11, 0, 0));
  EXPECT_TRUE(T.isMacOSXVersionGE(10, 15, 0));
}

TEST(TripleTest, CanonicalizeOSVersion) {
  EXPECT_EQ(VersionTuple(10, 15, 4),
            Triple::getCanonicalVersionForOS(Triple::MacOSX,
                                             VersionTuple(10, 15, 4),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(11, 0),
            Triple::getCanonicalVersionForOS(
                Triple::MacOSX, VersionTuple(10, 16), /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(20),
            Triple::getCanonicalVersionForOS(Triple::Darwin, VersionTuple(20),
                                             /*IsInValidRange=*/true));

  // Validate mappings for all expected OS versions remapping to 26.
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::MacOSX, VersionTuple(16),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::IOS, VersionTuple(19),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::TvOS, VersionTuple(19),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::WatchOS, VersionTuple(12),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::XROS, VersionTuple(3),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::Darwin, VersionTuple(26),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::BridgeOS, VersionTuple(26),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(26),
            Triple::getCanonicalVersionForOS(Triple::BridgeOS, VersionTuple(26),
                                             /*IsInValidRange=*/true));
  EXPECT_EQ(VersionTuple(10),
            Triple::getCanonicalVersionForOS(Triple::BridgeOS, VersionTuple(10),
                                             /*IsInValidRange=*/true));

  // Verify invalid ranges can be remapped.
  EXPECT_EQ(VersionTuple(28),
            Triple::getCanonicalVersionForOS(Triple::MacOSX, VersionTuple(18),
                                             /*IsInValidRange=*/false));
  EXPECT_EQ(VersionTuple(28),
            Triple::getCanonicalVersionForOS(Triple::IOS, VersionTuple(21),
                                             /*IsInValidRange=*/false));
  EXPECT_EQ(VersionTuple(28),
            Triple::getCanonicalVersionForOS(Triple::WatchOS, VersionTuple(14),
                                             /*IsInValidRange=*/false));
  EXPECT_EQ(VersionTuple(28),
            Triple::getCanonicalVersionForOS(Triple::TvOS, VersionTuple(21),
                                             /*IsInValidRange=*/false));
}

TEST(TripleTest, CheckValidOSVersion) {
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::MacOSX, VersionTuple(16)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::IOS, VersionTuple(19)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::TvOS, VersionTuple(19)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::TvOS, VersionTuple(18, 2)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::WatchOS, VersionTuple(12)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::XROS, VersionTuple(3)));
  EXPECT_TRUE(Triple::isValidVersionForOS(Triple::Darwin, VersionTuple(26)));
  EXPECT_TRUE(
      Triple::isValidVersionForOS(Triple::BridgeOS, VersionTuple(26, 1, 1)));

  EXPECT_FALSE(
      Triple::isValidVersionForOS(Triple::MacOSX, VersionTuple(16, 1)));
  EXPECT_FALSE(Triple::isValidVersionForOS(Triple::MacOSX, VersionTuple(18)));
  EXPECT_FALSE(Triple::isValidVersionForOS(Triple::IOS, VersionTuple(21)));
  EXPECT_FALSE(Triple::isValidVersionForOS(Triple::WatchOS, VersionTuple(14)));
  EXPECT_FALSE(Triple::isValidVersionForOS(Triple::TvOS, VersionTuple(21)));
}

TEST(TripleTest, FileFormat) {
  EXPECT_EQ(Triple::ELF, Triple("i686-unknown-linux-gnu").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("i686-unknown-freebsd").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("i686-unknown-netbsd").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("i686--win32-elf").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("i686---elf").getObjectFormat());

  EXPECT_EQ(Triple::MachO, Triple("i686-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::MachO, Triple("i686-apple-ios").getObjectFormat());
  EXPECT_EQ(Triple::MachO, Triple("i686---macho").getObjectFormat());
  EXPECT_EQ(Triple::MachO, Triple("powerpc-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::MachO, Triple("riscv32-apple-firmware").getObjectFormat());

  EXPECT_EQ(Triple::COFF, Triple("i686--win32").getObjectFormat());
  // These do not represent any real system. They just document the current
  // default.
  EXPECT_EQ(Triple::ELF, Triple("riscv32--win32").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("riscv64--win32").getObjectFormat());

  EXPECT_EQ(Triple::ELF, Triple("i686-pc-windows-msvc-elf").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("i686-pc-cygwin-elf").getObjectFormat());

  EXPECT_EQ(Triple::ELF, Triple("systemz-ibm-linux").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("systemz-ibm-unknown").getObjectFormat());

  EXPECT_EQ(Triple::GOFF, Triple("s390x-ibm-zos").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("systemz-ibm-zos").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390x-ibm-zos-goff").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390x-unknown-zos-goff").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390x---goff").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390-ibm-zos").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("systemz32-ibm-zos").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390-ibm-zos-goff").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390-unknown-zos-goff").getObjectFormat());
  EXPECT_EQ(Triple::GOFF, Triple("s390---goff").getObjectFormat());
  EXPECT_EQ(Triple::UnknownObjectFormat,
            Triple("s390-unknown-linux").getObjectFormat());

  EXPECT_EQ(Triple::Wasm, Triple("wasm32-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::Wasm, Triple("wasm64-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::Wasm, Triple("wasm32-wasi").getObjectFormat());
  EXPECT_EQ(Triple::Wasm, Triple("wasm64-wasi").getObjectFormat());
  EXPECT_EQ(Triple::Wasm, Triple("wasm32-unknown-wasi").getObjectFormat());
  EXPECT_EQ(Triple::Wasm, Triple("wasm64-unknown-wasi").getObjectFormat());

  EXPECT_EQ(Triple::Wasm,
            Triple("wasm32-unknown-unknown-wasm").getObjectFormat());
  EXPECT_EQ(Triple::Wasm,
            Triple("wasm64-unknown-unknown-wasm").getObjectFormat());
  EXPECT_EQ(Triple::Wasm,
            Triple("wasm32-wasi-wasm").getObjectFormat());
  EXPECT_EQ(Triple::Wasm,
            Triple("wasm64-wasi-wasm").getObjectFormat());
  EXPECT_EQ(Triple::Wasm,
            Triple("wasm32-unknown-wasi-wasm").getObjectFormat());
  EXPECT_EQ(Triple::Wasm,
            Triple("wasm64-unknown-wasi-wasm").getObjectFormat());

  EXPECT_EQ(Triple::XCOFF, Triple("powerpc-ibm-aix").getObjectFormat());
  EXPECT_EQ(Triple::XCOFF, Triple("powerpc64-ibm-aix").getObjectFormat());
  EXPECT_EQ(Triple::XCOFF, Triple("powerpc---xcoff").getObjectFormat());
  EXPECT_EQ(Triple::XCOFF, Triple("powerpc64---xcoff").getObjectFormat());

  EXPECT_EQ(Triple::ELF, Triple("csky-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("csky-unknown-linux").getObjectFormat());

  EXPECT_EQ(Triple::SPIRV, Triple("spirv-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::SPIRV, Triple("spirv32-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::SPIRV, Triple("spirv64-unknown-unknown").getObjectFormat());

  EXPECT_EQ(Triple::ELF, Triple("amdgcn-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("amdgpu-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("amdgpu-amd-amdhsa").getObjectFormat());

  EXPECT_EQ(Triple::ELF,
            Triple("loongarch32-unknown-unknown").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("loongarch64-unknown-linux").getObjectFormat());

  Triple MSVCNormalized(Triple::normalize("i686-pc-windows-msvc-elf"));
  EXPECT_EQ(Triple::ELF, MSVCNormalized.getObjectFormat());

  Triple GNUWindowsNormalized(Triple::normalize("i686-pc-windows-gnu-elf"));
  EXPECT_EQ(Triple::ELF, GNUWindowsNormalized.getObjectFormat());

  Triple CygnusNormalised(Triple::normalize("i686-pc-windows-cygnus-elf"));
  EXPECT_EQ(Triple::ELF, CygnusNormalised.getObjectFormat());

  Triple CygwinNormalized(Triple::normalize("i686-pc-cygwin-elf"));
  EXPECT_EQ(Triple::ELF, CygwinNormalized.getObjectFormat());

  EXPECT_EQ(Triple::DXContainer,
            Triple("dxil-unknown-shadermodel").getObjectFormat());

  Triple T = Triple("");
  T.setObjectFormat(Triple::ELF);
  EXPECT_EQ(Triple::ELF, T.getObjectFormat());
  EXPECT_EQ("elf", Triple::getObjectFormatTypeName(T.getObjectFormat()));

  T.setObjectFormat(Triple::MachO);
  EXPECT_EQ(Triple::MachO, T.getObjectFormat());
  EXPECT_EQ("macho", Triple::getObjectFormatTypeName(T.getObjectFormat()));

  T.setObjectFormat(Triple::XCOFF);
  EXPECT_EQ(Triple::XCOFF, T.getObjectFormat());
  EXPECT_EQ("xcoff", Triple::getObjectFormatTypeName(T.getObjectFormat()));

  T.setObjectFormat(Triple::GOFF);
  EXPECT_EQ(Triple::GOFF, T.getObjectFormat());
  EXPECT_EQ("goff", Triple::getObjectFormatTypeName(T.getObjectFormat()));

  T.setObjectFormat(Triple::SPIRV);
  EXPECT_EQ(Triple::SPIRV, T.getObjectFormat());
  EXPECT_EQ("spirv", Triple::getObjectFormatTypeName(T.getObjectFormat()));

  EXPECT_EQ(Triple::ELF, Triple("amdgcn-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::ELF, Triple("amdgpu-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::SPIRV, Triple("spirv-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::SPIRV, Triple("spirv32-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::SPIRV, Triple("spirv64-apple-macosx").getObjectFormat());
  EXPECT_EQ(Triple::DXContainer, Triple("dxil-apple-macosx").getObjectFormat());
}

TEST(TripleTest, SupportsDebugEntryValues) {
  EXPECT_TRUE(Triple("i686-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("x86_64-apple-macosx").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("arm64-apple-macosx").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("arm64e-apple-ios").supportsDebugEntryValues());
  EXPECT_TRUE(
      Triple("armv7-unknown-linux-gnueabihf").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("armeb-unknown-linux-gnueabi").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("mips-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("mipsel-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("mips64-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("mips64el-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("riscv32-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_TRUE(Triple("riscv64-unknown-linux-gnu").supportsDebugEntryValues());

  EXPECT_FALSE(Triple("arm64_32-apple-watchos").supportsDebugEntryValues());
  EXPECT_FALSE(Triple("thumbv7-apple-ios").supportsDebugEntryValues());
  EXPECT_FALSE(Triple("wasm32-unknown-wasip1").supportsDebugEntryValues());
  EXPECT_FALSE(
      Triple("powerpc64le-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_FALSE(Triple("s390x-unknown-linux-gnu").supportsDebugEntryValues());
  EXPECT_FALSE(Triple("").supportsDebugEntryValues());
}

TEST(TripleTest, SupportsMathErrno) {
  EXPECT_TRUE(Triple("x86_64-unknown-linux-gnu").supportsMathErrno());
  EXPECT_TRUE(Triple("aarch64-unknown-linux-gnu").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-pc-windows-msvc").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-w64-windows-gnu").supportsMathErrno());
  EXPECT_TRUE(Triple("powerpc64-ibm-aix").supportsMathErrno());
  EXPECT_TRUE(Triple("s390x-ibm-zos").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-unknown-netbsd").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-unknown-dragonfly").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-unknown-haiku").supportsMathErrno());
  EXPECT_TRUE(Triple("x86_64-scei-ps4").supportsMathErrno());
  EXPECT_TRUE(Triple("armv7-none-eabi").supportsMathErrno());
  EXPECT_TRUE(Triple("wasm32-unknown-unknown").supportsMathErrno());
  EXPECT_TRUE(Triple("").supportsMathErrno());

  EXPECT_FALSE(Triple("x86_64-apple-macosx").supportsMathErrno());
  EXPECT_FALSE(Triple("arm64-apple-ios").supportsMathErrno());
  EXPECT_FALSE(Triple("aarch64-unknown-linux-android").supportsMathErrno());
  EXPECT_FALSE(Triple("x86_64-unknown-linux-musl").supportsMathErrno());
  EXPECT_FALSE(Triple("armv7-unknown-linux-musleabihf").supportsMathErrno());
  EXPECT_FALSE(Triple("aarch64-unknown-linux-ohos").supportsMathErrno());
  EXPECT_FALSE(Triple("x86_64-unknown-fuchsia").supportsMathErrno());
  EXPECT_FALSE(Triple("x86_64-unknown-freebsd").supportsMathErrno());
  EXPECT_FALSE(Triple("x86_64-unknown-openbsd").supportsMathErrno());
  EXPECT_FALSE(Triple("wasm32-unknown-wasip1").supportsMathErrno());
  EXPECT_FALSE(Triple("wasm32-unknown-wasi").supportsMathErrno());
  EXPECT_FALSE(Triple("wasm32-unknown-wasip2").supportsMathErrno());
  EXPECT_FALSE(Triple("wasm32-unknown-wasip3").supportsMathErrno());
  EXPECT_FALSE(Triple("wasm32-unknown-emscripten").supportsMathErrno());
  EXPECT_FALSE(Triple("amdgpu-amd-amdhsa").supportsMathErrno());
  EXPECT_FALSE(Triple("nvptx64-nvidia-cuda").supportsMathErrno());
  EXPECT_FALSE(Triple("nvptx-nvidia-cuda").supportsMathErrno());
  EXPECT_FALSE(Triple("spirv64-unknown-unknown").supportsMathErrno());
  EXPECT_FALSE(Triple("spir64-unknown-unknown").supportsMathErrno());
  EXPECT_FALSE(Triple("spir-unknown-unknown").supportsMathErrno());
  EXPECT_FALSE(Triple("spirv-unknown-unknown").supportsMathErrno());
  EXPECT_FALSE(Triple("spirv32-unknown-unknown").supportsMathErrno());
}

TEST(TripleTest, DefaultRelocModel) {
  static constexpr std::pair<StringRef, Reloc::Model> Cases[] = {
      {"x86_64-unknown-linux-gnu", Reloc::Static},
      {"x86_64-apple-macosx", Reloc::PIC_},
      {"x86_64-pc-windows-msvc", Reloc::PIC_},
      {"x86_64-unknown-uefi", Reloc::Static},
      {"i686-unknown-linux-gnu", Reloc::Static},
      {"i686-pc-windows-msvc", Reloc::Static},
      {"i686-apple-macosx", Reloc::DynamicNoPIC},
      {"aarch64-unknown-linux-gnu", Reloc::Static},
      {"aarch64_be-unknown-linux-gnu", Reloc::Static},
      {"aarch64_32-unknown-linux-gnu", Reloc::Static},
      {"arm64-apple-ios", Reloc::PIC_},
      {"arm64_32-apple-watchos", Reloc::PIC_},
      {"aarch64-pc-windows-msvc", Reloc::PIC_},
      {"aarch64-unknown-uefi", Reloc::PIC_},
      {"armv7-unknown-linux-gnueabihf", Reloc::Static},
      {"armebv7-unknown-linux-gnueabihf", Reloc::Static},
      {"thumbv7m-none-eabi", Reloc::Static},
      {"thumbebv7-none-eabi", Reloc::Static},
      {"armv7-apple-ios", Reloc::PIC_},
      {"thumbv7-apple-ios", Reloc::PIC_},
      {"thumbv7m-unknown-unknown-macho", Reloc::PIC_},
      {"riscv32-unknown-elf", Reloc::Static},
      {"riscv64-unknown-linux-gnu", Reloc::Static},
      {"riscv32be-unknown-elf", Reloc::Static},
      {"riscv64be-unknown-elf", Reloc::Static},
      {"riscv32-unknown-unknown-macho", Reloc::PIC_},
      {"powerpc-unknown-linux-gnu", Reloc::Static},
      {"powerpcle-unknown-linux-gnu", Reloc::Static},
      {"powerpc64le-unknown-linux-gnu", Reloc::Static},
      {"powerpc-ibm-aix", Reloc::PIC_},
      {"powerpc64-ibm-aix", Reloc::PIC_},
      {"powerpc64-unknown-linux-gnu", Reloc::PIC_},
      {"s390x-unknown-linux-gnu", Reloc::Static},
      {"s390-unknown-linux-gnu", Reloc::Static},
      {"s390x-ibm-zos", Reloc::DynamicNoPIC},
      {"amdgpu-amd-amdhsa", Reloc::PIC_},
      {"r600-unknown-unknown", Reloc::PIC_},
      {"bpfel", Reloc::PIC_},
      {"bpfeb", Reloc::PIC_},
      {"lanai-unknown-unknown", Reloc::PIC_},
      {"nvptx-nvidia-cuda", Reloc::PIC_},
      {"nvptx64-nvidia-cuda", Reloc::PIC_},
      {"pisa-unknown-unknown", Reloc::PIC_},
      {"spirv-unknown-unknown", Reloc::PIC_},
      {"spirv32-unknown-unknown", Reloc::PIC_},
      {"spirv64-unknown-unknown", Reloc::PIC_},
      {"wasm32-unknown-unknown", Reloc::Static},
      {"wasm64-unknown-unknown", Reloc::Static},
      {"mips64-unknown-linux-gnu", Reloc::Static},
      {"sparcv9-unknown-linux-gnu", Reloc::Static},
      {"hexagon-unknown-linux-musl", Reloc::Static},
      {"loongarch64-unknown-linux-gnu", Reloc::Static},
  };

  for (const std::pair<StringRef, Reloc::Model> &Case : Cases) {
    EXPECT_EQ(Case.second, Triple(Case.first).getDefaultRelocModel())
        << Case.first;
  }
}

TEST(TripleTest, DefaultExceptionHandling) {
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i686-unknown-linux-gnu").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i686-unknown-freebsd").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::None,
            Triple("wasm32-unknown-wasi-wasm").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("wasm64-unknown-wasi-wasm").getDefaultExceptionHandling());

  EXPECT_EQ(
      ExceptionHandling::ARM,
      Triple("arm-unknown-linux-android16").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("armv6-unknown-netbsd-eabi").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::ARM,
            Triple("armv7-suse-linux-gnueabihf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::ARM,
            Triple("thumbv7-linux-gnueabihf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("thumbv7-none-netbsd").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::ZOS,
            Triple("s390x-ibm-zos").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("systemz-ibm-linux").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("sparcel-unknown-unknown").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::None,
            Triple("amdgcn--").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("amdgpu--").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("nvptx64--").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("spirv32--").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("spirv64--").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::None,
            Triple("avr--").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i686-pc-windows-msvc-elf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("i686-pc-windows-msvc").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i386-apple-darwin9").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("x86_64-unknown-uefi").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI, // ???
            Triple("x86_64-unknown-msvc").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("riscv32-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("riscv64-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("xcore-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("xtensa-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("lanai-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("arc-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(
      ExceptionHandling::DwarfCFI,
      Triple("loongarch32-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(
      ExceptionHandling::DwarfCFI,
      Triple("loongarch64-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("msp430-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("m68k-unknown-unknown").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("csky-unknown-unknown").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::AIX,
            Triple("powerpc-ibm-aix").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::AIX,
            Triple("powerpc---xcoff").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("powerpc-apple-macosx").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i686-pc-cygwin-elf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("x86_64-pc-cygwin-elf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("x86_64-pc-win32").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("x86_64-pc-windows-coreclr").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::SjLj,
            Triple("ve-unknown-linux").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::SjLj,
            Triple("ve-unknown-unknown").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("armv7k-apple-watchos").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::SjLj,
            Triple("armv7-apple-ios").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("mips64-mti-linux-gnu").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("mips").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("mips-pc-windows-msvc").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("mips-pc-windows-msvc-coff").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("mipsel-windows--coff").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("mipsel-windows-msvc").getDefaultExceptionHandling());

  EXPECT_EQ(
      ExceptionHandling::WinEH,
      Triple("aarch64-unknown-windows-msvc").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("aarch64-unknown-unknown").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("arm64_32-apple-ios").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("arm64-apple-macosx").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("xcore-xmos-elf").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("i386-pc-windows-msvc").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i386-mingw32").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("i386-pc-win32").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i386-pc-mingw32").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("i686-pc-cygwin").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("x86_64-pc-mingw64").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("x86_64-win32-gnu").getDefaultExceptionHandling());

  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("x86_64-scei-ps4").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::WinEH,
            Triple("aarch64-pc-windows-msvc").getDefaultExceptionHandling());
  EXPECT_EQ(ExceptionHandling::DwarfCFI,
            Triple("aarch64-pc-windows-elf").getDefaultExceptionHandling());
}

TEST(TripleTest, NormalizeWindows) {
  EXPECT_EQ("i686-pc-windows-msvc", Triple::normalize("i686-pc-win32"));
  EXPECT_EQ("i686-unknown-windows-msvc", Triple::normalize("i686-win32"));
  EXPECT_EQ("i686-pc-windows-gnu", Triple::normalize("i686-pc-mingw32"));
  EXPECT_EQ("i686-unknown-windows-gnu", Triple::normalize("i686-mingw32"));
  EXPECT_EQ("i686-pc-windows-gnu", Triple::normalize("i686-pc-mingw32-w64"));
  EXPECT_EQ("i686-unknown-windows-gnu", Triple::normalize("i686-mingw32-w64"));
  EXPECT_EQ("i686-pc-windows-cygnus", Triple::normalize("i686-pc-cygwin"));
  EXPECT_EQ("i686-unknown-windows-cygnus", Triple::normalize("i686-cygwin"));
  EXPECT_EQ("i686-pc-windows-cygnus", Triple::normalize("i686-pc-msys"));
  EXPECT_EQ("i686-unknown-windows-cygnus", Triple::normalize("i686-msys"));

  EXPECT_EQ("x86_64-pc-windows-msvc", Triple::normalize("x86_64-pc-win32"));
  EXPECT_EQ("x86_64-unknown-windows-msvc", Triple::normalize("x86_64-win32"));
  EXPECT_EQ("x86_64-pc-windows-gnu", Triple::normalize("x86_64-pc-mingw32"));
  EXPECT_EQ("x86_64-unknown-windows-gnu", Triple::normalize("x86_64-mingw32"));
  EXPECT_EQ("x86_64-pc-windows-gnu",
            Triple::normalize("x86_64-pc-mingw32-w64"));
  EXPECT_EQ("x86_64-unknown-windows-gnu",
            Triple::normalize("x86_64-mingw32-w64"));
  EXPECT_EQ("x86_64-pc-windows-cygnus", Triple::normalize("x86_64-pc-cygwin"));
  EXPECT_EQ("x86_64-unknown-windows-cygnus",
            Triple::normalize("x86_64-cygwin"));
  EXPECT_EQ("x86_64-pc-windows-cygnus", Triple::normalize("x86_64-pc-msys"));
  EXPECT_EQ("x86_64-unknown-windows-cygnus", Triple::normalize("x86_64-msys"));

  EXPECT_EQ("i686-pc-windows-elf", Triple::normalize("i686-pc-win32-elf"));
  EXPECT_EQ("i686-unknown-windows-elf", Triple::normalize("i686-win32-elf"));
  EXPECT_EQ("i686-pc-windows-macho", Triple::normalize("i686-pc-win32-macho"));
  EXPECT_EQ("i686-unknown-windows-macho",
            Triple::normalize("i686-win32-macho"));

  EXPECT_EQ("x86_64-pc-windows-elf", Triple::normalize("x86_64-pc-win32-elf"));
  EXPECT_EQ("x86_64-unknown-windows-elf",
            Triple::normalize("x86_64-win32-elf"));
  EXPECT_EQ("x86_64-pc-windows-macho",
            Triple::normalize("x86_64-pc-win32-macho"));
  EXPECT_EQ("x86_64-unknown-windows-macho",
            Triple::normalize("x86_64-win32-macho"));

  EXPECT_EQ("i686-pc-windows-cygnus",
            Triple::normalize("i686-pc-windows-cygnus"));
  EXPECT_EQ("i686-pc-windows-gnu", Triple::normalize("i686-pc-windows-gnu"));
  EXPECT_EQ("i686-pc-windows-itanium",
            Triple::normalize("i686-pc-windows-itanium"));
  EXPECT_EQ("i686-pc-windows-msvc", Triple::normalize("i686-pc-windows-msvc"));

  EXPECT_EQ("i686-pc-windows-elf",
            Triple::normalize("i686-pc-windows-elf-elf"));

  EXPECT_TRUE(Triple("x86_64-pc-win32").isWindowsMSVCEnvironment());

  EXPECT_TRUE(Triple(Triple::normalize("mipsel-windows-msvccoff")).isOSBinFormatCOFF());
  EXPECT_TRUE(Triple(Triple::normalize("mipsel-windows-msvc")).isOSBinFormatCOFF());
  EXPECT_TRUE(Triple(Triple::normalize("mipsel-windows-gnu")).isOSBinFormatCOFF());
}

TEST(TripleTest, NormalizeAndroid) {
  EXPECT_EQ("arm-unknown-linux-android16",
            Triple::normalize("arm-linux-androideabi16"));
  EXPECT_EQ("armv7a-unknown-linux-android",
            Triple::normalize("armv7a-linux-androideabi"));
  EXPECT_EQ("aarch64-unknown-linux-android21",
            Triple::normalize("aarch64-linux-android21"));
}

TEST(TripleTest, NormalizeARM) {
  EXPECT_EQ("armv6-unknown-netbsd-eabi",
            Triple::normalize("armv6-netbsd-eabi"));
  EXPECT_EQ("armv7-unknown-netbsd-eabi",
            Triple::normalize("armv7-netbsd-eabi"));
  EXPECT_EQ("armv6eb-unknown-netbsd-eabi",
            Triple::normalize("armv6eb-netbsd-eabi"));
  EXPECT_EQ("armv7eb-unknown-netbsd-eabi",
            Triple::normalize("armv7eb-netbsd-eabi"));
  EXPECT_EQ("armv6-unknown-netbsd-eabihf",
            Triple::normalize("armv6-netbsd-eabihf"));
  EXPECT_EQ("armv7-unknown-netbsd-eabihf",
            Triple::normalize("armv7-netbsd-eabihf"));
  EXPECT_EQ("armv6eb-unknown-netbsd-eabihf",
            Triple::normalize("armv6eb-netbsd-eabihf"));
  EXPECT_EQ("armv7eb-unknown-netbsd-eabihf",
            Triple::normalize("armv7eb-netbsd-eabihf"));

  EXPECT_EQ("armv7-suse-linux-gnueabihf",
            Triple::normalize("armv7-suse-linux-gnueabi"));

  Triple T;
  T = Triple("armv6--netbsd-eabi");
  EXPECT_EQ(Triple::arm, T.getArch());
  T = Triple("armv6eb--netbsd-eabi");
  EXPECT_EQ(Triple::armeb, T.getArch());
  T = Triple("armv7-suse-linux-gnueabihf");
  EXPECT_EQ(Triple::GNUEABIHF, T.getEnvironment());
}

TEST(TripleTest, ParseARMArch) {
  // ARM
  {
    Triple T = Triple("arm");
    EXPECT_EQ(Triple::arm, T.getArch());
  }
  {
    Triple T = Triple("armeb");
    EXPECT_EQ(Triple::armeb, T.getArch());
  }
  // THUMB
  {
    Triple T = Triple("thumb");
    EXPECT_EQ(Triple::thumb, T.getArch());
  }
  {
    Triple T = Triple("thumbeb");
    EXPECT_EQ(Triple::thumbeb, T.getArch());
  }
  // AARCH64
  {
    Triple T = Triple("arm64");
    EXPECT_EQ(Triple::aarch64, T.getArch());
  }
  {
    Triple T = Triple("arm64_32");
    EXPECT_EQ(Triple::aarch64_32, T.getArch());
  }
  {
    Triple T = Triple("aarch64");
    EXPECT_EQ(Triple::aarch64, T.getArch());
  }
  {
    Triple T = Triple("aarch64_be");
    EXPECT_EQ(Triple::aarch64_be, T.getArch());
  }
  {
    Triple T = Triple("arm64e");
    EXPECT_EQ(Triple::aarch64, T.getArch());
    EXPECT_EQ(Triple::AArch64SubArch_arm64e, T.getSubArch());
  }
  {
    Triple T = Triple("arm64ec");
    EXPECT_EQ(Triple::aarch64, T.getArch());
    EXPECT_EQ(Triple::AArch64SubArch_arm64ec, T.getSubArch());
  }
  {
    Triple T;
    T.setArch(Triple::aarch64, Triple::AArch64SubArch_arm64ec);
    EXPECT_EQ("arm64ec", T.getArchName());
  }
}

TEST(TripleTest, isArmT32) {
  // Not isArmT32
  {
    Triple T = Triple("thumbv6m");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv8m.base");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv7s");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv7k");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv7ve");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv6");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv6m");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv6k");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv6t2");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv5");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv5te");
    EXPECT_FALSE(T.isArmT32());
  }
  {
    Triple T = Triple("armv4t");
    EXPECT_FALSE(T.isArmT32());
  }

  // isArmT32
  {
    Triple T = Triple("arm");
    EXPECT_TRUE(T.isArmT32());
  }
  {
    Triple T = Triple("armv7m");
    EXPECT_TRUE(T.isArmT32());
  }
  {
    Triple T = Triple("armv7em");
    EXPECT_TRUE(T.isArmT32());
  }
  {
    Triple T = Triple("armv8m.main");
    EXPECT_TRUE(T.isArmT32());
  }
  {
    Triple T = Triple("armv8.1m.main");
    EXPECT_TRUE(T.isArmT32());
  }
}

TEST(TripleTest, isArmMClass) {
  // not M-class
  {
    Triple T = Triple("armv7s");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv7k");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv7ve");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv6");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv6k");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv6t2");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv5");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv5te");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv4t");
    EXPECT_FALSE(T.isArmMClass());
  }
  {
    Triple T = Triple("arm");
    EXPECT_FALSE(T.isArmMClass());
  }

  // is M-class
  {
    Triple T = Triple("armv6m");
    EXPECT_TRUE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv7m");
    EXPECT_TRUE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv7em");
    EXPECT_TRUE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv8m.base");
    EXPECT_TRUE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv8m.main");
    EXPECT_TRUE(T.isArmMClass());
  }
  {
    Triple T = Triple("armv8.1m.main");
    EXPECT_TRUE(T.isArmMClass());
  }
}

TEST(TripleTest, DXILNormalizeWithVersion) {
  EXPECT_EQ("dxilv1.0-unknown-shadermodel6.0",
            Triple::normalize("dxilv1.0--shadermodel6.0"));
  EXPECT_EQ("dxilv1.0-unknown-shadermodel6.0",
            Triple::normalize("dxil--shadermodel6.0"));
  EXPECT_EQ("dxilv1.1-unknown-shadermodel6.1-library",
            Triple::normalize("dxil-shadermodel6.1-unknown-library"));
  EXPECT_EQ("dxilv1.9-unknown-shadermodel6.9-unknown",
            Triple::normalize("dxil-unknown-shadermodel6.9-unknown"));
  EXPECT_EQ("dxilv1.10-unknown-shadermodel6.x-unknown",
            Triple::normalize("dxil-unknown-shadermodel6.x-unknown"));
  EXPECT_EQ("dxil-unknown-unknown-unknown", Triple::normalize("dxil---"));
  EXPECT_EQ("dxilv1.0-pc-shadermodel5.0-compute",
            Triple::normalize("dxil-shadermodel5.0-pc-compute"));
}

TEST(TripleTest, isCompatibleWith) {
  struct {
    const char *A;
    const char *B;
    bool Result;
  } Cases[] = {
      {"armv7-linux-gnueabihf", "thumbv7-linux-gnueabihf", true},
      {"armv4-none-unknown-eabi", "thumbv6-unknown-linux-gnueabihf", false},
      {"x86_64-apple-macosx10.9.0", "x86_64-apple-macosx10.10.0", true},
      {"x86_64-apple-macosx10.9.0", "i386-apple-macosx10.9.0", false},
      {"x86_64-apple-macosx10.9.0", "x86_64h-apple-macosx10.9.0", true},
      {"x86_64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", true},
      {"x86_64-unknown-linux-gnu", "i386-unknown-linux-gnu", false},
      {"x86_64-unknown-linux-gnu", "x86_64h-unknown-linux-gnu", true},
      {"x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc", false},
      {"x86_64-pc-windows-msvc", "x86_64-pc-windows-msvc-elf", false},
      {"i686-w64-windows-gnu", "i386-w64-windows-gnu", true},
      {"x86_64-w64-windows-gnu", "x86_64-pc-windows-gnu", true},
      {"armv7-w64-windows-gnu", "thumbv7-pc-windows-gnu", true},
      {"amdgpu9-amd-amdhsa", "amdgpu-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa-llvm", "amdgpu-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa-llvm", "amdgpu9-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa-coff", "amdgpu9-amd-amdhsa", false},
      {"amdgpu-unknown-amdhsa-coff", "amdgpu-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa-llvm", "amdgpu9-amd-amdhsa", false},

      {"amdgpu6-amd-amdhsa", "amdgpu6.00-amd-amdhsa", true},
      {"amdgpu6-amd-amdhsa", "amdgpu6.01-amd-amdhsa", true},
      {"amdgpu6-amd-amdhsa", "amdgpu6.02-amd-amdhsa", true},
      {"amdgpu6-amd-amdhsa", "amdgpu7-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu8-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu9-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu9.4-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu10.1-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu7.00-amd-amdhsa", false},
      {"amdgpu6-amd-amdhsa", "amdgpu700-amd-amdhsa", false},

      {"amdgpu7-amd-amdhsa", "amdgpu7.00-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu7.01-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu7.02-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu7.03-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu7.04-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu7.05-amd-amdhsa", true},
      {"amdgpu7-amd-amdhsa", "amdgpu8-amd-amdhsa", false},

      {"amdgpu8-amd-amdhsa", "amdgpu8.01-amd-amdhsa", true},
      {"amdgpu8-amd-amdhsa", "amdgpu8.02-amd-amdhsa", true},
      {"amdgpu8-amd-amdhsa", "amdgpu8.03-amd-amdhsa", true},
      {"amdgpu8-amd-amdhsa", "amdgpu8.10-amd-amdhsa", false},

      {"amdgpu9-amd-amdhsa", "amdgpu9.00-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.02-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.04-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.06-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.08-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa", "amdgpu9.09-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.0a-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa", "amdgpu9.0c-amd-amdhsa", true},
      {"amdgpu9.08-amd-amdhsa", "amdgpu9.08-amd-amdhsa", true},
      {"amdgpu9.0a-amd-amdhsa", "amdgpu9.0a-amd-amdhsa", true},
      {"amdgpu9-amd-amdhsa", "amdgpu9.4-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa", "amdgpu9.42-amd-amdhsa", false},
      {"amdgpu9-amd-amdhsa", "amdgpu9.50-amd-amdhsa", false},
      {"amdgpu9.00-amd-amdhsa", "amdgpu9.50-amd-amdhsa", false},
      {"amdgpu9.50-amd-amdhsa", "amdgpu9.00-amd-amdhsa", false},
      {"amdgpu9.00-amd-amdhsa", "amdgpu9.08-amd-amdhsa", false},
      {"amdgpu9.08-amd-amdhsa", "amdgpu9.00-amd-amdhsa", false},
      {"amdgpu9.00-amd-amdhsa", "amdgpu9.06-amd-amdhsa", false},
      {"amdgpu9.06-amd-amdhsa", "amdgpu9.00-amd-amdhsa", false},
      {"amdgpu10.1-amd-amdhsa", "amdgpu10.10-amd-amdhsa", true},
      {"amdgpu10.1-amd-amdhsa", "amdgpu10.11-amd-amdhsa", true},
      {"amdgpu10.1-amd-amdhsa", "amdgpu10.12-amd-amdhsa", true},
      {"amdgpu10.1-amd-amdhsa", "amdgpu10.13-amd-amdhsa", true},

      {"amdgpu10.3-amd-amdhsa", "amdgpu10.1-amd-amdhsa", false},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.10-amd-amdhsa", false},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.30-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.31-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.32-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.33-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.34-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.35-amd-amdhsa", true},
      {"amdgpu10.3-amd-amdhsa", "amdgpu10.36-amd-amdhsa", true},

      {"amdgpu11-amd-amdhsa", "amdgpu10.1-amd-amdhsa", false},
      {"amdgpu11-amd-amdhsa", "amdgpu11.00-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.01-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.02-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.03-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.50-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.51-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.52-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.53-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.54-amd-amdhsa", true},
      {"amdgpu11-amd-amdhsa", "amdgpu11.7-amd-amdhsa", false},
      {"amdgpu11-amd-amdhsa", "amdgpu11.70-amd-amdhsa", false},
      {"amdgpu11-amd-amdhsa", "amdgpu11.71-amd-amdhsa", false},
      {"amdgpu11-amd-amdhsa", "amdgpu11.72-amd-amdhsa", false},

      {"amdgpu11.7-amd-amdhsa", "amdgpu11-amd-amdhsa", false},
      {"amdgpu11.7-amd-amdhsa", "amdgpu11.70-amd-amdhsa", true},
      {"amdgpu11.7-amd-amdhsa", "amdgpu11.71-amd-amdhsa", true},
      {"amdgpu11.7-amd-amdhsa", "amdgpu11.72-amd-amdhsa", true},

      {"amdgpu12-amd-amdhsa", "amdgpu12.00-amd-amdhsa", true},
      {"amdgpu12-amd-amdhsa", "amdgpu12.01-amd-amdhsa", true},
      {"amdgpu12-amd-amdhsa", "amdgpu12.5-amd-amdhsa", false},
      {"amdgpu12-amd-amdhsa", "amdgpu12.50-amd-amdhsa", false},
      {"amdgpu12-amd-amdhsa", "amdgpu12.51-amd-amdhsa", false},
      {"amdgpu12-amd-amdhsa", "amdgpu12.60-amd-amdhsa", false},

      {"amdgpu12.5-amd-amdhsa", "amdgpu12.50-amd-amdhsa", true},
      {"amdgpu12.5-amd-amdhsa", "amdgpu12.51-amd-amdhsa", true},
      {"amdgpu12.5-amd-amdhsa", "amdgpu12.60-amd-amdhsa", true},

      // amdgpu12.50s is its own major subarch: compatible only with itself.
      {"amdgpu12.50s-amd-amdhsa", "amdgpu12.50s-amd-amdhsa", true},
      {"amdgpu12.5-amd-amdhsa", "amdgpu12.50s-amd-amdhsa", false},
      {"amdgpu12.50-amd-amdhsa", "amdgpu12.50s-amd-amdhsa", false},
      {"amdgpu12.51-amd-amdhsa", "amdgpu12.50s-amd-amdhsa", false},
      {"amdgpu12-amd-amdhsa", "amdgpu12.50s-amd-amdhsa", false},

      {"amdgpu13-amd-amdhsa", "amdgpu13.10-amd-amdhsa", true},

      // A vendor mismatch is incompatible even when the subarch is otherwise
      // compatible.
      {"amdgpu9-amd-amdhsa", "amdgpu9.00-unknown-amdhsa", false},
      {"amdgpu9.00-amd-amdhsa", "amdgpu9.00-unknown-amdhsa", false},
      {"amdgpu12.5-amd-amdhsa", "amdgpu12.50-unknown-amdhsa", false},
  };

  auto DoTest = [](const char *A, const char *B,
                   bool Result) -> testing::AssertionResult {
    if (Triple(A).isCompatibleWith(Triple(B)) != Result) {
      return testing::AssertionFailure()
             << llvm::formatv("Triple {0} and {1} were expected to be {2}", A,
                              B, Result ? "compatible" : "incompatible");
    }
    return testing::AssertionSuccess();
  };
  for (const auto &C : Cases) {
    EXPECT_TRUE(DoTest(C.A, C.B, C.Result));
    // Test that the comparison is commutative.
    EXPECT_TRUE(DoTest(C.B, C.A, C.Result));
  }
}

TEST(TripleTest, Merge) {
  // Baseline: merging identical triples returns that triple.
  EXPECT_EQ("x86_64-unknown-linux-gnu",
            Triple(Triple::normalize("x86_64-unknown-linux-gnu"))
                .merge(Triple(Triple::normalize("x86_64-unknown-linux-gnu"))));

  // General rule (no Apple/AMDGPU special case): the merge takes the other
  // triple.
  EXPECT_EQ("i386-unknown-linux-gnu",
            Triple(Triple::normalize("x86_64-unknown-linux-gnu"))
                .merge(Triple(Triple::normalize("i386-unknown-linux-gnu"))));
  EXPECT_EQ("x86_64-unknown-linux-gnu",
            Triple(Triple::normalize("i386-unknown-linux-gnu"))
                .merge(Triple(Triple::normalize("x86_64-unknown-linux-gnu"))));

  // AMDGPU with a matching OS/vendor merges the subarchitectures: merging a
  // major-family subarch with a specific one in that family yields the
  // specific subarch, regardless of order.
  EXPECT_EQ("amdgpu9.00-amd-amdhsa",
            Triple(Triple::normalize("amdgpu9-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu9.00-amd-amdhsa"))));
  EXPECT_EQ("amdgpu9.00-amd-amdhsa",
            Triple(Triple::normalize("amdgpu9.00-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu9-amd-amdhsa"))));

  // An AMDGPU triple without a subarch merges to the other AMDGPU triple's
  // subarch.
  EXPECT_EQ("amdgpu9-amd-amdhsa",
            Triple(Triple::normalize("amdgpu-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu9-amd-amdhsa"))));
  EXPECT_EQ("amdgpu9-amd-amdhsa",
            Triple(Triple::normalize("amdgpu9-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu-amd-amdhsa"))));

  // Identical AMDGPU triples merge to themselves.
  EXPECT_EQ("amdgpu9.00-amd-amdhsa",
            Triple(Triple::normalize("amdgpu9.00-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu9.00-amd-amdhsa"))));

  // The AMDGPU subarch merge only kicks in when the receiver is AMDGPU and the
  // OS and vendor match; otherwise the general rule applies and the other
  // triple wins.
  EXPECT_EQ("x86_64-unknown-linux-gnu",
            Triple(Triple::normalize("amdgpu9-amd-amdhsa"))
                .merge(Triple(Triple::normalize("x86_64-unknown-linux-gnu"))));
  EXPECT_EQ("amdgpu9-amd-amdhsa",
            Triple(Triple::normalize("x86_64-unknown-linux-gnu"))
                .merge(Triple(Triple::normalize("amdgpu9-amd-amdhsa"))));

  // The subarch merge does not fire when only the receiver is amdgcn but the
  // other triple is a different.
  EXPECT_EQ("x86_64-amd-amdhsa",
            Triple(Triple::normalize("amdgpu9-amd-amdhsa"))
                .merge(Triple(Triple::normalize("x86_64-amd-amdhsa"))));
  EXPECT_EQ("amdgpu9-amd-amdhsa",
            Triple(Triple::normalize("x86_64-amd-amdhsa"))
                .merge(Triple(Triple::normalize("amdgpu9-amd-amdhsa"))));
}

TEST(DataLayoutTest, UEFI) {
  Triple TT = Triple("x86_64-unknown-uefi");

  // Test UEFI X86_64 Mangling Component.
  EXPECT_THAT(TT.computeDataLayout(), testing::HasSubstr("-m:w-"));
}

TEST(TripleTest, WindowsOrUEFI) {
  EXPECT_TRUE(Triple("x86_64-pc-windows-msvc").isOSWindowsOrUEFI());
  EXPECT_TRUE(Triple("x86_64-w64-windows-gnu").isOSWindowsOrUEFI());
  EXPECT_TRUE(Triple("x86_64-unknown-uefi").isOSWindowsOrUEFI());
  EXPECT_FALSE(Triple("x86_64-unknown-linux-gnu").isOSWindowsOrUEFI());
}

TEST(TripleTest, DefaultWCharSize) {
  EXPECT_EQ(4u, Triple("x86_64-unknown-linux-gnu").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("aarch64-unknown-linux-gnu").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("riscv64-unknown-linux-gnu").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("amdgcn-amd-amdhsa").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("nvptx64-nvidia-cuda").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("armv7-unknown-linux-gnueabi").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("s390x-none-zos").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("powerpc64-ibm-aix").getDefaultWCharSize());
  EXPECT_EQ(4u, Triple("").getDefaultWCharSize());

  EXPECT_EQ(2u, Triple("x86_64-pc-windows-msvc").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("aarch64-pc-windows-msvc").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("x86_64-w64-windows-gnu").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("x86_64-unknown-uefi").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("x86_64-scei-ps4").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("x86_64-scei-ps5").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("powerpc-ibm-aix").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("avr-unknown-unknown").getDefaultWCharSize());
  EXPECT_EQ(2u, Triple("msp430-unknown-unknown").getDefaultWCharSize());

  EXPECT_EQ(1u, Triple("xcore-unknown-unknown").getDefaultWCharSize());
}

TEST(DataLayoutTest, NVPTX) {
  Triple TT32 = Triple("nvptx-nvidia-cuda");
  Triple TT64 = Triple("nvptx64-nvidia-cuda");

  auto PointerLayoutSpecs = [](StringRef DataLayout) {
    SmallVector<std::string, 8> Specs;
    for (StringRef Spec : split(DataLayout, '-'))
      if (Spec.starts_with("p"))
        Specs.emplace_back(Spec);
    return Specs;
  };

  // The 32-bit target uses a single 32-bit pointer specification and is
  // unaffected by the ABI name.
  EXPECT_THAT(PointerLayoutSpecs(TT32.computeDataLayout("")),
              testing::ElementsAre("p:32:32"));
  EXPECT_THAT(PointerLayoutSpecs(TT32.computeDataLayout("shortptr")),
              testing::ElementsAre("p:32:32"));

  // The default 64-bit target only shrinks Tensor Memory (addrspace:6).
  EXPECT_THAT(PointerLayoutSpecs(TT64.computeDataLayout("")),
              testing::ElementsAre("p6:32:32"));

  // In shortptr mode the extra address spaces become 32-bit. The pointer
  // specifications must remain sorted by address space.
  EXPECT_THAT(PointerLayoutSpecs(TT64.computeDataLayout("shortptr")),
              testing::ElementsAre("p3:32:32", "p4:32:32", "p5:32:32",
                                   "p6:32:32", "p7:32:32", "p101:32:32"));
}

TEST(DataLayoutTest, PowerPC64FreeBSD) {
  // FreeBSD uses the ELFv2 ABI on both big- and little-endian powerpc64 and
  // shares the 16-byte stack alignment and the vector alignment of Linux.
  EXPECT_EQ(Triple("powerpc64le-unknown-freebsd").computeDataLayout(),
            Triple("powerpc64le-unknown-linux-gnu").computeDataLayout());
  EXPECT_EQ(Triple("powerpc64le-unknown-freebsd").computeDataLayout(),
            "e-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512");
  EXPECT_EQ(Triple("powerpc64-unknown-freebsd").computeDataLayout(),
            "E-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512");
}

TEST(DataLayoutTest, PowerPC64OpenBSD) {
  // OpenBSD uses the ELFv2 ABI on big-endian powerpc64 and shares the
  // 16-byte stack alignment and the vector alignment of Linux.
  EXPECT_EQ(Triple("powerpc64-unknown-openbsd").computeDataLayout(),
            Triple("powerpc64-unknown-freebsd").computeDataLayout());
  EXPECT_EQ(Triple("powerpc64-unknown-openbsd").computeDataLayout(),
            "E-m:e-Fn32-i64:64-i128:128-n32:64-S128-v256:256:256-v512:512:512");
}

TEST(DataLayoutTest, CheriRISCV32) {
  Triple TT = Triple("riscv32-unknown-unknown");

  EXPECT_THAT(TT.computeDataLayout(""),
              testing::Not(testing::HasSubstr("pe200")));
  EXPECT_THAT(TT.computeDataLayout(""),
              testing::Not(testing::HasSubstr("A200-P200-G200")));
  EXPECT_THAT(TT.computeDataLayout("cheriot"),
              testing::HasSubstr("pe200:64:64:64:32"));
  EXPECT_THAT(TT.computeDataLayout("cheriot"),
              testing::HasSubstr("A200-P200-G200"));
}

TEST(TripleTest, X86_64APX) {
  {
    Triple T = Triple("x86_64apx-pc-windows-msvc");
    EXPECT_EQ(Triple::x86_64, T.getArch());
    EXPECT_EQ(Triple::X86_64SubArch_apx, T.getSubArch());
    EXPECT_TRUE(T.isX86_64APX());
    EXPECT_TRUE(T.isWindowsAPX());
  }
  {
    // PE/COFF targets that share the Windows ABI (Cygwin, MSYS, UEFI) also
    // default to the wincall calling convention.
    for (const char *T :
         {"x86_64apx-pc-windows-cygnus", "x86_64apx-pc-windows-msys",
          "x86_64apx-unknown-uefi"}) {
      Triple APX = Triple(T);
      EXPECT_TRUE(APX.isX86_64APX());
      EXPECT_TRUE(APX.isWindowsAPX());
    }
  }
  {
    Triple T = Triple("x86_64apx-pc-linux-gnu");
    EXPECT_EQ(Triple::x86_64, T.getArch());
    EXPECT_EQ(Triple::X86_64SubArch_apx, T.getSubArch());
    EXPECT_TRUE(T.isX86_64APX());
    EXPECT_FALSE(T.isWindowsAPX());
  }
  {
    Triple T;
    T.setArch(Triple::x86_64, Triple::X86_64SubArch_apx);
    EXPECT_EQ("x86_64apx", T.getArchName());
  }
  {
    Triple T = Triple("x86_64-pc-windows-msvc");
    EXPECT_FALSE(T.isX86_64APX());
    EXPECT_FALSE(T.isWindowsAPX());
  }
  {
    // Plain non-APX UEFI is not a wincall target.
    Triple T = Triple("x86_64-unknown-uefi");
    EXPECT_FALSE(T.isX86_64APX());
    EXPECT_FALSE(T.isWindowsAPX());
  }
}

TEST(DataLayoutTest, SystemZZOS) {
  // 64-bit z/OS keeps the ptr32 address space and the default 64-bit pointer.
  Triple TT64 = Triple("s390x-ibm-zos");
  EXPECT_THAT(TT64.computeDataLayout(), testing::HasSubstr("-p1:32:32"));
  EXPECT_THAT(TT64.computeDataLayout(),
              testing::Not(testing::HasSubstr("-p:32:32")));

  // 32-bit z/OS uses 32-bit pointers and has no separate ptr32 address space.
  Triple TT32 = Triple("s390-ibm-zos");
  EXPECT_THAT(TT32.computeDataLayout(), testing::HasSubstr("-p:32:32"));
  EXPECT_THAT(TT32.computeDataLayout(),
              testing::Not(testing::HasSubstr("-p1:32:32")));
}

} // end anonymous namespace
