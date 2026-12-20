//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Platform/OpenBSD/PlatformOpenBSD.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Host/FileSystem.h"
#include "lldb/Host/HostInfo.h"
#include "gtest/gtest.h"

using namespace lldb_private;
using namespace lldb_private::platform_openbsd;

namespace {
class PlatformOpenBSDTest : public ::testing::Test {
  SubsystemRAII<FileSystem, HostInfo> subsystems;
};
} // namespace

TEST_F(PlatformOpenBSDTest, CanDebugProcessHost) {
  auto platform_sp = std::make_shared<PlatformOpenBSD>(/*is_host=*/true);
  EXPECT_TRUE(platform_sp->CanDebugProcess());
}

TEST_F(PlatformOpenBSDTest, CanDebugProcessRemoteNotConnected) {
  auto platform_sp = std::make_shared<PlatformOpenBSD>(/*is_host=*/false);
  EXPECT_FALSE(platform_sp->IsConnected());
  EXPECT_FALSE(platform_sp->CanDebugProcess());
}
