//===-------- RuntimeState.cpp ------------------------------------ C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Contains managing the OpenACC runtime state.
//
//===----------------------------------------------------------------------===//

#include "RuntimeState.h"
#include "Debug.h"
#include "DeviceManager.h"
#include "QueueManager.h"

#include <cassert>
#include <mutex>

namespace llvm::acc::target {
PluginManager *PM = nullptr;
} // namespace llvm::acc::target

using namespace llvm::acc::target;
using namespace llvm::acc::target::debug;

static std::mutex &getInitMutex() {
  static std::mutex Mutex;
  return Mutex;
}
static int32_t InitRefCount = 0;

static void initLocked(bool InitAllDevices) {
  assert(InitRefCount >= 0 && "Ref count cannot be negative.");

  if (InitRefCount++ == 0) {
    ODBG(ADT_Init) << "Init OpenACC runtime";
    assert(!PM && "PM is present");
    PM = new PluginManager();
    PM->init();
    // Tear down before liboffload deinitializes the platforms at exit.
    if (PM->isLibOffloadInitialized()) {
      if (ol_result_t Res = olRegisterShutdownCallback(
              [](void *) {
                if (PM)
                  PM->deinitDevices();
              },
              nullptr))
        REPORT() << "Failed to register shutdown callback: " << Res->Details;
    }

    DM = new DeviceManagerTy();
    DM->init();

    QM = new QueueManagerTy();
    QM->init();
  }
  if (InitAllDevices) {
    PM->initializeAllDevices();
    DM->refreshDeviceMapping(/*UpdateDeviceType=*/true);
  }
}

static void deinitLocked() {
  assert(PM && "OpenACC runtime not initialized");
  assert(InitRefCount > 0 && "Ref count cannot be negative.");

  if (--InitRefCount == 0) {
    ODBG(ADT_Init) << "Deinit OpenACC runtime";
    QM->deinit();
    delete QM;
    QM = nullptr;

    DM->deinit();
    delete DM;
    DM = nullptr;

    PM->deinit();
    delete PM;
    PM = nullptr;
  }
}

namespace llvm::acc::target {
void initRuntime(bool InitAllDevices) {
  std::scoped_lock<std::mutex> Lock(getInitMutex());
  initLocked(InitAllDevices);
}

void deinitRuntime() {
  std::scoped_lock<std::mutex> Lock(getInitMutex());
  deinitLocked();
}

void registerLib(__tgt_bin_desc *Desc) {
  std::scoped_lock<std::mutex> Lock(getInitMutex());
  initLocked(/*InitAllDevices=*/false);
  PM->registerLib(Desc);
  DM->refreshDeviceMapping(/*UpdateDeviceType=*/true);
}

void unregisterLib(__tgt_bin_desc *Desc) {
  std::scoped_lock<std::mutex> Lock(getInitMutex());
  assert(PM && "Unbalanced register and unregister libs!");
  PM->unregisterLib(Desc);
  deinitLocked();
}
} // namespace llvm::acc::target
