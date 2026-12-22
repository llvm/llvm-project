//===- RPC.h - Interface for remote procedure calls from the GPU ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RPC.h"

#include "Shared/Debug.h"
#include "Shared/RPCOpcodes.h"

#include "PluginInterface.h"

#include "shared/rpc.h"
#include "shared/rpc_opcodes.h"
#include "shared/rpc_server.h"

using namespace llvm;
using namespace offload;

template <uint32_t NumLanes>
rpc::RPCStatus handleOffloadOpcodes(plugin::GenericDeviceTy &Device,
                                    rpc::Server::Port &Port) {

  switch (Port.get_opcode()) {
  case LIBC_MALLOC: {
    Port.recv_and_send([&](rpc::Buffer *Buffer, uint32_t) {
      auto PtrOrErr = Device.allocate(Buffer->data[0], OL_ALLOC_TYPE_DEVICE);
      void *Ptr = nullptr;
      if (!PtrOrErr)
        llvm::consumeError(PtrOrErr.takeError());
      else
        Ptr = *PtrOrErr;
      Buffer->data[0] = reinterpret_cast<uintptr_t>(Ptr);
    });
    break;
  }
  case LIBC_FREE: {
    Port.recv([&](rpc::Buffer *Buffer, uint32_t) {
      if (auto Err = Device.free(reinterpret_cast<void *>(Buffer->data[0]),
                                 OL_ALLOC_TYPE_DEVICE))
        llvm::consumeError(std::move(Err));
    });
    break;
  }
  case OFFLOAD_HOST_CALL: {
    uint64_t Sizes[NumLanes] = {0};
    unsigned long long Results[NumLanes] = {0};
    void *Args[NumLanes] = {nullptr};
    Port.recv_n(Args, Sizes, [&](uint64_t Size) { return new char[Size]; });
    Port.recv([&](rpc::Buffer *buffer, uint32_t ID) {
      using FuncPtrTy = unsigned long long (*)(void *);
      auto Func = reinterpret_cast<FuncPtrTy>(buffer->data[0]);
      Results[ID] = Func(Args[ID]);
    });
    Port.send([&](rpc::Buffer *Buffer, uint32_t ID) {
      Buffer->data[0] = static_cast<uint64_t>(Results[ID]);
      delete[] reinterpret_cast<char *>(Args[ID]);
    });
    break;
  }
  default:
    return rpc::RPC_UNHANDLED_OPCODE;
    break;
  }
  return rpc::RPC_SUCCESS;
}

static rpc::RPCStatus handleOffloadOpcodes(plugin::GenericDeviceTy &Device,
                                           rpc::Server::Port &Port,
                                           uint32_t NumLanes) {
  if (NumLanes == 1)
    return handleOffloadOpcodes<1>(Device, Port);
  else if (NumLanes == 32)
    return handleOffloadOpcodes<32>(Device, Port);
  else if (NumLanes == 64)
    return handleOffloadOpcodes<64>(Device, Port);
  else
    return rpc::RPC_ERROR;
}

static rpc::RPCStatus
runServer(plugin::GenericDeviceTy &Device, void *Buffer,
          llvm::SmallSetVector<RPCServerTy::RPCServerCallbackTy, 0> &Callbacks,
          bool &ClientInUse) {
  const uint64_t NumPorts =
      std::min(Device.requestedRPCPortCount(), rpc::MAX_PORT_COUNT);
  rpc::Server Server(NumPorts, Buffer);

  auto Port = Server.try_open(Device.getRPCNumLanes());
  if (!Port)
    return rpc::RPC_SUCCESS;
  ClientInUse = true;

  rpc::RPCStatus Status = rpc::RPC_UNHANDLED_OPCODE;
  const uint32_t NumLanes = Device.getRPCNumLanes();

  for (RPCServerTy::RPCServerCallbackTy Callback : Callbacks) {
    Status = static_cast<rpc::RPCStatus>(Callback(&*Port, NumLanes));
    if (Status != rpc::RPC_UNHANDLED_OPCODE)
      break;
  }

  if (Status == rpc::RPC_UNHANDLED_OPCODE)
    Status = handleOffloadOpcodes(Device, *Port, NumLanes);

  if (Status == rpc::RPC_UNHANDLED_OPCODE)
    Status = rpc::handle_libc_opcodes(*Port, NumLanes);

  return Status;
}

static void flushServer(
    plugin::GenericDeviceTy &Device, void *Buffer,
    llvm::SmallSetVector<RPCServerTy::RPCServerCallbackTy, 0> Callbacks) {
  bool Pending = true;
  while (Pending) {
    Pending = false;
    if (runServer(Device, Buffer, Callbacks, Pending) != rpc::RPC_SUCCESS)
      FAILURE_MESSAGE("Unhandled or invalid RPC opcode!\n");
  }
}

void RPCServerTy::ServerThread::startThread() {
  if (!Running.fetch_or(true, std::memory_order_acquire))
    Worker = std::thread([this]() { run(); });
}

void RPCServerTy::ServerThread::shutDown() {
  if (!Running.fetch_and(false, std::memory_order_release))
    return;
  {
    std::lock_guard<decltype(Mutex)> Lock(Mutex);
    CV.notify_all();
  }
  if (WakeFunction)
    WakeFunction();
  if (Worker.joinable())
    Worker.join();
}

void RPCServerTy::ServerThread::run() {
  std::unique_lock<decltype(Mutex)> Lock(Mutex);

  for (;;) {
    CV.wait(Lock, [&]() {
      return NumUsers.load(std::memory_order_acquire) > 0 ||
             !Running.load(std::memory_order_acquire);
    });

    if (!Running.load(std::memory_order_acquire))
      return;

    Lock.unlock();
    bool ClientInUse = false;
    while (NumUsers.load(std::memory_order_relaxed) > 0 &&
           Running.load(std::memory_order_relaxed)) {

      if (!ClientInUse)
        SleepFunction();

      ClientInUse = false;
      std::lock_guard<decltype(Mutex)> Lock(BufferMutex);
      for (const auto &[Buffer, Device] : llvm::zip_equal(Buffers, Devices)) {
        if (!Buffer || !Device)
          continue;

        // If running the server failed, print a message but keep running.
        if (runServer(*Device, Buffer, Callbacks, ClientInUse) !=
            rpc::RPC_SUCCESS)
          FAILURE_MESSAGE("Unhandled or invalid RPC opcode!");
      }
    }
    Lock.lock();
  }
}

RPCServerTy::RPCServerTy(plugin::GenericPluginTy &Plugin)
    : Buffers(std::make_unique<void *[]>(Plugin.getNumDevices())),
      Devices(std::make_unique<plugin::GenericDeviceTy *[]>(
          Plugin.getNumDevices())),
      Contexts(std::make_unique<std::unique_ptr<plugin::PluginContextTy>[]>(
          Plugin.getNumDevices())),
      Thread(new ServerThread(Buffers.get(), Devices.get(),
                              Plugin.getNumDevices(), BufferMutex, Callbacks)) {
}

RPCServerTy::~RPCServerTy() = default;

llvm::Error RPCServerTy::startThread() {
  Thread->startThread();
  return Error::success();
}

llvm::Error RPCServerTy::shutDown(plugin::GenericPluginTy &Plugin) {
  Thread->shutDown();
  return Plugin.deinitRPCDoorbell();
}

llvm::Expected<bool>
RPCServerTy::isDeviceUsingRPC(plugin::GenericDeviceTy &Device,
                              plugin::GenericGlobalHandlerTy &Handler,
                              plugin::DeviceImageTy &Image) {
  return Handler.isSymbolInImage(Device, Image, "__llvm_rpc_client");
}

Error RPCServerTy::initDevice(plugin::GenericDeviceTy &Device,
                              plugin::GenericGlobalHandlerTy &Handler,
                              plugin::DeviceImageTy &Image) {
  std::lock_guard<decltype(BufferMutex)> Lock(BufferMutex);
  int32_t DeviceId = Device.getDeviceId();
  uint64_t NumPorts =
      std::min(Device.requestedRPCPortCount(), rpc::MAX_PORT_COUNT);
  void *RPCBuffer = Buffers[DeviceId];
  if (!RPCBuffer) {
    // The buffer is host memory the device accesses, so allocate it in a
    // context of the server's own that groups the device.
    plugin::GenericDeviceTy *ContextDevices[] = {&Device};
    auto ContextOrErr = Device.Plugin.createPluginContext(ContextDevices);
    if (!ContextOrErr)
      return ContextOrErr.takeError();
    Contexts[DeviceId] = std::move(*ContextOrErr);

    auto RPCBufferOrErr = Contexts[DeviceId]->allocateHost(
        rpc::Server::allocation_size(Device.getRPCNumLanes(), NumPorts),
        /*Alignment=*/0);
    if (!RPCBufferOrErr)
      return joinErrors(RPCBufferOrErr.takeError(),
                        releaseDeviceBuffer(DeviceId));

    RPCBuffer = *RPCBufferOrErr;
    if (!RPCBuffer)
      return joinErrors(
          plugin::Plugin::error(error::ErrorCode::UNKNOWN,
                                "failed to initialize RPC server for device %d",
                                DeviceId),
          releaseDeviceBuffer(DeviceId));
    Buffers[DeviceId] = RPCBuffer;

    // The doorbell is used by AMDGPU targets to let the server thread be
    // descheduled. It is optional and will be ignored if the fields are null.
    rpc::Doorbell Doorbell{};
    if (auto Err = Device.Plugin.initRPCDoorbell(
            Doorbell.value, Doorbell.mailbox, Doorbell.event_id))
      return joinErrors(std::move(Err), releaseDeviceBuffer(DeviceId));

    auto *DoorbellPtr = reinterpret_cast<rpc::Doorbell *>(
        static_cast<uint8_t *>(RPCBuffer) + rpc::Server::doorbell_offset());
    std::memcpy(DoorbellPtr, &Doorbell, sizeof(rpc::Doorbell));

    Devices[DeviceId] = &Device;
  }

  // Each image has its own client that must point at the shared buffer.
  plugin::GlobalTy ClientGlobal("__llvm_rpc_client", sizeof(rpc::Client));
  if (auto Err =
          Handler.getGlobalMetadataFromDevice(Device, Image, ClientGlobal))
    return Err;

  rpc::Client client(NumPorts, RPCBuffer);
  if (auto Err = Device.dataSubmit(ClientGlobal.getPtr(), &client,
                                   sizeof(rpc::Client), nullptr))
    return Err;

  return Error::success();
}

Error RPCServerTy::releaseDeviceBuffer(int32_t DeviceId) {
  std::unique_ptr<plugin::PluginContextTy> Context =
      std::move(Contexts[DeviceId]);
  void *Buffer = Buffers[DeviceId];
  Buffers[DeviceId] = nullptr;
  Devices[DeviceId] = nullptr;
  if (!Context)
    return Error::success();

  Error Err = Buffer ? Context->deallocateHost(Buffer) : Error::success();
  Context->releaseMemoryManagers();
  return joinErrors(std::move(Err), Context->deinit());
}

Error RPCServerTy::deinitDevice(plugin::GenericDeviceTy &Device) {
  std::lock_guard<decltype(BufferMutex)> Lock(BufferMutex);
  // Flush any requests the device may have pushed before being deinitialized.
  if (void *Buffer = Buffers[Device.getDeviceId()])
    flushServer(Device, Buffer, Callbacks);
  return releaseDeviceBuffer(Device.getDeviceId());
}

void RPCServerTy::flushDevice(plugin::GenericDeviceTy &Device) {
  std::lock_guard<decltype(BufferMutex)> Lock(BufferMutex);
  if (void *Buffer = Buffers[Device.getDeviceId()])
    flushServer(Device, Buffer, Callbacks);
}

void RPCServerTy::registerCallback(RPCServerCallbackTy FnPtr) {
  std::lock_guard<decltype(BufferMutex)> Lock(BufferMutex);
  Callbacks.insert(FnPtr);
}

void RPCServerTy::setSleepFunction(std::function<void()> Sleep,
                                   std::function<void()> Wake) {
  // Only called from 'initDevice', already under the BufferMutex lock.
  Thread->SleepFunction = std::move(Sleep);
  Thread->WakeFunction = std::move(Wake);
}
