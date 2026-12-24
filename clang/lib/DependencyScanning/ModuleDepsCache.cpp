//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/DependencyScanning/ModuleDepsCache.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Serialization/ModuleFile.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/HashBuilder.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>

using namespace clang;
using namespace dependencies;

std::string InvocationModuleDeps::getKey(const serialization::ModuleFile &MF) {
  std::string Key;
  llvm::raw_string_ostream OS(Key);
  OS << MF.FileName.str() << '\0' << MF.Size << '\0' << MF.ModTime << '\0'
     << llvm::toHex(MF.Signature);
  return Key;
}

std::shared_ptr<const ModuleDeps>
InvocationModuleDeps::lookup(const serialization::ModuleFile &MF) const {
  std::string Key = getKey(MF);
  std::shared_lock<std::shared_mutex> Lock(Mutex);
  auto It = Entries.find(Key);
  return It == Entries.end() ? nullptr : It->second;
}

std::shared_ptr<const ModuleDeps>
InvocationModuleDeps::add(const serialization::ModuleFile &MF,
                          std::shared_ptr<const ModuleDeps> MD) {
  std::string Key = getKey(MF);
  std::unique_lock<std::shared_mutex> Lock(Mutex);
  return Entries.try_emplace(Key, std::move(MD)).first->second;
}

ModuleDepsCache::InvocationKey
ModuleDepsCache::getKey(const CompilerInvocation &Invocation,
                        StringRef WorkingDirectory) {
  llvm::HashBuilder<llvm::TruncatedBLAKE3<16>, llvm::endianness::native>
      HashBuilder;

  // The working directory affects path canonicalization and whether it can be
  // ignored by module builds.
  HashBuilder.add(WorkingDirectory);

  // TODO: The per-TU options are reset, including the inputs, so their kinds
  //   are not part of this. The language options mostly represent the language
  //   of the inputs, but this may not be entirely sound.
  SmallString<0> ArgVec;
  ArgVec.reserve(4096);
  Invocation.generateCC1CommandLine([&](const Twine &Arg) {
    Arg.toVector(ArgVec);
    ArgVec.push_back('\0');
  });
  HashBuilder.add(ArgVec);

  return HashBuilder.final();
}

std::shared_ptr<InvocationModuleDeps>
ModuleDepsCache::getOrCreate(const CompilerInvocation &Invocation,
                             StringRef WorkingDirectory) {
  InvocationKey Key = getKey(Invocation, WorkingDirectory);
  std::shared_ptr<InvocationModuleDeps> Result;
  // Destroyed after releasing the lock, since it may take a while.
  std::vector<std::shared_ptr<InvocationModuleDeps>> Pruned;
  {
    std::lock_guard<std::mutex> Lock(Mutex);
    InvocationEntry &Entry = Invocations[Key];
    Entry.LastUse = ++UseCounter;
    Result = Entry.Deps;
    if (!Result) {
      Result = Entry.Deps = std::make_shared<InvocationModuleDeps>();
      // The number of invocations only grows here, so this is the only place
      // that needs to prune. The new one is held by \c Result, so it stays.
      pruneInvocations(Pruned);
    }
  }
  return Result;
}

void ModuleDepsCache::pruneInvocations(
    std::vector<std::shared_ptr<InvocationModuleDeps>> &Pruned) {
  // References to an \c InvocationModuleDeps are only created under the lock,
  // so an idle invocation stays idle until we release the lock. Other
  // references may concurrently go away, which only makes this conservative.
  std::vector<std::map<InvocationKey, InvocationEntry>::iterator> Idle;
  for (auto It = Invocations.begin(), End = Invocations.end(); It != End; ++It)
    if (It->second.Deps.use_count() == 1)
      Idle.push_back(It);

  // Keep up to two idle invocations per worker. Translation units of the same
  // invocation are typically scanned back to back, so one per worker would
  // mostly do. The second one gives slack to builds that interleave scanning
  // of multiple build targets, and to serial builds, where an invocation is
  // momentarily idle between one of its translation units finishing and the
  // next one starting.
  //
  // The number of workers is the peak number of workers of the service that
  // existed at the same time. It approximates how many translation units are
  // scanned in parallel, and unlike the current number of workers, it isn't
  // affected by build systems destroying their workers between builds and
  // lazily creating them again, which would otherwise prune everything.
  //
  // The invocation that was just created is held by the caller for now, but it
  // is the most recently used one once it's released, so leave room for it.
  size_t MaxIdle =
      size_t(std::max(PeakNumWorkers.load(std::memory_order_relaxed), 1u)) * 2 -
      1;
  if (Idle.size() <= MaxIdle)
    return;

  size_t NumToPrune = Idle.size() - MaxIdle;
  auto ByLastUse = [](const auto &LHS, const auto &RHS) {
    return LHS->second.LastUse < RHS->second.LastUse;
  };
  std::nth_element(Idle.begin(), Idle.begin() + (NumToPrune - 1), Idle.end(),
                   ByLastUse);
  for (size_t I = 0; I != NumToPrune; ++I) {
    Pruned.push_back(std::move(Idle[I]->second.Deps));
    Invocations.erase(Idle[I]);
  }
}

size_t ModuleDepsCache::getNumInvocations() {
  std::lock_guard<std::mutex> Lock(Mutex);
  return Invocations.size();
}
