//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_EXECUTIONENGINE_ORC_INPROCESSPGO_H
#define LLVM_EXECUTIONENGINE_ORC_INPROCESSPGO_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/ReOptimizeLayer.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/MemoryBuffer.h"
#include <memory>
#include <string>
#include <vector>

namespace llvm {
class Module;

namespace orc {

/// Locates the profile data of an instrumented function.
struct ProfileData {
  /// The PGO name of the function.
  std::string FuncName;

  /// The name of the global that holds the data in the module.
  std::string SymbolName;
};

/// A module instrumented for edge profiling, plus the locations of its
/// profile data.
struct InstrumentedModule {
  ThreadSafeModule TSM;
  std::vector<ProfileData> ProfileData;
};

/// Instruments M with edge profile counters and returns the locations of its
/// profile data. If M has no target triple, the target of ES is used.
LLVM_ABI std::vector<ProfileData> instrumentModule(ExecutionSession &ES,
                                                   Module &M);

/// Returns an instrumented copy of TSM, which is left unmodified.
LLVM_ABI Expected<InstrumentedModule>
instrumentModule(ExecutionSession &ES, const ThreadSafeModule &TSM);

/// Collects the profile of the functions described by Data, which must be
/// defined in JD and in the current process.
///
/// Returns the profile in the format that PGOInstrumentationUse reads. The
/// counts are approximate, as counters may be updated while they are read.
LLVM_ABI Expected<std::unique_ptr<MemoryBuffer>>
collectProfile(ExecutionSession &ES, JITDylib &JD, ArrayRef<ProfileData> Data);

/// Annotates M with Profile, which must have been collected for IR matching M.
LLVM_ABI Error applyProfile(Module &M, const MemoryBuffer &Profile);

/// Returns a copy of TSM annotated with Profile.
LLVM_ABI Expected<ThreadSafeModule> applyProfile(const ThreadSafeModule &TSM,
                                                 const MemoryBuffer &Profile);

/// Hooks for ReOptimizeLayer that recompile a unit with the default O2
/// pipeline and the profile collected from its instrumented first version,
/// once the unit has been called ReOptimizeLayer::CallCountThreshold times.
///
/// Recompilation runs in the thread that makes the triggering call. The first
/// version is removed once no thread is running it and the new version is
/// called again, unless the module uses the address of one of its functions,
/// makes a musttail call to a function of the module, or the recompiled
/// module does not define all the symbols of the unit anymore.
///
/// The state of this object lives as long as its hooks, so the object can be
/// destroyed while they are installed.
class LLVM_ABI ProfileGuidedReoptimizer {
public:
  ProfileGuidedReoptimizer();
  ~ProfileGuidedReoptimizer();

  /// Returns the number of units that have been reoptimized.
  size_t getNumReoptimizations();

  /// Returns the number of first versions that are still kept.
  size_t getNumFirstVersions();

  ReOptimizeLayer::AddProfilerFunc addProfilerFunc();
  ReOptimizeLayer::ReOptimizeFunc reoptimizeFunc();

private:
  struct State;
  std::weak_ptr<State> S;
};

} // end namespace orc
} // end namespace llvm

#endif // LLVM_EXECUTIONENGINE_ORC_INPROCESSPGO_H
