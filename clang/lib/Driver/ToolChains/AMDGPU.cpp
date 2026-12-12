//===--- AMDGPU.cpp - AMDGPU ToolChain Implementations ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "HIPAMD.h"
#include "clang/Basic/TargetID.h"
#include "clang/Config/config.h"
#include "clang/Driver/CommonArgs.h"
#include "clang/Driver/Compilation.h"
#include "clang/Driver/Driver.h"
#include "clang/Driver/InputInfo.h"
#include "clang/Driver/SanitizerArgs.h"
#include "clang/Options/Options.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"
#include "llvm/TargetParser/Host.h"
#include <optional>
#include <system_error>

using namespace clang::driver;
using namespace clang::driver::tools;
using namespace clang::driver::toolchains;
using namespace clang;
using namespace llvm::opt;

RocmInstallationDetector::CommonBitcodeLibsPreferences::
    CommonBitcodeLibsPreferences(const Driver &D,
                                 const llvm::opt::ArgList &DriverArgs,
                                 StringRef GPUArch,
                                 const Action::OffloadKind DeviceOffloadingKind,
                                 const bool NeedsASanRT)
    : ABIVer(DeviceLibABIVersion::fromCodeObjectVersion(
          tools::getAMDGPUCodeObjectVersion(D, DriverArgs))) {
  const auto Kind = llvm::AMDGPU::parseArchAMDGCN(GPUArch);
  const llvm::AMDGPU::AMDGPUFeatureBitset &Features =
      llvm::AMDGPU::getFeatureBitset(Kind);

  IsOpenMP = DeviceOffloadingKind == Action::OFK_OpenMP;

  const bool HasWave32 = Features.test(llvm::AMDGPU::FEAT_SUPPORTS_WAVE32);
  Wave64 =
      !HasWave32 || DriverArgs.hasFlag(options::OPT_mwavefrontsize64,
                                       options::OPT_mno_wavefrontsize64, false);

  const bool IsKnownOffloading = DeviceOffloadingKind == Action::OFK_OpenMP ||
                                 DeviceOffloadingKind == Action::OFK_HIP;

  // Default to enabling f32 denormals on subtargets where fma is fast with
  // denormals
  const bool DefaultDAZ =
      (Kind == llvm::AMDGPU::GK_NONE)
          ? false
          : !(Features.test(llvm::AMDGPU::FEAT_FAST_FMAF) &&
              Features.test(llvm::AMDGPU::FEAT_FAST_DENORMAL_F32));
  // TODO: There are way too many flags that change this. Do we need to
  // check them all?
  DAZ = IsKnownOffloading
            ? DriverArgs.hasFlag(options::OPT_fgpu_flush_denormals_to_zero,
                                 options::OPT_fno_gpu_flush_denormals_to_zero,
                                 DefaultDAZ)
            : DriverArgs.hasArg(options::OPT_cl_denorms_are_zero) || DefaultDAZ;

  FiniteOnly = DriverArgs.hasArg(options::OPT_cl_finite_math_only) ||
               DriverArgs.hasFlag(options::OPT_ffinite_math_only,
                                  options::OPT_fno_finite_math_only, false);

  UnsafeMathOpt =
      DriverArgs.hasArg(options::OPT_cl_unsafe_math_optimizations) ||
      DriverArgs.hasFlag(options::OPT_funsafe_math_optimizations,
                         options::OPT_fno_unsafe_math_optimizations, false);

  FastRelaxedMath = DriverArgs.hasArg(options::OPT_cl_fast_relaxed_math) ||
                    DriverArgs.hasFlag(options::OPT_ffast_math,
                                       options::OPT_fno_fast_math, false);

  // GPU Sanitizer currently only supports ASan and is enabled through host
  // ASan.
  GPUSan = (DriverArgs.hasFlag(options::OPT_fgpu_sanitize,
                               options::OPT_fno_gpu_sanitize, true) &&
            NeedsASanRT);
}

void RocmInstallationDetector::scanLibDevicePath(llvm::StringRef Path) {
  assert(!Path.empty());

  const StringRef Suffix(".bc");
  const StringRef Suffix2(".amdgcn.bc");

  std::error_code EC;
  for (llvm::vfs::directory_iterator LI = D.getVFS().dir_begin(Path, EC), LE;
       !EC && LI != LE; LI = LI.increment(EC)) {
    StringRef FilePath = LI->path();
    StringRef FileName = llvm::sys::path::filename(FilePath);
    if (!FileName.ends_with(Suffix))
      continue;

    StringRef BaseName;
    if (FileName.ends_with(Suffix2))
      BaseName = FileName.drop_back(Suffix2.size());
    else if (FileName.ends_with(Suffix))
      BaseName = FileName.drop_back(Suffix.size());

    const StringRef ABIVersionPrefix = "oclc_abi_version_";
    if (BaseName == "ocml") {
      OCML = FilePath;
    } else if (BaseName == "ockl") {
      OCKL = FilePath;
    } else if (BaseName == "opencl") {
      OpenCL = FilePath;
    } else if (BaseName == "asanrtl") {
      AsanRTL = FilePath;
    } else if (BaseName == "oclc_finite_only_off") {
      FiniteOnly.Off = FilePath;
    } else if (BaseName == "oclc_finite_only_on") {
      FiniteOnly.On = FilePath;
    } else if (BaseName == "oclc_unsafe_math_on") {
      UnsafeMath.On = FilePath;
    } else if (BaseName == "oclc_unsafe_math_off") {
      UnsafeMath.Off = FilePath;
    } else if (BaseName == "oclc_wavefrontsize64_on") {
      WavefrontSize64.On = FilePath;
    } else if (BaseName == "oclc_wavefrontsize64_off") {
      WavefrontSize64.Off = FilePath;
    } else if (BaseName.starts_with(ABIVersionPrefix)) {
      unsigned ABIVersionNumber;
      if (BaseName.drop_front(ABIVersionPrefix.size())
              .getAsInteger(/*Redex=*/0, ABIVersionNumber))
        continue;
      ABIVersionMap[ABIVersionNumber] = FilePath.str();
    } else {
      // Process all bitcode filenames that look like
      // ocl_isa_version_XXX.amdgcn.bc
      const StringRef DeviceLibPrefix = "oclc_isa_version_";
      if (!BaseName.starts_with(DeviceLibPrefix))
        continue;

      StringRef IsaVersionNumber =
        BaseName.drop_front(DeviceLibPrefix.size());

      llvm::Twine GfxName = Twine("gfx") + IsaVersionNumber;
      SmallString<8> Tmp;
      LibDeviceMap.insert({GfxName.toStringRef(Tmp), FilePath.str()});
    }
  }
}

// Parse and extract version numbers from `.hipVersion`. Return `true` if
// the parsing fails.
bool RocmInstallationDetector::parseHIPVersionFile(llvm::StringRef V) {
  SmallVector<StringRef, 4> VersionParts;
  V.split(VersionParts, '\n');
  unsigned Major = ~0U;
  unsigned Minor = ~0U;
  for (auto Part : VersionParts) {
    auto Splits = Part.rtrim().split('=');
    if (Splits.first == "HIP_VERSION_MAJOR") {
      if (Splits.second.getAsInteger(0, Major))
        return true;
    } else if (Splits.first == "HIP_VERSION_MINOR") {
      if (Splits.second.getAsInteger(0, Minor))
        return true;
    } else if (Splits.first == "HIP_VERSION_PATCH")
      VersionPatch = Splits.second.str();
  }
  if (Major == ~0U || Minor == ~0U)
    return true;
  VersionMajorMinor = llvm::VersionTuple(Major, Minor);
  DetectedVersion =
      (Twine(Major) + "." + Twine(Minor) + "." + VersionPatch).str();
  return false;
}

/// \returns a list of candidate directories for ROCm installation, which is
/// cached and populated only once.
const SmallVectorImpl<RocmInstallationDetector::Candidate> &
RocmInstallationDetector::getInstallationPathCandidates() {

  // Return the cached candidate list if it has already been populated.
  if (!ROCmSearchDirs.empty())
    return ROCmSearchDirs;

  auto DoPrintROCmSearchDirs = [&]() {
    if (PrintROCmSearchDirs)
      for (auto Cand : ROCmSearchDirs) {
        llvm::errs() << "ROCm installation search path: " << Cand.Path << '\n';
      }
  };

  // For candidate specified by --rocm-path we do not do strict check, i.e.,
  // checking existence of HIP version file and device library files.
  if (!RocmPathArg.empty()) {
    ROCmSearchDirs.emplace_back(RocmPathArg.str());
    DoPrintROCmSearchDirs();
    return ROCmSearchDirs;
  } else if (std::optional<std::string> RocmPathEnv =
                 llvm::sys::Process::GetEnv("ROCM_PATH")) {
    if (!RocmPathEnv->empty()) {
      ROCmSearchDirs.emplace_back(std::move(*RocmPathEnv));
      DoPrintROCmSearchDirs();
      return ROCmSearchDirs;
    }
  }

  // Try to find relative to the compiler binary.
  StringRef InstallDir = D.Dir;

  // Check both a normal Unix prefix position of the clang binary, as well as
  // the Windows-esque layout the ROCm packages use with the host architecture
  // subdirectory of bin.
  auto DeduceROCmPath = [](StringRef ClangPath) {
    // Strip off directory (usually bin)
    StringRef ParentDir = llvm::sys::path::parent_path(ClangPath);
    StringRef ParentName = llvm::sys::path::filename(ParentDir);

    // Some builds use bin/{host arch}, so go up again.
    if (ParentName == "bin") {
      ParentDir = llvm::sys::path::parent_path(ParentDir);
      ParentName = llvm::sys::path::filename(ParentDir);
    }

    // Some versions of the rocm llvm package install to /opt/rocm/llvm/bin
    // Some versions of the aomp package install to /opt/rocm/aomp/bin
    if (ParentName == "llvm" || ParentName.starts_with("aomp")) {
      ParentDir = llvm::sys::path::parent_path(ParentDir);
      ParentName = llvm::sys::path::filename(ParentDir);

      // Some versions of the rocm llvm package install to
      // /opt/rocm/lib/llvm/bin, so also back up if within the lib dir still
      if (ParentName == "lib")
        ParentDir = llvm::sys::path::parent_path(ParentDir);
    }

    return Candidate(ParentDir.str(), /*StrictChecking=*/true);
  };

  // Deduce ROCm path by the path used to invoke clang. Do not resolve symbolic
  // link of clang itself.
  ROCmSearchDirs.emplace_back(DeduceROCmPath(InstallDir));

  // Deduce ROCm path by the real path of the invoked clang, resolving symbolic
  // link of clang itself.
  llvm::SmallString<256> RealClangPath;
  llvm::sys::fs::real_path(D.getDriverProgramPath(), RealClangPath);
  auto ParentPath = llvm::sys::path::parent_path(RealClangPath);
  if (ParentPath != InstallDir)
    ROCmSearchDirs.emplace_back(DeduceROCmPath(ParentPath));

  // Device library may be installed in clang or resource directory.
  auto ClangRoot = llvm::sys::path::parent_path(InstallDir);
  auto RealClangRoot = llvm::sys::path::parent_path(ParentPath);
  ROCmSearchDirs.emplace_back(ClangRoot.str(), /*StrictChecking=*/true);
  if (RealClangRoot != ClangRoot)
    ROCmSearchDirs.emplace_back(RealClangRoot.str(), /*StrictChecking=*/true);
  ROCmSearchDirs.emplace_back(D.ResourceDir,
                              /*StrictChecking=*/true);

  ROCmSearchDirs.emplace_back(D.SysRoot + "/opt/rocm",
                              /*StrictChecking=*/true);

  // Find the latest /opt/rocm-{release} directory.
  std::error_code EC;
  std::string LatestROCm;
  llvm::VersionTuple LatestVer;
  // Get ROCm version from ROCm directory name.
  auto GetROCmVersion = [](StringRef DirName) {
    llvm::VersionTuple V;
    std::string VerStr = DirName.drop_front(strlen("rocm-")).str();
    // The ROCm directory name follows the format of
    // rocm-{major}.{minor}.{subMinor}[-{build}]
    llvm::replace(VerStr, '-', '.');
    V.tryParse(VerStr);
    return V;
  };
  for (llvm::vfs::directory_iterator
           File = D.getVFS().dir_begin(D.SysRoot + "/opt", EC),
           FileEnd;
       File != FileEnd && !EC; File.increment(EC)) {
    llvm::StringRef FileName = llvm::sys::path::filename(File->path());
    if (!FileName.starts_with("rocm-"))
      continue;
    if (LatestROCm.empty()) {
      LatestROCm = FileName.str();
      LatestVer = GetROCmVersion(LatestROCm);
      continue;
    }
    auto Ver = GetROCmVersion(FileName);
    if (LatestVer < Ver) {
      LatestROCm = FileName.str();
      LatestVer = Ver;
    }
  }
  if (!LatestROCm.empty())
    ROCmSearchDirs.emplace_back(D.SysRoot + "/opt/" + LatestROCm,
                                /*StrictChecking=*/true);

  ROCmSearchDirs.emplace_back(D.SysRoot + "/usr/local",
                              /*StrictChecking=*/true);
  ROCmSearchDirs.emplace_back(D.SysRoot + "/usr",
                              /*StrictChecking=*/true);

  DoPrintROCmSearchDirs();
  return ROCmSearchDirs;
}

RocmInstallationDetector::RocmInstallationDetector(
    const Driver &D, const llvm::Triple &HostTriple,
    const llvm::opt::ArgList &Args, bool DetectHIPRuntime)
    : D(D) {
  Verbose = Args.hasArg(options::OPT_v);
  RocmPathArg = Args.getLastArgValue(options::OPT_rocm_path_EQ);
  PrintROCmSearchDirs = Args.hasArg(options::OPT_print_rocm_search_dirs);
  RocmDeviceLibPathArg =
      Args.getAllArgValues(options::OPT_rocm_device_lib_path_EQ);
  HIPPathArg = Args.getLastArgValue(options::OPT_hip_path_EQ);
  HIPStdParPathArg = Args.getLastArgValue(options::OPT_hipstdpar_path_EQ);
  HasHIPStdParLibrary =
    !HIPStdParPathArg.empty() && D.getVFS().exists(HIPStdParPathArg +
                                                   "/hipstdpar_lib.hpp");
  HIPRocThrustPathArg =
      Args.getLastArgValue(options::OPT_hipstdpar_thrust_path_EQ);
  HasRocThrustLibrary = !HIPRocThrustPathArg.empty() &&
                        D.getVFS().exists(HIPRocThrustPathArg + "/thrust");
  HIPRocPrimPathArg = Args.getLastArgValue(options::OPT_hipstdpar_prim_path_EQ);
  HasRocPrimLibrary = !HIPRocPrimPathArg.empty() &&
                      D.getVFS().exists(HIPRocPrimPathArg + "/rocprim");

  if (auto *A = Args.getLastArg(options::OPT_hip_version_EQ)) {
    HIPVersionArg = A->getValue();
    unsigned Major = ~0U;
    unsigned Minor = ~0U;
    SmallVector<StringRef, 3> Parts;
    HIPVersionArg.split(Parts, '.');
    if (!Parts.empty())
      Parts[0].getAsInteger(0, Major);
    if (Parts.size() > 1)
      Parts[1].getAsInteger(0, Minor);
    if (Parts.size() > 2)
      VersionPatch = Parts[2].str();
    if (VersionPatch.empty())
      VersionPatch = "0";
    if (Major != ~0U && Minor == ~0U)
      Minor = 0;
    if (Major == ~0U || Minor == ~0U)
      D.Diag(diag::err_drv_invalid_value)
          << A->getAsString(Args) << HIPVersionArg;

    VersionMajorMinor = llvm::VersionTuple(Major, Minor);
    DetectedVersion =
        (Twine(Major) + "." + Twine(Minor) + "." + VersionPatch).str();
  } else {
    VersionPatch = DefaultVersionPatch;
    VersionMajorMinor =
        llvm::VersionTuple(DefaultVersionMajor, DefaultVersionMinor);
    DetectedVersion = (Twine(DefaultVersionMajor) + "." +
                       Twine(DefaultVersionMinor) + "." + VersionPatch)
                          .str();
  }

  if (DetectHIPRuntime)
    detectHIPRuntime(HostTriple);
}

void RocmInstallationDetector::detectDeviceLibrary() {
  assert(LibDevicePath.empty());

  if (!RocmDeviceLibPathArg.empty())
    LibDevicePath = RocmDeviceLibPathArg.back();
  else if (std::optional<std::string> LibPathEnv =
               llvm::sys::Process::GetEnv("HIP_DEVICE_LIB_PATH"))
    LibDevicePath = std::move(*LibPathEnv);

  auto &FS = D.getVFS();
  if (!LibDevicePath.empty()) {
    // Maintain compatability with HIP flag/envvar pointing directly at the
    // bitcode library directory. This points directly at the library path instead
    // of the rocm root installation.
    if (!FS.exists(LibDevicePath))
      return;

    scanLibDevicePath(LibDevicePath);
    HasDeviceLibrary = allGenericLibsValid() && !LibDeviceMap.empty();
    return;
  }

  // Check device library exists at the given path.
  auto CheckDeviceLib = [&](StringRef Path, bool StrictChecking) {
    bool CheckLibDevice = (!NoBuiltinLibs || StrictChecking);
    if (CheckLibDevice && !FS.exists(Path))
      return false;

    scanLibDevicePath(Path);

    if (!NoBuiltinLibs) {
      // Check that the required non-target libraries are all available.
      if (!allGenericLibsValid())
        return false;

      // Check that we have found at least one libdevice that we can link in
      // if -nobuiltinlib hasn't been specified.
      if (LibDeviceMap.empty())
        return false;
    }
    return true;
  };

  // Find device libraries in <LLVM_DIR>/lib/clang/<ver>/lib/amdgcn/bitcode
  LibDevicePath = D.ResourceDir;
  llvm::sys::path::append(LibDevicePath, CLANG_INSTALL_LIBDIR_BASENAME,
                          "amdgcn", "bitcode");
  HasDeviceLibrary = CheckDeviceLib(LibDevicePath, true);
  if (HasDeviceLibrary)
    return;

  // Find device libraries in a legacy ROCm directory structure
  // ${ROCM_ROOT}/amdgcn/bitcode/*
  auto &ROCmDirs = getInstallationPathCandidates();
  for (const auto &Candidate : ROCmDirs) {
    LibDevicePath = Candidate.Path;
    llvm::sys::path::append(LibDevicePath, "amdgcn", "bitcode");
    HasDeviceLibrary = CheckDeviceLib(LibDevicePath, Candidate.StrictChecking);
    if (HasDeviceLibrary)
      return;
  }
}

void RocmInstallationDetector::detectHIPRuntime(
    const llvm::Triple &HostTriple) {
  SmallVector<Candidate, 4> HIPSearchDirs;
  if (!HIPPathArg.empty())
    HIPSearchDirs.emplace_back(HIPPathArg.str());
  else if (std::optional<std::string> HIPPathEnv =
               llvm::sys::Process::GetEnv("HIP_PATH")) {
    if (!HIPPathEnv->empty())
      HIPSearchDirs.emplace_back(std::move(*HIPPathEnv));
  }
  if (HIPSearchDirs.empty())
    HIPSearchDirs.append(getInstallationPathCandidates());
  auto &FS = D.getVFS();

  for (const auto &Candidate : HIPSearchDirs) {
    InstallPath = Candidate.Path;
    if (InstallPath.empty() || !FS.exists(InstallPath))
      continue;

    BinPath = InstallPath;
    llvm::sys::path::append(BinPath, "bin");
    IncludePath = InstallPath;
    llvm::sys::path::append(IncludePath, "include");

    // ROCm's lib path is the place where the amdhsa64 library is located.
    // Probe for it and fallback to /rocm/lib if we cannot find it.
    StringRef LibAmdHip64 =
        HostTriple.isOSMSVCRT() ? "amdhip64.lib" : "libamdhip64.so";
    LibPath.clear();
    for (StringRef LibPathSuffix : {"lib", "lib64"}) {
      SmallString<0> LibAmdHip64Location;
      llvm::sys::path::append(LibAmdHip64Location, InstallPath, LibPathSuffix,
                              LibAmdHip64);
      if (FS.exists(LibAmdHip64Location)) {
        llvm::sys::path::append(LibPath, InstallPath, LibPathSuffix);
        break;
      }
    }

    if (LibPath.empty())
      llvm::sys::path::append(LibPath, InstallPath, "lib");

    SharePath = InstallPath;
    llvm::sys::path::append(SharePath, "share");

    // Get parent of InstallPath and append "share"
    SmallString<0> ParentSharePath = llvm::sys::path::parent_path(InstallPath);
    llvm::sys::path::append(ParentSharePath, "share");

    auto Append = [](SmallString<0> &path, const Twine &a, const Twine &b = "",
                     const Twine &c = "", const Twine &d = "") {
      SmallString<0> newpath = path;
      llvm::sys::path::append(newpath, a, b, c, d);
      return newpath;
    };
    // If HIP version file can be found and parsed, use HIP version from there.
    std::vector<SmallString<0>> VersionFilePaths = {
        Append(SharePath, "hip", "version"),
        InstallPath != D.SysRoot + "/usr/local"
            ? Append(ParentSharePath, "hip", "version")
            : SmallString<0>(),
        Append(BinPath, ".hipVersion")};

    for (const auto &VersionFilePath : VersionFilePaths) {
      if (VersionFilePath.empty())
        continue;
      llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> VersionFile =
          FS.getBufferForFile(VersionFilePath);
      if (!VersionFile)
        continue;
      if (HIPVersionArg.empty() && VersionFile)
        if (parseHIPVersionFile((*VersionFile)->getBuffer()))
          continue;

      HasHIPRuntime = true;
      return;
    }
    // Otherwise, if -rocm-path is specified (no strict checking), use the
    // default HIP version or specified by --hip-version.
    if (!Candidate.StrictChecking) {
      HasHIPRuntime = true;
      return;
    }
  }
  HasHIPRuntime = false;
}

void RocmInstallationDetector::print(raw_ostream &OS) const {
  if (hasHIPRuntime())
    OS << "Found HIP installation: " << InstallPath << ", version "
       << DetectedVersion << '\n';
}

void RocmInstallationDetector::AddHIPIncludeArgs(const ArgList &DriverArgs,
                                                 ArgStringList &CC1Args) const {
  bool UsesRuntimeWrapper = VersionMajorMinor > llvm::VersionTuple(3, 5) &&
                            !DriverArgs.hasArg(options::OPT_nohipwrapperinc);
  bool HasHipStdPar = DriverArgs.hasArg(options::OPT_hipstdpar);

  if (DriverArgs.hasFlag(options::OPT_foffload_via_llvm,
                         options::OPT_fno_offload_via_llvm, false))
    return;

  if (!DriverArgs.hasArg(options::OPT_nobuiltininc)) {
    // HIP header includes standard library wrapper headers under clang
    // cuda_wrappers directory. Since these wrapper headers include_next
    // standard C++ headers, whereas libc++ headers include_next other clang
    // headers. The include paths have to follow this order:
    // - wrapper include path
    // - standard C++ include path
    // - other clang include path
    // Since standard C++ and other clang include paths are added in other
    // places after this function, here we only need to make sure wrapper
    // include path is added.
    //
    // ROCm 3.5 does not fully support the wrapper headers. Therefore it needs
    // a workaround.
    SmallString<128> P(D.ResourceDir);
    if (UsesRuntimeWrapper)
      llvm::sys::path::append(P, "include", "cuda_wrappers");
    CC1Args.push_back("-internal-isystem");
    CC1Args.push_back(DriverArgs.MakeArgString(P));
  }

  const auto AddAfter = [&](StringRef Path) {
    CC1Args.append({"-idirafter", DriverArgs.MakeArgStringRef(Path)});
  };
  SmallString<128> HipcclInc(getIncludePath());
  llvm::sys::path::append(HipcclInc, "hipccl");
  if (HasHipStdPar) {
    if (HasRocThrustLibrary)
      AddAfter(HIPRocThrustPathArg);
    if (HasRocPrimLibrary)
      AddAfter(HIPRocPrimPathArg);
  }

  const auto HandleHipStdPar = [&]() {
    StringRef Inc = getIncludePath();
    auto &FS = D.getVFS();
    auto ExistsInSDK = [&](StringRef Sub) {
      return FS.exists(StringRef(HipcclInc) + Sub) || FS.exists(Inc + Sub);
    };

    SmallVector<const char *, 3> ForwarderPaths;
    if (hasHIPStdParLibrary()) {
      ForwarderPaths.push_back(DriverArgs.MakeArgString(HIPStdParPathArg));
    } else {
      constexpr llvm::StringLiteral ForwarderSubdir =
          "/thrust/system/hip/hipstdpar";
      ForwarderPaths.push_back(
          DriverArgs.MakeArgString(HipcclInc + ForwarderSubdir));
      if (HasRocThrustLibrary)
        ForwarderPaths.push_back(DriverArgs.MakeArgString(
            HIPRocThrustPathArg + "/system/hip/hipstdpar"));
      ForwarderPaths.push_back(DriverArgs.MakeArgString(Inc + ForwarderSubdir));

      // Keep the driver diagnostic while letting the frontend search in order.
      if (!HIPStdParPathArg.empty() ||
          llvm::none_of(ForwarderPaths, [&](StringRef Path) {
            return FS.exists(Path + "/hipstdpar_lib.hpp");
          })) {
        D.Diag(diag::err_drv_no_hipstdpar_lib);
        return;
      }
    }
    if (!HasRocThrustLibrary && !ExistsInSDK("/thrust")) {
      D.Diag(diag::err_drv_no_hipstdpar_thrust_lib);
      return;
    }
    if (!HasRocPrimLibrary && !ExistsInSDK("/rocprim")) {
      D.Diag(diag::err_drv_no_hipstdpar_prim_lib);
      return;
    }
    if (!HasRocThrustLibrary)
      AddAfter(SmallString<128>({Inc, "/thrust"}));
    if (!HasRocPrimLibrary)
      AddAfter(SmallString<128>({Inc, "/rocprim"}));
    for (const char *Path : ForwarderPaths)
      CC1Args.append({"-idirafter", Path});
    CC1Args.append({"-include", "hipstdpar_lib.hpp"});
  };

  if (!DriverArgs.hasFlag(options::OPT_offload_inc, options::OPT_no_offload_inc,
                          true)) {
    if (HasHipStdPar)
      HandleHipStdPar();

    return;
  }

  if (!hasHIPRuntime()) {
    D.Diag(diag::err_drv_no_hip_runtime);
    return;
  }

  // Prefer the newer HIPStdPar headers when both SDK layouts are installed.
  if (HasHipStdPar)
    AddAfter(HipcclInc);
  // The ROCm toolkit include path (e.g. /opt/rocm/include) is added later
  // by AddHIPIncludeArgsLate, which is called after C++ stdlib headers but
  // before C system headers. This positional ordering ensures ROCm headers
  // beat distro-installed HIP headers in /usr/include without breaking
  // C++ #include_next chains.

  // Ordinary HIP searches the unified layout after the existing SDK paths.
  if (!HasHipStdPar) {
    auto HipcclStatus = D.getVFS().status(HipcclInc);
    if (HipcclStatus && HipcclStatus->isDirectory())
      AddAfter(HipcclInc);
  }
  if (UsesRuntimeWrapper)
    CC1Args.append({"-include", "__clang_hip_runtime_wrapper.h"});
  if (HasHipStdPar)
    HandleHipStdPar();
}

void RocmInstallationDetector::AddHIPIncludeArgsLate(
    const ArgList &DriverArgs, ArgStringList &CC1Args) const {
  if (!DriverArgs.hasFlag(options::OPT_offload_inc, options::OPT_no_offload_inc,
                          true))
    return;
  if (!hasHIPRuntime())
    return;

  StringRef IncPath = getIncludePath();
  CC1Args.push_back("-internal-isystem");
  CC1Args.push_back(DriverArgs.MakeArgString(IncPath));
  SmallString<128> LibHipCxxPath(IncPath);
  llvm::sys::path::append(LibHipCxxPath, "libhipcxx");
  if (D.getVFS().exists(LibHipCxxPath)) {
    CC1Args.push_back("-internal-isystem");
    CC1Args.push_back(DriverArgs.MakeArgString(LibHipCxxPath));
  }
}

void amdgpu::Linker::ConstructJob(Compilation &C, const JobAction &JA,
                                  const InputInfo &Output,
                                  const InputInfoList &Inputs,
                                  const ArgList &Args,
                                  const char *LinkingOutput) const {
  std::string Linker = getToolChain().GetLinkerPath();
  ArgStringList CmdArgs;
  if (!Args.hasArg(options::OPT_r)) {
    CmdArgs.push_back("--no-undefined");
    CmdArgs.push_back("-shared");
  }

  if (Args.hasArg(options::OPT_hipstdpar))
    CmdArgs.push_back("-plugin-opt=-amdgpu-enable-hipstdpar");

  if (auto LTO = getToolChain().getLTOMode(Args); LTO != LTOK_None) {
    addLTOOptions(getToolChain(), Args, CmdArgs, Output, Inputs,
                  LTO == LTOK_Thin);
  } else if (Args.hasArg(options::OPT_mcpu_EQ)) {
    CmdArgs.push_back(Args.MakeArgString(
        "-plugin-opt=mcpu=" +
        getProcessorFromTargetID(getToolChain().getTriple(),
                                 Args.getLastArgValue(options::OPT_mcpu_EQ))));
  }
  addLinkerCompressDebugSectionsOption(getToolChain(), Args, CmdArgs);
  getToolChain().AddFilePathLibArgs(Args, CmdArgs);
  Args.AddAllArgs(CmdArgs, options::OPT_L);
  AddLinkerInputs(getToolChain(), Inputs, Args, CmdArgs, JA);

  // Always pass the target-id features to the LTO job.
  std::vector<StringRef> Features;
  getAMDGPUTargetFeatures(C.getDriver(), getToolChain().getEffectiveTriple(),
                          Args, Features);
  // Keep only the last selection for each feature so the linker receives the
  // same normalized list as Clang's target feature emission.
  auto UnifiedFeatures = unifyTargetFeatures(Features);
  if (!UnifiedFeatures.empty()) {
    CmdArgs.push_back(Args.MakeArgString("-plugin-opt=-mattr=" +
                                         llvm::join(UnifiedFeatures, ",")));
  }

  getToolChain().addProfileRTLibs(Args, CmdArgs);
  // FIXME: Device ASan is provided by the ROCm device library, not compiler-rt.
  if (!getToolChain().getSanitizerArgs(Args).needsAsanRt())
    addSanitizerRuntimes(getToolChain(), Args, CmdArgs, C);

  if (Args.hasArg(options::OPT_stdlib))
    CmdArgs.append({"-lc", "-lm"});
  if (Args.hasArg(options::OPT_startfiles)) {
    std::optional<std::string> IncludePath = getToolChain().getStdlibPath();
    if (!IncludePath)
      IncludePath = "/lib";
    SmallString<128> P(*IncludePath);
    llvm::sys::path::append(P, "crt1.o");
    CmdArgs.push_back(Args.MakeArgString(P));
  }

  CmdArgs.push_back("-o");
  CmdArgs.push_back(Output.getFilename());
  C.addCommand(std::make_unique<Command>(
      JA, *this, ResponseFileSupport::AtFileCurCP(), Args.MakeArgString(Linker),
      CmdArgs, Inputs, Output));
}

void amdgpu::getAMDGPUTargetFeatures(const Driver &D,
                                     const llvm::Triple &Triple,
                                     const llvm::opt::ArgList &Args,
                                     std::vector<StringRef> &Features,
                                     bool ForAS) {
  if (Args.hasFlag(options::OPT_mwavefrontsize64,
                   options::OPT_mno_wavefrontsize64, false))
    Features.push_back("+wavefrontsize64");

  if (Args.hasFlag(options::OPT_mamdgpu_precise_memory_op,
                   options::OPT_mno_amdgpu_precise_memory_op, false))
    Features.push_back("+precise-memory");

  // When assembling, the xnack/sramecc mode cannot come from a module flag
  // (there is no module), so forward it to the assembler as a feature.
  if (ForAS) {
    if (Arg *A = Args.getLastArg(options::OPT_mxnack, options::OPT_mno_xnack)) {
      Features.push_back(
          A->getOption().matches(options::OPT_mxnack) ? "+xnack" : "-xnack");
    }

    if (Arg *A =
            Args.getLastArg(options::OPT_msramecc, options::OPT_mno_sramecc)) {
      Features.push_back(A->getOption().matches(options::OPT_msramecc)
                             ? "+sramecc"
                             : "-sramecc");
    }
  }

  handleTargetFeaturesGroup(D, Triple, Args, Features,
                            options::OPT_m_amdgpu_Features_Group);
}

/// AMDGPU Toolchain
AMDGPUToolChain::AMDGPUToolChain(const Driver &D, const llvm::Triple &Triple,
                                 const ArgList &Args, const ToolChain *HostTC_,
                                 Action::OffloadKind Kind,
                                 bool ShouldLinkDeviceLibs)
    : Generic_ELF(D, Triple, Args),
      OptionsDefault(
          {{options::OPT_O, "3"}, {options::OPT_cl_std_EQ, "CL1.2"}}),
      HostTC(HostTC_), UseHIPLinker(Kind == Action::OFK_HIP),
      ShouldLinkDeviceLibs(ShouldLinkDeviceLibs) {
  loadMultilibsFromYAML(Args, D);

  // Check code object version options. Emit warnings for legacy options
  // and errors for the last invalid code object version options.
  // It is done here to avoid repeated warning or error messages for
  // each tool invocation.
  checkAMDGPUCodeObjectVersion(D, Args);

  bool UsesLLVMOffloading = Args.hasFlag(
      options::OPT_foffload_via_llvm, options::OPT_fno_offload_via_llvm, false);
  if (Triple.getOS() == llvm::Triple::AMDHSA &&
      Triple.getEnvironment() != llvm::Triple::LLVM && !UsesLLVMOffloading)
    RocmInstallation->detectDeviceLibrary();

  if (HostTC)
    getProgramPaths().push_back(getDriver().Dir);
}

Tool *AMDGPUToolChain::buildLinker() const {
  // FIXME: Should not have 2 linker paths.
  if (UseHIPLinker)
    return new tools::AMDGCN::Linker(*this);
  return new tools::amdgpu::Linker(*this);
}

static void eraseUnsupportedModeArg(const Driver &D, DerivedArgList &DAL,
                                    StringRef GPUName, OptSpecifier On,
                                    OptSpecifier Off) {
  Arg *A = DAL.getLastArg(On, Off);
  if (!A)
    return;

  D.Diag(diag::warn_drv_unsupported_option_for_target)
      << A->getAsString(DAL) << GPUName;
  DAL.eraseArg(On);
  DAL.eraseArg(Off);
}

DerivedArgList *
AMDGPUToolChain::TranslateArgs(const DerivedArgList &Args, BoundArch BA,
                               Action::OffloadKind DeviceOffloadKind) const {
  DerivedArgList *DAL = Generic_ELF::TranslateArgs(Args, BA, DeviceOffloadKind);
  if (!DAL) {
    DAL = new DerivedArgList(Args.getBaseArgs());
    for (Arg *A : Args)
      DAL->append(A);
  }

  const OptTable &Opts = getDriver().getOpts();

  if (DeviceOffloadKind == Action::OFK_None) {
    // AMDGPU is intended to use `-mcpu` but we accept `-march` for legacy.
    if (Arg *A = DAL->getLastArg(options::OPT_march_EQ)) {
      DAL->eraseArg(options::OPT_march_EQ);
      if (!DAL->hasArg(options::OPT_mcpu_EQ))
        DAL->AddJoinedArg(A, Opts.getOption(options::OPT_mcpu_EQ),
                          A->getValue());
    }
  }

  // Replace -mcpu=native with detected GPU.
  Arg *LastMCPUArg = DAL->getLastArg(options::OPT_mcpu_EQ);
  if (LastMCPUArg && StringRef(LastMCPUArg->getValue()) == "native") {
    DAL->eraseArg(options::OPT_mcpu_EQ);
    auto GPUsOrErr = getSystemGPUArchs(Args);
    if (!GPUsOrErr) {
      getDriver().Diag(diag::err_drv_undetermined_gpu_arch)
          << getArchName() << llvm::toString(GPUsOrErr.takeError()) << "-mcpu";
    } else {
      auto &GPUs = *GPUsOrErr;
      if (!llvm::all_equal(GPUs))
        getDriver().Diag(diag::warn_drv_multi_gpu_arch)
            << getArchName() << llvm::join(GPUs, ", ") << "-mcpu";
      DAL->AddJoinedArg(nullptr, Opts.getOption(options::OPT_mcpu_EQ),
                        Args.MakeArgString(GPUs.front()));
    }
  }

  if (!BA.empty()) {
    DAL->eraseArg(options::OPT_mcpu_EQ);
    DAL->AddJoinedArg(nullptr, Opts.getOption(options::OPT_mcpu_EQ),
                      BA.ArchName);
  }

  if (!getTriple().isSPIRV()) {
    AMDGPUToolChain::ParsedTargetIDType PTID = checkTargetID(*DAL);

    llvm::Triple EffectiveTriple(ComputeEffectiveClangTriple(*DAL, BA));
    llvm::AMDGPU::GPUKind Kind =
        llvm::AMDGPU::getGPUKindFromSubArch(EffectiveTriple.getSubArch());
    if (Kind != llvm::AMDGPU::GK_NONE) {
      StringRef GPUName = llvm::AMDGPU::getArchNameAMDGCN(Kind);
      const llvm::AMDGPU::AMDGPUFeatureBitset &Features =
          llvm::AMDGPU::getFeatureBitset(Kind);
      if (!Features.test(llvm::AMDGPU::FEAT_XNACK_ON_OFF_MODES)) {
        eraseUnsupportedModeArg(getDriver(), *DAL, GPUName, options::OPT_mxnack,
                                options::OPT_mno_xnack);
      }

      if (!Features.test(llvm::AMDGPU::FEAT_SRAMECC_ON_OFF_MODES)) {
        eraseUnsupportedModeArg(getDriver(), *DAL, GPUName,
                                options::OPT_msramecc,
                                options::OPT_mno_sramecc);
      }

      Arg *Wave64Arg = DAL->getLastArg(options::OPT_mwavefrontsize64,
                                       options::OPT_mno_wavefrontsize64);
      if (Wave64Arg &&
          Wave64Arg->getOption().matches(options::OPT_mwavefrontsize64) &&
          Features.test(llvm::AMDGPU::FEAT_WAVEFRONTSIZE32)) {
        getDriver().Diag(diag::err_drv_unsupported_option_for_target)
            << Wave64Arg->getAsString(*DAL) << GPUName;
      }
    }

    // Synthesize feature flags for target ID modifiers (xnack, sramecc).
    if (PTID.OptionalFeatureMap) {
      const llvm::StringMap<bool> &FeatureMap = *PTID.OptionalFeatureMap;

      auto XnackIt = FeatureMap.find("xnack");
      if (XnackIt != FeatureMap.end()) {
        DAL->AddFlagArg(nullptr, Opts.getOption(XnackIt->second
                                                    ? options::OPT_mxnack
                                                    : options::OPT_mno_xnack));
      }

      auto SrameccIt = FeatureMap.find("sramecc");
      if (SrameccIt != FeatureMap.end()) {
        DAL->AddFlagArg(nullptr,
                        Opts.getOption(SrameccIt->second
                                           ? options::OPT_msramecc
                                           : options::OPT_mno_sramecc));
      }
    }
  }

  // Filter out sanitizer coverage options that are not supported for AMDGPU.
  for (Arg *A : Args) {
    // Sanitizer coverage is currently not supported for AMDGPU.
    if (A->getOption().matches(options::OPT_fsan_cov_Group)) {
      // Upgrade to error if the option was explicitly specified for device
      bool IsExplicitDevice =
          A->getBaseArg().getOption().matches(options::OPT_Xarch_device);
      getDriver().Diag(IsExplicitDevice
                           ? diag::err_drv_unsupported_option_for_target
                           : diag::warn_drv_unsupported_option_for_target)
          << A->getAsString(Args) << getTriple().str();
    }
  }

  if (Args.getLastArgValue(options::OPT_x) != "cl")
    return DAL;

  // Phase 1 (.cl -> .bc)
  if (Args.hasArg(options::OPT_c) && Args.hasArg(options::OPT_emit_llvm)) {
    // Have to check OPT_O4, OPT_O0 & OPT_Ofast separately
    // as they defined that way in Options.td
    if (!Args.hasArg(options::OPT_O, options::OPT_O0, options::OPT_O4,
                     options::OPT_Ofast))
      DAL->AddJoinedArg(nullptr, Opts.getOption(options::OPT_O),
                        getOptionDefault(options::OPT_O));
  }

  return DAL;
}

bool AMDGPUToolChain::getDefaultDenormsAreZeroForTarget(
    llvm::AMDGPU::GPUKind Kind) {

  // Assume nothing without a specific target.
  if (Kind == llvm::AMDGPU::GK_NONE)
    return false;

  const llvm::AMDGPU::AMDGPUFeatureBitset &Features =
      llvm::AMDGPU::getFeatureBitset(Kind);

  // Default to enabling f32 denormals by default on subtargets where fma is
  // fast with denormals
  const bool BothDenormAndFMAFast =
      Features.test(llvm::AMDGPU::FEAT_FAST_FMAF) &&
      Features.test(llvm::AMDGPU::FEAT_FAST_DENORMAL_F32);
  return !BothDenormAndFMAFast;
}

llvm::DenormalMode AMDGPUToolChain::getDefaultDenormalModeForType(
    const llvm::opt::ArgList &DriverArgs, const JobAction &JA,
    const llvm::fltSemantics *FPType) const {
  // Denormals should always be enabled for f16 and f64.
  if (!FPType || FPType != &llvm::APFloat::IEEEsingle())
    return llvm::DenormalMode::getIEEE();

  if (JA.getOffloadingDeviceKind() == Action::OFK_HIP ||
      JA.getOffloadingDeviceKind() == Action::OFK_Cuda) {
    BoundArch BA = JA.getOffloadingArch();
    // FIXME: Missing conversion from OffloadArch to GPUKind
    auto Arch = getProcessorFromTargetID(getTriple(), BA.ArchName);
    auto Kind = llvm::AMDGPU::parseArchAMDGCN(Arch);
    if (FPType && FPType == &llvm::APFloat::IEEEsingle() &&
        DriverArgs.hasFlag(options::OPT_fgpu_flush_denormals_to_zero,
                           options::OPT_fno_gpu_flush_denormals_to_zero,
                           getDefaultDenormsAreZeroForTarget(Kind)))
      return llvm::DenormalMode::getPreserveSign();

    return llvm::DenormalMode::getIEEE();
  }

  const StringRef GpuArch = getGPUArch(DriverArgs);
  auto Kind = llvm::AMDGPU::parseArchAMDGCN(GpuArch);

  // TODO: There are way too many flags that change this. Do we need to check
  // them all?
  bool DAZ = DriverArgs.hasArg(options::OPT_cl_denorms_are_zero) ||
             getDefaultDenormsAreZeroForTarget(Kind);

  // Outputs are flushed to zero (FTZ), preserving sign. Denormal inputs are
  // also implicit treated as zero (DAZ).
  return DAZ ? llvm::DenormalMode::getPreserveSign() :
               llvm::DenormalMode::getIEEE();
}

bool AMDGPUToolChain::isWave64(const llvm::opt::ArgList &DriverArgs,
                               llvm::AMDGPU::GPUKind Kind) {
  bool HasWave32 = llvm::AMDGPU::getFeatureBitset(Kind).test(
      llvm::AMDGPU::FEAT_SUPPORTS_WAVE32);

  return !HasWave32 || DriverArgs.hasFlag(
    options::OPT_mwavefrontsize64, options::OPT_mno_wavefrontsize64, false);
}

void AMDGPUToolChain::addClangTargetOptions(
    const llvm::opt::ArgList &DriverArgs, llvm::opt::ArgStringList &CC1Args,
    BoundArch BA, Action::OffloadKind DeviceOffloadingKind) const {
  bool UsesLLVMOffloading = DriverArgs.hasFlag(
      options::OPT_foffload_via_llvm, options::OPT_fno_offload_via_llvm, false);
  if (DeviceOffloadingKind == Action::OFK_HIP ||
      (DeviceOffloadingKind == Action::OFK_Cuda && UsesLLVMOffloading)) {
    CC1Args.append({"-fcuda-is-device", "-fno-threadsafe-statics"});

    if (!DriverArgs.hasFlag(options::OPT_fgpu_rdc, options::OPT_fno_gpu_rdc,
                            false)) {
      CC1Args.append({"-mllvm", "-amdgpu-internalize-symbols"});
      if (DriverArgs.hasArgNoClaim(options::OPT_hipstdpar))
        CC1Args.append({"-mllvm", "-amdgpu-enable-hipstdpar"});
    }
  }

  DriverArgs.AddLastArg(CC1Args, options::OPT_gpu_max_threads_per_block_EQ);

  // Default to "hidden" visibility, as object level linking will not be
  // supported for the foreseeable future.
  // TODO: remove the SPIR-V bypass once it can encode (hidden) visibility.
  if (!DriverArgs.hasArg(options::OPT_fvisibility_EQ,
                         options::OPT_fvisibility_ms_compat) &&
      !getEffectiveTriple().isSPIRV() && !getDriver().IsFlangMode()) {
    CC1Args.push_back("-fvisibility=hidden");
    CC1Args.push_back("-fapply-global-visibility-to-externs");
  }

  if (getEffectiveTriple().isSPIRV()) {
    // For HIP + SPIRV, embed the command-line into the generated binary
    if (DeviceOffloadingKind == Action::OFK_HIP &&
        !DriverArgs.hasArg(options::OPT_fembed_bitcode_marker))
      CC1Args.push_back("-fembed-bitcode=marker");

    // For SPIR-V we want to retain the pristine output of Clang CodeGen, since
    // optimizations might lose structure / information that is necessary for
    // generating optimal concrete AMDGPU code.
    //
    // For standalone SPIR-V, use -disable-llvm-optzns
    // TODO: using the below option is a temporary placeholder until Clang
    //       provides the required functionality, which essentially boils down
    //       to -O0 being refactored / reworked to not imply optnone / remove
    //       TBAA. Once that is added, we should pivot to that functionality,
    //       being mindful to not corrupt the user provided and subsequently
    //       embedded command-line (i.e. if the user asks for -O3 this is what
    //       the finalisation should use).
    if (!DriverArgs.hasArg(options::OPT_disable_llvm_optzns))
      CC1Args.push_back("-disable-llvm-optzns");

    return; // No DeviceLibs for SPIR-V.
  }

  if (DeviceOffloadingKind == Action::OFK_None) {
    // For the OpenCL case where there is no offload target, accept -nostdlib to
    // disable bitcode linking.
    if (DriverArgs.hasArg(options::OPT_nostdlib))
      return;

    if (addOpenCLBuiltinsLib(getDriver(), getTriple(), DriverArgs, CC1Args))
      return;
  }

  if (!DriverArgs.hasFlag(options::OPT_offloadlib, options::OPT_no_offloadlib,
                          true))
    return;

  // With an LLVM environment, only use libraries provided by the resource
  // directory.
  if (getEffectiveTriple().getEnvironment() == llvm::Triple::LLVM)
    return;

  // Link device libraries for OpenCL, HIP, and OpenMP
  for (auto BCFile : getDeviceLibs(DriverArgs, BA, DeviceOffloadingKind)) {
    CC1Args.push_back(BCFile.ShouldInternalize ? "-mlink-builtin-bitcode"
                                               : "-mlink-bitcode-file");
    CC1Args.push_back(DriverArgs.MakeArgStringRef(BCFile.Path));
  }
}

void AMDGPUToolChain::addClangWarningOptions(ArgStringList &CC1Args) const {
  // AMDGPU does not support atomic lib call. Treat atomic alignment
  // warnings as errors.
  CC1Args.push_back("-Werror=atomic-alignment");
}

void AMDGPUToolChain::AddClangSystemIncludeArgs(const ArgList &DriverArgs,
                                                ArgStringList &CC1Args) const {
  // In an offloading compilation the device toolchain must pick up the host's
  // system include paths, even when compiling device code.
  if (HostTC) {
    HostTC->AddClangSystemIncludeArgs(DriverArgs, CC1Args);
    return;
  }

  if (DriverArgs.hasArg(options::OPT_nostdinc) ||
      DriverArgs.hasArg(options::OPT_nostdlibinc))
    return;

  // Add multilib variant include paths in priority order.
  for (const Multilib &M : getOrderedMultilibs()) {
    if (M.isDefault())
      continue;
    if (std::optional<std::string> StdlibIncDir = getStdlibIncludePath()) {
      SmallString<128> Dir(*StdlibIncDir);
      llvm::sys::path::append(Dir, M.includeSuffix());
      if (getDriver().getVFS().exists(Dir))
        addSystemInclude(DriverArgs, CC1Args, Dir);
    }
  }

  if (std::optional<std::string> Path = getStdlibIncludePath())
    addSystemInclude(DriverArgs, CC1Args, *Path);
}

StringRef
AMDGPUToolChain::getGPUArch(const llvm::opt::ArgList &DriverArgs) const {
  return getProcessorFromTargetID(
      getTriple(), DriverArgs.getLastArgValue(options::OPT_mcpu_EQ));
}

AMDGPUToolChain::ParsedTargetIDType
AMDGPUToolChain::getParsedTargetID(const llvm::opt::ArgList &DriverArgs) const {
  StringRef TargetID = DriverArgs.getLastArgValue(options::OPT_mcpu_EQ);
  if (TargetID.empty())
    return {};

  llvm::StringMap<bool> FeatureMap;
  auto OptionalGpuArch = parseTargetID(getTriple(), TargetID, &FeatureMap);
  if (!OptionalGpuArch)
    return {TargetID.str(), std::nullopt, std::nullopt};

  return {TargetID.str(), OptionalGpuArch->str(), FeatureMap};
}

AMDGPUToolChain::ParsedTargetIDType
AMDGPUToolChain::checkTargetID(const llvm::opt::ArgList &DriverArgs) const {
  auto PTID = getParsedTargetID(DriverArgs);
  if (PTID.OptionalTargetID && !PTID.OptionalGPUArch) {
    getDriver().Diag(clang::diag::err_drv_bad_target_id)
        << *PTID.OptionalTargetID;
    return PTID;
  }

  if (getTriple().getSubArch() != llvm::Triple::NoSubArch &&
      PTID.OptionalGPUArch) {
    llvm::AMDGPU::GPUKind Kind =
        llvm::AMDGPU::parseArchAMDGCN(*PTID.OptionalGPUArch);
    llvm::Triple::SubArchType KindSubArch =
        static_cast<llvm::Triple::SubArchType>(llvm::AMDGPU::getSubArch(Kind));
    if (getTriple().getSubArch() != KindSubArch &&
        getTriple().getSubArch() !=
            llvm::AMDGPU::getMajorSubArch(KindSubArch)) {
      getDriver().Diag(clang::diag::err_target_unsupported_arch)
          << *PTID.OptionalGPUArch << getTriple().getArchName();
    }
  }
  return PTID;
}

Expected<SmallVector<std::string>>
AMDGPUToolChain::getSystemGPUArchs(const ArgList &Args) const {
  // Detect AMD GPUs availible on the system.
  std::string Program;
  if (Arg *A = Args.getLastArg(options::OPT_offload_arch_tool_EQ))
    Program = A->getValue();
  else
    Program = GetProgramPath("amdgpu-arch");

  auto StdoutOrErr = getDriver().executeProgram({Program});
  if (!StdoutOrErr)
    return StdoutOrErr.takeError();

  SmallVector<std::string, 1> GPUArchs;
  for (StringRef Arch : llvm::split((*StdoutOrErr)->getBuffer(), "\n"))
    if (!Arch.empty())
      GPUArchs.push_back(Arch.str());

  if (GPUArchs.empty())
    return llvm::createStringError(std::error_code(),
                                   "No AMD GPU detected in the system");

  return std::move(GPUArchs);
}

bool RocmInstallationDetector::checkCommonBitcodeLibs(
    StringRef GPUArch, StringRef LibDeviceFile,
    DeviceLibABIVersion ABIVer) const {
  if (!hasDeviceLibrary()) {
    D.Diag(diag::err_drv_no_rocm_device_lib) << 0;
    return false;
  }
  if (LibDeviceFile.empty()) {
    D.Diag(diag::err_drv_no_rocm_device_lib) << 1 << GPUArch;
    return false;
  }
  if (ABIVer.requiresLibrary() && getABIVersionPath(ABIVer).empty()) {
    // Starting from COV6, we will report minimum ROCm version requirement in
    // the error message.
    if (ABIVer.getAsCodeObjectVersion() < 6)
      D.Diag(diag::err_drv_no_rocm_device_lib) << 2 << ABIVer.toString() << 0;
    else
      D.Diag(diag::err_drv_no_rocm_device_lib)
          << 2 << ABIVer.toString() << 1 << "6.3";
    return false;
  }
  return true;
}

llvm::SmallVector<ToolChain::BitCodeLibraryInfo, 12>
RocmInstallationDetector::getCommonBitcodeLibs(
    const llvm::opt::ArgList &DriverArgs, StringRef LibDeviceFile,
    StringRef GPUArch, const Action::OffloadKind DeviceOffloadingKind,
    const bool NeedsASanRT) const {
  llvm::SmallVector<ToolChain::BitCodeLibraryInfo, 12> BCLibs;

  CommonBitcodeLibsPreferences Pref{D, DriverArgs, GPUArch,
                                    DeviceOffloadingKind, NeedsASanRT};

  auto AddBCLib = [&](ToolChain::BitCodeLibraryInfo BCLib,
                      bool Internalize = true) {
    if (!BCLib.Path.empty()) {
      BCLib.ShouldInternalize = Internalize;
      BCLibs.emplace_back(BCLib);
    }
  };
  auto AddSanBCLibs = [&]() {
    if (Pref.GPUSan)
      AddBCLib(getAsanRTLPath(), false);
  };

  AddSanBCLibs();
  AddBCLib(getOCMLPath());
  if (!Pref.IsOpenMP)
    AddBCLib(getOCKLPath());
  else if (Pref.GPUSan && Pref.IsOpenMP)
    AddBCLib(getOCKLPath());
  AddBCLib(getUnsafeMathPath(Pref.UnsafeMathOpt || Pref.FastRelaxedMath));
  AddBCLib(getFiniteOnlyPath(Pref.FiniteOnly || Pref.FastRelaxedMath));
  AddBCLib(getWavefrontSize64Path(Pref.Wave64));
  AddBCLib(LibDeviceFile);
  auto ABIVerPath = getABIVersionPath(Pref.ABIVer);
  if (!ABIVerPath.empty())
    AddBCLib(ABIVerPath);

  return BCLibs;
}

llvm::SmallVector<ToolChain::BitCodeLibraryInfo, 12>
AMDGPUToolChain::getCommonDeviceLibNames(
    const llvm::opt::ArgList &DriverArgs, llvm::StringRef TargetID,
    llvm::StringRef GPUArch, Action::OffloadKind DeviceOffloadingKind) const {
  auto Kind = llvm::AMDGPU::parseArchAMDGCN(GPUArch);
  const StringRef CanonArch = llvm::AMDGPU::getArchNameAMDGCN(Kind);

  StringRef LibDeviceFile = RocmInstallation->getLibDeviceFile(CanonArch);
  auto ABIVer = DeviceLibABIVersion::fromCodeObjectVersion(
      getAMDGPUCodeObjectVersion(getDriver(), DriverArgs));
  if (!RocmInstallation->checkCommonBitcodeLibs(CanonArch, LibDeviceFile,
                                                ABIVer))
    return {};

  return RocmInstallation->getCommonBitcodeLibs(
      DriverArgs, LibDeviceFile, GPUArch, DeviceOffloadingKind,
      getSanitizerArgs(DriverArgs, BoundArch(TargetID), DeviceOffloadingKind)
          .needsAsanRt());
}

llvm::SmallVector<ToolChain::BitCodeLibraryInfo, 12>
AMDGPUToolChain::getDeviceLibs(const llvm::opt::ArgList &DriverArgs,
                               BoundArch BA,
                               Action::OffloadKind DeviceOffloadKind) const {
  assert(getEffectiveTriple().isAMDGPU() &&
         "spirv should not try to link device libs");

  if (!DriverArgs.hasFlag(options::OPT_offloadlib, options::OPT_no_offloadlib,
                          true) ||
      getEffectiveTriple().getEnvironment() == llvm::Triple::LLVM)
    return {};

  if (getTriple().getOS() != llvm::Triple::AMDHSA)
    return {};

  StringRef GpuArch;
  StringRef TargetID;
  if (DeviceOffloadKind == Action::OFK_None) {
    TargetID = DriverArgs.getLastArgValue(options::OPT_mcpu_EQ);
    GpuArch = getProcessorFromTargetID(getTriple(), TargetID);
  } else {
    TargetID = BA.ArchName;
    GpuArch = getProcessorFromTargetID(getTriple(), BA.ArchName);
  }

  llvm::SmallVector<BitCodeLibraryInfo, 12> BCLibs;

  // HIP-specific handling
  if (DeviceOffloadKind == Action::OFK_HIP) {
    // Handle --hip-device-lib manual override
    auto BCLibArgs = DriverArgs.getAllArgValues(options::OPT_hip_device_lib_EQ);
    if (!BCLibArgs.empty()) {
      ArgStringList LibraryPaths;
      for (StringRef Path : RocmInstallation->getRocmDeviceLibPathArg())
        LibraryPaths.push_back(DriverArgs.MakeArgStringRef(Path));
      addDirectoryList(DriverArgs, LibraryPaths, "", "HIP_DEVICE_LIB_PATH");

      for (StringRef BCName : BCLibArgs) {
        bool Found = false;
        for (StringRef LibraryPath : LibraryPaths) {
          SmallString<128> Path(LibraryPath);
          llvm::sys::path::append(Path, BCName);
          if (llvm::sys::fs::exists(Path)) {
            BCLibs.emplace_back(Path);
            Found = true;
            break;
          }
        }
        if (!Found)
          getDriver().Diag(diag::err_drv_no_such_file) << BCName;
      }
      return BCLibs;
    }

    if (!RocmInstallation->hasDeviceLibrary()) {
      getDriver().Diag(diag::err_drv_no_rocm_device_lib) << 0;
      return {};
    }

    // Add common device libraries
    for (auto N : getCommonDeviceLibNames(DriverArgs, TargetID, GpuArch,
                                          DeviceOffloadKind))
      BCLibs.emplace_back(N);

    // Add instrument lib for HIP
    auto InstLib =
        DriverArgs.getLastArgValue(options::OPT_gpu_instrument_lib_EQ);
    if (!InstLib.empty()) {
      if (llvm::sys::fs::exists(InstLib))
        BCLibs.emplace_back(InstLib);
      else
        getDriver().Diag(diag::err_drv_no_such_file) << InstLib;
    }

    return BCLibs;
  }

  // OpenMP handling
  if (DeviceOffloadKind == Action::OFK_OpenMP) {
    for (auto BCLib : getCommonDeviceLibNames(DriverArgs, TargetID, GpuArch,
                                              DeviceOffloadKind))
      BCLibs.emplace_back(BCLib);
    return BCLibs;
  }

  // The libraries are currently only built for amdhsa.
  if (getTriple().getOS() != llvm::Triple::AMDHSA)
    return {};

  // Only link device libraries if requested (set by Driver based on input type)
  if (!ShouldLinkDeviceLibs)
    return {};

  StringRef LibDeviceFile = RocmInstallation->getLibDeviceFile(GpuArch);

  auto ABIVer = DeviceLibABIVersion::fromCodeObjectVersion(
      getAMDGPUCodeObjectVersion(getDriver(), DriverArgs));
  if (!RocmInstallation->checkCommonBitcodeLibs(GpuArch, LibDeviceFile, ABIVer))
    return {};

  // Add the OpenCL specific bitcode library
  BCLibs.emplace_back(RocmInstallation->getOpenCLPath().str());

  // Add the generic set of libraries
  BCLibs.append(RocmInstallation->getCommonBitcodeLibs(
      DriverArgs, LibDeviceFile, GpuArch, DeviceOffloadKind,
      getSanitizerArgs(DriverArgs, BoundArch{TargetID}, DeviceOffloadKind)
          .needsAsanRt()));

  return BCLibs;
}

ToolChain::CXXStdlibType
AMDGPUToolChain::GetCXXStdlibType(const ArgList &Args) const {
  if (HostTC)
    return HostTC->GetCXXStdlibType(Args);
  return ToolChain::GetCXXStdlibType(Args);
}

void AMDGPUToolChain::AddClangCXXStdlibIncludeArgs(
    const ArgList &Args, ArgStringList &CC1Args) const {
  if (HostTC)
    HostTC->AddClangCXXStdlibIncludeArgs(Args, CC1Args);
  else
    ToolChain::AddClangCXXStdlibIncludeArgs(Args, CC1Args);
}

void AMDGPUToolChain::AddIAMCUIncludeArgs(const ArgList &Args,
                                          ArgStringList &CC1Args) const {
  if (HostTC)
    HostTC->AddIAMCUIncludeArgs(Args, CC1Args);
}

void AMDGPUToolChain::AddHIPIncludeArgs(const ArgList &DriverArgs,
                                        ArgStringList &CC1Args) const {
  if (getTriple().getEnvironment() == llvm::Triple::LLVM) {
    if (DriverArgs.hasFlag(options::OPT_offload_inc,
                           options::OPT_no_offload_inc, true) &&
        !DriverArgs.hasArg(options::OPT_nohipwrapperinc) &&
        !DriverArgs.hasArg(options::OPT_nobuiltininc)) {
      SmallString<128> P(getDriver().ResourceDir);
      llvm::sys::path::append(P, "include", "hip_wrappers");
      CC1Args.push_back("-internal-isystem");
      CC1Args.push_back(DriverArgs.MakeArgString(P));
    }
    return;
  }

  RocmInstallation->AddHIPIncludeArgs(DriverArgs, CC1Args);
}

void AMDGPUToolChain::AddHIPIncludeArgsLate(const ArgList &DriverArgs,
                                            ArgStringList &CC1Args) const {
  if (getTriple().getEnvironment() == llvm::Triple::LLVM)
    return;
  RocmInstallation->AddHIPIncludeArgsLate(DriverArgs, CC1Args);
}

VersionTuple AMDGPUToolChain::computeMSVCVersion(const Driver *D,
                                                 const ArgList &Args) const {
  if (HostTC)
    return HostTC->computeMSVCVersion(D, Args);
  return ToolChain::computeMSVCVersion(D, Args);
}

LTOKind AMDGPUToolChain::getDefaultLTOMode() const {
  // Offload toolchains use full LTO by default.
  return HostTC == nullptr ? LTOK_None : LTOK_Full;
}

LTOKind AMDGPUToolChain::getLTOMode(const ArgList &Args,
                                    Action::OffloadKind Kind) const {
  if (getTriple().isAMDGCN() && getDriver().offloadDeviceOnly() &&
      !Args.hasFlag(options::OPT_fgpu_rdc, options::OPT_fno_gpu_rdc, false) &&
      !Args.hasArg(options::OPT_foffload_lto, options::OPT_foffload_lto_EQ))
    return LTOK_None;
  return ToolChain::getLTOMode(Args, Kind);
}

static bool isXnackAvailable(const llvm::Triple &TT, llvm::StringRef TargetID) {
  // Arch-specific check - only report as supported if arch has xnack+
  if (!TT.isAMDGCN())
    return false;
  llvm::StringRef Processor = getProcessorFromTargetID(TT, TargetID);
  llvm::AMDGPU::GPUKind ProcKind = llvm::AMDGPU::parseArchAMDGCN(Processor);
  const llvm::AMDGPU::AMDGPUFeatureBitset &Features =
      llvm::AMDGPU::getFeatureBitset(ProcKind);

  // If processor has xnack but doesn't support on/off modes, xnack is always on
  bool XnackAlwaysOn = Features.test(llvm::AMDGPU::FEAT_XNACK_SUPPORT) &&
                       !Features.test(llvm::AMDGPU::FEAT_XNACK_ON_OFF_MODES);
  if (XnackAlwaysOn)
    return true;

  // Otherwise, check if xnack+ is explicitly enabled in the target ID
  llvm::StringMap<bool> FeatureMap;
  auto OptionalGpuArch = parseTargetID(TT, TargetID, &FeatureMap);
  if (!OptionalGpuArch)
    return false;
  auto Loc = FeatureMap.find("xnack");
  return (Loc != FeatureMap.end() && Loc->second);
}

SanitizerMask AMDGPUToolChain::getSupportedSanitizers(
    BoundArch BA, Action::OffloadKind DeviceOffloadKind) const {
  SanitizerMask SupportedMask =
      ToolChain::getSupportedSanitizers(BA, DeviceOffloadKind);

  // Address sanitizer is potentially supported, but depends on the exact target
  // arch XNACK support; for SPIR-V, the availability of XNACK is known at
  // finalisation time.
  if (!BA ||
      (isXnackAvailable(getTriple(), BA.ArchName) || getTriple().isSPIRV()))
    SupportedMask |= SanitizerKind::Address;
  // Watchpoint probes do not require xnack, but the runtime requires HSA.
  if (getTriple().getOS() == llvm::Triple::AMDHSA)
    SupportedMask |= SanitizerKind::Concurrency;

  return SupportedMask;
}

StringRef AMDGPUToolChain::getSanitizerRequirement(SanitizerMask Kinds,
                                                   BoundArch BA) const {
  if (getTriple().isSPIRV())
    return {};
  // Address sanitizer requires xnack+ feature
  if ((Kinds & SanitizerKind::Address) && BA &&
      !isXnackAvailable(getTriple(), BA.ArchName)) {
    return "xnack+";
  }
  return "";
}
