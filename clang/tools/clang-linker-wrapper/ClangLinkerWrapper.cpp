//===-- clang-linker-wrapper/ClangLinkerWrapper.cpp -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This tool works as a wrapper over a linking job. This tool is used to create
// linked device images for offloading. It scans the linker's input for embedded
// device offloading data stored in sections `.llvm.offloading` and extracts it
// as a temporary file. The extracted device files will then be passed to a
// device linking job to create a final device image.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/LinkerFlavor.h"
#include "clang/Basic/TargetID.h"
#include "clang/Basic/Version.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/LTO/LTO.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/IRObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Object/OffloadBinary.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#include "llvm/Remarks/HotnessThresholdParser.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileOutputBuffer.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/SmallVectorMemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/StringSaver.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include <optional>

using namespace llvm;
using namespace llvm::opt;
using namespace llvm::object;

// Various tools (e.g., llc and opt) duplicate this series of declarations for
// options related to passes and remarks.

static cl::opt<bool> RemarksWithHotness(
    "pass-remarks-with-hotness",
    cl::desc("With PGO, include profile count in optimization remarks"),
    cl::Hidden);

static cl::opt<std::optional<uint64_t>, false, remarks::HotnessThresholdParser>
    RemarksHotnessThreshold(
        "pass-remarks-hotness-threshold",
        cl::desc("Minimum profile count required for "
                 "an optimization remark to be output. "
                 "Use 'auto' to apply the threshold from profile summary."),
        cl::value_desc("N or 'auto'"), cl::init(0), cl::Hidden);

static cl::opt<std::string>
    RemarksFilename("pass-remarks-output",
                    cl::desc("Output filename for pass remarks"),
                    cl::value_desc("filename"));

static cl::opt<std::string>
    RemarksPasses("pass-remarks-filter",
                  cl::desc("Only record optimization remarks from passes whose "
                           "names match the given regular expression"),
                  cl::value_desc("regex"));

static cl::opt<std::string> RemarksFormat(
    "pass-remarks-format",
    cl::desc("The format used for serializing remarks (default: YAML)"),
    cl::value_desc("format"), cl::init("yaml"));

static cl::opt<std::string> PassPipeline(
    "passes",
    cl::desc(
        "A textual description of the pass pipeline. To have analysis passes "
        "available before a certain pass, add 'require<foo-analysis>'. "
        "'-passes' overrides the pass pipeline (but not all effects) from "
        "specifying '--opt-level=O?' (O2 is the default) to "
        "clang-linker-wrapper.  Be sure to include the corresponding "
        "'default<O?>' in '-passes'."));
static cl::alias PassPipeline2("p", cl::aliasopt(PassPipeline),
                               cl::desc("Alias for -passes"));

/// Path of the current binary.
static const char *LinkerExecutable;

/// Save intermediary results.
static bool SaveTemps = false;

/// Print arguments without executing.
static bool DryRun = false;

/// Print verbose output.
static bool Verbose = false;

/// Filename of the executable being created.
static StringRef ExecutableName;

/// Binary path for the CUDA installation.
static std::string CudaBinaryPath;

/// Mutex lock to protect writes to shared TempFiles in parallel.
static std::mutex TempFilesMutex;

/// Serializes warnings emitted by device links that run in parallel.
static std::mutex WarningMutex;

/// Temporary files created by the linker wrapper.
static std::list<SmallString<128>> TempFiles;

/// Whether or not to look through symlinks when resolving binaries.
static bool CanonicalPrefixes = true;

using OffloadingImage = OffloadBinary::OffloadingImage;

static bool usesLLVMOffloadWrapper(ArrayRef<OffloadingImage> Images) {
  return llvm::any_of(Images, [](const OffloadingImage &Image) {
    return Triple(Image.StringData.lookup("triple")).getEnvironment() ==
           Triple::LLVM;
  });
}

namespace llvm {
// Provide DenseMapInfo so that OffloadKind can be used in a DenseMap.
template <> struct DenseMapInfo<OffloadKind> {
  static unsigned getHashValue(const OffloadKind &Val) { return Val; }

  static bool isEqual(const OffloadKind &LHS, const OffloadKind &RHS) {
    return LHS == RHS;
  }
};
} // namespace llvm

namespace {
using std::error_code;

/// Must not overlap with llvm::opt::DriverFlag.
enum WrapperFlags {
  WrapperOnlyOption = (1 << 4), // Options only used by the linker wrapper.
  DeviceOnlyOption = (1 << 5),  // Options only used for device linking.
};

/// One visibility per linker flavor; see LinkerWrapperOpts.td. Must not overlap
/// with llvm::opt::DefaultVis.
enum WrapperVisibility {
  GNUFlavor = (1 << 1),
  MSVCFlavor = (1 << 2),
};

enum ID {
  OPT_INVALID = 0, // This is not an option ID.
#define OPTION(...) LLVM_MAKE_OPT_ID(__VA_ARGS__),
#include "LinkerWrapperOpts.inc"
  LastOption
#undef OPTION
};

#define OPTTABLE_CODE
#include "LinkerWrapperOpts.inc"

class WrapperOptTable : public opt::OptTable {
public:
  WrapperOptTable() : opt::OptTable(optionTables()) {}
};

const OptTable &getOptTable() {
  static const WrapperOptTable Table;
  return Table;
}

void printCommands(ArrayRef<StringRef> CmdArgs) {
  if (CmdArgs.empty())
    return;

  llvm::errs() << " \"" << CmdArgs.front() << "\" ";
  for (auto IC = std::next(CmdArgs.begin()), IE = CmdArgs.end(); IC != IE; ++IC)
    llvm::errs() << *IC << (std::next(IC) != IE ? " " : "\n");
}

[[noreturn]] void reportError(Error E) {
  outs().flush();
  logAllUnhandledErrors(std::move(E),
                        WithColor::error(errs(), LinkerExecutable));
  exit(EXIT_FAILURE);
}

/// Return the option visibility for the last '--linker-flavor=' (default
/// 'gnu'), so that only options valid for that linker flavor are parsed. The
/// flavor must be known before parsing, so read it from the raw arguments.
static unsigned getFlavorVisibility(ArrayRef<const char *> ArgStrings) {
  StringRef Name = clang::getLinkerFlavorName(clang::LinkerFlavor::GNU);
  for (StringRef Arg : ArgStrings)
    if (Arg.consume_front("--linker-flavor="))
      Name = Arg;

  std::optional<clang::LinkerFlavor> Flavor =
      clang::getLinkerFlavorFromName(Name);
  if (!Flavor)
    reportError(createStringError(
        "invalid linker flavor '" + Name.str() + "'; expected '" +
        clang::getLinkerFlavorName(clang::LinkerFlavor::GNU) + "' or '" +
        clang::getLinkerFlavorName(clang::LinkerFlavor::MSVC) + "'"));

  switch (*Flavor) {
  case clang::LinkerFlavor::GNU:
    return GNUFlavor;
  case clang::LinkerFlavor::MSVC:
    return MSVCFlavor;
  }
  llvm_unreachable("unknown linker flavor");
}

/// Return the visibility mask to parse with: shared options plus the options
/// of the linker flavor.
Visibility getWrapperVisibility(ArrayRef<const char *> ArgStrings) {
  return Visibility(DefaultVis | getFlavorVisibility(ArgStrings));
}

/// Return the host linker flavor from the parsed arguments. The name was
/// already checked by getFlavorVisibility().
static clang::LinkerFlavor getLinkerFlavor(const ArgList &Args) {
  StringRef Name = Args.getLastArgValue(
      OPT_linker_flavor_EQ,
      clang::getLinkerFlavorName(clang::LinkerFlavor::GNU));
  return *clang::getLinkerFlavorFromName(Name);
}

/// Parse the wrapper's command line. Expanded response file strings are owned
/// by \p Saver, which must outlive the returned list. If \p VisibilityOut is
/// set, it receives the visibility mask used for parsing.
InputArgList parseWrapperArgs(int Argc, char **Argv, StringSaver &Saver,
                              Visibility *VisibilityOut = nullptr) {
  SmallVector<const char *, 0> ArgStrings;
  cl::expandResponseFiles(Argc, Argv, /*EnvVar=*/nullptr, Saver, ArgStrings);

  Visibility VisibilityMask = getWrapperVisibility(ArgStrings);
  if (VisibilityOut)
    *VisibilityOut = VisibilityMask;

  unsigned MissingArgIndex, MissingArgCount;
  InputArgList Args = getOptTable().ParseArgs(ArgStrings, MissingArgIndex,
                                              MissingArgCount, VisibilityMask);
  if (MissingArgCount)
    reportError(createStringError(Twine(Args.getArgString(MissingArgIndex)) +
                                  ": missing argument"));
  return Args;
}

std::string getExecutableDir(const char *Name) {
  if (!CanonicalPrefixes)
    return sys::path::parent_path(LinkerExecutable).str();
  void *Ptr = reinterpret_cast<void *>(&getExecutableDir);
  return sys::path::parent_path(sys::fs::getMainExecutable(Name, Ptr)).str();
}

/// Get a temporary filename suitable for output.
Expected<StringRef> createOutputFile(const Twine &Prefix, StringRef Extension) {
  std::scoped_lock<decltype(TempFilesMutex)> Lock(TempFilesMutex);
  SmallString<128> OutputFile;
  std::string PrefixStr = clang::sanitizeTargetIDInFileName(Prefix.str());

  if (SaveTemps) {
    (PrefixStr + "." + Extension).toNullTerminatedStringRef(OutputFile);
  } else {
    if (std::error_code EC = sys::fs::createTemporaryFile(
            sys::path::filename(PrefixStr), Extension, OutputFile))
      return createFileError(OutputFile, EC);
  }

  TempFiles.emplace_back(std::move(OutputFile));
  return TempFiles.back();
}

/// How a tool splits a response file into arguments.
enum class RspQuoting {
  POSIX,
  Windows,
};

/// Write \p Arg to \p OS, quoted and escaped for MSVC-style linkers. This isn't
/// really complete, but good enough. For example:
///   \\srv\share\x.lib           ->  \\srv\share\x.lib
///   my file.obj                 ->  "my file.obj"
///   -libpath:C:\Program Files\  ->  "-libpath:C:\Program Files\\"
static void printWindowsArg(raw_ostream &OS, StringRef Arg) {
  if (!Arg.empty() && Arg.find_first_of(" \t\r\n\v\"") == StringRef::npos) {
    OS << Arg;
    return;
  }

  // Double the backslashes at the end, so they don't escape the closing quote.
  size_t Trailing = Arg.size() - Arg.rtrim('\\').size();
  OS << '"' << Arg << std::string(Trailing, '\\') << '"';
}

/// Execute the command \p ExecutablePath with the arguments \p Args.
/// If \p Proc is set, launch without waiting and store the process handle.
/// If the arguments are too long for the command line, they are passed in a
/// response file written with \p Quoting.
Error executeCommands(StringRef ExecutablePath, ArrayRef<StringRef> Args,
                      sys::ProcessInfo *Proc = nullptr,
                      RspQuoting Quoting = RspQuoting::POSIX) {
  if (Verbose || DryRun)
    printCommands(Args);

  if (DryRun)
    return Error::success();

  auto Launch = [&](ArrayRef<StringRef> ExecArgs) -> Error {
    if (Proc) {
      bool ExecutionFailed = false;
      *Proc = sys::ExecuteNoWait(ExecutablePath, ExecArgs, std::nullopt, {}, 0,
                                 nullptr, &ExecutionFailed);
      if (ExecutionFailed)
        return createStringError(
            "'%s' failed", sys::path::filename(ExecutablePath).str().c_str());
      return Error::success();
    }
    if (sys::ExecuteAndWait(ExecutablePath, ExecArgs))
      return createStringError(
          "'%s' failed", sys::path::filename(ExecutablePath).str().c_str());
    return Error::success();
  };

  // If the command line fits within system limits, execute directly.
  if (sys::commandLineFitsWithinSystemLimits(ExecutablePath, Args))
    return Launch(Args);

  // Write the arguments to a response file and pass that instead.
  auto TempFileOrErr = createOutputFile("response", "rsp");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallString<256> Contents;
  raw_svector_ostream OS(Contents);
  for (StringRef Arg : llvm::drop_begin(Args)) {
    if (Quoting == RspQuoting::Windows)
      printWindowsArg(OS, Arg);
    else
      sys::printArg(OS, Arg, /*Quote=*/true);
    OS << " ";
  }

  if (std::error_code EC = sys::writeFileWithEncoding(*TempFileOrErr, Contents))
    return createStringError("failed to write response file: %s",
                             EC.message().c_str());

  std::string ResponseFile = ("@" + *TempFileOrErr).str();
  SmallVector<StringRef, 2> NewArgs = {Args.front(), ResponseFile};
  return Launch(NewArgs);
}

Expected<std::string> findProgram(StringRef Name, ArrayRef<StringRef> Paths) {

  ErrorOr<std::string> Path = sys::findProgramByName(Name, Paths);
  if (!Path)
    Path = sys::findProgramByName(Name);
  if (!Path && DryRun)
    return Name.str();
  if (!Path)
    return createStringError(Path.getError(),
                             "Unable to find '" + Name + "' in path");
  return *Path;
}

bool linkerSupportsLTO(const ArgList &Args) {
  llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  return Triple.isNVPTX() || Triple.isAMDGPU() ||
         (!Triple.isGPU() &&
          Args.getLastArgValue(OPT_linker_path_EQ).ends_with("lld"));
}

/// Returns the hashed value for a constant string.
std::string getHash(StringRef Str) {
  llvm::MD5 Hasher;
  llvm::MD5::MD5Result Hash;
  Hasher.update(Str);
  Hasher.final(Hash);
  return llvm::utohexstr(Hash.low(), /*LowerCase=*/true);
}

/// Renames offloading entry sections in a relocatable link so they do not
/// conflict with a later link job.
Error relocateOffloadSection(const ArgList &Args, StringRef Output) {
  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  if (Triple.isOSWindows())
    return createStringError(
        "Relocatable linking is not supported on COFF targets");

  Expected<std::string> ObjcopyPath =
      findProgram("llvm-objcopy", {getExecutableDir("llvm-objcopy")});
  if (!ObjcopyPath)
    return ObjcopyPath.takeError();

  // Use the linker output file to get a unique hash. This creates a unique
  // identifier to rename the sections to that is deterministic to the contents.
  auto BufferOrErr = DryRun ? MemoryBuffer::getMemBuffer("")
                            : MemoryBuffer::getFileOrSTDIN(Output);
  if (!BufferOrErr)
    return createStringError("Failed to open %s", Output.str().c_str());
  std::string Suffix = "_" + getHash((*BufferOrErr)->getBuffer());

  SmallVector<StringRef> ObjcopyArgs = {
      *ObjcopyPath,
      Output,
  };

  // Remove the old .llvm.offloading section to prevent further linking.
  ObjcopyArgs.emplace_back("--remove-section");
  ObjcopyArgs.emplace_back(".llvm.offloading");
  StringRef Prefix = "llvm";
  auto Section = (Prefix + "_offload_entries").str();
  // Rename the offloading entries to make them private to this link unit.
  ObjcopyArgs.emplace_back("--rename-section");
  ObjcopyArgs.emplace_back(
      Args.MakeArgString(Section + "=" + Section + Suffix));

  // Rename the __start_ / __stop_ symbols appropriately to iterate over the
  // newly renamed section containing the offloading entries.
  ObjcopyArgs.emplace_back("--redefine-sym");
  ObjcopyArgs.emplace_back(Args.MakeArgString("__start_" + Section + "=" +
                                              "__start_" + Section + Suffix));
  ObjcopyArgs.emplace_back("--redefine-sym");
  ObjcopyArgs.emplace_back(Args.MakeArgString("__stop_" + Section + "=" +
                                              "__stop_" + Section + Suffix));

  if (Error Err = executeCommands(*ObjcopyPath, ObjcopyArgs))
    return Err;

  return Error::success();
}

/// Runs the wrapped linker job with the newly created input.
Error runLinker(ArrayRef<StringRef> Files, const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("Execute host linker");

  // Render the linker arguments and add the newly created image. We add it
  // after the output file to ensure it is linked with the correct libraries.
  StringRef LinkerPath = Args.getLastArgValue(OPT_linker_path_EQ);
  if (LinkerPath.empty())
    return createStringError("linker path missing, must pass 'linker-path'");
  ArgStringList NewLinkerArgs;
  for (const opt::Arg *Arg : Args) {
    // Do not forward arguments only intended for the linker wrapper.
    if (Arg->getOption().hasFlag(WrapperOnlyOption))
      continue;

    Arg->render(Args, NewLinkerArgs);
    if (Arg->getOption().matches(OPT_o) || Arg->getOption().matches(OPT_out))
      llvm::transform(Files, std::back_inserter(NewLinkerArgs),
                      [&](StringRef A) { return Args.MakeArgString(A); });
  }

  SmallVector<StringRef> LinkerArgs({LinkerPath});
  for (StringRef Arg : NewLinkerArgs)
    LinkerArgs.push_back(Arg);
  // MSVC-style linkers read response files with Windows quoting rules.
  RspQuoting Quoting = getLinkerFlavor(Args) == clang::LinkerFlavor::MSVC
                           ? RspQuoting::Windows
                           : RspQuoting::POSIX;
  if (Error Err =
          executeCommands(LinkerPath, LinkerArgs, /*Proc=*/nullptr, Quoting))
    return Err;

  if (Args.hasArg(OPT_relocatable))
    return relocateOffloadSection(Args, ExecutableName);

  return Error::success();
}

void printVersion(raw_ostream &OS) {
  OS << clang::getClangToolFullVersion("clang-linker-wrapper") << '\n';
}

namespace nvptx {
Expected<StringRef>
fatbinary(ArrayRef<std::pair<StringRef, StringRef>> InputFiles,
          const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("NVPTX fatbinary");
  // NVPTX uses the fatbinary program to bundle the linked images.
  Expected<std::string> FatBinaryPath =
      findProgram("fatbinary", {CudaBinaryPath + "/bin"});
  if (!FatBinaryPath)
    return FatBinaryPath.takeError();

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  // Create a new file to write the linked device image to.
  auto TempFileOrErr = createOutputFile(ExecutableName, "fatbin");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 16> CmdArgs;
  CmdArgs.push_back(*FatBinaryPath);
  CmdArgs.push_back(Triple.isArch64Bit() ? "-64" : "-32");
  CmdArgs.push_back("--create");
  CmdArgs.push_back(*TempFileOrErr);
  for (const auto &[File, Arch] : InputFiles)
    CmdArgs.push_back(Args.MakeArgString(
        "--image3=kind=elf,sm=" + Arch.drop_front(3) + ",file=" + File));

  if (Error Err = executeCommands(*FatBinaryPath, CmdArgs))
    return std::move(Err);

  return *TempFileOrErr;
}
} // namespace nvptx

namespace amdgcn {

Expected<StringRef>
fatbinary(ArrayRef<std::tuple<StringRef, StringRef, StringRef>> InputFiles,
          const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("AMDGPU Fatbinary");

  // AMDGPU uses the clang-offload-bundler to bundle the linked images.
  Expected<std::string> OffloadBundlerPath = findProgram(
      "clang-offload-bundler", {getExecutableDir("clang-offload-bundler")});
  if (!OffloadBundlerPath)
    return OffloadBundlerPath.takeError();

  // Create a new file to write the linked device image to.
  auto TempFileOrErr = createOutputFile(ExecutableName, "hipfb");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  SmallVector<StringRef, 16> CmdArgs;
  CmdArgs.push_back(*OffloadBundlerPath);
  CmdArgs.push_back("-type=o");
  CmdArgs.push_back("-bundle-align=4096");

  if (Args.hasArg(OPT_compress))
    CmdArgs.push_back("-compress");
  if (auto *Arg = Args.getLastArg(OPT_compression_level_eq))
    CmdArgs.push_back(
        Args.MakeArgString(Twine("-compression-level=") + Arg->getValue()));

  llvm::Triple HostTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  SmallVector<StringRef> Targets = {
      Saver.save("-targets=host-" +
                 HostTriple.normalize(Triple::CanonicalForm::FOUR_IDENT))};
  for (const auto &[File, TripleRef, Arch] : InputFiles) {
    std::string NormalizedTriple =
        clang::normalizeForBundler(Triple(TripleRef), Arch);
    Targets.push_back(Saver.save("hip-" + NormalizedTriple + "-" + Arch));
  }
  CmdArgs.push_back(Saver.save(llvm::join(Targets, ",")));

#ifdef _WIN32
  CmdArgs.push_back("-input=NUL");
#else
  CmdArgs.push_back("-input=/dev/null");
#endif
  for (const auto &[File, Triple, Arch] : InputFiles)
    CmdArgs.push_back(Saver.save("-input=" + File));

  CmdArgs.push_back(Saver.save("-output=" + *TempFileOrErr));

  if (Error Err = executeCommands(*OffloadBundlerPath, CmdArgs))
    return std::move(Err);

  return *TempFileOrErr;
}
} // namespace amdgcn

namespace generic {
Expected<StringRef> clang(ArrayRef<StringRef> InputFiles, const ArgList &Args,
                          uint16_t ActiveOffloadKindMask) {
  llvm::TimeTraceScope TimeScope("Clang");
  // Use `clang` to invoke the appropriate device tools.
  Expected<std::string> ClangPath =
      findProgram("clang", {getExecutableDir("clang")});
  if (!ClangPath)
    return ClangPath.takeError();

  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  StringRef Arch = Args.getLastArgValue(OPT_arch_EQ);
  // Create a new file to write the linked device image to. Assume that the
  // input filename already has the device and architecture.
  std::string OutputFileBase =
      "." + Triple.getArchName().str() + "." + Arch.str();
  // Two device links can have the same architecture, e.g. igca_30r for
  // xe-mtl-u and for xe-mtl-h, so add the real devices to the output name.
  std::vector<std::string> Devices = Args.getAllArgValues(OPT_code_EQ);
  for (const std::string &Device : Devices)
    OutputFileBase += "." + Device;
  auto TempFileOrErr = createOutputFile(ExecutableName + OutputFileBase, "img");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  SmallVector<StringRef, 16> CmdArgs{
      *ClangPath,
      "--no-default-config",
      "-o",
      *TempFileOrErr,
      // Without -dumpdir, Clang will place auxiliary output files in the
      // temporary directory of TempFileOrErr, where they will not easily be
      // found by the user and might eventually be automatically removed.  Tell
      // Clang to instead place them alongside the final executable.
      "-dumpdir",
      Args.MakeArgString(ExecutableName + OutputFileBase + ".img."),
      Args.MakeArgString("--target=" + Triple.getTriple()),
  };

  if (!Arch.empty())
    Triple.isAMDGPU() ? CmdArgs.push_back(Args.MakeArgString("-mcpu=" + Arch))
                      : CmdArgs.push_back(Args.MakeArgString("-march=" + Arch));

  // Forward all of the `--offload-opt` and `-mllvm` options to the device.
  for (auto &Arg : Args.filtered(OPT_offload_opt_eq_minus, OPT_mllvm))
    CmdArgs.append(
        {"-Xlinker",
         Args.MakeArgString("--plugin-opt=" + StringRef(Arg->getValue()))});

  if (!Triple.isNVPTX() && !Triple.isSPIRV())
    CmdArgs.push_back("-Wl,--no-undefined");

  for (StringRef InputFile : InputFiles)
    CmdArgs.push_back(InputFile);

  // If this is CPU offloading we copy the input libraries.
  if (!Triple.isGPU()) {
    CmdArgs.push_back("-Wl,-Bsymbolic");
    CmdArgs.push_back("-shared");
    ArgStringList LinkerArgs;
    for (const opt::Arg *Arg :
         Args.filtered(OPT_INPUT, OPT_library, OPT_library_path, OPT_rpath,
                       OPT_whole_archive, OPT_no_whole_archive)) {
      // Sometimes needed libraries are passed by name, such as when using
      // sanitizers. We need to check the file magic for any libraries.
      if (Arg->getOption().matches(OPT_INPUT)) {
        if (!sys::fs::exists(Arg->getValue()) ||
            sys::fs::is_directory(Arg->getValue()))
          continue;

        file_magic Magic;
        if (auto EC = identify_magic(Arg->getValue(), Magic))
          return createStringError("Failed to open %s", Arg->getValue());
        if (Magic != file_magic::archive &&
            Magic != file_magic::elf_shared_object)
          continue;
      }
      if (Arg->getOption().matches(OPT_whole_archive))
        LinkerArgs.push_back(Args.MakeArgString("-Wl,--whole-archive"));
      else if (Arg->getOption().matches(OPT_no_whole_archive))
        LinkerArgs.push_back(Args.MakeArgString("-Wl,--no-whole-archive"));
      else
        Arg->render(Args, LinkerArgs);
    }
    llvm::append_range(CmdArgs, LinkerArgs);
  }

  // Pass on -mllvm options to the linker invocation.
  for (const opt::Arg *Arg : Args.filtered(OPT_mllvm))
    CmdArgs.append({"-Xlinker", Args.MakeArgString(
                                    "-mllvm=" + StringRef(Arg->getValue()))});

  if (SaveTemps && linkerSupportsLTO(Args))
    CmdArgs.push_back("-Wl,--save-temps");

  if (Args.hasArg(OPT_embed_bitcode)) {
    // SPIR-V does not use the LTO linker path, it links bitcode via llvm-link.
    if (Triple.isSPIRV())
      CmdArgs.push_back("-emit-llvm");
    else
      CmdArgs.push_back("-Wl,--lto-emit-llvm");
  }

  // For linking device code with the SYCL offload kind, special handling is
  // required. Passing --sycl-link to clang results in a call to
  // clang-sycl-linker, which also takes the real devices to compile for.
  if (ActiveOffloadKindMask & OFK_SYCL) {
    CmdArgs.push_back("--sycl-link");
    for (const std::string &Device : Devices)
      CmdArgs.append({"-Xlinker", Args.MakeArgString("--code=" + Device)});
    if (Args.hasArg(OPT_no_embed_virtual_arch))
      CmdArgs.append({"-Xlinker", "--no-embed-virtual-arch"});
  }

  for (StringRef Arg : Args.getAllArgValues(OPT_linker_arg_EQ))
    CmdArgs.append({"-Xlinker", Args.MakeArgString(Arg)});
  for (StringRef Arg : Args.getAllArgValues(OPT_compiler_arg_EQ))
    CmdArgs.push_back(Args.MakeArgString(Arg));

  // We cannot generate temporary assembly files to satisfy `--save-temps`
  // through the LTO pipeline. Launch a separate clang job to emit the file.
  sys::ProcessInfo AsmProc;
  if (SaveTemps && Triple.isAMDGPU()) {
    SmallVector<StringRef, 16> AsmArgs(CmdArgs);
    llvm::erase(AsmArgs, "-Wl,--save-temps");
    AsmArgs.append({"-Xlinker", "--lto-emit-asm"});
    if (Error Err = executeCommands(*ClangPath, AsmArgs, &AsmProc))
      return std::move(Err);
  }

  Error Err = executeCommands(*ClangPath, CmdArgs);
  if (SaveTemps && Triple.isAMDGPU() && !DryRun) {
    if (sys::Wait(AsmProc, std::nullopt).ReturnCode && !Err)
      Err = createStringError("'%s' failed",
                              sys::path::filename(*ClangPath).str().c_str());
  }
  if (Err)
    return std::move(Err);

  return *TempFileOrErr;
}
} // namespace generic

Expected<StringRef> linkDevice(ArrayRef<StringRef> InputFiles,
                               const ArgList &Args,
                               uint16_t ActiveOffloadKindMask) {
  const llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  switch (Triple.getArch()) {
  case Triple::nvptx:
  case Triple::nvptx64:
  case Triple::amdgpu:
  case Triple::x86:
  case Triple::x86_64:
  case Triple::aarch64:
  case Triple::aarch64_be:
  case Triple::ppc64:
  case Triple::ppc64le:
  case Triple::spirv64:
  case Triple::systemz:
  case Triple::loongarch64:
    return generic::clang(InputFiles, Args, ActiveOffloadKindMask);
  default:
    return createStringError(Triple.getArchName() +
                             " linking is not supported");
  }
}

Error containerizeRawImage(std::unique_ptr<MemoryBuffer> &Img, OffloadKind Kind,
                           const ArgList &Args) {
  llvm::Triple Triple(Args.getLastArgValue(OPT_triple_EQ));
  if (Kind == OFK_OpenMP && Triple.isSPIRV() &&
      Triple.getVendor() == llvm::Triple::Intel &&
      !Args.hasArg(OPT_embed_bitcode))
    return offloading::intel::containerizeOpenMPSPIRVImage(Img, Triple);
  return Error::success();
}

/// \return the real devices that \p Binary lists in "code".
SmallVector<StringRef> getCodeDevices(const OffloadBinary &Binary) {
  SmallVector<StringRef> Devices;
  Binary.getString("code").split(Devices, ',', /*MaxSplit=*/-1,
                                 /*KeepEmpty=*/false);
  return Devices;
}

/// \return the name to extract \p Binary to.
std::string getExtractedFileName(const OffloadBinary &Binary) {
  std::string Name =
      (sys::path::stem(Binary.getMemoryBufferRef().getBufferIdentifier()) +
       "-" + Binary.getTriple() + "-" + Binary.getArch())
          .str();
  for (StringRef Device : getCodeDevices(Binary))
    Name += ("." + Device).str();
  return Name;
}

Expected<StringRef> writeOffloadFile(const OffloadFile &File) {
  const OffloadBinary &Binary = *File.getBinary();

  auto TempFileOrErr = createOutputFile(getExtractedFileName(Binary), "o");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();

  Expected<std::unique_ptr<FileOutputBuffer>> OutputOrErr =
      FileOutputBuffer::create(*TempFileOrErr, Binary.getImage().size());
  if (!OutputOrErr)
    return OutputOrErr.takeError();
  std::unique_ptr<FileOutputBuffer> Output = std::move(*OutputOrErr);
  llvm::copy(Binary.getImage(), Output->getBufferStart());
  if (Error E = Output->commit())
    return std::move(E);

  return *TempFileOrErr;
}

// Compile the module to an object file using the appropriate target machine for
// the host triple.
Expected<StringRef> compileModule(Module &M, OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Compile module");
  std::string Msg;
  const Target *T = TargetRegistry::lookupTarget(M.getTargetTriple(), Msg);
  if (!T)
    return createStringError(Msg);

  auto Options = codegen::getTargetOptions(M.getContext().getLibraryOptions(),
                                           M.getTargetTriple());
  StringRef CPU = "";
  StringRef Features = "";
  std::unique_ptr<TargetMachine> TM(
      T->createTargetMachine(M.getTargetTriple(), CPU, Features, Options,
                             Reloc::PIC_, M.getCodeModel()));

  int FD = -1;
  auto TempFileOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "o");
  if (!TempFileOrErr)
    return TempFileOrErr.takeError();
  if (std::error_code EC = sys::fs::openFileForWrite(*TempFileOrErr, FD))
    return errorCodeToError(EC);

  auto OS = std::make_unique<llvm::raw_fd_ostream>(FD, true);

  legacy::PassManager CodeGenPasses;
  TargetLibraryInfoImpl TLII(M.getTargetTriple());
  CodeGenPasses.add(new TargetLibraryInfoWrapperPass(TLII));
  if (TM->addPassesToEmitFile(CodeGenPasses, *OS, nullptr,
                              CodeGenFileType::ObjectFile))
    return createStringError("Failed to execute host backend");
  CodeGenPasses.run(M);

  return *TempFileOrErr;
}

/// Performs the wrapping stage with individual tool invocations for verbose
/// printing.
Expected<StringRef>
wrapDeviceImagesVerbose(ArrayRef<std::unique_ptr<MemoryBuffer>> Buffers,
                        const ArgList &Args, OffloadKind Kind) {
  Expected<std::string> WrapperPath = findProgram(
      "llvm-offload-wrapper", {getExecutableDir("llvm-offload-wrapper")});
  if (!WrapperPath)
    return WrapperPath.takeError();

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  // Generate the runtime registration bitcode from the bundled images.
  auto BitcodeOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "bc");
  if (!BitcodeOrErr)
    return BitcodeOrErr.takeError();

  SmallVector<StringRef> WrapperArgs = {
      *WrapperPath,
      Args.MakeArgString("--kind=" + getOffloadKindName(Kind)),
      Args.MakeArgString("--triple=" + Triple.getTriple()),
      "-o",
      *BitcodeOrErr,
  };
  if ((Kind == OFK_OpenMP || Kind == OFK_OpenACC || Kind == OFK_SYCL) &&
      Args.hasArg(OPT_relocatable))
    WrapperArgs.push_back("--relocatable");
  for (const auto &Buffer : Buffers)
    WrapperArgs.push_back(Buffer->getBufferIdentifier());

  if (Error Err = executeCommands(*WrapperPath, WrapperArgs))
    return std::move(Err);

  // Compile the generated registration bitcode into a host object.
  Expected<std::string> ClangPath =
      findProgram("clang", {getExecutableDir("clang")});
  if (!ClangPath)
    return ClangPath.takeError();

  auto ObjectOrErr = createOutputFile(
      ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper", "o");
  if (!ObjectOrErr)
    return ObjectOrErr.takeError();

  const StringRef ClangArgs[] = {
      *ClangPath,
      "--no-default-config",
      Args.MakeArgString("--target=" + Triple.getTriple()),
      "-c",
      "-fPIC",
      "-o",
      *ObjectOrErr,
      *BitcodeOrErr,
  };
  if (Error Err = executeCommands(*ClangPath, ClangArgs))
    return std::move(Err);

  return *ObjectOrErr;
}

/// Creates the object file containing the device image and runtime
/// registration code from the device images stored in \p Images.
Expected<StringRef>
wrapDeviceImages(ArrayRef<std::unique_ptr<MemoryBuffer>> Buffers,
                 const ArgList &Args, OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Wrap bundled images");

  // We use the discrete tools if we are in verbose mode with '--save-temps'.
  if (Verbose && SaveTemps && !Args.hasArg(OPT_print_wrapped_module))
    return wrapDeviceImagesVerbose(Buffers, Args, Kind);

  SmallVector<ArrayRef<char>, 4> BuffersToWrap;
  for (const auto &Buffer : Buffers)
    BuffersToWrap.emplace_back(
        ArrayRef<char>(Buffer->getBufferStart(), Buffer->getBufferSize()));

  LLVMContext Context;
  Module M("offload.wrapper.module", Context);
  Triple TheTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  M.setTargetTriple(TheTriple);
  M.setDataLayout(TheTriple.computeDataLayout());

  switch (Kind) {
  case OFK_OpenMP:
    if (Error Err = offloading::wrapOpenMPBinaries(
            M, BuffersToWrap, offloading::getOffloadEntryArray(M),
            /*Suffix=*/"", /*Relocatable=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  case OFK_OpenACC:
    if (Error Err = offloading::wrapOpenACCBinaries(
            M, BuffersToWrap, offloading::getOffloadEntryArray(M),
            /*Relocatable=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  case OFK_Cuda:
    if (Error Err = offloading::wrapCudaBinary(
            M, BuffersToWrap.front(), offloading::getOffloadEntryArray(M),
            /*Suffix=*/"", /*EmitSurfacesAndTextures=*/false))
      return std::move(Err);
    break;
  case OFK_HIP:
    if (Error Err = offloading::wrapHIPBinary(
            M, BuffersToWrap.front(), offloading::getOffloadEntryArray(M)))
      return std::move(Err);
    break;
  case OFK_SYCL: {
    // TODO: fill these options once the Driver supports them.
    offloading::SYCLJITOptions Options;
    if (Error Err = offloading::wrapSYCLBinaries(
            M, BuffersToWrap.front(), Options,
            /*IsFinalizedImage=*/Args.hasArg(OPT_relocatable)))
      return std::move(Err);
    break;
  }
  default:
    return createStringError(getOffloadKindName(Kind) +
                             " wrapping is not supported");
  }

  if (Args.hasArg(OPT_print_wrapped_module))
    errs() << M;
  if (Args.hasArg(OPT_save_temps)) {
    int FD = -1;
    auto TempFileOrErr = createOutputFile(
        ExecutableName + "." + getOffloadKindName(Kind) + ".image.wrapper",
        "bc");
    if (!TempFileOrErr)
      return TempFileOrErr.takeError();
    if (std::error_code EC = sys::fs::openFileForWrite(*TempFileOrErr, FD))
      return errorCodeToError(EC);
    llvm::raw_fd_ostream OS(FD, true);
    WriteBitcodeToFile(M, OS);
  }

  auto FileOrErr = compileModule(M, Kind);
  if (!FileOrErr)
    return FileOrErr.takeError();
  return *FileOrErr;
}

/// Perform the OpenMP and OpenACC bundling with 'llvm-offload-binary' in
/// verbose mode.
Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleOmpAccVerbose(ArrayRef<OffloadingImage> Images) {
  Expected<std::string> OffloadBinaryPath = findProgram(
      "llvm-offload-binary", {getExecutableDir("llvm-offload-binary")});
  if (!OffloadBinaryPath)
    return OffloadBinaryPath.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  for (const OffloadingImage &Image : Images) {
    StringRef ImageFile = Image.Image->getBufferIdentifier();
    auto BinaryOrErr =
        createOutputFile(sys::path::stem(ImageFile) + "." +
                             getOffloadKindName(Image.TheOffloadKind),
                         "offload");
    if (!BinaryOrErr)
      return BinaryOrErr.takeError();

    std::string ImageArg = ("--image=file=" + ImageFile +
                            ",kind=" + getOffloadKindName(Image.TheOffloadKind))
                               .str();
    for (const auto &[Key, Value] : Image.StringData)
      ImageArg += ("," + Key + "=" + Value).str();

    SmallVector<StringRef> CmdArgs = {*OffloadBinaryPath, "-o", *BinaryOrErr,
                                      Saver.save(ImageArg)};
    if (Error Err = executeCommands(*OffloadBinaryPath, CmdArgs))
      return std::move(Err);

    auto BufferOrErr = MemoryBuffer::getFileOrSTDIN(*BinaryOrErr);
    if (std::error_code EC = BufferOrErr.getError()) {
      if (DryRun)
        BufferOrErr = MemoryBuffer::getMemBuffer("", *BinaryOrErr);
      else
        return createFileError(*BinaryOrErr, EC);
    }
    Buffers.emplace_back(std::move(*BufferOrErr));
  }

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleOmpAcc(ArrayRef<OffloadingImage> Images) {
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  for (const OffloadingImage &Image : Images)
    Buffers.emplace_back(
        MemoryBuffer::getMemBufferCopy(OffloadBinary::write(Image)));

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleSYCL(ArrayRef<OffloadingImage> Images) {
  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  assert(!Images.empty() && "expected at least one linked image");
  if (Images.size() == 1) {
    const MemoryBuffer &Image = *Images.front().Image;
    Buffers.emplace_back(MemoryBuffer::getMemBufferCopy(
        Image.getBuffer(), Image.getBufferIdentifier()));
    return std::move(Buffers);
  }

  // The SYCL runtime registers one offload binary per wrapper, so merge the
  // device images of all device links into one.
  SmallVector<std::unique_ptr<OffloadBinary>> Binaries;
  SmallVector<OffloadingImage> Merged;
  for (const OffloadingImage &Image : Images) {
    // A dry run has no linked output to read.
    if (Image.Image->getBufferSize() == 0)
      continue;

    auto BinariesOrErr = OffloadBinary::create(Image.Image->getMemBufferRef());
    if (!BinariesOrErr)
      return BinariesOrErr.takeError();
    for (std::unique_ptr<OffloadBinary> &Binary : *BinariesOrErr) {
      OffloadingImage Entry;
      Entry.TheImageKind = Binary->getImageKind();
      Entry.TheOffloadKind = Binary->getOffloadKind();
      Entry.Flags = Binary->getFlags();
      for (const auto &[Key, Value] : Binary->strings())
        Entry.StringData[Key] = Value;
      Entry.Image =
          MemoryBuffer::getMemBuffer(Binary->getImage(), "",
                                     /*RequiresNullTerminator=*/false);
      Merged.push_back(std::move(Entry));
      Binaries.push_back(std::move(Binary));
    }
  }

  SmallString<0> Data;
  if (!Merged.empty())
    Data = OffloadBinary::write(Merged);

  // With --save-temps, also write the merged offload binary to its own file,
  // which --wrapper-verbose passes to llvm-offload-wrapper.
  StringRef Identifier = Images.front().Image->getBufferIdentifier();
  if (SaveTemps) {
    auto FileOrErr = createOutputFile(ExecutableName + ".sycl.merged", "out");
    if (!FileOrErr)
      return FileOrErr.takeError();
    if (!DryRun) {
      int FD = -1;
      if (std::error_code EC = sys::fs::openFileForWrite(*FileOrErr, FD))
        return errorCodeToError(EC);
      llvm::raw_fd_ostream OS(FD, true);
      OS << Data;
    }
    Identifier = *FileOrErr;
  }
  Buffers.emplace_back(std::make_unique<SmallVectorMemoryBuffer>(
      std::move(Data), Identifier, /*RequiresNullTerminator=*/false));
  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleCuda(ArrayRef<OffloadingImage> Images, const ArgList &Args) {
  SmallVector<std::pair<StringRef, StringRef>, 4> InputFiles;
  for (const OffloadingImage &Image : Images)
    InputFiles.emplace_back(std::make_pair(Image.Image->getBufferIdentifier(),
                                           Image.StringData.lookup("arch")));

  auto FileOrErr = nvptx::fatbinary(InputFiles, Args);
  if (!FileOrErr)
    return FileOrErr.takeError();

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> ImageOrError =
      llvm::MemoryBuffer::getFileOrSTDIN(*FileOrErr);

  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  if (std::error_code EC = ImageOrError.getError()) {
    if (DryRun)
      ImageOrError = MemoryBuffer::getMemBuffer("", *FileOrErr);
    else
      return createFileError(*FileOrErr, EC);
  }
  Buffers.emplace_back(std::move(*ImageOrError));

  return std::move(Buffers);
}

Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleHIP(ArrayRef<OffloadingImage> Images, const ArgList &Args) {
  SmallVector<std::tuple<StringRef, StringRef, StringRef>, 4> InputFiles;
  for (const OffloadingImage &Image : Images)
    InputFiles.emplace_back(std::make_tuple(Image.Image->getBufferIdentifier(),
                                            Image.StringData.lookup("triple"),
                                            Image.StringData.lookup("arch")));

  auto FileOrErr = amdgcn::fatbinary(InputFiles, Args);
  if (!FileOrErr)
    return FileOrErr.takeError();

  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> ImageOrError =
      llvm::MemoryBuffer::getFileOrSTDIN(*FileOrErr);

  SmallVector<std::unique_ptr<MemoryBuffer>> Buffers;
  if (std::error_code EC = ImageOrError.getError()) {
    if (DryRun)
      ImageOrError = MemoryBuffer::getMemBuffer("", *FileOrErr);
    else
      return createFileError(*FileOrErr, EC);
  }
  Buffers.emplace_back(std::move(*ImageOrError));

  return std::move(Buffers);
}

/// Transforms the input \p Images into the binary format the runtime expects
/// for the given \p Kind.
Expected<SmallVector<std::unique_ptr<MemoryBuffer>>>
bundleLinkedOutput(ArrayRef<OffloadingImage> Images, const ArgList &Args,
                   OffloadKind Kind) {
  llvm::TimeTraceScope TimeScope("Bundle linked output");
  switch (Kind) {
  case OFK_OpenMP:
  case OFK_OpenACC:
    return (Verbose && SaveTemps) ? bundleOmpAccVerbose(Images)
                                  : bundleOmpAcc(Images);
  case OFK_SYCL:
    return bundleSYCL(Images);
  case OFK_Cuda:
    return bundleCuda(Images, Args);
  case OFK_HIP:
    return bundleHIP(Images, Args);
  default:
    return createStringError(getOffloadKindName(Kind) +
                             " bundling is not supported");
  }
}

/// Returns a new ArgList containing arguments used for the device linking
/// phase.
DerivedArgList getLinkerArgs(ArrayRef<OffloadFile> Input,
                             const InputArgList &Args) {
  DerivedArgList DAL(Args);
  for (Arg *A : Args)
    DAL.append(A);

  // Set the subarchitecture and target triple for this compilation.
  const OptTable &Tbl = getOptTable();
  const OffloadBinary &Binary = *Input.front().getBinary();
  StringRef Arch = Args.MakeArgString(Binary.getArch());
  DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_arch_EQ),
                   Arch == "generic" ? "" : Arch);
  DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_triple_EQ),
                   Args.MakeArgString(Binary.getTriple()));

  for (StringRef Device : getCodeDevices(Binary))
    DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_code_EQ),
                     Args.MakeArgString(Device));

  // Pass --no-embed-virtual-arch only if there is at least one non-generic
  // image (generic ones, arch=generic, come from objects compiled without
  // --offload-arch), and all of them ask to drop the virtual architecture
  // code. A missing "embed-virtual-arch" entry means the default for the
  // image's offload kind.
  size_t NumNonGenericImages = 0;
  size_t NumNonGenericAskingToDrop = 0;
  for (const OffloadFile &File : Input) {
    const OffloadBinary &Image = *File.getBinary();
    if (Image.getArch() == "generic")
      continue;
    ++NumNonGenericImages;
    StringRef Embed = Image.getString("embed-virtual-arch");
    bool KeepsVirtualArch =
        Embed.empty() ? embedsVirtualArchByDefault(Image.getOffloadKind())
                      : Embed != "0";
    if (!KeepsVirtualArch)
      ++NumNonGenericAskingToDrop;
  }
  if (NumNonGenericImages > 0 &&
      NumNonGenericAskingToDrop == NumNonGenericImages) {
    DAL.AddFlagArg(nullptr, Tbl.getOption(OPT_no_embed_virtual_arch));
  } else if (NumNonGenericAskingToDrop > 0) {
    std::scoped_lock<std::mutex> Lock(WarningMutex);
    raw_ostream &Warning = WithColor::warning(errs(), LinkerExecutable);
    Warning << "not all device images for '" << Binary.getArch() << "'";
    if (StringRef Code = Binary.getString("code"); !Code.empty())
      Warning << " with code '" << Code << "'";
    Warning << " were compiled with --no-offload-embed-virtual-arch; keeping "
               "the virtual architecture code\n";
  }

  // If every input file is bitcode we have whole program visibility as we
  // do only support static linking with bitcode.
  auto ContainsBitcode = [](const OffloadFile &F) {
    return identify_magic(F.getBinary()->getImage()) == file_magic::bitcode;
  };
  if (llvm::all_of(Input, ContainsBitcode))
    DAL.AddFlagArg(nullptr, Tbl.getOption(OPT_whole_program));

  llvm::Triple CurrentTT(DAL.getLastArgValue(OPT_triple_EQ));

  // Forward '-Xoffload-linker' options to the appropriate backend.
  for (StringRef Arg : Args.getAllArgValues(OPT_device_linker_args_EQ)) {
    auto [Triple, Value] = Arg.split('=');
    llvm::Triple TT(Triple);
    // If this isn't a recognized triple then it's an `arg=value` option.
    if (TT.getArch() == Triple::ArchType::UnknownArch)
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_linker_arg_EQ),
                       Args.MakeArgString(Arg));
    else if (Value.empty())
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_linker_arg_EQ),
                       Args.MakeArgString(Triple));
    else if (TT.isCompatibleWith(CurrentTT))
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_linker_arg_EQ),
                       Args.MakeArgString(Value));
  }

  // Forward '-Xoffload-compiler' options to the appropriate backend.
  for (StringRef Arg : Args.getAllArgValues(OPT_device_compiler_args_EQ)) {
    auto [Triple, Value] = Arg.split('=');
    llvm::Triple TT(Triple);
    // If this isn't a recognized triple then it's an `arg=value` option.
    if (TT.getArch() == Triple::ArchType::UnknownArch)
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_compiler_arg_EQ),
                       Args.MakeArgString(Arg));
    else if (Value.empty())
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_compiler_arg_EQ),
                       Args.MakeArgString(Triple));
    else if (TT.isCompatibleWith(CurrentTT))
      DAL.AddJoinedArg(nullptr, Tbl.getOption(OPT_compiler_arg_EQ),
                       Args.MakeArgString(Value));
  }

  return DAL;
}

Error handleOverrideImages(
    const InputArgList &Args,
    MapVector<OffloadKind, SmallVector<OffloadingImage, 0>> &Images) {
  for (StringRef Arg : Args.getAllArgValues(OPT_override_image)) {
    OffloadKind Kind = getOffloadKind(Arg.split("=").first);
    StringRef Filename = Arg.split("=").second;

    ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
        MemoryBuffer::getFileOrSTDIN(Filename);
    if (std::error_code EC = BufferOrErr.getError())
      return createFileError(Filename, EC);

    Expected<std::unique_ptr<ObjectFile>> ElfOrErr =
        ObjectFile::createELFObjectFile(**BufferOrErr,
                                        /*InitContent=*/false);
    if (!ElfOrErr)
      return ElfOrErr.takeError();
    ObjectFile &Elf = **ElfOrErr;

    OffloadingImage TheImage{};
    TheImage.TheImageKind = IMG_Object;
    TheImage.TheOffloadKind = Kind;
    TheImage.StringData["triple"] =
        Args.MakeArgString(Elf.makeTriple().getTriple());
    if (std::optional<StringRef> CPU = Elf.tryGetCPUName())
      TheImage.StringData["arch"] = Args.MakeArgString(*CPU);
    TheImage.Image = std::move(*BufferOrErr);

    Images[Kind].emplace_back(std::move(TheImage));
  }
  return Error::success();
}

/// Transforms all the extracted offloading input files into an image that can
/// be registered by the runtime. If NeedsWrapping is false, writes bundled
/// output directly without wrapping or host linking.
Expected<SmallVector<StringRef>>
linkAndWrapDeviceFiles(ArrayRef<SmallVector<OffloadFile>> LinkerInputFiles,
                       const InputArgList &Args, char **Argv, int Argc,
                       bool NeedsWrapping) {
  llvm::TimeTraceScope TimeScope("Handle all device input");

  std::mutex ImageMtx;
  MapVector<OffloadKind, SmallVector<OffloadingImage, 0>> Images;

  // Initialize the images with any overriding inputs.
  if (Args.hasArg(OPT_override_image))
    if (Error Err = handleOverrideImages(Args, Images))
      return std::move(Err);

  auto Err = parallelForEachError(LinkerInputFiles, [&](auto &Input) -> Error {
    llvm::TimeTraceScope TimeScope("Link device input");

    // Each thread needs its own copy of the base arguments to maintain
    // per-device argument storage of synthetic strings.
    BumpPtrAllocator Alloc;
    StringSaver Saver(Alloc);
    auto BaseArgs = parseWrapperArgs(Argc, Argv, Saver);
    auto LinkerArgs = getLinkerArgs(Input, BaseArgs);

    uint16_t ActiveOffloadKindMask = 0u;
    for (const auto &File : Input)
      ActiveOffloadKindMask |= File.getBinary()->getOffloadKind();

    // Linking images of SYCL offload kind with images of other kind is not
    // supported.
    // TODO: Remove the above limitation.
    if ((ActiveOffloadKindMask & OFK_SYCL) &&
        ((ActiveOffloadKindMask ^ OFK_SYCL) != 0))
      return createStringError("Linking images of SYCL offload kind with "
                               "images of any other kind is not supported");

    // Write any remaining device inputs to an output file.
    SmallVector<StringRef> InputFiles;
    for (const OffloadFile &File : Input) {
      auto FileNameOrErr = writeOffloadFile(File);
      if (!FileNameOrErr)
        return FileNameOrErr.takeError();
      InputFiles.emplace_back(*FileNameOrErr);
    }

    // Link the remaining device files using the device linker.
    auto OutputOrErr =
        linkDevice(InputFiles, LinkerArgs, ActiveOffloadKindMask);
    if (!OutputOrErr)
      return OutputOrErr.takeError();

    // Store the offloading image for each linked output file.
    for (OffloadKind Kind = OFK_FIRST; Kind != OFK_LAST;
         Kind = static_cast<OffloadKind>((uint16_t)(Kind) << 1)) {
      if ((ActiveOffloadKindMask & Kind) == 0)
        continue;
      llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> FileOrErr =
          llvm::MemoryBuffer::getFileOrSTDIN(*OutputOrErr);
      if (std::error_code EC = FileOrErr.getError()) {
        if (DryRun)
          FileOrErr = MemoryBuffer::getMemBuffer("", *OutputOrErr);
        else
          return createFileError(*OutputOrErr, EC);
      }

      // Manually containerize offloading images not in ELF format.
      if (Error E = containerizeRawImage(*FileOrErr, Kind, LinkerArgs))
        return E;

      std::scoped_lock<decltype(ImageMtx)> Guard(ImageMtx);
      OffloadingImage TheImage{};
      TheImage.TheImageKind =
          Args.hasArg(OPT_embed_bitcode) ? IMG_Bitcode : IMG_Object;
      TheImage.TheOffloadKind = Kind;
      TheImage.StringData["triple"] =
          Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_triple_EQ));
      TheImage.StringData["arch"] =
          Args.MakeArgString(LinkerArgs.getLastArgValue(OPT_arch_EQ));
      if (LinkerArgs.hasArg(OPT_code_EQ))
        TheImage.StringData["code"] = Args.MakeArgString(
            llvm::join(LinkerArgs.getAllArgValues(OPT_code_EQ), ","));
      TheImage.Image = std::move(*FileOrErr);

      Images[Kind].emplace_back(std::move(TheImage));
    }
    return Error::success();
  });
  if (Err)
    return std::move(Err);

  // Create a binary image of each offloading image and either embed it into a
  // new object file, or if all inputs were direct offload binaries, emit the
  // fat binary directly (e.g. .hipfb / .fatbin).
  SmallVector<StringRef> WrappedOutput;
  for (auto &[Kind, Input] : Images) {
    OffloadKind WrapperKind = usesLLVMOffloadWrapper(Input) ? OFK_OpenMP : Kind;
    // We sort the entries before bundling so they appear in a deterministic
    // order in the final binary.
    llvm::sort(Input, [](OffloadingImage &A, OffloadingImage &B) {
      StringRef TripleA = A.StringData.lookup("triple");
      StringRef TripleB = B.StringData.lookup("triple");
      StringRef ArchA = A.StringData.lookup("arch");
      StringRef ArchB = B.StringData.lookup("arch");
      if (TripleA != TripleB)
        return TripleA > TripleB;
      if (ArchA != ArchB)
        return ArchA > ArchB;
      StringRef CodeA = A.StringData.lookup("code");
      StringRef CodeB = B.StringData.lookup("code");
      if (CodeA != CodeB)
        return CodeA > CodeB;
      return A.TheOffloadKind < B.TheOffloadKind;
    });
    auto BundledImagesOrErr = bundleLinkedOutput(Input, Args, WrapperKind);
    if (!BundledImagesOrErr)
      return BundledImagesOrErr.takeError();

    if (!NeedsWrapping) {
      if (BundledImagesOrErr->size() != 1)
        return createStringError(
            "Expected a single bundled image for direct fat binary output");

      Expected<std::unique_ptr<FileOutputBuffer>> FOBOrErr =
          FileOutputBuffer::create(
              ExecutableName, BundledImagesOrErr->front()->getBufferSize());
      if (!FOBOrErr)
        return FOBOrErr.takeError();
      std::unique_ptr<FileOutputBuffer> FOB = std::move(*FOBOrErr);
      llvm::copy(BundledImagesOrErr->front()->getBuffer(),
                 FOB->getBufferStart());
      if (Error E = FOB->commit())
        return std::move(E);

      continue;
    }

    auto OutputOrErr = wrapDeviceImages(*BundledImagesOrErr, Args, WrapperKind);
    if (!OutputOrErr)
      return OutputOrErr.takeError();
    WrappedOutput.push_back(*OutputOrErr);
  }

  return WrappedOutput;
}

std::optional<std::string> findFile(StringRef Dir, StringRef Root,
                                    const Twine &Name) {
  SmallString<128> Path;
  if (Dir.starts_with("="))
    sys::path::append(Path, Root, Dir.substr(1), Name);
  else
    sys::path::append(Path, Dir, Name);

  if (sys::fs::exists(Path))
    return static_cast<std::string>(Path);
  return std::nullopt;
}

std::optional<std::string>
findFromSearchPaths(StringRef Name, StringRef Root,
                    ArrayRef<StringRef> SearchPaths) {
  for (StringRef Dir : SearchPaths)
    if (std::optional<std::string> File = findFile(Dir, Root, Name))
      return File;
  return std::nullopt;
}

std::optional<std::string>
searchLibraryBaseName(StringRef Name, StringRef Root,
                      ArrayRef<StringRef> SearchPaths,
                      const llvm::Triple &HostTriple) {
  SmallVector<std::string> Candidates;
  if (HostTriple.isOSWindows())
    Candidates = {"lib" + Name.str() + ".dll.a", Name.str() + ".dll.a",
                  "lib" + Name.str() + ".a", Name.str() + ".lib"};
  else if (HostTriple.isOSBinFormatMachO())
    Candidates = {"lib" + Name.str() + ".tbd", "lib" + Name.str() + ".dylib",
                  "lib" + Name.str() + ".so", "lib" + Name.str() + ".a"};
  else
    Candidates = {"lib" + Name.str() + ".so", "lib" + Name.str() + ".a"};

  for (StringRef Dir : SearchPaths)
    for (StringRef Candidate : Candidates)
      if (std::optional<std::string> File = findFile(Dir, Root, Candidate))
        return File;
  return std::nullopt;
}

/// Search for static libraries in the linker's library path given input like
/// `-lfoo` or `-l:libfoo.a`.
std::optional<std::string> searchLibrary(StringRef Input, StringRef Root,
                                         ArrayRef<StringRef> SearchPaths,
                                         const llvm::Triple &HostTriple) {
  if (Input.starts_with(":"))
    return findFromSearchPaths(Input.drop_front(), Root, SearchPaths);
  if (Input.ends_with(".lib"))
    return findFromSearchPaths(Input, Root, SearchPaths);
  return searchLibraryBaseName(Input, Root, SearchPaths, HostTriple);
}

/// Search for an input file given by name, e.g. `foo.lib`. COFF linkers use
/// this in place of `-lfoo` and look it up in \p SearchPaths.
std::optional<std::string> searchInput(StringRef Input, StringRef Root,
                                       ArrayRef<StringRef> SearchPaths) {
  if (sys::fs::exists(Input))
    return std::string(Input);
  return findFromSearchPaths(Input, Root, SearchPaths);
}

/// In verbose mode we need to replay the extracted files so the user can
/// reproduce the generated. This only prints the steps that would result in the
/// same output files given the input.
Error emitExtractCommands(
    ArrayRef<SmallVector<OffloadFile>> InputsForTarget,
    const DenseMap<StringRef, StringRef> &SourceForImage) {
  Expected<std::string> OffloadBinaryPath = findProgram(
      "llvm-offload-binary", {getExecutableDir("llvm-offload-binary")});
  if (!OffloadBinaryPath)
    return OffloadBinaryPath.takeError();

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  MapVector<StringRef, SmallVector<StringRef>> Commands;
  DenseSet<StringRef> Seen;
  // Filter on an empty "code" only if some image has one, so that an image
  // without "code" does not also match one with it for the same architecture.
  bool AnyCode = llvm::any_of(InputsForTarget, [](const auto &Input) {
    return llvm::any_of(Input, [](const OffloadFile &File) {
      return !File.getBinary()->getString("code").empty();
    });
  });
  for (const auto &Input : InputsForTarget) {
    for (const OffloadFile &File : Input) {
      const OffloadBinary &Binary = *File.getBinary();
      StringRef Identifier = Binary.getMemoryBufferRef().getBufferIdentifier();
      StringRef Source = SourceForImage.lookup(Identifier);
      if (Source.empty())
        Source = Identifier;

      auto OutputOrErr = createOutputFile(getExtractedFileName(Binary), "o");
      if (!OutputOrErr)
        return OutputOrErr.takeError();

      std::string ImageArg =
          ("--image=kind=" + getOffloadKindName(Binary.getOffloadKind()) +
           ",triple=" + Binary.getTriple())
              .str();
      if (!Binary.getArch().empty())
        ImageArg += (",arch=" + Binary.getArch()).str();
      SmallVector<StringRef> Devices = getCodeDevices(Binary);
      if (Devices.empty() && AnyCode)
        ImageArg += ",code=";
      for (StringRef Device : Devices)
        ImageArg += (",code=" + Device).str();
      file_magic Magic;
      if (!identify_magic(Source, Magic) && Magic == file_magic::archive)
        ImageArg += (",member=" + sys::path::filename(Identifier)).str();
      ImageArg += (",file=" + *OutputOrErr).str();

      // Shared images only need to be extracted once per source.
      StringRef SavedImage = Saver.save(ImageArg);
      if (!Seen.insert(Saver.save(Source + "\x01" + SavedImage)).second)
        continue;
      Commands[Source].push_back(SavedImage);
    }
  }

  for (const auto &[Source, Images] : Commands) {
    SmallVector<StringRef> CmdArgs = {*OffloadBinaryPath, Source};
    llvm::append_range(CmdArgs, Images);
    printCommands(CmdArgs);
  }
  return Error::success();
}

/// Search the input files and libraries for embedded device offloading code
/// and add it to the list of files to be linked. Files coming from static
/// libraries are only added to the input if they are used by an existing
/// input file. Returns a list of input files intended for a single linking job.
Expected<SmallVector<SmallVector<OffloadFile>>>
getDeviceInput(const ArgList &Args) {
  llvm::TimeTraceScope TimeScope("ExtractDeviceCode");

  // Skip all the input if the user is overriding the output.
  if (Args.hasArg(OPT_override_image))
    return SmallVector<SmallVector<OffloadFile>>();

  const llvm::Triple HostTriple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));

  StringRef Root = Args.getLastArgValue(OPT_sysroot_EQ);
  SmallVector<StringRef> LibraryPaths;
  for (const opt::Arg *Arg : Args.filtered(OPT_library_path, OPT_libpath))
    LibraryPaths.push_back(Arg->getValue());

  // Only `link.exe` style linkers search for their input files.
  SmallVector<StringRef> InputPaths;
  for (const opt::Arg *Arg : Args.filtered(OPT_libpath))
    InputPaths.push_back(Arg->getValue());

  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);

  // ld64 also searches its default library paths under each -syslibroot.
  for (StringRef Dir : {"/usr/lib", "/usr/local/lib"})
    for (const opt::Arg *Arg : Args.filtered(OPT_syslibroot))
      LibraryPaths.push_back(Saver.save(Twine(Arg->getValue()) + Dir));

  // Try to extract device code from the linker input files.
  bool WholeArchive = Args.hasArg(OPT_wholearchive_flag);
  SmallVector<OffloadFile> ObjectFilesToExtract;
  SmallVector<OffloadFile> ArchiveFilesToExtract;
  DenseMap<StringRef, StringRef> SourceForImage;
  for (const opt::Arg *Arg :
       Args.filtered(OPT_INPUT, OPT_library, OPT_wholearchive_file,
                     OPT_whole_archive, OPT_no_whole_archive)) {
    if (Arg->getOption().matches(OPT_whole_archive) ||
        Arg->getOption().matches(OPT_no_whole_archive)) {
      WholeArchive = Arg->getOption().matches(OPT_whole_archive);
      continue;
    }

    std::optional<std::string> Filename =
        Arg->getOption().matches(OPT_library)
            ? searchLibrary(Arg->getValue(), Root, LibraryPaths, HostTriple)
            : searchInput(Arg->getValue(), Root, InputPaths);

    if (!Filename && Arg->getOption().matches(OPT_library))
      return createStringError("unable to find library -l%s", Arg->getValue());

    if (!Filename || !sys::fs::exists(*Filename) ||
        sys::fs::is_directory(*Filename))
      continue;

    // Unlike `--whole-archive`, `/wholearchive:` applies to a single library.
    bool ExtractWholeArchive =
        WholeArchive || Arg->getOption().matches(OPT_wholearchive_file);

    ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
        MemoryBuffer::getFileOrSTDIN(*Filename);
    if (std::error_code EC = BufferOrErr.getError())
      return createFileError(*Filename, EC);

    MemoryBufferRef Buffer = **BufferOrErr;
    if (identify_magic(Buffer.getBuffer()) == file_magic::elf_shared_object)
      continue;

    SmallVector<OffloadFile> Binaries;
    if (Error Err = extractOffloadBinaries(Buffer, Binaries))
      return std::move(Err);

    for (auto &Binary : Binaries) {
      if (Verbose && SaveTemps)
        SourceForImage.try_emplace(
            Binary.getBinary()->getMemoryBufferRef().getBufferIdentifier(),
            Saver.save(StringRef(*Filename)));
      if (identify_magic(Buffer.getBuffer()) == file_magic::archive &&
          !ExtractWholeArchive)
        ArchiveFilesToExtract.emplace_back(std::move(Binary));
      else
        ObjectFilesToExtract.emplace_back(std::move(Binary));
    }
  }

  // Handle the most specific target-ids first so a generic input merges last.
  llvm::stable_sort(ObjectFilesToExtract,
                    [](const OffloadFile &A, const OffloadFile &B) {
                      return A.getBinary()->getArch().count(':') >
                             B.getBinary()->getArch().count(':');
                    });

  // Link all standard input files and update the list of symbols.
  MapVector<OffloadFile::TargetID, SmallVector<OffloadFile, 0>> InputFiles;
  for (OffloadFile &Binary : ObjectFilesToExtract) {
    if (!Binary.getBinary())
      continue;

    OffloadFile::TargetID Target = Binary;
    SmallVector<OffloadFile::TargetID> CompatibleTargets;
    for (const auto &[ID, Input] : InputFiles)
      if (object::areTargetsEquivalent(Target, ID))
        CompatibleTargets.emplace_back(ID);

    // Seed a new image when no existing target can provide for this input.
    if (CompatibleTargets.empty())
      CompatibleTargets.emplace_back(Target);

    for (const auto &[Index, ID] : llvm::enumerate(CompatibleTargets)) {
      // If another target needs this binary it must be copied instead.
      if (Index == CompatibleTargets.size() - 1)
        InputFiles[ID].emplace_back(std::move(Binary));
      else
        InputFiles[ID].emplace_back(Binary.copy());
    }
  }

  llvm::DenseSet<StringRef> ShouldExtract;
  for (StringRef Arg : Args.getAllArgValues(OPT_should_extract))
    ShouldExtract.insert(Saver.save(Arg));

  // We only extract archive members from the fat binary if we find a used or
  // requested target. Unlike normal static archive handling, we just extract
  // every object file contained in the archive.
  for (OffloadFile &Binary : ArchiveFilesToExtract) {
    if (!Binary.getBinary())
      continue;

    SmallVector<OffloadFile::TargetID> CompatibleTargets = {Binary};
    for (const auto &[ID, Input] : InputFiles)
      if (OffloadFile::TargetID(Binary) != ID &&
          object::areTargetsCompatible(Binary, ID))
        CompatibleTargets.emplace_back(ID);

    for (const auto &[Index, ID] : llvm::enumerate(CompatibleTargets)) {
      // Only extract if we have an object matching this target or it
      // was specifically requested.
      if (!InputFiles.count(ID) && !ShouldExtract.contains(ID.Arch))
        continue;

      // If another target needs this binary it must be copied instead.
      if (Index == CompatibleTargets.size() - 1)
        InputFiles[ID].emplace_back(std::move(Binary));
      else
        InputFiles[ID].emplace_back(Binary.copy());
    }
  }

  SmallVector<SmallVector<OffloadFile>> InputsForTarget;
  for (auto &[ID, Input] : InputFiles)
    InputsForTarget.emplace_back(std::move(Input));

  if (Verbose && SaveTemps)
    if (Error Err = emitExtractCommands(InputsForTarget, SourceForImage))
      return std::move(Err);

  return std::move(InputsForTarget);
}

} // namespace

int main(int Argc, char **Argv) {
  InitLLVM X(Argc, Argv);
  InitializeAllTargetInfos();
  InitializeAllTargets();
  InitializeAllTargetMCs();
  InitializeAllAsmParsers();
  InitializeAllAsmPrinters();

  LinkerExecutable = Argv[0];
  sys::PrintStackTraceOnErrorSignal(Argv[0]);

  const OptTable &Tbl = getOptTable();
  BumpPtrAllocator Alloc;
  StringSaver Saver(Alloc);
  Visibility VisibilityMask;
  auto Args = parseWrapperArgs(Argc, Argv, Saver, &VisibilityMask);

  if (Args.hasArg(OPT_help) || Args.hasArg(OPT_help_hidden)) {
    Tbl.printHelp(
        outs(),
        "clang-linker-wrapper [options] -- <options to pass to the linker>",
        "\nA wrapper utility over the host linker. It scans the input files\n"
        "for sections that require additional processing prior to linking.\n"
        "It will then transparently pass all arguments and input to the\n"
        "specified host linker to create the final binary.\n",
        Args.hasArg(OPT_help_hidden), Args.hasArg(OPT_help_hidden),
        VisibilityMask);
    return EXIT_SUCCESS;
  }
  if (Args.hasArg(OPT_version)) {
    printVersion(outs());
    return EXIT_SUCCESS;
  }

  // This forwards '-mllvm' arguments to LLVM if present.
  SmallVector<const char *> NewArgv = {Argv[0]};
  for (const opt::Arg *Arg : Args.filtered(OPT_mllvm))
    NewArgv.push_back(Arg->getValue());
  for (const opt::Arg *Arg : Args.filtered(OPT_offload_opt_eq_minus))
    NewArgv.push_back(Arg->getValue());
  cl::LibraryOptionsContext LibraryOptions;
  cl::parseCommandLineOptions(LibraryOptions, NewArgv);

  Verbose = Args.hasArg(OPT_verbose);
  DryRun = Args.hasArg(OPT_dry_run);
  SaveTemps = Args.hasArg(OPT_save_temps);
  CudaBinaryPath = Args.getLastArgValue(OPT_cuda_path_EQ).str();
  CanonicalPrefixes = !Args.hasArg(OPT_no_canonical_prefixes);

  llvm::Triple Triple(
      Args.getLastArgValue(OPT_host_triple_EQ, sys::getDefaultTargetTriple()));
  if (Args.hasArg(OPT_o))
    ExecutableName = Args.getLastArgValue(OPT_o, "a.out");
  else if (Args.hasArg(OPT_out))
    ExecutableName = Args.getLastArgValue(OPT_out, "a.exe");
  else
    ExecutableName = Triple.isOSWindows() ? "a.exe" : "a.out";

  parallel::strategy = hardware_concurrency(1);
  if (auto *Arg = Args.getLastArg(OPT_wrapper_jobs)) {
    StringRef Val = Arg->getValue();
    if (Val.equals_insensitive("jobserver"))
      parallel::strategy = jobserver_concurrency();
    else {
      unsigned Threads = 0;
      if (!llvm::to_integer(Val, Threads) || Threads == 0)
        reportError(createStringError(
            "%s: expected a positive integer or 'jobserver', got '%s'",
            Arg->getSpelling().data(), Val.data()));
      else
        parallel::strategy = hardware_concurrency(Threads);
    }
  }

  if (Args.hasArg(OPT_wrapper_time_trace_eq)) {
    unsigned Granularity;
    if (Args.getLastArgValue(OPT_wrapper_time_trace_granularity, "500")
            .getAsInteger(10, Granularity))
      reportError(
          createStringError("invalid value for time trace granularity"));
    timeTraceProfilerInitialize(Granularity, Argv[0]);
  }

  {
    llvm::TimeTraceScope TimeScope("Execute linker wrapper");

    // Extract the device input files stored in the host fat binary.
    auto DeviceInputFiles = getDeviceInput(Args);
    if (!DeviceInputFiles)
      reportError(DeviceInputFiles.takeError());

    // Check if we should emit fat binary directly without wrapping or host
    // linking.
    bool EmitFatbinOnly = Args.hasArg(OPT_emit_fatbin_only);

    // Link and process the device images. The function may emit a direct fat
    // binary if --emit-fatbin-only is specified.
    auto FilesOrErr = linkAndWrapDeviceFiles(*DeviceInputFiles, Args, Argv,
                                             Argc, !EmitFatbinOnly);
    if (!FilesOrErr)
      reportError(FilesOrErr.takeError());

    // Run the host linking job with the rendered arguments.
    if (!EmitFatbinOnly) {
      if (Error Err = runLinker(*FilesOrErr, Args))
        reportError(std::move(Err));
    }
  }

  if (const opt::Arg *Arg = Args.getLastArg(OPT_wrapper_time_trace_eq)) {
    if (Error Err = timeTraceProfilerWrite(Arg->getValue(), ExecutableName))
      reportError(std::move(Err));
    timeTraceProfilerCleanup();
  }

  // Remove the temporary files created.
  if (!SaveTemps)
    for (const auto &TempFile : TempFiles)
      if (std::error_code EC = sys::fs::remove(TempFile))
        reportError(createFileError(TempFile, EC));

  return EXIT_SUCCESS;
}
