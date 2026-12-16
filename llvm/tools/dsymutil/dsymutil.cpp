//===- dsymutil.cpp - Debug info dumping utility for llvm -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This program is a utility that aims to be a dropin replacement for Darwin's
// dsymutil.
//===----------------------------------------------------------------------===//

#include "dsymutil.h"
#include "BinaryHolder.h"
#include "CFBundle.h"
#include "DebugMap.h"
#include "DwarfLinkerForBinary.h"
#include "LinkDiagnostics.h"
#include "LinkUtils.h"
#include "MachOUtils.h"
#include "Reproducer.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/DebugInfo/DIContext.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/DWARF/DWARFVerifier.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/MachO.h"
#include "llvm/Option/Arg.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/Option.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/CrashRecoveryContext.h"
#include "llvm/Support/Driver.h"
#include "llvm/Support/FileCollector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/YAMLTraits.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/thread.h"
#include "llvm/TargetParser/Triple.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <system_error>

using namespace llvm;
using namespace llvm::dsymutil;
using namespace object;
using namespace llvm::dwarf_linker;

namespace {
enum ID {
  OPT_INVALID = 0, // This is not an option ID.
#define OPTION(...) LLVM_MAKE_OPT_ID(__VA_ARGS__),
#include "Options.inc"
#undef OPTION
};

using namespace llvm::opt;
#define OPTTABLE_CODE
#include "Options.inc"

class DsymutilOptTable : public opt::OptTable {
public:
  DsymutilOptTable() : opt::OptTable(optionTables()) {}
};
} // namespace

enum class DWARFVerify : uint8_t {
  None = 0,
  Input = 1 << 0,
  Output = 1 << 1,
  OutputOnValidInput = 1 << 2,
  All = Input | Output,
  Auto = Input | OutputOnValidInput,
#if !defined(NDEBUG) || defined(EXPENSIVE_CHECKS)
  Default = Auto
#else
  Default = None
#endif
};

inline bool flagIsSet(DWARFVerify Flags, DWARFVerify SingleFlag) {
  return static_cast<uint8_t>(Flags) & static_cast<uint8_t>(SingleFlag);
}

struct DsymutilOptions {
  bool DumpDebugMap = false;
  bool DumpStab = false;
  bool Flat = false;
  bool InputIsYAMLDebugMap = false;
  bool ForceKeepFunctionForStatic = false;
  bool NoObjectTimestamp = false;
  std::string OutputFile;
  std::string Toolchain;
  std::string CodesignIdentity;
  std::string ReproducerPath;
  std::string AllowFile;
  std::string DisallowFile;
  std::vector<std::string> Archs;
  std::vector<std::string> InputFiles;
  unsigned NumThreads;
  DWARFVerify Verify = DWARFVerify::Default;
  ReproducerMode ReproMode = ReproducerMode::GenerateOnCrash;
  dsymutil::LinkOptions LinkOpts;
};

/// Return a list of input files. This function has logic for dealing with the
/// special case where we might have dSYM bundles as input. The function
/// returns an error when the directory structure doesn't match that of a dSYM
/// bundle.
static Expected<std::vector<std::string>> getInputs(opt::InputArgList &Args,
                                                    bool DsymAsInput) {
  std::vector<std::string> InputFiles;
  for (auto *File : Args.filtered(OPT_INPUT))
    InputFiles.push_back(File->getValue());

  if (!DsymAsInput)
    return InputFiles;

  // If we are updating, we might get dSYM bundles as input.
  std::vector<std::string> Inputs;
  for (const auto &Input : InputFiles) {
    if (!sys::fs::is_directory(Input)) {
      Inputs.push_back(Input);
      continue;
    }

    // Make sure that we're dealing with a dSYM bundle.
    SmallString<256> BundlePath(Input);
    sys::path::append(BundlePath, "Contents", "Resources", "DWARF");
    if (!sys::fs::is_directory(BundlePath))
      return make_error<StringError>(
          Input + " is a directory, but doesn't look like a dSYM bundle.",
          inconvertibleErrorCode());

    // Create a directory iterator to iterate over all the entries in the
    // bundle.
    std::error_code EC;
    sys::fs::directory_iterator DirIt(BundlePath, EC);
    sys::fs::directory_iterator DirEnd;
    if (EC)
      return errorCodeToError(EC);

    // Add each entry to the list of inputs.
    while (DirIt != DirEnd) {
      Inputs.push_back(DirIt->path());
      DirIt.increment(EC);
      if (EC)
        return errorCodeToError(EC);
    }
  }
  return Inputs;
}

// Verify that the given combination of options makes sense.
static Error verifyOptions(const DsymutilOptions &Options) {
  if (Options.LinkOpts.Verbose && Options.LinkOpts.Quiet) {
    return make_error<StringError>(
        "--quiet and --verbose cannot be specified together",
        errc::invalid_argument);
  }

  if (Options.InputFiles.empty()) {
    return make_error<StringError>("no input files specified",
                                   errc::invalid_argument);
  }

  // An update replaces the debug info of the input.
  if (Options.LinkOpts.Update &&
      Options.LinkOpts.DWARFLinkerType == DsymutilDWARFLinkerType::Parallel2)
    return make_error<StringError>(
        "--update is not yet implemented by --linker=parallel2",
        errc::invalid_argument);

  if (!Options.Flat && Options.OutputFile == "-")
    return make_error<StringError>(
        "cannot emit to standard output without --flat.",
        errc::invalid_argument);

  if (Options.InputFiles.size() > 1 && Options.Flat &&
      !Options.OutputFile.empty())
    return make_error<StringError>(
        "cannot use -o with multiple inputs in flat mode.",
        errc::invalid_argument);

  if (!Options.ReproducerPath.empty() &&
      Options.ReproMode != ReproducerMode::Use)
    return make_error<StringError>(
        "cannot combine --gen-reproducer and --use-reproducer.",
        errc::invalid_argument);

  if (Options.InputIsYAMLDebugMap &&
      (!Options.AllowFile.empty() || !Options.DisallowFile.empty()))
    return make_error<StringError>(
        "-y and --allow/--disallow cannot be specified together",
        errc::invalid_argument);

  if (!Options.AllowFile.empty() && !Options.DisallowFile.empty())
    return make_error<StringError>(
        "--allow and --disallow cannot be specified together",
        errc::invalid_argument);

  if (Options.Flat && !Options.LinkOpts.EmbedResources.empty())
    return make_error<StringError>(
        "--embed-resource is not supported with --flat",
        errc::invalid_argument);

  if (!Options.CodesignIdentity.empty() && Options.Flat)
    return make_error<StringError>(
        "--codesign is not supported with --flat: no bundle to sign",
        errc::invalid_argument);

  if (!Options.CodesignIdentity.empty() && Options.LinkOpts.NoOutput)
    return make_error<StringError>(
        "--codesign is not supported with --no-output: nothing to sign",
        errc::invalid_argument);

  return Error::success();
}

static Expected<DsymutilAccelTableKind>
getAccelTableKind(opt::InputArgList &Args) {
  if (opt::Arg *Accelerator = Args.getLastArg(OPT_accelerator)) {
    StringRef S = Accelerator->getValue();
    if (S == "Apple")
      return DsymutilAccelTableKind::Apple;
    if (S == "Dwarf")
      return DsymutilAccelTableKind::Dwarf;
    if (S == "Pub")
      return DsymutilAccelTableKind::Pub;
    if (S == "Default")
      return DsymutilAccelTableKind::Default;
    if (S == "None")
      return DsymutilAccelTableKind::None;
    return make_error<StringError>("invalid accelerator type specified: '" + S +
                                       "'. Supported values are 'Apple', "
                                       "'Dwarf', 'Pub', 'Default' and 'None'.",
                                   inconvertibleErrorCode());
  }
  return DsymutilAccelTableKind::Default;
}

static Expected<DsymutilDWARFLinkerType>
getDWARFLinkerType(opt::InputArgList &Args) {
  if (opt::Arg *LinkerType = Args.getLastArg(OPT_linker)) {
    StringRef S = LinkerType->getValue();
    if (S == "classic")
      return DsymutilDWARFLinkerType::Classic;
    if (S == "parallel")
      return DsymutilDWARFLinkerType::Parallel;
    // Not listed below: It doesn't work yet, and will replace 'parallel' once
    // it does.
    if (S == "parallel2")
      return DsymutilDWARFLinkerType::Parallel2;
    return make_error<StringError>("invalid DWARF linker type specified: '" +
                                       S +
                                       "'. Supported values are 'classic', "
                                       "'parallel'.",
                                   inconvertibleErrorCode());
  }

  return DsymutilDWARFLinkerType::Parallel;
}

/// Warns about the options in \p Args that the DWARF linker has to implement,
/// at least in part, and that the parallel2 linker does not implement yet. All
/// other options are handled outside of the DWARF linker.
static void warnAboutUnimplementedOptions(const opt::InputArgList &Args) {
  for (const opt::Arg *Arg : Args) {
    switch (Arg->getOption().getID()) {
    case OPT_accelerator:
    case OPT_keep_func_for_static:
    case OPT_no_odr:
    case OPT_object_prefix_map:
    case OPT_statistics:
    case OPT_threads:
    case OPT_verbose:
      break;
    case OPT_verify_dwarf:
      // Verifying the output is not up to the DWARF linker.
      if (StringRef(Arg->getValue()) == "none" ||
          StringRef(Arg->getValue()) == "output")
        continue;
      break;
    default:
      continue;
    }
    WithColor::warning() << "'" << Arg->getSpelling()
                         << "' not yet implemented by --linker=parallel2\n";
  }
}

static Expected<ReproducerMode> getReproducerMode(opt::InputArgList &Args) {
  if (Args.hasArg(OPT_gen_reproducer))
    return ReproducerMode::GenerateOnExit;
  if (opt::Arg *Reproducer = Args.getLastArg(OPT_reproducer)) {
    StringRef S = Reproducer->getValue();
    if (S == "GenerateOnExit")
      return ReproducerMode::GenerateOnExit;
    if (S == "GenerateOnCrash")
      return ReproducerMode::GenerateOnCrash;
    if (S == "Off")
      return ReproducerMode::Off;
    return make_error<StringError>(
        "invalid reproducer mode: '" + S +
            "'. Supported values are 'GenerateOnExit', 'GenerateOnCrash', "
            "'Off'.",
        inconvertibleErrorCode());
  }
  return ReproducerMode::GenerateOnCrash;
}

static Expected<DWARFVerify> getVerifyKind(opt::InputArgList &Args) {
  if (Args.hasArg(OPT_verify))
    return DWARFVerify::Output;
  if (opt::Arg *Verify = Args.getLastArg(OPT_verify_dwarf)) {
    StringRef S = Verify->getValue();
    if (S == "input")
      return DWARFVerify::Input;
    if (S == "output")
      return DWARFVerify::Output;
    if (S == "all")
      return DWARFVerify::All;
    if (S == "auto")
      return DWARFVerify::Auto;
    if (S == "none")
      return DWARFVerify::None;
    return make_error<StringError>("invalid verify type specified: '" + S +
                                       "'. Supported values are 'none', "
                                       "'input', 'output', 'all' and 'auto'.",
                                   inconvertibleErrorCode());
  }
  return DWARFVerify::Default;
}

/// Parses the command line options into the LinkOptions struct and performs
/// some sanity checking. Returns an error in case the latter fails.
static Expected<DsymutilOptions> getOptions(opt::InputArgList &Args) {
  DsymutilOptions Options;

  Options.DumpDebugMap = Args.hasArg(OPT_dump_debug_map);
  Options.DumpStab = Args.hasArg(OPT_symtab);
  Options.Flat = Args.hasArg(OPT_flat);
  Options.InputIsYAMLDebugMap = Args.hasArg(OPT_yaml_input);
  Options.NoObjectTimestamp = Args.hasArg(OPT_no_object_timestamp);

  if (Expected<DWARFVerify> Verify = getVerifyKind(Args)) {
    Options.Verify = *Verify;
  } else {
    return Verify.takeError();
  }

  Options.LinkOpts.NoODR = Args.hasArg(OPT_no_odr);
  Options.LinkOpts.VerifyInputDWARF =
      flagIsSet(Options.Verify, DWARFVerify::Input);
  Options.LinkOpts.NoOutput = Args.hasArg(OPT_no_output);
  Options.LinkOpts.NoTimestamp = Args.hasArg(OPT_no_swiftmodule_timestamp);
  Options.LinkOpts.Update = Args.hasArg(OPT_update);
  Options.LinkOpts.Verbose = Args.hasArg(OPT_verbose);
  Options.LinkOpts.Quiet = Args.hasArg(OPT_quiet);
  Options.LinkOpts.Statistics = Args.hasArg(OPT_statistics);
  Options.LinkOpts.Fat64 = Args.hasArg(OPT_fat64);
  Options.LinkOpts.KeepFunctionForStatic =
      Args.hasArg(OPT_keep_func_for_static);
  Options.LinkOpts.AllowSectionHeaderOffsetOverflow =
      Args.hasArg(OPT_allow_section_header_offset_overflow);

  if (opt::Arg *ReproducerPath = Args.getLastArg(OPT_use_reproducer)) {
    Options.ReproMode = ReproducerMode::Use;
    Options.ReproducerPath = ReproducerPath->getValue();
  } else {
    if (Expected<ReproducerMode> ReproMode = getReproducerMode(Args)) {
      Options.ReproMode = *ReproMode;
    } else {
      return ReproMode.takeError();
    }
  }

  if (Expected<DsymutilAccelTableKind> AccelKind = getAccelTableKind(Args)) {
    Options.LinkOpts.TheAccelTableKind = *AccelKind;
  } else {
    return AccelKind.takeError();
  }

  if (Expected<DsymutilDWARFLinkerType> DWARFLinkerType =
          getDWARFLinkerType(Args)) {
    Options.LinkOpts.DWARFLinkerType = *DWARFLinkerType;
  } else {
    return DWARFLinkerType.takeError();
  }
  if (Options.LinkOpts.DWARFLinkerType == DsymutilDWARFLinkerType::Parallel2)
    warnAboutUnimplementedOptions(Args);

  if (Expected<std::vector<std::string>> InputFiles =
          getInputs(Args, Options.LinkOpts.Update)) {
    Options.InputFiles = std::move(*InputFiles);
  } else {
    return InputFiles.takeError();
  }

  for (auto *Arch : Args.filtered(OPT_arch))
    Options.Archs.push_back(Arch->getValue());

  if (opt::Arg *OsoPrependPath = Args.getLastArg(OPT_oso_prepend_path))
    Options.LinkOpts.PrependPath = OsoPrependPath->getValue();

  for (const auto &Arg : Args.getAllArgValues(OPT_object_prefix_map)) {
    auto Split = StringRef(Arg).split('=');
    Options.LinkOpts.ObjectPrefixMap.insert(
        {std::string(Split.first), std::string(Split.second)});
  }

  if (opt::Arg *OutputFile = Args.getLastArg(OPT_output))
    Options.OutputFile = OutputFile->getValue();

  if (opt::Arg *Toolchain = Args.getLastArg(OPT_toolchain))
    Options.Toolchain = Toolchain->getValue();

  if (opt::Arg *Codesign = Args.getLastArg(OPT_codesign))
    Options.CodesignIdentity = Codesign->getValue();

  if (Args.hasArg(OPT_assembly))
    Options.LinkOpts.FileType = DWARFLinkerBase::OutputFileType::Assembly;

  if (opt::Arg *NumThreads = Args.getLastArg(OPT_threads))
    Options.LinkOpts.Threads = atoi(NumThreads->getValue());
  else
    Options.LinkOpts.Threads = 0; // Use all available hardware threads

  if (Options.DumpDebugMap || Options.LinkOpts.Verbose)
    Options.LinkOpts.Threads = 1;

  if (opt::Arg *RemarksPrependPath = Args.getLastArg(OPT_remarks_prepend_path))
    Options.LinkOpts.RemarksPrependPath = RemarksPrependPath->getValue();

  if (opt::Arg *RemarksOutputFormat =
          Args.getLastArg(OPT_remarks_output_format)) {
    if (Expected<remarks::Format> FormatOrErr =
            remarks::parseFormat(RemarksOutputFormat->getValue()))
      Options.LinkOpts.RemarksFormat = *FormatOrErr;
    else
      return FormatOrErr.takeError();
  }

  Options.LinkOpts.RemarksKeepAll =
      !Args.hasArg(OPT_remarks_drop_without_debug);

  Options.LinkOpts.IncludeSwiftModulesFromInterface =
      Args.hasArg(OPT_include_swiftmodules_from_interface);

  if (opt::Arg *BuildVariantSuffix = Args.getLastArg(OPT_build_variant_suffix))
    Options.LinkOpts.BuildVariantSuffix = BuildVariantSuffix->getValue();

  for (auto *Arg : Args.filtered(OPT_embed_resource)) {
    StringRef Val = Arg->getValue();
    auto [Src, Dst] = Val.split('=');
    if (Src.empty() || Dst.empty())
      return make_error<StringError>("invalid --embed-resource argument '" +
                                         Val +
                                         "': expected <src-path>=<dst-path>",
                                     inconvertibleErrorCode());

    // Reject destinations that would escape the Resources directory.
    SmallString<128> NormalizedDst(Dst);
    sys::path::remove_dots(NormalizedDst, /*remove_dot_dot=*/true);
    if (sys::path::is_absolute(NormalizedDst) ||
        NormalizedDst.starts_with(".."))
      return make_error<StringError>(
          "invalid --embed-resource destination '" + Dst +
              "': must be a relative path within the bundle",
          inconvertibleErrorCode());
    Options.LinkOpts.EmbedResources[NormalizedDst] = Src.str();
  }

  for (auto *SearchPath : Args.filtered(OPT_dsym_search_path))
    Options.LinkOpts.DSYMSearchPaths.push_back(SearchPath->getValue());

  if (opt::Arg *AllowArg = Args.getLastArg(OPT_allow))
    Options.AllowFile = AllowArg->getValue();

  if (opt::Arg *DisallowArg = Args.getLastArg(OPT_disallow))
    Options.DisallowFile = DisallowArg->getValue();

  if (Error E = verifyOptions(Options))
    return std::move(E);
  return Options;
}

static Error createPlistFile(StringRef Bin, StringRef BundleRoot,
                             StringRef Toolchain,
                             LinkDiagnostics &Diagnostics) {
  // Create plist file to write to.
  SmallString<128> InfoPlist(BundleRoot);
  sys::path::append(InfoPlist, "Contents/Info.plist");
  std::error_code EC;
  raw_fd_ostream PL(InfoPlist, EC, sys::fs::OF_TextWithCRLF);
  if (EC)
    return make_error<StringError>(
        "cannot create Plist: " + toString(errorCodeToError(EC)), EC);

  CFBundleInfo BI = getBundleInfo(Bin, Diagnostics);

  if (BI.IDStr.empty()) {
    StringRef BundleID = *sys::path::rbegin(BundleRoot);
    if (sys::path::extension(BundleRoot) == ".dSYM")
      BI.IDStr = std::string(sys::path::stem(BundleID));
    else
      BI.IDStr = std::string(BundleID);
  }

  // Print out information to the plist file.
  PL << "<?xml version=\"1.0\" encoding=\"UTF-8\"\?>\n"
     << "<!DOCTYPE plist PUBLIC \"-//Apple Computer//DTD PLIST 1.0//EN\" "
     << "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
     << "<plist version=\"1.0\">\n"
     << "\t<dict>\n"
     << "\t\t<key>CFBundleDevelopmentRegion</key>\n"
     << "\t\t<string>English</string>\n"
     << "\t\t<key>CFBundleIdentifier</key>\n"
     << "\t\t<string>com.apple.xcode.dsym.";
  printHTMLEscaped(BI.IDStr, PL);
  PL << "</string>\n"
     << "\t\t<key>CFBundleInfoDictionaryVersion</key>\n"
     << "\t\t<string>6.0</string>\n"
     << "\t\t<key>CFBundlePackageType</key>\n"
     << "\t\t<string>dSYM</string>\n"
     << "\t\t<key>CFBundleSignature</key>\n"
     << "\t\t<string>\?\?\?\?</string>\n";

  if (!BI.OmitShortVersion()) {
    PL << "\t\t<key>CFBundleShortVersionString</key>\n";
    PL << "\t\t<string>";
    printHTMLEscaped(BI.ShortVersionStr, PL);
    PL << "</string>\n";
  }

  PL << "\t\t<key>CFBundleVersion</key>\n";
  PL << "\t\t<string>";
  printHTMLEscaped(BI.VersionStr, PL);
  PL << "</string>\n";

  if (!Toolchain.empty()) {
    PL << "\t\t<key>Toolchain</key>\n";
    PL << "\t\t<string>";
    printHTMLEscaped(Toolchain, PL);
    PL << "</string>\n";
  }

  PL << "\t</dict>\n"
     << "</plist>\n";

  return finishOutput(PL, InfoPlist);
}

static Error createBundleDir(StringRef BundleBase) {
  SmallString<128> Bundle(BundleBase);
  sys::path::append(Bundle, "Contents", "Resources", "DWARF");
  if (std::error_code EC =
          create_directories(Bundle.str(), true, sys::fs::perms::all_all))
    return make_error<StringError>(
        "cannot create bundle: " + toString(errorCodeToError(EC)), EC);

  return Error::success();
}

static bool verifyOutput(StringRef OutputFile, StringRef Arch,
                         DsymutilOptions Options, LinkDiagnostics &Messages) {

  if (OutputFile == "-") {
    if (!Options.LinkOpts.Quiet)
      Messages.warning("verification skipped for " + Arch +
                       " because writing to stdout.");
    return true;
  }

  if (Options.LinkOpts.NoOutput) {
    if (!Options.LinkOpts.Quiet)
      Messages.warning("verification skipped for " + Arch +
                       " because --no-output was passed.");
    return true;
  }

  Expected<OwningBinary<Binary>> BinOrErr = createBinary(OutputFile);
  if (!BinOrErr)
    return Messages.error(OutputFile + ": " + toString(BinOrErr.takeError()));

  Binary &Binary = *BinOrErr.get().getBinary();
  if (auto *Obj = dyn_cast<MachOObjectFile>(&Binary)) {
    std::unique_ptr<DWARFContext> DICtx = DWARFContext::create(*Obj);
    if (DICtx->getMaxVersion() > 5) {
      if (!Options.LinkOpts.Quiet)
        Messages.warning(
            "verification skipped for " + Arch +
            " because DWARF standard greater than v5 is not supported yet.");
      return true;
    }

    if (Options.LinkOpts.Verbose)
      Messages.log("Verifying DWARF for architecture: " + Arch);

    std::string Buffer;
    raw_string_ostream VerifyOS(Buffer);

    DIDumpOptions DumpOpts;
    bool success = DICtx->verify(VerifyOS, DumpOpts.noImplicitRecursion());
    if (!success)
      Messages.outputVerificationFailed(Arch, Buffer);
    return success;
  }

  return false;
}

namespace {
struct OutputLocation {
  OutputLocation(std::string DWARFFile,
                 std::optional<std::string> ResourceDir = {})
      : DWARFFile(DWARFFile), ResourceDir(ResourceDir) {}
  /// This method is a workaround for older compilers.
  std::optional<std::string> getResourceDir() const { return ResourceDir; }
  std::string DWARFFile;
  std::optional<std::string> ResourceDir;
};
} // namespace

static Expected<OutputLocation>
getOutputFileName(StringRef InputFile, const DsymutilOptions &Options,
                  LinkDiagnostics &Diagnostics) {
  if (Options.OutputFile == "-")
    return OutputLocation(Options.OutputFile);

  // When updating, do in place replacement.
  if (Options.OutputFile.empty() && Options.LinkOpts.Update)
    return OutputLocation(std::string(InputFile));

  // When dumping the debug map, just return an empty output location. This
  // allows us to compute the output location once.
  if (Options.DumpDebugMap)
    return OutputLocation("");

  // If a flat dSYM has been requested, things are pretty simple.
  if (Options.Flat) {
    if (Options.OutputFile.empty()) {
      if (InputFile == "-")
        return OutputLocation{"a.out.dwarf", {}};
      return OutputLocation((InputFile + ".dwarf").str());
    }

    return OutputLocation(Options.OutputFile);
  }

  // We need to create/update a dSYM bundle.
  // A bundle hierarchy looks like this:
  //   <bundle name>.dSYM/
  //       Contents/
  //          Info.plist
  //          Resources/
  //             DWARF/
  //                <DWARF file(s)>
  std::string DwarfFile =
      std::string(InputFile == "-" ? StringRef("a.out") : InputFile);
  SmallString<128> Path(Options.OutputFile);
  if (Path.empty())
    Path = DwarfFile + ".dSYM";
  if (!Options.LinkOpts.NoOutput) {
    if (auto E = createBundleDir(Path))
      return std::move(E);
    if (auto E =
            createPlistFile(DwarfFile, Path, Options.Toolchain, Diagnostics))
      return std::move(E);
  }

  sys::path::append(Path, "Contents", "Resources");
  std::string ResourceDir = std::string(Path);
  sys::path::append(Path, "DWARF", sys::path::filename(DwarfFile));
  return OutputLocation(std::string(Path), ResourceDir);
}

static Error codesignBundle(StringRef BundlePath, StringRef Identity,
                            StringRef SDKPath) {
  auto Path = sys::findProgramByName("codesign", ArrayRef(SDKPath));
  if (!Path)
    Path = sys::findProgramByName("codesign");

  if (!Path)
    return make_error<StringError>(
        "codesign not found: " + Path.getError().message(), Path.getError());

  SmallVector<StringRef, 5> Args;
  Args.push_back("codesign");
  Args.push_back("-f");
  Args.push_back("-s");
  Args.push_back(Identity);
  Args.push_back(BundlePath);

  std::string ErrMsg;
  int Result =
      sys::ExecuteAndWait(*Path, Args, std::nullopt, {}, 0, 0, &ErrMsg);
  if (Result)
    return make_error<StringError>("codesign failed: " + ErrMsg,
                                   inconvertibleErrorCode());

  return Error::success();
}

int dsymutil_main(int argc, char **argv, const llvm::ToolContext &) {
  // Parse arguments.
  DsymutilOptTable T;
  unsigned MAI;
  unsigned MAC;
  ArrayRef<const char *> ArgsArr = ArrayRef(argv + 1, argc - 1);
  opt::InputArgList Args = T.ParseArgs(ArgsArr, MAI, MAC);

  void *P = (void *)(intptr_t)getOutputFileName;
  std::string SDKPath = sys::fs::getMainExecutable(argv[0], P);
  SDKPath = std::string(sys::path::parent_path(SDKPath));

  for (auto *Arg : Args.filtered(OPT_UNKNOWN)) {
    WithColor::warning() << "ignoring unknown option: " << Arg->getSpelling()
                         << '\n';
  }

  if (Args.hasArg(OPT_help)) {
    T.printHelp(
        outs(), (std::string(argv[0]) + " [options] <input files>").c_str(),
        "manipulate archived DWARF debug symbol files.\n\n"
        "dsymutil links the DWARF debug information found in the object files\n"
        "for the executable <input file> by using debug symbols information\n"
        "contained in its symbol table.\n",
        false);
    return EXIT_SUCCESS;
  }

  if (Args.hasArg(OPT_version)) {
    cl::PrintVersionMessage();
    return EXIT_SUCCESS;
  }

  auto OptionsOrErr = getOptions(Args);
  if (!OptionsOrErr) {
    WithColor::error() << toString(OptionsOrErr.takeError()) << '\n';
    return EXIT_FAILURE;
  }

  auto &Options = *OptionsOrErr;

  InitializeAllTargetInfos();
  InitializeAllTargetMCs();
  InitializeAllTargets();
  InitializeAllAsmPrinters();

  auto Repro = Reproducer::createReproducer(Options.ReproMode,
                                            Options.ReproducerPath, argc, argv);
  if (!Repro) {
    WithColor::error() << toString(Repro.takeError()) << '\n';
    return EXIT_FAILURE;
  }

  Options.LinkOpts.VFS = (*Repro)->getVFS();

  for (const auto &Arch : Options.Archs)
    if (Arch != "*" && Arch != "all" &&
        !object::MachOObjectFile::isValidArch(Arch)) {
      WithColor::error() << "unsupported cpu architecture: '" << Arch << "'\n";
      return EXIT_FAILURE;
    }

  for (auto &InputFile : Options.InputFiles) {
    // Shared a single binary holder for all the link steps.
    LinkDiagnostics Messages(errs(), Options.LinkOpts.Verbose);
    BinaryHolder::Options BinOpts{Messages, Options.LinkOpts.Verbose,
                                  !Options.NoObjectTimestamp};
    BinaryHolder BinHolder(Options.LinkOpts.VFS, BinOpts);

    // Dump the symbol table for each input file and requested arch
    if (Options.DumpStab) {
      if (!dumpStab(BinHolder, InputFile, Options.Archs,
                    Options.LinkOpts.DSYMSearchPaths,
                    Options.LinkOpts.PrependPath,
                    Options.LinkOpts.BuildVariantSuffix))
        return EXIT_FAILURE;
      continue;
    }

    // Parse allow/disallow object list YAML files if specified.
    std::optional<StringSet<>> ObjectFilter;
    enum ObjectFilterType ObjectFilterType = Allow;

    auto ParseAllowDisallowFile =
        [&](const std::string &FilePath) -> Expected<StringSet<>> {
      auto BufOrErr = MemoryBuffer::getFile(FilePath, /*IsText=*/true);
      if (!BufOrErr)
        return make_error<StringError>(
            Twine("cannot open allow/disallow file '") + FilePath +
                "': " + BufOrErr.getError().message(),
            BufOrErr.getError());

      StringSet<> Result;
      StringRef Content = (*BufOrErr)->getBuffer();
      if (!Content.trim().empty()) {
        yaml::Input YAMLIn(Content);
        std::unique_ptr<DebugMapFilter> DebugMapFilter;
        YAMLIn >> DebugMapFilter;
        if (YAMLIn.error())
          return make_error<StringError>(
              Twine("cannot parse allow/disallow file '") + FilePath + "'",
              YAMLIn.error());
        for (const auto &Entry : *DebugMapFilter) {
          SmallString<80> Path(Options.LinkOpts.PrependPath);
          sys::path::append(Path, Entry->getObjectFilename());
          Result.insert(Path);
        }
      }
      return Result;
    };

    if (!Options.AllowFile.empty()) {
      auto AllowedOrErr = ParseAllowDisallowFile(Options.AllowFile);
      if (!AllowedOrErr) {
        Messages.error(toString(AllowedOrErr.takeError()));
        return EXIT_FAILURE;
      }
      ObjectFilter = std::move(*AllowedOrErr);
      ObjectFilterType = Allow;
    }

    if (!Options.DisallowFile.empty()) {
      auto DisallowedOrErr = ParseAllowDisallowFile(Options.DisallowFile);
      if (!DisallowedOrErr) {
        Messages.error(toString(DisallowedOrErr.takeError()));
        return EXIT_FAILURE;
      }
      ObjectFilter = std::move(*DisallowedOrErr);
      ObjectFilterType = Disallow;
    }

    auto DebugMapPtrsOrErr = parseDebugMap(
        BinHolder, InputFile, Options.Archs, Options.LinkOpts.DSYMSearchPaths,
        Options.LinkOpts.PrependPath, Options.LinkOpts.BuildVariantSuffix,
        Options.LinkOpts.Verbose, Options.InputIsYAMLDebugMap, ObjectFilter,
        ObjectFilterType);

    if (auto EC = DebugMapPtrsOrErr.getError()) {
      Messages.error("cannot parse the debug map for '" + InputFile +
                     "': " + EC.message());
      return EXIT_FAILURE;
    }

    // Remember the number of debug maps that are being processed to decide how
    // to name the remark files.
    Options.LinkOpts.NumDebugMaps = DebugMapPtrsOrErr->size();

    if (Options.LinkOpts.Update) {
      // The debug map should be empty. Add one object file corresponding to
      // the input file.
      for (auto &Map : *DebugMapPtrsOrErr)
        Map->addDebugMapObject(InputFile,
                               sys::TimePoint<std::chrono::seconds>());
    }

    // Ensure that the debug map is not empty (anymore).
    if (DebugMapPtrsOrErr->empty()) {
      Messages.error("no architecture to link");
      return EXIT_FAILURE;
    }

    // Compute the output location and update the resource directory.
    Expected<OutputLocation> OutputLocationOrErr =
        getOutputFileName(InputFile, Options, Messages);
    if (!OutputLocationOrErr) {
      Messages.error(toString(OutputLocationOrErr.takeError()));
      return EXIT_FAILURE;
    }
    Options.LinkOpts.ResourceDir = OutputLocationOrErr->getResourceDir();

    // Use a single thread for --statistics and --verbose (which forces one
    // thread) so the per-architecture link output is emitted in order.
    DefaultThreadPool ThreadPool(hardware_concurrency(
        Options.LinkOpts.Statistics ? 1 : Options.LinkOpts.Threads));

    // If there is more than one link to execute, we need to generate
    // temporary files.
    const bool NeedsTempFiles =
        !Options.DumpDebugMap && (Options.OutputFile != "-") &&
        (DebugMapPtrsOrErr->size() != 1 || Options.LinkOpts.Update);

    std::atomic_char AllOK(1);
    SmallVector<std::string, 4> TempFiles;
    scope_exit Cleanup([&] {
      for (const auto &Path : TempFiles)
        sys::fs::remove(Path);
    });

    // Set up a crash recovery context.
    CrashRecoveryContext::Enable();
    CrashRecoveryContext CRC;
    CRC.DumpStackAndCleanupOnFailure = true;

    const bool Crashed = !CRC.RunSafely([&]() {
      for (auto &Map : *DebugMapPtrsOrErr) {
        if (Options.DumpDebugMap) {
          Map->print(outs());
          continue;
        }

        if (Map->begin() == Map->end() && !Options.LinkOpts.Quiet)
          Messages.warning(
              "no debug symbols in executable (-arch " +
              MachOUtils::getArchName(Map->getTriple().getArchName()) + ")");

        // Using a std::shared_ptr rather than std::unique_ptr because move-only
        // types don't work with std::bind in the ThreadPool implementation.
        std::shared_ptr<raw_fd_ostream> OS;

        std::string OutputFile = OutputLocationOrErr->DWARFFile;
        if (NeedsTempFiles) {
          int FD;
          SmallString<128> Path;
          if (std::error_code EC =
                  sys::fs::createTemporaryFile("dsym", "dwarf", FD, Path)) {
            Messages.error(EC.message());
            AllOK.fetch_and(false);
            break;
          }
          OS = std::make_shared<raw_fd_ostream>(FD, /*shouldClose=*/true);
          OutputFile = TempFiles.emplace_back(Path.str());
        } else {
          std::error_code EC;
          OS = std::make_shared<raw_fd_ostream>(
              Options.LinkOpts.NoOutput ? "-" : OutputFile, EC,
              sys::fs::OF_None);
          if (EC) {
            Messages.error(OutputFile + ": " + EC.message());
            AllOK.fetch_and(false);
            break;
          }
        }

        auto LinkLambda = [&,
                           OutputFile](std::shared_ptr<raw_fd_ostream> Stream) {
          // Print the debug map here, on the thread that links it, so verbose
          // output stays interleaved per architecture.
          if (Options.LinkOpts.Verbose)
            Map->print(outs());
          DwarfLinkerForBinary Linker(*Stream, BinHolder, Options.LinkOpts,
                                      Messages, &ThreadPool);
          AllOK.fetch_and(Linker.link(*Map));
          StringRef StreamPath = Options.LinkOpts.NoOutput && !NeedsTempFiles
                                     ? "-"
                                     : StringRef(OutputFile);
          if (Error E = finishOutput(*Stream, StreamPath)) {
            Messages.error(toString(std::move(E)));
            AllOK = false;
            return;
          }
          if (flagIsSet(Options.Verify, DWARFVerify::Output) ||
              (flagIsSet(Options.Verify, DWARFVerify::OutputOnValidInput) &&
               !Linker.InputVerificationFailed())) {
            AllOK.fetch_and(verifyOutput(
                OutputFile, Map->getTriple().getArchName(), Options, Messages));
          }
        };

        ThreadPool.async(LinkLambda, OS);
      }

      ThreadPool.wait();
      if (AllOK && NeedsTempFiles) {
        if (auto E = MachOUtils::generateUniversalBinary(
                TempFiles, OutputLocationOrErr->DWARFFile, Options.LinkOpts,
                Messages)) {
          Messages.error(toString(std::move(E)));
          AllOK = false;
        }
      }
    });

    if (Crashed)
      (*Repro)->generate();

    if (!AllOK || Crashed)
      return EXIT_FAILURE;

    if (!Options.CodesignIdentity.empty()) {
      StringRef DWARFFile = OutputLocationOrErr->DWARFFile;
      auto Pos = DWARFFile.find(".dSYM/");
      if (Pos == StringRef::npos)
        Pos = DWARFFile.find(".dSYM");
      if (Pos != StringRef::npos) {
        std::string BundlePath = DWARFFile.substr(0, Pos + 5).str();
        if (auto E =
                codesignBundle(BundlePath, Options.CodesignIdentity, SDKPath)) {
          Messages.error(toString(std::move(E)));
          return EXIT_FAILURE;
        }
      }
    }

    // Bump the .dSYM bundle directory's mtime so macOS Spotlight reimports
    // the (possibly new) UUID. Rewriting the inner DWARF file alone leaves
    // the bundle directory mtime frozen, and Spotlight keeps serving the
    // previous build's UUID, falling through to slow dsymForUUID lookups.
    {
      StringRef DWARFFile = OutputLocationOrErr->DWARFFile;
      // Walk components from the right: the innermost match is the bundle
      // itself, even when a parent directory is also named *.dSYM.
      StringRef BundlePath;
      for (auto I = sys::path::rbegin(DWARFFile),
                E = sys::path::rend(DWARFFile);
           I != E; ++I) {
        StringRef Component = *I;
        if (sys::path::extension(Component) == ".dSYM") {
          BundlePath = DWARFFile.substr(0, Component.end() - DWARFFile.begin());
          break;
        }
      }
      if (!BundlePath.empty()) {
        auto Now = std::chrono::system_clock::now();
        if (auto EC =
                sys::fs::setLastAccessAndModificationTime(BundlePath, Now))
          Messages.warning("could not update mtime of " + BundlePath + ": " +
                           EC.message());
      }
    }
  }

  return EXIT_SUCCESS;
}
