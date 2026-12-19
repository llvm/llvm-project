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

#include "LinkJob.h"
#include "Reproducer.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Object/MachO.h"
#include "llvm/Option/Arg.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Option/OptTable.h"
#include "llvm/Option/Option.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/CrashRecoveryContext.h"
#include "llvm/Support/Driver.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdint>
#include <cstdlib>
#include <string>
#include <system_error>

using namespace llvm;
using namespace llvm::dsymutil;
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

struct DsymutilOptions : LinkJob {
  std::string CodesignIdentity;
  std::string ReproducerPath;
  std::vector<std::string> InputFiles;
  ReproducerMode ReproMode = ReproducerMode::GenerateOnCrash;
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

  void *P = (void *)(intptr_t)dsymutil_main;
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

  CrashRecoveryContext::Enable();
  for (const auto &Input : Options.InputFiles) {
    Error E = linkInput(
        Input, Options, errs(),
        [&](auto Work) {
          CrashRecoveryContext CRC;
          CRC.DumpStackAndCleanupOnFailure = true;
          if (CRC.RunSafely(Work))
            return true;
          (*Repro)->generate();
          return false;
        },
        [&](StringRef DWARFFile) -> Error {
          if (!Options.CodesignIdentity.empty()) {
            auto Pos = DWARFFile.find(".dSYM/");
            if (Pos == StringRef::npos)
              Pos = DWARFFile.find(".dSYM");
            if (Pos != StringRef::npos) {
              std::string BundlePath = DWARFFile.substr(0, Pos + 5).str();
              if (auto E = codesignBundle(BundlePath, Options.CodesignIdentity,
                                          SDKPath))
                return E;
            }
          }

          return Error::success();
        });
    if (E) {
      logAllUnhandledErrors(std::move(E), WithColor::error(), "");
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}
