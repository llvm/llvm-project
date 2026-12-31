//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ToolDrivers/dsymutil/Dsymutil.h"
#include "BinaryHolder.h"
#include "CFBundle.h"
#include "DebugMap.h"
#include "DwarfLinkerForBinary.h"
#include "LinkDiagnostics.h"
#include "LinkJob.h"
#include "LinkUtils.h"
#include "MachOUtils.h"
#include "dsymutil.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/DebugInfo/DIContext.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/MachO.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ThreadPool.h"
#include "llvm/Support/YAMLTraits.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include <cstdint>
#include <string>
#include <system_error>

using namespace llvm;
using namespace llvm::dsymutil;
using namespace object;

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

static bool verifyOutput(StringRef OutputFile, StringRef Arch, LinkJob Options,
                         LinkDiagnostics &Messages) {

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
getOutputFileName(StringRef InputFile, const LinkJob &Options,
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

Error llvm::dsymutil::linkInput(StringRef InputFile, LinkJob &Options,
                                raw_ostream &Diagnostics,
                                function_ref<bool(function_ref<void()>)> Run,
                                function_ref<Error(StringRef)> AfterLink) {
  // Shared a single binary holder for all the link steps.
  LinkDiagnostics Messages(Diagnostics, Options.LinkOpts.Verbose);
  BinaryHolder::Options BinOpts{Messages, Options.LinkOpts.Verbose,
                                !Options.NoObjectTimestamp};
  BinaryHolder BinHolder(Options.LinkOpts.VFS, BinOpts);

  // Dump the symbol table for each input file and requested arch
  if (Options.DumpStab) {
    if (!dumpStab(BinHolder, InputFile, Options.Archs,
                  Options.LinkOpts.DSYMSearchPaths,
                  Options.LinkOpts.PrependPath,
                  Options.LinkOpts.BuildVariantSuffix))
      return createStringError("could not dump symbol table for %s",
                               InputFile.str().c_str());
    return Error::success();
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
    if (!AllowedOrErr)
      return AllowedOrErr.takeError();
    ObjectFilter = std::move(*AllowedOrErr);
    ObjectFilterType = Allow;
  }

  if (!Options.DisallowFile.empty()) {
    auto DisallowedOrErr = ParseAllowDisallowFile(Options.DisallowFile);
    if (!DisallowedOrErr)
      return DisallowedOrErr.takeError();
    ObjectFilter = std::move(*DisallowedOrErr);
    ObjectFilterType = Disallow;
  }

  auto DebugMapPtrsOrErr = parseDebugMap(
      BinHolder, InputFile, Options.Archs, Options.LinkOpts.DSYMSearchPaths,
      Options.LinkOpts.PrependPath, Options.LinkOpts.BuildVariantSuffix,
      Options.LinkOpts.Verbose, Options.InputIsYAMLDebugMap, ObjectFilter,
      ObjectFilterType);

  if (auto EC = DebugMapPtrsOrErr.getError())
    return createStringError(EC, "cannot parse the debug map for '%s': %s",
                             InputFile.str().c_str(), EC.message().c_str());

  // Remember the number of debug maps that are being processed to decide how
  // to name the remark files.
  Options.LinkOpts.NumDebugMaps = DebugMapPtrsOrErr->size();

  if (Options.LinkOpts.Update) {
    // The debug map should be empty. Add one object file corresponding to
    // the input file.
    for (auto &Map : *DebugMapPtrsOrErr)
      Map->addDebugMapObject(InputFile, sys::TimePoint<std::chrono::seconds>());
  }

  // Ensure that the debug map is not empty (anymore).
  if (DebugMapPtrsOrErr->empty())
    return createStringError("no architecture to link");

  // Compute the output location and update the resource directory.
  Expected<OutputLocation> OutputLocationOrErr =
      getOutputFileName(InputFile, Options, Messages);
  if (!OutputLocationOrErr)
    return OutputLocationOrErr.takeError();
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

  const bool Completed = Run([&]() {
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
          AllOK = false;
          break;
        }
        OS = std::make_shared<raw_fd_ostream>(FD, /*shouldClose=*/true);
        OutputFile = TempFiles.emplace_back(Path.str());
      } else {
        std::error_code EC;
        OS = std::make_shared<raw_fd_ostream>(
            Options.LinkOpts.NoOutput ? "-" : OutputFile, EC, sys::fs::OF_None);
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

  if (!Completed || !AllOK)
    return createStringError("failed to link debug information for %s",
                             InputFile.str().c_str());

  if (Error E = AfterLink(OutputLocationOrErr->DWARFFile))
    return E;

  // Bump the .dSYM bundle directory's mtime so macOS Spotlight reimports
  // the (possibly new) UUID. Rewriting the inner DWARF file alone leaves
  // the bundle directory mtime frozen, and Spotlight keeps serving the
  // previous build's UUID, falling through to slow dsymForUUID lookups.
  {
    StringRef DWARFFile = OutputLocationOrErr->DWARFFile;
    // Walk components from the right: the innermost match is the bundle
    // itself, even when a parent directory is also named *.dSYM.
    StringRef BundlePath;
    for (auto I = sys::path::rbegin(DWARFFile), E = sys::path::rend(DWARFFile);
         I != E; ++I) {
      StringRef Component = *I;
      if (sys::path::extension(Component) == ".dSYM") {
        BundlePath = DWARFFile.substr(0, Component.end() - DWARFFile.begin());
        break;
      }
    }
    if (!BundlePath.empty()) {
      auto Now = std::chrono::system_clock::now();
      if (auto EC = sys::fs::setLastAccessAndModificationTime(BundlePath, Now))
        Messages.warning("could not update mtime of " + BundlePath + ": " +
                         EC.message());
    }
  }

  return Error::success();
}

Error llvm::dsymutil::linkDsymBundle(StringRef Input, StringRef Bundle,
                                     raw_ostream &Diagnostics,
                                     StringRef ObjectPrefix) {
  if (Input.empty() || Input == "-" || Bundle == "-")
    return createStringError("expected an input file and a bundle path");
  LinkJob Options;
  Options.LinkOpts.PrependPath = ObjectPrefix.str();
  Options.OutputFile = Bundle.str();
  Options.LinkOpts.Threads = 0;
  Options.LinkOpts.VerifyInputDWARF =
      flagIsSet(Options.Verify, DWARFVerify::Input);
  return linkInput(
      Input, Options, Diagnostics,
      [](auto Work) {
        Work();
        return true;
      },
      [](StringRef) { return Error::success(); });
}
