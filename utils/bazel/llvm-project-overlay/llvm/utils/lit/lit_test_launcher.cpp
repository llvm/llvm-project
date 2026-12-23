//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// The executable of a Bazel `lit_test` or `lit_testsuite` target. It runs lit
/// (`//llvm/utils/lit:lit_bin`) on the test described by a parameter file,
/// whose rlocation path the rule puts in the LIT_TEST_PARAMS environment
/// variable.
///
/// The parameter file holds one field per line, `tag<TAB>value`:
///
///   runner      <rlocationpath>  the lit program to start
///   workspace   <name>           the name of the main repository's runfiles
///   repository  <name>           the name of the test's repository's runfiles
///   package     <path>           the package of the test in its repository
///   suite       <0|1>            whether lit discovers the tests
///   arg         <argument>       an argument to lit, once per argument
///   path        <short path>     a file of the test, once per file
///
/// lit finds a test's configuration by walking up from the test, and the
/// configuration finds tools and inputs relative to itself, so lit only works
/// out of a runfiles tree. Where there is only a runfiles manifest (the
/// default on Windows), the same layout is made under TEST_TMPDIR from the
/// manifest.
///
/// Bazel's test protocol is mapped onto lit's flags: the shard a test is asked
/// to run becomes `--num-shards` and `--run-shard`, and XML_OUTPUT_FILE becomes
/// `--xunit-xml-output`, so each lit test is reported as its own test case.
/// Arguments given to this program are passed on to lit.
///
//===----------------------------------------------------------------------===//

#include "rules_cc/cc/runfiles/runfiles.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

using namespace llvm;
using rules_cc::cc::runfiles::Runfiles;

static raw_ostream &error() { return WithColor::error(errs(), "lit_test"); }

static std::string getEnv(StringRef Name) {
  return sys::Process::GetEnv(Name).value_or("");
}

static void setEnv(const std::string &Name, const std::string &Value) {
#ifdef _WIN32
  _putenv_s(Name.c_str(), Value.c_str());
#else
  setenv(Name.c_str(), Value.c_str(), 1);
#endif
}

static std::unique_ptr<MemoryBuffer> readFile(StringRef Path) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> BufferOrErr =
      MemoryBuffer::getFile(Path, /*IsText=*/true);
  if (!BufferOrErr) {
    error() << "cannot read " << Path << ": "
            << BufferOrErr.getError().message() << '\n';
    return nullptr;
  }
  return std::move(*BufferOrErr);
}

/// Undoes the escaping of a runfiles manifest entry that has a space, newline
/// or backslash in it.
static std::string unescape(StringRef Text) {
  std::string Result;
  for (size_t I = 0, E = Text.size(); I != E; ++I) {
    if (Text[I] != '\\' || I + 1 == E) {
      Result.push_back(Text[I]);
      continue;
    }
    switch (Text[++I]) {
    case 's':
      Result.push_back(' ');
      break;
    case 'n':
      Result.push_back('\n');
      break;
    case 'b':
      Result.push_back('\\');
      break;
    default:
      Result.push_back(Text[I]);
      break;
    }
  }
  return Result;
}

/// Places \p Target at \p Dest: a link, or a copy where links cannot be made.
static std::error_code place(StringRef Target, StringRef Dest) {
  if (!sys::fs::create_link(Target, Dest))
    return std::error_code();
  if (!sys::fs::is_directory(Target))
    return sys::fs::copy_file(Target, Dest);

  std::error_code EC = sys::fs::create_directories(Dest);
  for (sys::fs::recursive_directory_iterator I(Target, EC), E; !EC && I != E;
       I.increment(EC)) {
    SmallString<256> To(Dest);
    sys::path::append(To, StringRef(I->path()).substr(Target.size()));
    if (sys::fs::is_directory(I->path()))
      EC = sys::fs::create_directories(To);
    else
      EC = sys::fs::copy_file(I->path(), To);
  }
  return EC;
}

/// Makes the tree that the runfiles manifest \p Manifest describes under
/// \p Tree.
static bool materialize(StringRef Manifest, StringRef Tree) {
  std::unique_ptr<MemoryBuffer> Buffer = readFile(Manifest);
  if (!Buffer)
    return false;
  for (line_iterator Line(*Buffer); !Line.is_at_eof(); ++Line) {
    // An entry is `link target`. One that starts with a space is escaped.
    StringRef Entry = *Line;
    bool IsEscaped = Entry.consume_front(" ");
    auto [Link, Target] = Entry.split(' ');
    SmallString<256> Dest(Tree);
    sys::path::append(Dest, IsEscaped ? unescape(Link) : Link.str());
    std::error_code EC =
        sys::fs::create_directories(sys::path::parent_path(Dest));
    if (!EC)
      EC = sys::fs::remove(Dest);
    if (!EC && Target.empty()) {
      // An entry with no target is an empty file.
      raw_fd_ostream Empty(Dest, EC);
    } else if (!EC) {
      EC = place(IsEscaped ? unescape(Target) : Target.str(), Dest);
    }
    if (EC) {
      error() << "cannot place " << Link << " in " << Tree << ": "
              << EC.message() << '\n';
      return false;
    }
  }
  return true;
}

/// Returns the runfiles tree of this test: the one Bazel made if \p Probe is
/// in it, otherwise one made from the runfiles manifest. Returns an empty
/// string on failure.
static std::string findRunfilesTree(StringRef Self, StringRef Stem,
                                    StringRef Probe) {
  std::vector<std::string> Trees;
  if (!getEnv("RUNFILES_DIR").empty())
    Trees.push_back(getEnv("RUNFILES_DIR"));
  Trees.push_back((Self + ".runfiles").str());
  Trees.push_back((Stem + ".runfiles").str());
  if (!getEnv("TEST_SRCDIR").empty())
    Trees.push_back(getEnv("TEST_SRCDIR"));
  for (const std::string &Candidate : Trees) {
    if (!sys::fs::exists(Twine(Candidate) + "/" + Probe))
      continue;
    SmallString<256> Tree(Candidate);
    sys::fs::make_absolute(Tree);
    return std::string(Tree);
  }

  std::vector<std::string> Manifests;
  if (!getEnv("RUNFILES_MANIFEST_FILE").empty())
    Manifests.push_back(getEnv("RUNFILES_MANIFEST_FILE"));
  Manifests.push_back((Self + ".runfiles_manifest").str());
  Manifests.push_back((Self + ".runfiles/MANIFEST").str());
  Manifests.push_back((Stem + ".runfiles_manifest").str());
  for (const std::string &Manifest : Manifests) {
    if (!sys::fs::is_regular_file(Manifest))
      continue;
    SmallString<256> Tree(getEnv("TEST_TMPDIR"));
    if (Tree.empty()) {
      if (std::error_code EC =
              sys::fs::createUniqueDirectory("lit_test", Tree)) {
        error() << "cannot create a directory for the runfiles: "
                << EC.message() << '\n';
        return std::string();
      }
    }
    sys::fs::make_absolute(Tree);
    sys::path::append(Tree, "_lit_test.runfiles");
    return materialize(Manifest, Tree) ? std::string(Tree) : std::string();
  }
  error() << "no runfiles tree and no runfiles manifest for " << Self << '\n';
  return std::string();
}

/// Collects in \p Paths the files and directories to run lit on, inside
/// \p Tree.
///
/// A suite's files within its package are reduced to the top-level files and
/// directories they are in, so that lit applies the excludes of the suite's
/// `lit.cfg.py` and `lit.local.cfg` files while it walks them. The package
/// directory itself is no use for that: in the runfiles it also holds files
/// that are not the suite's. A file from outside the package is handed to lit
/// as is.
static bool getTestPaths(StringRef Tree, StringRef Package, bool IsSuite,
                         ArrayRef<std::string> RlocationPaths,
                         std::vector<std::string> &Paths) {
  std::string Prefix = (Package + "/").str();
  std::vector<StringRef> Entries;
  for (StringRef Entry : RlocationPaths) {
    if (IsSuite && Entry.starts_with(Prefix))
      Entry = Entry.substr(0, Entry.find('/', Prefix.size()));
    if (!is_contained(Entries, Entry))
      Entries.push_back(Entry);
  }
  for (StringRef Entry : Entries) {
    SmallString<256> Path(Tree);
    sys::path::append(Path, Entry);
    sys::path::remove_dots(Path, /*remove_dot_dot=*/true);
    sys::path::native(Path);
    if (!sys::fs::exists(Path)) {
      error() << "runfile not found: " << Entry << '\n';
      return false;
    }
    Paths.push_back(std::string(Path));
  }
  return true;
}

/// Returns the lit arguments implied by Bazel's test environment.
static std::vector<std::string> getBazelArgs() {
  std::vector<std::string> Args;

  // https://bazel.build/reference/test-encyclopedia#test-sharding
  // Bazel's shard index is zero-based, lit's `--run-shard` is one-based.
  std::string TotalShards = getEnv("TEST_TOTAL_SHARDS");
  if (!TotalShards.empty()) {
    unsigned ShardIndex = 0;
    StringRef(getEnv("TEST_SHARD_INDEX")).getAsInteger(10, ShardIndex);
    Args.insert(Args.end(), {"--num-shards", TotalShards, "--run-shard",
                             std::to_string(ShardIndex + 1)});

    // Creating this file tells Bazel the test runner honors sharding.
    std::string StatusFile = getEnv("TEST_SHARD_STATUS_FILE");
    if (!StatusFile.empty()) {
      std::error_code EC;
      raw_fd_ostream Status(StatusFile, EC);
    }
  }

  // Bazel reads JUnit XML from this path. lit writes the file once the run is
  // over, whether or not tests failed.
  std::string XmlOutputFile = getEnv("XML_OUTPUT_FILE");
  if (!XmlOutputFile.empty())
    Args.insert(Args.end(), {"--xunit-xml-output", XmlOutputFile});

  return Args;
}

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);

  SmallString<256> Self(argv[0]);
  sys::fs::make_absolute(Self);
  StringRef Stem = Self;
  Stem.consume_back(".exe");

  std::string RunfilesError;
  std::unique_ptr<Runfiles> RF(
      Runfiles::Create(argv[0], BAZEL_CURRENT_REPOSITORY, &RunfilesError));
  if (!RF) {
    error() << "cannot locate runfiles: " << RunfilesError << '\n';
    return 1;
  }

  std::string ParamsRlocationPath = getEnv("LIT_TEST_PARAMS");
  if (ParamsRlocationPath.empty()) {
    error() << "LIT_TEST_PARAMS is not set; run this test with `bazel test` or "
               "`bazel run`\n";
    return 1;
  }
  std::string ParamsPath = RF->Rlocation(ParamsRlocationPath);
  if (ParamsPath.empty()) {
    error() << "runfile not found: " << ParamsRlocationPath << '\n';
    return 1;
  }
  std::unique_ptr<MemoryBuffer> Params = readFile(ParamsPath);
  if (!Params)
    return 1;

  // A `path` is a short path: relative to the main repository's runfiles, and
  // reaching another repository's with a leading `../`.
  StringRef RunnerRlocationPath, Workspace, Repository, Package;
  bool IsSuite = false;
  std::vector<std::string> LitArgs, RlocationPaths;
  for (line_iterator Line(*Params); !Line.is_at_eof(); ++Line) {
    auto [Tag, Value] = Line->split('\t');
    if (Tag == "runner")
      RunnerRlocationPath = Value;
    else if (Tag == "workspace")
      Workspace = Value;
    else if (Tag == "repository")
      Repository = Value;
    else if (Tag == "package")
      Package = Value;
    else if (Tag == "suite")
      IsSuite = Value == "1";
    else if (Tag == "arg")
      LitArgs.push_back(Value.str());
    else if (Tag == "path" && Value.consume_front("../"))
      RlocationPaths.push_back(Value.str());
    else if (Tag == "path")
      RlocationPaths.push_back((Workspace + "/" + Value).str());
  }

  // lit is started where the runfiles library finds it, and not out of a
  // tree made here, so that it is next to the files it was built with.
  std::string Runner = RF->Rlocation(RunnerRlocationPath.str());
  if (Runner.empty() || !sys::fs::exists(Runner)) {
    error() << "runfile not found: " << RunnerRlocationPath << '\n';
    return 1;
  }

  std::string Tree = findRunfilesTree(Self, Stem, RunnerRlocationPath);
  if (Tree.empty())
    return 1;
  setEnv("RUNFILES_DIR", Tree);

  std::vector<std::string> Paths;
  if (!getTestPaths(Tree, (Repository + "/" + Package).str(), IsSuite,
                    RlocationPaths, Paths))
    return 1;

  std::vector<std::string> BazelArgs = getBazelArgs();
  std::vector<StringRef> Args = {Runner};
  append_range(Args, LitArgs);
  append_range(Args, ArrayRef<char *>(argv + 1, argc - 1));
  append_range(Args, BazelArgs);
  append_range(Args, Paths);

  std::string ErrMsg;
  int Result = sys::ExecuteAndWait(Runner, Args, /*Env=*/std::nullopt,
                                   /*Redirects=*/{}, /*SecondsToWait=*/0,
                                   /*MemoryLimit=*/0, &ErrMsg);
  if (Result < 0) {
    error() << "cannot run " << Runner << ": " << ErrMsg << '\n';
    return 1;
  }
  return Result;
}
