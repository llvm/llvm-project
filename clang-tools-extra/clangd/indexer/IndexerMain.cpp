//===--- IndexerMain.cpp -----------------------------------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// clangd-indexer is a tool to gather index data (symbols, xrefs) from source.
//
//===----------------------------------------------------------------------===//

#include "ClangdServer.h"
#include "CompileCommands.h"
#include "Compiler.h"
#include "ConfigProvider.h"
#include "GlobalCompilationDatabase.h"
#include "SourceCode.h"
#include "URI.h"
#include "index/Background.h"
#include "index/FileIndex.h"
#include "index/IndexAction.h"
#include "index/Merge.h"
#include "index/Ref.h"
#include "index/Serialization.h"
#include "index/Symbol.h"
#include "index/SymbolCollector.h"
#include "support/Context.h"
#include "support/Logger.h"
#include "support/ThreadsafeFS.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Tooling/ArgumentsAdjusters.h"
#include "clang/Tooling/Execution.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Signals.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace clang {
namespace clangd {

enum class IndexOutputMode { Monolithic, Sharded };

namespace {

static llvm::cl::opt<IndexFileFormat>
    Format("format", llvm::cl::desc("Format of the index to be written"),
           llvm::cl::values(clEnumValN(IndexFileFormat::YAML, "yaml",
                                       "human-readable YAML format"),
                            clEnumValN(IndexFileFormat::RIFF, "binary",
                                       "binary RIFF format")),
           llvm::cl::init(IndexFileFormat::RIFF));

static llvm::cl::opt<IndexOutputMode> OutputMode(
    "index-type", llvm::cl::desc("Type of index output"),
    llvm::cl::values(
        clEnumValN(IndexOutputMode::Monolithic, "monolithic",
                   "Single merged index file written to stdout (default)"),
        clEnumValN(IndexOutputMode::Sharded, "sharded",
                   "Per-file shards written to disk")),
    llvm::cl::init(IndexOutputMode::Monolithic));

static llvm::cl::list<std::string> QueryDriverGlobs{
    "query-driver",
    llvm::cl::desc(
        "Comma separated list of globs for white-listing gcc-compatible "
        "drivers that are safe to execute. Drivers matching any of these globs "
        "will be used to extract system includes. e.g. "
        "/usr/bin/**/clang-*,/path/to/repo/**/g++-*"),
    llvm::cl::CommaSeparated,
};

static llvm::cl::opt<bool> EnableConfig{
    "enable-config",
    llvm::cl::desc(config::Provider::EnableConfigFlagDesc),
    llvm::cl::init(true),
};

static llvm::cl::opt<std::string> CompileCommandsDir{
    "compile-commands-dir",
    llvm::cl::desc(
        "Only used with --index-type=sharded. Specify a path to look for "
        "compile_commands.json when deciding where to store index shards, "
        "matching clangd's option of the same name. If clangd is run with "
        "--compile-commands-dir, pass the same value here. Otherwise, clangd "
        "looks in the parent directories of each source file, and so does "
        "clangd-indexer."),
};

// Action factory that merges all symbols into a single index (for YAML/RIFF).
class IndexActionFactory : public tooling::FrontendActionFactory {
public:
  IndexActionFactory(IndexFileIn &Result) : Result(Result) {}

  std::unique_ptr<FrontendAction> create() override {
    SymbolCollector::Options Opts;
    Opts.CountReferences = true;
    Opts.FileFilter = [&](const SourceManager &SM, FileID FID) {
      const auto F = SM.getFileEntryRefForID(FID);
      if (!F)
        return false; // Skip invalid files.
      auto AbsPath = getCanonicalPath(*F, SM.getFileManager());
      if (!AbsPath)
        return false; // Skip files without absolute path.
      std::lock_guard<std::mutex> Lock(FilesMu);
      return Files.insert(*AbsPath).second; // Skip already processed files.
    };
    return createStaticIndexingAction(Opts, [&](IndexFileIn Result) {
      {
        // Merge as we go.
        std::lock_guard<std::mutex> Lock(SymbolsMu);
        for (const auto &Sym : *Result.Symbols) {
          if (const auto *Existing = Symbols.find(Sym.ID))
            Symbols.insert(mergeSymbol(*Existing, Sym));
          else
            Symbols.insert(Sym);
        }
      }
      {
        std::lock_guard<std::mutex> Lock(RefsMu);
        for (const auto &Sym : *Result.Refs) {
          // Deduplication happens during insertion.
          for (const auto &Ref : Sym.second)
            Refs.insert(Sym.first, Ref);
        }
      }
      {
        std::lock_guard<std::mutex> Lock(RelsMu);
        for (const auto &R : *Result.Relations) {
          Relations.insert(R);
        }
      }
      // FIXME: Handle Result.Sources?
    });
  }

  bool runInvocation(std::shared_ptr<CompilerInvocation> Invocation,
                     FileManager *Files,
                     std::shared_ptr<PCHContainerOperations> PCHContainerOps,
                     DiagnosticConsumer *DiagConsumer) override {
    disableUnsupportedOptions(*Invocation);
    return tooling::FrontendActionFactory::runInvocation(
        std::move(Invocation), Files, std::move(PCHContainerOps), DiagConsumer);
  }

  // Awkward: we write the result in the destructor, because the executor
  // takes ownership so it's the easiest way to get our data back out.
  ~IndexActionFactory() {
    Result.Symbols = std::move(Symbols).build();
    Result.Refs = std::move(Refs).build();
    Result.Relations = std::move(Relations).build();
  }

private:
  IndexFileIn &Result;
  std::mutex FilesMu;
  llvm::StringSet<> Files;
  std::mutex SymbolsMu;
  SymbolSlab::Builder Symbols;
  std::mutex RefsMu;
  RefSlab::Builder Refs;
  std::mutex RelsMu;
  RelationSlab::Builder Relations;
};

// Wraps an indexing action to record whether the TU had uncompilable errors.
// This is recorded once the TU has been parsed, before the wrapped action's
// EndSourceFile(), which is where the index data for the TU is reported.
class ErrorTrackingAction : public WrapperFrontendAction {
public:
  ErrorTrackingAction(std::unique_ptr<FrontendAction> Wrapped,
                      std::shared_ptr<bool> HadErrors)
      : WrapperFrontendAction(std::move(Wrapped)),
        HadErrors(std::move(HadErrors)) {}

protected:
  void ExecuteAction() override {
    WrapperFrontendAction::ExecuteAction();
    CompilerInstance &CI = getCompilerInstance();
    *HadErrors = CI.hasDiagnostics() &&
                 CI.getDiagnostics().hasUncompilableErrorOccurred();
  }

private:
  std::shared_ptr<bool> HadErrors;
};

// Action factory that writes per-file shards (for sharded index format), in
// the same way as clangd's background index.
// Each TU's index data is sharded independently, with no merging across TUs.
// Files whose shard has already been written with the same contents (and
// without errors) are skipped, so e.g. common headers are not re-indexed and
// re-written for every TU that includes them.
class ShardedIndexActionFactory : public tooling::FrontendActionFactory {
public:
  ShardedIndexActionFactory(
      BackgroundIndexStorage::Factory &IndexStorageFactory,
      std::atomic<unsigned> &ShardsWritten)
      : IndexStorageFactory(IndexStorageFactory), ShardsWritten(ShardsWritten) {
  }

  std::unique_ptr<FrontendAction> create() override {
    // Take a snapshot of the versions to avoid locking for each file in the TU.
    auto Snapshot = std::make_shared<llvm::StringMap<ShardVersion>>();
    {
      std::lock_guard<std::mutex> Lock(ShardVersionsMu);
      *Snapshot = ShardVersions;
    }

    SymbolCollector::Options Opts;
    // Don't count references: when shards are loaded, FileSymbols does its own
    // bookkeeping of reference counts, and expects them to be zero.
    Opts.CountReferences = false;
    Opts.CollectMainFileRefs = true;
    // Don't collect index results from files with unchanged digests, unless
    // they previously had errors.
    Opts.FileFilter = [Snapshot](const SourceManager &SM, FileID FID) {
      const auto F = SM.getFileEntryRefForID(FID);
      if (!F)
        return false; // Skip invalid files.
      auto AbsPath = getCanonicalPath(*F, SM.getFileManager());
      if (!AbsPath)
        return false; // Skip files without absolute path.
      auto Digest = digestFile(SM, FID);
      if (!Digest)
        return false;
      auto D = Snapshot->find(*AbsPath);
      if (D != Snapshot->end() && D->second.Digest == Digest &&
          !D->second.HadErrors)
        return false; // Skip files that haven't changed, without errors.
      return true;
    };

    auto HadErrors = std::make_shared<bool>(false);
    return std::make_unique<ErrorTrackingAction>(
        createStaticIndexingAction(
            Opts,
            [this, Snapshot, HadErrors](IndexFileIn Index) {
              writeShards(std::move(Index), *Snapshot, *HadErrors);
            }),
        HadErrors);
  }

  bool runInvocation(std::shared_ptr<CompilerInvocation> Invocation,
                     FileManager *Files,
                     std::shared_ptr<PCHContainerOperations> PCHContainerOps,
                     DiagnosticConsumer *DiagConsumer) override {
    disableUnsupportedOptions(*Invocation);
    return tooling::FrontendActionFactory::runInvocation(
        std::move(Invocation), Files, std::move(PCHContainerOps), DiagConsumer);
  }

private:
  // Mirrors BackgroundIndex::update(), minus updating in-memory index state.
  void writeShards(IndexFileIn Index,
                   const llvm::StringMap<ShardVersion> &Snapshot,
                   bool HadErrors) {
    if (!Index.Sources)
      return;

    // Find the URI of the main file (the TU root). Store as owned string
    // because we move Index below, which would invalidate any StringRef into
    // it.
    std::string MainUri;
    for (const auto &[Uri, Node] : *Index.Sources) {
      if (Node.Flags & IncludeGraphNode::SourceFlag::IsTU) {
        MainUri = Uri.str();
        break;
      }
    }

    // Record errors in the shards, so that clangd knows to re-index these
    // files when it loads them.
    if (HadErrors) {
      log("Failed to compile {0}, index may be incomplete", MainUri);
      for (auto &It : *Index.Sources)
        It.second.Flags |= IncludeGraphNode::SourceFlag::HadErrors;
    }

    // Keys are URIs.
    llvm::StringMap<std::pair<Path, FileDigest>> FilesToUpdate;
    for (const auto &[Uri, Node] : *Index.Sources) {
      auto AbsPath = URI::resolve(Uri, MainUri);
      if (!AbsPath) {
        elog("Failed to resolve URI {0}: {1}", Uri, AbsPath.takeError());
        continue;
      }
      const auto DigestIt = Snapshot.find(*AbsPath);
      // File has different contents, or indexing was successful this time.
      if (DigestIt == Snapshot.end() ||
          DigestIt->second.Digest != Node.Digest ||
          (DigestIt->second.HadErrors && !HadErrors))
        FilesToUpdate[Uri] = {std::move(*AbsPath), Node.Digest};
    }

    // Shard the index data by file.
    FileShardedIndex ShardedIndex(std::move(Index));

    unsigned Written = 0;
    for (const auto &[Uri, PathAndDigest] : FilesToUpdate) {
      auto Shard = ShardedIndex.getShard(Uri);
      if (!Shard) {
        elog("Failed to get shard for {0}", Uri);
        continue;
      }
      PathRef Path = PathAndDigest.first;
      const FileDigest &Digest = PathAndDigest.second;

      {
        std::lock_guard<std::mutex> Lock(ShardVersionsMu);
        auto [It, Inserted] = ShardVersions.try_emplace(Path);
        ShardVersion &SV = It->second;
        // Skip if another TU already wrote this shard with the same contents,
        // unless that one had errors and this one does not.
        if (!Inserted && SV.Digest == Digest && (HadErrors || !SV.HadErrors))
          continue;
        SV.Digest = Digest;
        SV.HadErrors = HadErrors;
      }

      // Command line is only meaningful for the TU's main file.
      if (Uri != MainUri)
        Shard->Cmd.reset();

      IndexFileOut Out(*Shard);
      Out.Format = IndexFileFormat::RIFF;
      if (auto Err = IndexStorageFactory(Path)->storeShard(Path, Out))
        elog("Failed to write shard for {0}: {1}", Path, std::move(Err));
      else
        ++Written;
    }

    ShardsWritten += Written;
    log("Wrote {0} shards for TU {1}", Written, MainUri);
  }

  BackgroundIndexStorage::Factory &IndexStorageFactory;
  std::mutex ShardVersionsMu;
  llvm::StringMap<ShardVersion> ShardVersions; // Key is absolute file path.
  std::atomic<unsigned> &ShardsWritten;
};

} // namespace
} // namespace clangd
} // namespace clang

int main(int argc, const char **argv) {
  llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);

  const char *Overview = R"(
  Creates an index of symbol information etc in a whole project.

  Example usage for a project using CMake compile commands:

  $ clangd-indexer --executor=all-TUs compile_commands.json > clangd.dex

  Example usage for file sequence index without flags:

  $ clangd-indexer File1.cpp File2.cpp ... FileN.cpp > clangd.dex

  Example usage for sharded index (writes shards to disk):

  $ clangd-indexer --index-type=sharded --executor=all-TUs build/compile_commands.json

  This writes index shards to the same locations clangd's background index
  uses (e.g. .cache/clangd/index/ in the directory containing the
  compile_commands.json for each file), where clangd will load them on startup.

  Note: only symbols from header files will be indexed.
  )";

  auto Executor = clang::tooling::createExecutorFromCommandLineArgs(
      argc, argv, llvm::cl::getGeneralCategory(), Overview);

  if (!Executor) {
    llvm::errs() << llvm::toString(Executor.takeError()) << "\n";
    return 1;
  }

  if (clang::clangd::OutputMode == clang::clangd::IndexOutputMode::Sharded &&
      clang::clangd::Format != clang::clangd::IndexFileFormat::RIFF) {
    llvm::errs() << "Error: --index-type=sharded only supports "
                    "--format=binary\n";
    return 1;
  }

  clang::clangd::RealThreadsafeFS TFS;
  std::vector<std::unique_ptr<clang::clangd::config::Provider>> ProviderStack;
  if (clang::clangd::EnableConfig)
    ProviderStack =
        clang::clangd::config::Provider::createDefaultProviders(TFS);
  auto ConfigProvider =
      clang::clangd::config::Provider::combine(std::move(ProviderStack));
  auto ContextProvider =
      clang::clangd::ClangdServer::createConfiguredContextProvider(
          ConfigProvider.get(), /*Callbacks=*/nullptr);

  auto Mangler = std::make_shared<clang::clangd::CommandMangler>(
      clang::clangd::CommandMangler::detect());
  Mangler->SystemIncludeExtractor = clang::clangd::getSystemIncludeExtractor(
      static_cast<llvm::ArrayRef<std::string>>(
          clang::clangd::QueryDriverGlobs));

  auto Adjuster = clang::tooling::ArgumentsAdjuster(
      [Mangler = std::move(Mangler), ContextProvider](
          const std::vector<std::string> &Args, llvm::StringRef File) {
        // FIXME: If File is relative, it's relative to the compile
        // command's "directory", not our CWD, but ToolExecutor doesn't
        // expose "directory" here. We don't have enough information to
        // correctly determine the absolute path, so we don't apply the
        // config for relative paths. See
        // indexer-clangd-config-relative-path.test.
        // FIXME: WithCfg only lives for this ArgumentsAdjuster call, so
        // it's visible to Mangler below but not to the parse that follows.
        // That's harmless today since clangd-indexer doesn't consult
        // config during the parse, but a real fix would need libTooling
        // changes to keep the context alive for the whole invocation.
        std::optional<clang::clangd::WithContext> WithCfg;
        if (llvm::sys::path::is_absolute(File)) {
          WithCfg.emplace(ContextProvider(File));
        }

        clang::tooling::CompileCommand Cmd;
        Cmd.CommandLine = Args;
        Mangler->operator()(Cmd, File);
        return Cmd.CommandLine;
      });

  // Handle sharded index type separately - writes per-file shards.
  if (clang::clangd::OutputMode == clang::clangd::IndexOutputMode::Sharded) {
    // Decide where to store each file's shard the same way clangd does, so
    // that clangd's background index finds them on startup.
    clang::clangd::DirectoryBasedGlobalCompilationDatabase::Options CDBOpts(
        TFS);
    CDBOpts.ContextProvider = ContextProvider;
    if (!clang::clangd::CompileCommandsDir.empty()) {
      llvm::SmallString<128> Dir(clang::clangd::CompileCommandsDir);
      if (std::error_code EC = llvm::sys::fs::make_absolute(Dir)) {
        llvm::errs() << "Error: Failed to make --compile-commands-dir path "
                        "absolute: "
                     << EC.message() << "\n";
        return 1;
      }
      if (!llvm::sys::fs::is_directory(Dir)) {
        llvm::errs() << "Error: --compile-commands-dir " << Dir
                     << " is not a directory\n";
        return 1;
      }
      CDBOpts.CompileCommandsDir = Dir.str().str();
    }
    clang::clangd::DirectoryBasedGlobalCompilationDatabase CDB(CDBOpts);
    auto IndexStorageFactory =
        clang::clangd::BackgroundIndexStorage::createDiskBackedStorageFactory(
            [&CDB](llvm::StringRef File) { return CDB.getProjectInfo(File); });

    std::atomic<unsigned> ShardsWritten{0};
    auto Err = Executor->get()->execute(
        std::make_unique<clang::clangd::ShardedIndexActionFactory>(
            IndexStorageFactory, ShardsWritten),
        std::move(Adjuster));
    if (Err) {
      clang::clangd::elog("{0}", std::move(Err));
      return 1;
    }

    llvm::errs() << "Wrote " << ShardsWritten << " index shards\n";
    return 0;
  }

  // Standard mode: collect and merge symbols, then emit to stdout.
  clang::clangd::IndexFileIn Data;
  auto Err = Executor->get()->execute(
      std::make_unique<clang::clangd::IndexActionFactory>(Data),
      std::move(Adjuster));
  if (Err) {
    clang::clangd::elog("{0}", std::move(Err));
  }

  // Emit collected data.
  clang::clangd::IndexFileOut Out(Data);
  Out.Format = clang::clangd::Format;
  llvm::outs() << Out;
  return 0;
}
