#include "Annotations.h"
#include "CompileCommands.h"
#include "Config.h"
#include "Headers.h"
#include "SyncAPI.h"
#include "TestFS.h"
#include "TestTU.h"
#include "URI.h"
#include "index/Background.h"
#include "index/BackgroundRebuild.h"
#include "index/MemIndex.h"
#include "support/Trace.h"
#include "clang/Tooling/ArgumentsAdjusters.h"
#include "clang/Tooling/CompilationDatabase.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ScopedPrinter.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <deque>
#include <random>

using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

namespace clang {
namespace clangd {

MATCHER_P(named, N, "") { return arg.Name == N; }
MATCHER_P(qName, N, "") { return (arg.Scope + arg.Name).str() == N; }
MATCHER(declared, "") {
  return !StringRef(arg.CanonicalDeclaration.FileURI).empty();
}
MATCHER(defined, "") { return !StringRef(arg.Definition.FileURI).empty(); }
MATCHER_P(fileURI, F, "") { return StringRef(arg.Location.FileURI) == F; }
::testing::Matcher<const RefSlab &>
refsAre(std::vector<::testing::Matcher<Ref>> Matchers) {
  return ElementsAre(::testing::Pair(_, UnorderedElementsAreArray(Matchers)));
}
// URI cannot be empty since it references keys in the IncludeGraph.
MATCHER(emptyIncludeNode, "") {
  return arg.Flags == IncludeGraphNode::SourceFlag::None && !arg.URI.empty() &&
         arg.Digest == FileDigest{{0}} && arg.DirectIncludes.empty();
}

MATCHER(hadErrors, "") {
  return arg.Flags & IncludeGraphNode::SourceFlag::HadErrors;
}

MATCHER_P(numReferences, N, "") { return arg.References == N; }

class MemoryShardStorage : public BackgroundIndexStorage {
  mutable std::mutex StorageMu;
  llvm::StringMap<std::string> &Storage;
  size_t &CacheHits;

public:
  MemoryShardStorage(llvm::StringMap<std::string> &Storage, size_t &CacheHits)
      : Storage(Storage), CacheHits(CacheHits) {}
  llvm::Error storeShard(llvm::StringRef ShardIdentifier,
                         IndexFileOut Shard) const override {
    std::lock_guard<std::mutex> Lock(StorageMu);
    AccessedPaths.insert(ShardIdentifier);
    Storage[ShardIdentifier] = llvm::to_string(Shard);
    return llvm::Error::success();
  }
  std::unique_ptr<IndexFileIn>
  loadShard(llvm::StringRef ShardIdentifier) const override {
    std::lock_guard<std::mutex> Lock(StorageMu);
    AccessedPaths.insert(ShardIdentifier);
    if (!Storage.contains(ShardIdentifier)) {
      return nullptr;
    }
    auto IndexFile =
        readIndexFile(Storage[ShardIdentifier], SymbolOrigin::Background);
    if (!IndexFile) {
      ADD_FAILURE() << "Error while reading " << ShardIdentifier << ':'
                    << IndexFile.takeError();
      return nullptr;
    }
    CacheHits++;
    return std::make_unique<IndexFileIn>(std::move(*IndexFile));
  }

  mutable llvm::StringSet<> AccessedPaths;
};

class BackgroundIndexTest : public ::testing::Test {
protected:
  BackgroundIndexTest() { BackgroundQueue::preventThreadStarvationInTests(); }
};

TEST_F(BackgroundIndexTest, NoCrashOnErrorFile) {
  MockFS FS;
  FS.Files[testPath("root/A.cc")] = "error file";
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", "-DA=1", testPath("root/A.cc")};
  CDB.setCompileCommand(testPath("root/A.cc"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());
}

TEST_F(BackgroundIndexTest, Config) {
  MockFS FS;
  // Set up two identical TUs, foo and bar.
  // They define foo::one and bar::one.
  std::vector<tooling::CompileCommand> Cmds;
  for (std::string Name : {"foo", "bar", "baz"}) {
    std::string Filename = Name + ".cpp";
    std::string Header = Name + ".h";
    FS.Files[Filename] = "#include \"" + Header + "\"";
    FS.Files[Header] = "namespace " + Name + " { int one; }";
    tooling::CompileCommand Cmd;
    Cmd.Filename = Filename;
    Cmd.Directory = testRoot();
    Cmd.CommandLine = {"clang++", Filename};
    Cmds.push_back(std::move(Cmd));
  }
  // Context provider that installs a configuration mutating foo's command.
  // This causes it to define foo::two instead of foo::one.
  // It also disables indexing of baz entirely.
  BackgroundIndex::Options Opts;
  Opts.ContextProvider = [](PathRef P) {
    Config C;
    if (P.ends_with("foo.cpp"))
      C.CompileFlags.Edits.push_back([](std::vector<std::string> &Argv) {
        Argv = tooling::getInsertArgumentAdjuster("-Done=two")(Argv, "");
      });
    if (P.ends_with("baz.cpp"))
      C.Index.Background = Config::BackgroundPolicy::Skip;
    return Context::current().derive(Config::Key, std::move(C));
  };
  // Create the background index.
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  // We need the CommandMangler, because that applies the config we're testing.
  OverlayCDB CDB(/*Base=*/nullptr, /*FallbackFlags=*/{},
                 CommandMangler::forTests());

  BackgroundIndex Idx(
      FS, CDB, [&](llvm::StringRef) { return &MSS; }, std::move(Opts));
  // Index the two files.
  for (auto &Cmd : Cmds) {
    std::string FullPath = testPath(Cmd.Filename);
    CDB.setCompileCommand(FullPath, std::move(Cmd));
  }
  // Wait for both files to be indexed.
  ASSERT_TRUE(Idx.blockUntilIdleForTest());
  EXPECT_THAT(runFuzzyFind(Idx, ""),
              UnorderedElementsAre(qName("foo"), qName("foo::two"),
                                   qName("bar"), qName("bar::one")));
}

TEST_F(BackgroundIndexTest, IndexTwoFiles) {
  MockFS FS;
  // a.h yields different symbols when included by A.cc vs B.cc.
  FS.Files[testPath("root/A.h")] = R"cpp(
      void common();
      void f_b();
      #if A
        class A_CC {};
      #else
        class B_CC{};
      #endif
      )cpp";
  FS.Files[testPath("root/A.cc")] =
      "#include \"A.h\"\nstatic void g() { (void)common; }";
  FS.Files[testPath("root/B.cc")] =
      R"cpp(
      #define A 0
      #include "A.h"
      void f_b() {
        (void)common;
        (void)common;
        (void)common;
        (void)common;
      })cpp";
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex::Options Opts;
  BackgroundIndex Idx(
      FS, CDB, [&](llvm::StringRef) { return &MSS; }, Opts);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", "-DA=1", testPath("root/A.cc")};
  CDB.setCompileCommand(testPath("root/A.cc"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());
  EXPECT_THAT(runFuzzyFind(Idx, ""),
              UnorderedElementsAre(AllOf(named("common"), numReferences(1U)),
                                   AllOf(named("A_CC"), numReferences(0U)),
                                   AllOf(named("g"), numReferences(1U)),
                                   AllOf(named("f_b"), declared(),
                                         Not(defined()), numReferences(0U))));

  Cmd.Filename = testPath("root/B.cc");
  Cmd.CommandLine = {"clang++", Cmd.Filename};
  CDB.setCompileCommand(testPath("root/B.cc"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());
  // B_CC is dropped as we don't collect symbols from A.h in this compilation.
  EXPECT_THAT(runFuzzyFind(Idx, ""),
              UnorderedElementsAre(AllOf(named("common"), numReferences(5U)),
                                   AllOf(named("A_CC"), numReferences(0U)),
                                   AllOf(named("g"), numReferences(1U)),
                                   AllOf(named("f_b"), declared(), defined(),
                                         numReferences(1U))));

  auto Syms = runFuzzyFind(Idx, "common");
  EXPECT_THAT(Syms, UnorderedElementsAre(named("common")));
  auto Common = *Syms.begin();
  EXPECT_THAT(getRefs(Idx, Common.ID),
              refsAre({fileURI("unittest:///root/A.h"),
                       fileURI("unittest:///root/A.cc"),
                       fileURI("unittest:///root/B.cc"),
                       fileURI("unittest:///root/B.cc"),
                       fileURI("unittest:///root/B.cc"),
                       fileURI("unittest:///root/B.cc")}));
}

TEST_F(BackgroundIndexTest, ConstructorForwarding) {
  Annotations Header(R"cpp(
    namespace std {
    template <class T> T &&forward(T &t);
    template <class T, class... Args> T *make_unique(Args &&...args) {
      return new T(std::forward<Args>(args)...);
    }
    }
    struct Test {
      [[Test]](){}
    };
  )cpp");
  Annotations Main(R"cpp(
    #include "header.hpp"
    int main() {
      auto a = std::[[make_unique]]<Test>();
    }
  )cpp");

  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex::Options Opts;
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; }, Opts);

  FS.Files[testPath("root/header.hpp")] = Header.code();
  FS.Files[testPath("root/test.cpp")] = Main.code();

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/test.cpp");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/test.cpp")};
  CDB.setCompileCommand(testPath("root/test.cpp"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  auto Syms = runFuzzyFind(Idx, "Test");
  auto Constructor =
      std::find_if(Syms.begin(), Syms.end(), [](const Symbol &S) {
        return S.SymInfo.Kind == index::SymbolKind::Constructor;
      });
  ASSERT_TRUE(Constructor != Syms.end());
  EXPECT_THAT(getRefs(Idx, Constructor->ID),
              refsAre({fileURI("unittest:///root/header.hpp"),
                       fileURI("unittest:///root/test.cpp")}));
}

TEST_F(BackgroundIndexTest, ConstructorForwardingMultiFile) {
  // If a forwarding function like `make_unique` is defined in a header its body
  // used to be skipped on the second encounter. This meant in practise we could
  // only find constructors indirectly called by these type of functions in the
  // first indexed file (and all files that were indexed at the same time,
  // before a flag to skip it was set).
  Annotations Header(R"cpp(
    namespace std {
    template <class T> T &&forward(T &t);
    template <class T, class... Args> T *make_unique(Args &&...args) {
      return new T(std::forward<Args>(args)...);
    }
    }
    struct Test {
      [[Test]](){}
    };
  )cpp");
  Annotations First(R"cpp(
    #include "header.hpp"
    int main() {
      auto a = std::[[make_unique]]<Test>();
    }
  )cpp");
  Annotations Second(R"cpp(
    #include "header.hpp"
    void test() {
      auto a = std::[[make_unique]]<Test>();
    }
  )cpp");

  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex::Options Opts;
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; }, Opts);

  FS.Files[testPath("root/header.hpp")] = Header.code();
  FS.Files[testPath("root/first.cpp")] = First.code();
  FS.Files[testPath("root/second.cpp")] = Second.code();

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/first.cpp");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/first.cpp")};
  CDB.setCompileCommand(testPath("root/first.cpp"), Cmd);

  // Make sure the first file is done indexing to make sure the flag for the
  // header is set.
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  Cmd.Filename = testPath("root/second.cpp");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/second.cpp")};
  CDB.setCompileCommand(testPath("root/second.cpp"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  auto Syms = runFuzzyFind(Idx, "Test");
  auto Constructor =
      std::find_if(Syms.begin(), Syms.end(), [](const Symbol &S) {
        return S.SymInfo.Kind == index::SymbolKind::Constructor;
      });
  ASSERT_TRUE(Constructor != Syms.end());
  EXPECT_THAT(getRefs(Idx, Constructor->ID),
              refsAre({fileURI("unittest:///root/header.hpp"),
                       fileURI("unittest:///root/first.cpp"),
                       fileURI("unittest:///root/second.cpp")}));
}

TEST_F(BackgroundIndexTest, MainFileRefs) {
  MockFS FS;
  FS.Files[testPath("root/A.h")] = R"cpp(
      void header_sym();
      )cpp";
  FS.Files[testPath("root/A.cc")] =
      "#include \"A.h\"\nstatic void main_sym() { (void)header_sym; }";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex::Options Opts;
  BackgroundIndex Idx(
      FS, CDB, [&](llvm::StringRef) { return &MSS; }, Opts);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/A.cc")};
  CDB.setCompileCommand(testPath("root/A.cc"), Cmd);

  ASSERT_TRUE(Idx.blockUntilIdleForTest());
  EXPECT_THAT(
      runFuzzyFind(Idx, ""),
      UnorderedElementsAre(AllOf(named("header_sym"), numReferences(1U)),
                           AllOf(named("main_sym"), numReferences(1U))));
}

TEST_F(BackgroundIndexTest, ShardStorageTest) {
  MockFS FS;
  FS.Files[testPath("root/A.h")] = R"cpp(
      void common();
      void f_b();
      class A_CC {};
      )cpp";
  FS.Files[testPath("root/A.cc")] = R"cpp(
      #include "A.h"
      void g() { (void)common; }
      class B_CC : public A_CC {};
      )cpp";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/A.cc")};
  // Check nothing is loaded from Storage, but A.cc and A.h has been stored.
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 0U);
  EXPECT_EQ(Storage.size(), 2U);

  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 2U); // Check both A.cc and A.h loaded from cache.
  EXPECT_EQ(Storage.size(), 2U);

  auto ShardHeader = MSS.loadShard(testPath("root/A.h"));
  EXPECT_NE(ShardHeader, nullptr);
  EXPECT_THAT(
      *ShardHeader->Symbols,
      UnorderedElementsAre(named("common"), named("A_CC"),
                           AllOf(named("f_b"), declared(), Not(defined()))));
  for (const auto &Ref : *ShardHeader->Refs)
    EXPECT_THAT(Ref.second,
                UnorderedElementsAre(fileURI("unittest:///root/A.h")));

  auto ShardSource = MSS.loadShard(testPath("root/A.cc"));
  EXPECT_NE(ShardSource, nullptr);
  EXPECT_THAT(*ShardSource->Symbols,
              UnorderedElementsAre(named("g"), named("B_CC")));
  for (const auto &Ref : *ShardSource->Refs)
    EXPECT_THAT(Ref.second,
                UnorderedElementsAre(fileURI("unittest:///root/A.cc")));

  // The BaseOf relationship between A_CC and B_CC is stored in both the file
  // containing the definition of the subject (A_CC) and the file containing
  // the definition of the object (B_CC).
  SymbolID A = findSymbol(*ShardHeader->Symbols, "A_CC").ID;
  SymbolID B = findSymbol(*ShardSource->Symbols, "B_CC").ID;
  EXPECT_THAT(*ShardHeader->Relations,
              UnorderedElementsAre(Relation{A, RelationKind::BaseOf, B}));
  EXPECT_THAT(*ShardSource->Relations,
              UnorderedElementsAre(Relation{A, RelationKind::BaseOf, B}));
}

TEST_F(BackgroundIndexTest, DirectIncludesTest) {
  MockFS FS;
  FS.Files[testPath("root/B.h")] = "";
  FS.Files[testPath("root/A.h")] = R"cpp(
      #include "B.h"
      void common();
      void f_b();
      class A_CC {};
      )cpp";
  FS.Files[testPath("root/A.cc")] =
      "#include \"A.h\"\nvoid g() { (void)common; }";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/A.cc")};
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }

  auto ShardSource = MSS.loadShard(testPath("root/A.cc"));
  EXPECT_TRUE(ShardSource->Sources);
  EXPECT_EQ(ShardSource->Sources->size(), 2U); // A.cc, A.h
  EXPECT_THAT(
      ShardSource->Sources->lookup("unittest:///root/A.cc").DirectIncludes,
      UnorderedElementsAre("unittest:///root/A.h"));
  EXPECT_NE(ShardSource->Sources->lookup("unittest:///root/A.cc").Digest,
            FileDigest{{0}});
  EXPECT_THAT(ShardSource->Sources->lookup("unittest:///root/A.h"),
              emptyIncludeNode());

  auto ShardHeader = MSS.loadShard(testPath("root/A.h"));
  EXPECT_TRUE(ShardHeader->Sources);
  EXPECT_EQ(ShardHeader->Sources->size(), 2U); // A.h, B.h
  EXPECT_THAT(
      ShardHeader->Sources->lookup("unittest:///root/A.h").DirectIncludes,
      UnorderedElementsAre("unittest:///root/B.h"));
  EXPECT_NE(ShardHeader->Sources->lookup("unittest:///root/A.h").Digest,
            FileDigest{{0}});
  EXPECT_THAT(ShardHeader->Sources->lookup("unittest:///root/B.h"),
              emptyIncludeNode());
}

TEST_F(BackgroundIndexTest, ShardStorageLoad) {
  MockFS FS;
  FS.Files[testPath("root/A.h")] = R"cpp(
      void common();
      void f_b();
      class A_CC {};
      )cpp";
  FS.Files[testPath("root/A.cc")] =
      "#include \"A.h\"\nvoid g() { (void)common; }";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/A.cc")};
  // Check nothing is loaded from Storage, but A.cc and A.h has been stored.
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }

  // Change header.
  FS.Files[testPath("root/A.h")] = R"cpp(
      void common();
      void f_b();
      class A_CC {};
      class A_CCnew {};
      )cpp";
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 2U); // Check both A.cc and A.h loaded from cache.

  // Check if the new symbol has arrived.
  auto ShardHeader = MSS.loadShard(testPath("root/A.h"));
  EXPECT_NE(ShardHeader, nullptr);
  EXPECT_THAT(*ShardHeader->Symbols, Contains(named("A_CCnew")));

  // Change source.
  FS.Files[testPath("root/A.cc")] =
      "#include \"A.h\"\nvoid g() { (void)common; }\nvoid f_b() {}";
  {
    CacheHits = 0;
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 2U); // Check both A.cc and A.h loaded from cache.

  // Check if the new symbol has arrived.
  ShardHeader = MSS.loadShard(testPath("root/A.h"));
  EXPECT_NE(ShardHeader, nullptr);
  EXPECT_THAT(*ShardHeader->Symbols, Contains(named("A_CCnew")));
  auto ShardSource = MSS.loadShard(testPath("root/A.cc"));
  EXPECT_NE(ShardSource, nullptr);
  EXPECT_THAT(*ShardSource->Symbols,
              Contains(AllOf(named("f_b"), declared(), defined())));
}

// Returns the path of the main file that Idx finds for Header, or an empty
// string.
static std::string mainFileIncluding(const SymbolIndex &Idx, PathRef Header) {
  auto Found = Idx.mainFileIncluding(URI::create(Header).toString());
  return Found ? llvm::cantFail(URI::resolve(*Found)) : std::string();
}

TEST_F(BackgroundIndexTest, Includers) {
  MockFS FS;
  FS.Files[testPath("root/a.h")] = "#include \"b.h\"";
  FS.Files[testPath("root/b.h")] = "";
  FS.Files[testPath("root/c.h")] = "";
  FS.Files[testPath("root/big.cc")] =
      "#include \"a.h\"\n#include \"b.h\"\n#include \"c.h\"";
  FS.Files[testPath("root/a.cc")] = "#include \"a.h\"";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  auto Expect = [&](const BackgroundIndex &Idx) {
    // Both include a.h directly; a.cc is named after it.
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/a.h")),
              testPath("root/a.cc"));
    // a.cc includes b.h only through a.h, but comes first alphabetically.
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/b.h")),
              testPath("root/a.cc"));
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/c.h")),
              testPath("root/big.cc"));
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/unknown.h")), "");
  };
  auto SetCommands = [&](OverlayCDB &CDB) {
    for (llvm::StringRef File : {"big.cc", "a.cc"}) {
      tooling::CompileCommand Cmd;
      Cmd.Filename = testPath("root/" + File.str());
      Cmd.Directory = testPath("root");
      Cmd.CommandLine = {"clang++", Cmd.Filename};
      CDB.setCompileCommand(Cmd.Filename, Cmd);
    }
  };

  // Includers recorded while indexing.
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    SetCommands(CDB);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
    Expect(Idx);
  }
  // Includers recorded while loading the shards. The sources are unreadable,
  // so nothing is indexed again and only the stored shards can provide them.
  CacheHits = 0;
  {
    MockFS NoSources;
    OverlayCDB CDB(/*Base=*/nullptr);
    SetCommands(CDB); // Before the index watches the database.
    BackgroundIndex Idx(NoSources, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    // A project is loaded in one batch, in which each shard is loaded once.
    Idx.enqueue({testPath("root/big.cc"), testPath("root/a.cc")});
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
    EXPECT_EQ(CacheHits, 5U);
    Expect(Idx);
  }
}

TEST_F(BackgroundIndexTest, IncludersKnownBeforeRebuild) {
  // Runs a callback when the symbol index is about to be rebuilt.
  struct RebuildTracer : public trace::EventTracer {
    Context beginSpan(
        llvm::StringRef Name,
        llvm::function_ref<void(llvm::json::Object *)> AttachDetails) override {
      if (Name == "RebuildBackgroundIndex")
        OnRebuild();
      return Context::current().clone();
    }
    std::function<void()> OnRebuild = [] {};
  } Tracer;
  trace::Session Session(Tracer);

  MockFS FS;
  FS.Files[testPath("root/a.h")] = "";
  FS.Files[testPath("root/a.cc")] = "#include \"a.h\"";
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/a.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", Cmd.Filename};
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(Cmd.Filename, Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});
  std::vector<std::string> IncluderAtRebuild;
  Tracer.OnRebuild = [&] {
    IncluderAtRebuild.push_back(mainFileIncluding(Idx, testPath("root/a.h")));
  };
  CDB.setCompileCommand(Cmd.Filename, Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());
  EXPECT_THAT(IncluderAtRebuild, ElementsAre(Cmd.Filename));
}

TEST_F(BackgroundIndexTest, TakeIncludersChanged) {
  MockFS FS;
  FS.Files[testPath("root/a.cc")] = "";
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/a.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", Cmd.Filename};
  // The first index loads nothing and indexes a.cc. The second one only loads.
  for (int I = 0; I < 2; ++I) {
    OverlayCDB CDB(/*Base=*/nullptr);
    // The context is needed before a.cc is loaded, and again before it is
    // indexed. Resetting the state there isolates the step that follows.
    std::atomic<BackgroundIndex *> IdxPtr = {nullptr};
    BackgroundIndex::Options Opts;
    Opts.ContextProvider = [&](PathRef) {
      if (BackgroundIndex *Idx = IdxPtr)
        Idx->takeIncludersChanged();
      return Context::current().clone();
    };
    BackgroundIndex Idx(
        FS, CDB, [&](llvm::StringRef) { return &MSS; }, std::move(Opts));
    IdxPtr = &Idx;
    EXPECT_FALSE(Idx.takeIncludersChanged());
    CDB.setCompileCommand(Cmd.Filename, Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
    EXPECT_TRUE(Idx.takeIncludersChanged());
    EXPECT_FALSE(Idx.takeIncludersChanged());
  }
}

TEST_F(BackgroundIndexTest, IncludersUnityBuild) {
  MockFS FS;
  FS.Files[testPath("root/x.h")] = "";
  FS.Files[testPath("root/unity.cc")] = "#include \"b.cc\"";
  FS.Files[testPath("root/b.cc")] = "#include \"x.h\"";
  FS.Files[testPath("root/d.cc")] = "#include \"x.h\"";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  auto Expect = [&](const BackgroundIndex &Idx, llvm::StringRef IncluderOfB) {
    // All of them reach x.h; b.cc comes first alphabetically.
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/x.h")),
              testPath("root/b.cc"));
    EXPECT_EQ(mainFileIncluding(Idx, testPath("root/b.cc")), IncluderOfB);
  };
  auto SetCommand = [&](OverlayCDB &CDB, llvm::StringRef File) {
    tooling::CompileCommand Cmd;
    Cmd.Filename = testPath("root/" + File.str());
    Cmd.Directory = testPath("root");
    Cmd.CommandLine = {"clang++", Cmd.Filename};
    CDB.setCompileCommand(Cmd.Filename, Cmd);
  };

  // unity.cc writes the shard of b.cc. That shard is up to date when b.cc is
  // added, so b.cc is loaded as a main file but not indexed.
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    for (llvm::StringRef File : {"unity.cc", "b.cc", "d.cc"}) {
      SetCommand(CDB, File);
      ASSERT_TRUE(Idx.blockUntilIdleForTest());
    }
    Expect(Idx, testPath("root/unity.cc"));
  }
  {
    MockFS NoSources;
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(NoSources, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    for (llvm::StringRef File : {"b.cc", "d.cc"})
      SetCommand(CDB, File);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
    Expect(Idx, "");
  }
}

// An includer that no longer includes the header is not found once it is
// indexed again, and the other includers are still known.
TEST_F(BackgroundIndexTest, IncludersReindexed) {
  MockFS FS;
  FS.Files[testPath("root/x.h")] = "";
  FS.Files[testPath("root/a.cc")] = "#include \"x.h\"";
  FS.Files[testPath("root/b.cc")] = "";
  FS.Files[testPath("root/c.cc")] = "#include \"x.h\"";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  auto IncluderOfX = [&] {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    for (llvm::StringRef File : {"a.cc", "b.cc", "c.cc"}) {
      tooling::CompileCommand Cmd;
      Cmd.Filename = testPath("root/" + File.str());
      Cmd.Directory = testPath("root");
      Cmd.CommandLine = {"clang++", Cmd.Filename};
      CDB.setCompileCommand(Cmd.Filename, Cmd);
    }
    EXPECT_TRUE(Idx.blockUntilIdleForTest());
    return mainFileIncluding(Idx, testPath("root/x.h"));
  };
  EXPECT_EQ(IncluderOfX(), testPath("root/a.cc"));
  // The shards of a.cc and b.cc are loaded and found to be stale.
  FS.Files[testPath("root/a.cc")] = "";
  FS.Files[testPath("root/b.cc")] = "#include \"x.h\"";
  EXPECT_EQ(IncluderOfX(), testPath("root/b.cc"));
  // The shards of both are up to date.
  EXPECT_EQ(IncluderOfX(), testPath("root/b.cc"));
  FS.Files[testPath("root/b.cc")] = "";
  EXPECT_EQ(IncluderOfX(), testPath("root/c.cc"));
}

TEST_F(BackgroundIndexTest, ShardStorageEmptyFile) {
  MockFS FS;
  FS.Files[testPath("root/A.h")] = R"cpp(
      void common();
      void f_b();
      class A_CC {};
      )cpp";
  FS.Files[testPath("root/B.h")] = R"cpp(
      #include "A.h"
      )cpp";
  FS.Files[testPath("root/A.cc")] =
      "#include \"B.h\"\nvoid g() { (void)common; }";

  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);

  tooling::CompileCommand Cmd;
  Cmd.Filename = testPath("root/A.cc");
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", testPath("root/A.cc")};
  // Check that A.cc, A.h and B.h has been stored.
  {
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_THAT(Storage.keys(),
              UnorderedElementsAre(testPath("root/A.cc"), testPath("root/A.h"),
                                   testPath("root/B.h")));
  auto ShardHeader = MSS.loadShard(testPath("root/B.h"));
  EXPECT_NE(ShardHeader, nullptr);
  EXPECT_TRUE(ShardHeader->Symbols->empty());

  // Check that A.cc, A.h and B.h has been loaded.
  {
    CacheHits = 0;
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 3U);

  // Update B.h to contain some symbols.
  FS.Files[testPath("root/B.h")] = R"cpp(
      #include "A.h"
      void new_func();
      )cpp";
  // Check that B.h has been stored with new contents.
  {
    CacheHits = 0;
    OverlayCDB CDB(/*Base=*/nullptr);
    BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                        /*Opts=*/{});
    CDB.setCompileCommand(testPath("root/A.cc"), Cmd);
    ASSERT_TRUE(Idx.blockUntilIdleForTest());
  }
  EXPECT_EQ(CacheHits, 3U);
  ShardHeader = MSS.loadShard(testPath("root/B.h"));
  EXPECT_NE(ShardHeader, nullptr);
  EXPECT_THAT(*ShardHeader->Symbols,
              Contains(AllOf(named("new_func"), declared(), Not(defined()))));
}

TEST_F(BackgroundIndexTest, NoDotsInAbsPath) {
  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  tooling::CompileCommand Cmd;
  FS.Files[testPath("root/A.cc")] = "";
  Cmd.Filename = "../A.cc";
  Cmd.Directory = testPath("root/build");
  Cmd.CommandLine = {"clang++", "../A.cc"};
  CDB.setCompileCommand(testPath("root/build/../A.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  FS.Files[testPath("root/B.cc")] = "";
  Cmd.Filename = "./B.cc";
  Cmd.Directory = testPath("root");
  Cmd.CommandLine = {"clang++", "./B.cc"};
  CDB.setCompileCommand(testPath("root/./B.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  for (llvm::StringRef AbsPath : MSS.AccessedPaths.keys()) {
    EXPECT_FALSE(AbsPath.contains("./")) << AbsPath;
    EXPECT_FALSE(AbsPath.contains("../")) << AbsPath;
  }
}

TEST_F(BackgroundIndexTest, UncompilableFiles) {
  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});

  tooling::CompileCommand Cmd;
  FS.Files[testPath("A.h")] = "void foo();";
  FS.Files[testPath("B.h")] = "#include \"C.h\"\nasdf;";
  FS.Files[testPath("C.h")] = "";
  FS.Files[testPath("A.cc")] = R"cpp(
  #include "A.h"
  #include "B.h"
  #include "not_found_header.h"

  void foo() {}
  )cpp";
  Cmd.Filename = "../A.cc";
  Cmd.Directory = testPath("build");
  Cmd.CommandLine = {"clang++", "../A.cc"};
  CDB.setCompileCommand(testPath("build/../A.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  EXPECT_THAT(Storage.keys(),
              UnorderedElementsAre(testPath("A.cc"), testPath("A.h"),
                                   testPath("B.h"), testPath("C.h")));

  {
    auto Shard = MSS.loadShard(testPath("A.cc"));
    EXPECT_THAT(*Shard->Symbols, UnorderedElementsAre(named("foo")));
    EXPECT_THAT(Shard->Sources->keys(),
                UnorderedElementsAre("unittest:///A.cc", "unittest:///A.h",
                                     "unittest:///B.h"));
    EXPECT_THAT(Shard->Sources->lookup("unittest:///A.cc"), hadErrors());
  }

  {
    auto Shard = MSS.loadShard(testPath("A.h"));
    EXPECT_THAT(*Shard->Symbols, UnorderedElementsAre(named("foo")));
    EXPECT_THAT(Shard->Sources->keys(),
                UnorderedElementsAre("unittest:///A.h"));
    EXPECT_THAT(Shard->Sources->lookup("unittest:///A.h"), hadErrors());
  }

  {
    auto Shard = MSS.loadShard(testPath("B.h"));
    EXPECT_THAT(*Shard->Symbols, UnorderedElementsAre(named("asdf")));
    EXPECT_THAT(Shard->Sources->keys(),
                UnorderedElementsAre("unittest:///B.h", "unittest:///C.h"));
    EXPECT_THAT(Shard->Sources->lookup("unittest:///B.h"), hadErrors());
  }

  {
    auto Shard = MSS.loadShard(testPath("C.h"));
    EXPECT_THAT(*Shard->Symbols, UnorderedElementsAre());
    EXPECT_THAT(Shard->Sources->keys(),
                UnorderedElementsAre("unittest:///C.h"));
    EXPECT_THAT(Shard->Sources->lookup("unittest:///C.h"), hadErrors());
  }
}

TEST_F(BackgroundIndexTest, HeaderIndexedAgainWithoutErrors) {
  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});

  FS.Files[testPath("A.h")] = R"cpp(
  #ifdef B
  void fromB();
  #endif
  )cpp";
  FS.Files[testPath("A.cc")] = "#include \"A.h\"\nasdf;";
  FS.Files[testPath("B.cc")] = "#define B\n#include \"A.h\"";

  auto IndexFile = [&](llvm::StringRef Name) {
    tooling::CompileCommand Cmd;
    Cmd.Filename = testPath(Name);
    Cmd.Directory = testRoot();
    Cmd.CommandLine = {"clang++", Cmd.Filename};
    CDB.setCompileCommand(Cmd.Filename, Cmd);
    return Idx.blockUntilIdleForTest();
  };

  ASSERT_TRUE(IndexFile("A.cc"));
  ASSERT_THAT(
      MSS.loadShard(testPath("A.h"))->Sources->lookup("unittest:///A.h"),
      hadErrors());
  EXPECT_THAT(runFuzzyFind(Idx, "fromB"), IsEmpty());

  // A.h has not changed, but it is now part of a main file without errors.
  ASSERT_TRUE(IndexFile("B.cc"));
  ASSERT_THAT(
      MSS.loadShard(testPath("A.h"))->Sources->lookup("unittest:///A.h"),
      Not(hadErrors()));
  EXPECT_THAT(runFuzzyFind(Idx, "fromB"), UnorderedElementsAre(named("fromB")));
}

TEST_F(BackgroundIndexTest, CmdLineHash) {
  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});

  tooling::CompileCommand Cmd;
  FS.Files[testPath("A.cc")] = "#include \"A.h\"";
  FS.Files[testPath("A.h")] = "";
  Cmd.Filename = "../A.cc";
  Cmd.Directory = testPath("build");
  Cmd.CommandLine = {"clang++", "../A.cc", "-fsyntax-only"};
  CDB.setCompileCommand(testPath("build/../A.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  EXPECT_THAT(Storage.keys(),
              UnorderedElementsAre(testPath("A.cc"), testPath("A.h")));
  // Make sure we only store the Cmd for main file.
  EXPECT_FALSE(MSS.loadShard(testPath("A.h"))->Cmd);

  tooling::CompileCommand CmdStored = *MSS.loadShard(testPath("A.cc"))->Cmd;
  EXPECT_EQ(CmdStored.CommandLine, Cmd.CommandLine);
  EXPECT_EQ(CmdStored.Directory, Cmd.Directory);
}

TEST_F(BackgroundIndexTest, Reindex) {
  MockFS FS;
  llvm::StringMap<std::string> Storage;
  size_t CacheHits = 0;
  MemoryShardStorage MSS(Storage, CacheHits);
  OverlayCDB CDB(/*Base=*/nullptr);
  BackgroundIndex Idx(FS, CDB, [&](llvm::StringRef) { return &MSS; },
                      /*Opts=*/{});

  // Index a file.
  FS.Files[testPath("A.cc")] = "int theOldFunction();";
  tooling::CompileCommand Cmd;
  Cmd.Filename = "../A.cc";
  Cmd.Directory = testPath("build");
  Cmd.CommandLine = {"clang++", "../A.cc", "-fsyntax-only"};
  CDB.setCompileCommand(testPath("A.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  // Verify the result is indexed and stored.
  EXPECT_EQ(1u, runFuzzyFind(Idx, "theOldFunction").size());
  EXPECT_EQ(0u, runFuzzyFind(Idx, "theNewFunction").size());
  std::string OldShard = Storage.lookup(testPath("A.cc"));
  EXPECT_NE("", OldShard);

  // Change the content and command, and notify to reindex it.
  Cmd.CommandLine.push_back("-DFOO");
  FS.Files[testPath("A.cc")] = "int theNewFunction();";
  CDB.setCompileCommand(testPath("A.cc"), Cmd);
  ASSERT_TRUE(Idx.blockUntilIdleForTest());

  // Currently, we will never index the same main file again.
  EXPECT_EQ(1u, runFuzzyFind(Idx, "theOldFunction").size());
  EXPECT_EQ(0u, runFuzzyFind(Idx, "theNewFunction").size());
  EXPECT_EQ(OldShard, Storage.lookup(testPath("A.cc")));
}

class BackgroundIndexRebuilderTest : public testing::Test {
protected:
  BackgroundIndexRebuilderTest()
      : Source(IndexContents::All, /*SupportContainedRefs=*/true),
        Target(std::make_unique<MemIndex>()),
        Rebuilder(&Target, &Source, /*Threads=*/10) {
    // Prepare FileSymbols with TestSymbol in it, for checkRebuild.
    TestSymbol.ID = SymbolID("foo");
  }

  // Perform Action and determine whether it rebuilt the index or not.
  bool checkRebuild(std::function<void()> Action) {
    // Update name so we can tell if the index updates.
    VersionStorage.push_back("Sym" + std::to_string(++VersionCounter));
    TestSymbol.Name = VersionStorage.back();
    SymbolSlab::Builder SB;
    SB.insert(TestSymbol);
    Source.update("", std::make_unique<SymbolSlab>(std::move(SB).build()),
                  nullptr, nullptr, false);
    // Now maybe update the index.
    Action();
    // Now query the index to get the name count.
    std::string ReadName;
    LookupRequest Req;
    Req.IDs.insert(TestSymbol.ID);
    Target.lookup(Req,
                  [&](const Symbol &S) { ReadName = std::string(S.Name); });
    // The index was rebuild if the name is up to date.
    return ReadName == VersionStorage.back();
  }

  Symbol TestSymbol;
  FileSymbols Source;
  SwapIndex Target;
  BackgroundIndexRebuilder Rebuilder;

  unsigned VersionCounter = 0;
  std::deque<std::string> VersionStorage;
};

TEST_F(BackgroundIndexRebuilderTest, IndexingTUs) {
  for (unsigned I = 0; I < Rebuilder.TUsBeforeFirstBuild - 1; ++I)
    EXPECT_FALSE(checkRebuild([&] { Rebuilder.indexedTU(); }));
  EXPECT_TRUE(checkRebuild([&] { Rebuilder.indexedTU(); }));
  for (unsigned I = 0; I < Rebuilder.TUsBeforeRebuild - 1; ++I)
    EXPECT_FALSE(checkRebuild([&] { Rebuilder.indexedTU(); }));
  EXPECT_TRUE(checkRebuild([&] { Rebuilder.indexedTU(); }));
}

TEST_F(BackgroundIndexRebuilderTest, LoadingShards) {
  Rebuilder.startLoading();
  Rebuilder.loadedShard(10);
  Rebuilder.loadedShard(20);
  EXPECT_TRUE(checkRebuild([&] { Rebuilder.doneLoading(); }));

  // No rebuild for no shards.
  Rebuilder.startLoading();
  EXPECT_FALSE(checkRebuild([&] { Rebuilder.doneLoading(); }));

  // Loads can overlap.
  Rebuilder.startLoading();
  Rebuilder.loadedShard(1);
  Rebuilder.startLoading();
  Rebuilder.loadedShard(1);
  EXPECT_FALSE(checkRebuild([&] { Rebuilder.doneLoading(); }));
  Rebuilder.loadedShard(1);
  EXPECT_TRUE(checkRebuild([&] { Rebuilder.doneLoading(); }));

  // No rebuilding for indexed files while loading.
  Rebuilder.startLoading();
  for (unsigned I = 0; I < 3 * Rebuilder.TUsBeforeRebuild; ++I)
    EXPECT_FALSE(checkRebuild([&] { Rebuilder.indexedTU(); }));
  // But they get indexed when we're done, even if no shards were loaded.
  EXPECT_TRUE(checkRebuild([&] { Rebuilder.doneLoading(); }));
}

TEST(BackgroundQueueTest, Priority) {
  // Create high and low priority tasks.
  // Once a bunch of high priority tasks have run, the queue is stopped.
  // So the low priority tasks should never run.
  BackgroundQueue Q;
  std::atomic<unsigned> HiRan(0), LoRan(0);
  BackgroundQueue::Task Lo([&] { ++LoRan; });
  BackgroundQueue::Task Hi([&] {
    if (++HiRan >= 10)
      Q.stop();
  });
  Hi.QueuePri = 100;

  // Enqueuing the low-priority ones first shouldn't make them run first.
  Q.append(std::vector<BackgroundQueue::Task>(30, Lo));
  for (unsigned I = 0; I < 30; ++I)
    Q.push(Hi);

  AsyncTaskRunner ThreadPool;
  for (unsigned I = 0; I < 5; ++I)
    ThreadPool.runAsync("worker", [&] { Q.work(); });
  // We should test enqueue with active workers, but it's hard to avoid races.
  // Just make sure we don't crash.
  Q.push(Lo);
  Q.append(std::vector<BackgroundQueue::Task>(2, Hi));

  // After finishing, check the tasks that ran.
  ThreadPool.wait();
  EXPECT_GE(HiRan, 10u);
  EXPECT_EQ(LoRan, 0u);
}

TEST(BackgroundQueueTest, Boost) {
  std::string Sequence;

  BackgroundQueue::Task A([&] { Sequence.push_back('A'); });
  A.Tag = "A";
  A.QueuePri = 1;

  BackgroundQueue::Task B([&] { Sequence.push_back('B'); });
  B.QueuePri = 2;
  B.Tag = "B";

  {
    BackgroundQueue Q;
    Q.append({A, B});
    Q.work([&] { Q.stop(); });
    EXPECT_EQ("BA", Sequence) << "priority order";
  }
  Sequence.clear();
  {
    BackgroundQueue Q;
    Q.boost("A", 3);
    Q.append({A, B});
    Q.work([&] { Q.stop(); });
    EXPECT_EQ("AB", Sequence) << "A was boosted before enqueueing";
  }
  Sequence.clear();
  {
    BackgroundQueue Q;
    Q.append({A, B});
    Q.boost("A", 3);
    Q.work([&] { Q.stop(); });
    EXPECT_EQ("AB", Sequence) << "A was boosted after enqueueing";
  }
}

TEST(BackgroundQueueTest, Duplicates) {
  std::string Sequence;
  BackgroundQueue::Task A([&] { Sequence.push_back('A'); });
  A.QueuePri = 100;
  A.Key = 1;
  BackgroundQueue::Task B([&] { Sequence.push_back('B'); });
  // B has no key, and is not subject to duplicate detection.
  B.QueuePri = 50;

  BackgroundQueue Q;
  Q.append({A, B, A, B}); // One A is dropped, the other is high priority.
  Q.work(/*OnIdle=*/[&] {
    // The first time we go idle, we enqueue the same task again.
    if (!llvm::is_contained(Sequence, ' ')) {
      Sequence.push_back(' ');
      Q.append({A, B, A, B}); // Both As are dropped.
    } else {
      Q.stop();
    }
  });

  // This could reasonably be "ABB BBA", if we had good *re*indexing support.
  EXPECT_EQ("ABB BB", Sequence);
}

TEST(BackgroundQueueTest, Progress) {
  using testing::AnyOf;
  BackgroundQueue::Stats S;
  BackgroundQueue Q([&](BackgroundQueue::Stats New) {
    // Verify values are sane.
    // Items are enqueued one at a time (at least in this test).
    EXPECT_THAT(New.Enqueued, AnyOf(S.Enqueued, S.Enqueued + 1));
    // Items are completed one at a time.
    EXPECT_THAT(New.Completed, AnyOf(S.Completed, S.Completed + 1));
    // Items are started or completed one at a time.
    EXPECT_THAT(New.Active, AnyOf(S.Active - 1, S.Active, S.Active + 1));
    // Idle point only advances in time.
    EXPECT_GE(New.LastIdle, S.LastIdle);
    // Idle point is a task that has been completed in the past.
    EXPECT_LE(New.LastIdle, New.Completed);
    // LastIdle is now only if we're really idle.
    EXPECT_EQ(New.LastIdle == New.Enqueued,
              New.Completed == New.Enqueued && New.Active == 0u);
    S = New;
  });

  // Two types of tasks: a ping task enqueues a pong task.
  // This avoids all enqueues followed by all completions (boring!)
  std::atomic<int> PingCount(0), PongCount(0);
  BackgroundQueue::Task Pong([&] { ++PongCount; });
  BackgroundQueue::Task Ping([&] {
    ++PingCount;
    Q.push(Pong);
  });

  for (int I = 0; I < 1000; ++I)
    Q.push(Ping);
  // Spin up some workers and stop while idle.
  AsyncTaskRunner ThreadPool;
  for (unsigned I = 0; I < 5; ++I)
    ThreadPool.runAsync("worker", [&] { Q.work([&] { Q.stop(); }); });
  ThreadPool.wait();

  // Everything's done, check final stats.
  // Assertions above ensure we got from 0 to 2000 in a reasonable way.
  EXPECT_EQ(PingCount.load(), 1000);
  EXPECT_EQ(PongCount.load(), 1000);
  EXPECT_EQ(S.Active, 0u);
  EXPECT_EQ(S.Enqueued, 2000u);
  EXPECT_EQ(S.Completed, 2000u);
  EXPECT_EQ(S.LastIdle, 2000u);
}

class IncluderGraphTest : public ::testing::Test {
protected:
  // Sets the direct includes of File.
  void include(llvm::StringRef File, std::vector<llvm::StringRef> Includes) {
    IncludeGraphNode Node;
    Node.URI = File;
    Node.DirectIncludes = std::move(Includes);
    Graph->setIncludes(Node);
  }
  void addMainFiles(const std::vector<std::string> &Files) {
    Graph->addMainFiles(Files);
  }
  // Returns the best includer, or an empty string.
  std::string includer(llvm::StringRef File) {
    return Graph->mainFileIncluding(File).value_or("");
  }
  // Returns all includers that the graph finds, the best one first. Removes the
  // includes of each one to find the next.
  std::vector<std::string> takeIncluders(llvm::StringRef File) {
    std::vector<std::string> Result;
    for (std::string Best = includer(File);
         !Best.empty() && !llvm::is_contained(Result, Best);
         Best = includer(File)) {
      Result.push_back(Best);
      include(Best, {});
    }
    return Result;
  }
  std::unique_ptr<IncluderGraph> Graph = std::make_unique<IncluderGraph>();
};

TEST_F(IncluderGraphTest, Rank) {
  addMainFiles({"/z/x.cc", "/lib/b.cc", "/lib/c.cc", "/a.cc"});
  include("/z/x.cc", {"/lib/x.h"});
  include("/lib/b.cc", {"/lib/y.h"});
  include("/lib/c.cc", {"/lib/x.h", "/lib/y.h"});
  include("/a.cc", {"/lib/x.h"});
  include("/lib/y.h", {"/lib/x.h"});

  EXPECT_EQ(includer("/a.cc"), "");
  EXPECT_EQ(includer("/unknown.h"), "");
  EXPECT_THAT(takeIncluders("/lib/x.h"),
              ElementsAre("/z/x.cc", "/lib/b.cc", "/lib/c.cc", "/a.cc"))
      << "the namesake, then the most shared folders, then the URI";
}

TEST_F(IncluderGraphTest, PrefersSharedFolders) {
  struct {
    llvm::StringRef Header, Best, Other;
  } Cases[] = {
      // The position of a name does not matter.
      {"/p/include/foo/x.h", "/p/src/foo/z.cpp", "/p/src/bar/a.cpp"},
      {"/a/b/c/x.h", "/c/b/a/z.cpp", "/a/b/y.cpp"},
      // A name counts as often as it is in both paths.
      {"/foo/bar/foo/x.h", "/foo/foo/z.cpp", "/foo/a.cpp"},
      {"/foo/bar/x.h", "/foo/a.cpp", "/foo/foo/z.cpp"},
      // Names are compared exactly.
      {"/foo/x.h", "/foo/z.cpp", "/Foo/a.cpp"},
      {"/foo/x.h", "/foo/z.cpp", "/foobar/a.cpp"},
      // File names do not count.
      {"/foo/x.h", "/a/a.cpp", "/z/foo"},
      {"/foo/x.h", "/a/a.cpp", "/x.h/a.cpp"},
      // Folders that only one path has do not matter.
      {"/foo/x.h", "/foo/a/b/c/a.cpp", "/foo/z.cpp"},
  };
  for (const auto &C : Cases) {
    Graph = std::make_unique<IncluderGraph>();
    addMainFiles({C.Other.str(), C.Best.str()});
    include(C.Other, {C.Header});
    include(C.Best, {C.Header});
    EXPECT_THAT(takeIncluders(C.Header), ElementsAre(C.Best, C.Other))
        << C.Header;
  }
}

TEST_F(IncluderGraphTest, PrefersNamesakes) {
  struct {
    llvm::StringRef Header, MainFile;
    bool Preferred;
  } Cases[] = {
      {"/inc/foo.h", "/src/foo.cpp", true},
      {"/inc/foo.h", "/build/foo.h.cxx", true},
      {"/inc/foo.inc.h", "/src/foo.inc.cpp", true},
      {"/inc/foo", "/src/foo.cpp", true},
      {"/inc/foo.h", "/src/foo_test.cpp", false},
      {"/inc/foo.h", "/src/foo.test.cpp", false},
      {"/inc/foo.h", "/src/Foo.cpp", false},
      {"/inc/foo.h", "/foo/main.cpp", false},
      {"/inc/foo.inc.h", "/src/foo.cpp", false},
  };
  for (const auto &C : Cases) {
    Graph = std::make_unique<IncluderGraph>();
    // /a.cpp ranks first by its URI.
    addMainFiles({"/a.cpp", C.MainFile.str(), "/b.cpp"});
    include("/a.cpp", {C.Header});
    include(C.MainFile, {C.Header});
    EXPECT_EQ(includer(C.Header), C.Preferred ? C.MainFile : "/a.cpp")
        << C.Header << " " << C.MainFile;

    include(C.MainFile, {"/b.h"});
    include("/b.h", {C.Header});
    include("/b.cpp", {"/b.h"});
    EXPECT_THAT(takeIncluders(C.Header),
                ElementsAre("/a.cpp", "/b.cpp", C.MainFile))
        << "the name of an indirect includer does not count";
  }
}

TEST_F(IncluderGraphTest, Cycles) {
  addMainFiles({"a.cc", "b.cc"});
  include("a.cc", {"x.h"});
  include("x.h", {"x.h", "y.h"});
  include("y.h", {"x.h", "b.cc"});
  include("b.cc", {"y.h"});
  EXPECT_EQ(includer("x.h"), "a.cc");
  EXPECT_EQ(includer("b.cc"), "a.cc");
  include("a.cc", {});
  EXPECT_EQ(includer("x.h"), "b.cc");
  EXPECT_EQ(includer("b.cc"), "") << "a file is not its own includer";
}

TEST_F(IncluderGraphTest, ReplacesIncludes) {
  addMainFiles({"a.cc", "b.cc"});
  include("a.cc", {"x.h", "y.h"});
  include("b.cc", {"y.h", "z.h"});
  EXPECT_EQ(includer("y.h"), "a.cc");
  include("a.cc", {"x.h", "z.h"});
  EXPECT_EQ(includer("x.h"), "a.cc");
  EXPECT_EQ(includer("y.h"), "b.cc");
  EXPECT_EQ(includer("z.h"), "a.cc");
  include("a.cc", {});
  EXPECT_EQ(includer("x.h"), "");
  EXPECT_EQ(includer("z.h"), "b.cc");
}

// The includers are the same in any recording order, also if there are more
// than the graph stores for a file.
TEST_F(IncluderGraphTest, RecordingOrder) {
  std::vector<std::pair<std::string, std::vector<llvm::StringRef>>> Files;
  std::vector<std::string> MainFiles;
  for (char C = 'a'; C <= 't'; ++C) {
    // Twenty includers in five folders.
    std::string Folder = "/" + std::string((C - 'a') % 5, 'f') + "/lib/";
    MainFiles.push_back(Folder + C + ".cc");
    Files.push_back({MainFiles.back(), {"/ff/lib/x.h", "/ff/lib/y.h"}});
  }
  MainFiles.push_back("/z/x.cc");
  Files.push_back({"/z/x.cc", {"/ff/lib/x.h"}});
  Files.push_back({"/ff/lib/y.h", {"/ff/lib/x.h"}});

  std::vector<std::string> Expected;
  std::mt19937 Generator;
  for (int I = 0; I < 20; ++I) {
    llvm::shuffle(Files.begin(), Files.end(), Generator);
    llvm::shuffle(MainFiles.begin(), MainFiles.end(), Generator);
    Graph = std::make_unique<IncluderGraph>();
    bool MainFilesFirst = I % 2 == 0;
    if (MainFilesFirst)
      addMainFiles(MainFiles);
    for (const auto &[File, Includes] : Files)
      include(File, Includes);
    if (!MainFilesFirst)
      addMainFiles(MainFiles);
    auto Found = takeIncluders("/ff/lib/x.h");
    ASSERT_FALSE(Found.empty());
    EXPECT_EQ(Found.front(), "/z/x.cc") << "the namesake is never left out";
    if (I == 0)
      Expected = Found;
    EXPECT_EQ(Found, Expected);
  }
}

TEST_F(IncluderGraphTest, KeepsBestIncluders) {
  std::vector<std::string> MainFiles;
  for (char C = 'z'; C >= 'a'; --C)
    MainFiles.push_back("/" + std::string(1, C) + ".cc");
  addMainFiles(MainFiles);
  for (const std::string &File : MainFiles)
    include(File, {"/foo.h", "/foo.h"}); // Takes one place, not two.
  include("/foo.h", {"/foo.h"});
  EXPECT_THAT(takeIncluders("/foo.h"),
              ElementsAre("/a.cc", "/b.cc", "/c.cc", "/d.cc", "/e.cc", "/f.cc",
                          "/g.cc", "/h.cc"));
  include("/z.cc", {}); // Not stored as an includer.
  EXPECT_EQ(includer("/foo.h"), "");
  include("/a.cc", {"/foo.h"});
  EXPECT_EQ(includer("/foo.h"), "/a.cc");
}

TEST_F(IncluderGraphTest, KeepsIncludersByRank) {
  std::vector<std::string> MainFiles = {"/lib/z.cc"};
  for (char C = 'h'; C >= 'a'; --C)
    MainFiles.push_back("/" + std::string(1, C) + ".cc");
  addMainFiles(MainFiles);
  for (const std::string &File : MainFiles)
    include(File, {"/lib/foo.h"});
  EXPECT_THAT(takeIncluders("/lib/foo.h"),
              ElementsAre("/lib/z.cc", "/a.cc", "/b.cc", "/c.cc", "/d.cc",
                          "/e.cc", "/f.cc", "/g.cc"));
}

TEST_F(IncluderGraphTest, StopsAfterNearestMainFiles) {
  addMainFiles({"/2.cc", "/lib/3.cc", "/lib/1.cc"});
  include("/2.cc", {"/a.h"});
  include("/a.h", {"/lib/x.h"});
  include("/b.h", {"/a.h"});
  include("/lib/3.cc", {"/b.h"});
  include("/c.h", {"/b.h"});
  include("/lib/1.cc", {"/c.h"});
  EXPECT_EQ(includer("/lib/x.h"), "/lib/3.cc")
      << "/lib/1.cc is two levels further away than /2.cc";
  EXPECT_EQ(includer("/b.h"), "/lib/1.cc");
}

TEST_F(IncluderGraphTest, LimitsVisitedFiles) {
  addMainFiles({"/main.cc"});
  include("/main.cc", {"/0.h"});
  for (int I = 0; I < 2000; ++I)
    include("/" + std::to_string(I) + ".h",
            {"/" + std::to_string(I + 1) + ".h"});
  EXPECT_EQ(includer("/900.h"), "/main.cc");
  EXPECT_EQ(includer("/2000.h"), "");
}

TEST(BackgroundIndex, Profile) {
  MockFS FS;
  MockCompilationDatabase CDB;
  BackgroundIndex Idx(FS, CDB, [](llvm::StringRef) { return nullptr; },
                      /*Opts=*/{});

  llvm::BumpPtrAllocator Alloc;
  MemoryTree MT(&Alloc);
  Idx.profile(MT);
  ASSERT_THAT(MT.children(),
              UnorderedElementsAre(Pair("slabs", _), Pair("index", _),
                                   Pair("includers", _)));
}

} // namespace clangd
} // namespace clang
