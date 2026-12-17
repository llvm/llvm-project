//===- unittests/Serialization/ModuleManagerVisitSubsetTest.cpp -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Driver/CreateInvocationFromArgs.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/CompilerInvocation.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Serialization/ASTReader.h"
#include "clang/Serialization/ModuleFile.h"
#include "clang/Serialization/ModuleManager.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

#include <memory>
#include <string>
#include <vector>

using namespace llvm;
using namespace clang;
using namespace clang::serialization;

namespace {

class ModuleManagerVisitSubsetTest : public ::testing::Test {
  void SetUp() override {
    ASSERT_FALSE(sys::fs::createUniqueDirectory("visit-subset-test", TestDir));
  }

  void TearDown() override { sys::fs::remove_directories(TestDir); }

public:
  SmallString<256> TestDir;

  void addFile(StringRef Path, StringRef Contents) {
    SmallString<256> AbsPath(TestDir);
    sys::path::append(AbsPath, Path);
    std::error_code EC;
    llvm::raw_fd_ostream OS(AbsPath, EC);
    ASSERT_FALSE(EC);
    OS << Contents;
  }

  void buildModule(StringRef ModuleName, StringRef Contents) {
    std::string FileName = (ModuleName + ".cppm").str();
    addFile(FileName, Contents);

    IntrusiveRefCntPtr<llvm::vfs::FileSystem> VFS =
        llvm::vfs::createPhysicalFileSystem();
    DiagnosticOptions DiagOpts;
    IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
        CompilerInstance::createDiagnostics(*VFS, DiagOpts);
    CreateInvocationOptions CIOpts;
    CIOpts.Diags = Diags;
    CIOpts.VFS = VFS;

    std::string PCMPath = (TestDir + "/" + ModuleName + ".pcm").str();
    std::string PrebuiltPath = "-fprebuilt-module-path=" + TestDir.str().str();
    const char *Args[] = {"clang++",
                          "-std=c++20",
                          "--precompile",
                          PrebuiltPath.c_str(),
                          "-working-directory",
                          TestDir.c_str(),
                          FileName.c_str(),
                          "-o",
                          PCMPath.c_str()};
    std::shared_ptr<CompilerInvocation> Invocation =
        createInvocation(Args, CIOpts);
    ASSERT_TRUE(Invocation);
    Invocation->getFrontendOpts().DisableFree = false;

    CompilerInstance Instance(std::move(Invocation));
    Instance.setDiagnostics(Diags);
    Instance.getFrontendOpts().OutputFile = PCMPath;
    GenerateModuleInterfaceAction Action;
    ASSERT_TRUE(Instance.ExecuteAction(Action));
    ASSERT_FALSE(Diags->hasErrorOccurred());
  }
};

TEST_F(ModuleManagerVisitSubsetTest, MatchesVisitOrderAndPruning) {
  // Build a diamond + unrelated sibling DAG:
  //   Top -> {Left, Right} -> Base
  //   Sibling (independent)
  buildModule("Base", "export module Base;\nexport int base_v = 1;\n");
  buildModule("Left",
              "export module Left;\nimport Base;\nexport int left_v = 2;\n");
  buildModule("Right",
              "export module Right;\nimport Base;\nexport int right_v = 3;\n");
  buildModule("Top", "export module Top;\nimport Left;\nimport Right;\n"
                     "export int top_v = 4;\n");
  buildModule("Sibling", "export module Sibling;\nexport int sibling_v = 5;\n");

  addFile("tu.cpp", "import Top;\nimport Sibling;\n"
                    "int f() { return top_v + sibling_v; }\n");

  IntrusiveRefCntPtr<llvm::vfs::FileSystem> VFS =
      llvm::vfs::createPhysicalFileSystem();
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*VFS, DiagOpts);
  CreateInvocationOptions CIOpts;
  CIOpts.Diags = Diags;
  CIOpts.VFS = VFS;

  std::string PrebuiltPath = "-fprebuilt-module-path=" + TestDir.str().str();
  const char *Args[] = {"clang++",
                        "-std=c++20",
                        "-fsyntax-only",
                        PrebuiltPath.c_str(),
                        "-working-directory",
                        TestDir.c_str(),
                        "tu.cpp"};
  std::shared_ptr<CompilerInvocation> Invocation =
      createInvocation(Args, CIOpts);
  ASSERT_TRUE(Invocation);
  Invocation->getFrontendOpts().DisableFree = false;

  CompilerInstance Instance(std::move(Invocation));
  Instance.setDiagnostics(Diags);

  struct CheckAction : public SyntaxOnlyAction {
    bool RanChecks = false;
    void EndSourceFileAction() override {
      ASTReader *Reader = getCompilerInstance().getASTReader().get();
      ASSERT_NE(Reader, nullptr);
      ModuleManager &MM = Reader->getModuleManager();

      ModuleFile *Base = MM.lookupByModuleName("Base");
      ModuleFile *Left = MM.lookupByModuleName("Left");
      ModuleFile *Right = MM.lookupByModuleName("Right");
      ModuleFile *Top = MM.lookupByModuleName("Top");
      ModuleFile *Sibling = MM.lookupByModuleName("Sibling");
      ASSERT_TRUE(Base && Left && Right && Top && Sibling);

      auto CheckEquivalence = [&](ArrayRef<ModuleFile *> Input,
                                  ArrayRef<ModuleFile *> StopAt) {
        SmallPtrSet<ModuleFile *, 8> InSet(Input.begin(), Input.end());
        SmallPtrSet<ModuleFile *, 8> StopSet(StopAt.begin(), StopAt.end());

        std::vector<ModuleFile *> FullVisited;
        MM.visit([&](ModuleFile &M) {
          if (!InSet.contains(&M))
            return false;
          FullVisited.push_back(&M);
          return StopSet.contains(&M);
        });

        SmallVector<ModuleFile *, 8> Candidates(Input.begin(), Input.end());
        std::vector<ModuleFile *> SubsetVisited;
        MM.visitSubset(Candidates, [&](ModuleFile &M) {
          SubsetVisited.push_back(&M);
          return StopSet.contains(&M);
        });

        EXPECT_EQ(SubsetVisited, FullVisited);
      };

      // Empty and single-element fast paths.
      CheckEquivalence({}, {});
      CheckEquivalence({Base}, {});
      CheckEquivalence({Top}, {Top});

      // Duplicate candidates are deduplicated.
      CheckEquivalence({Top, Top}, {});
      CheckEquivalence({Base, Top, Base, Top}, {Top});

      // Skipped-hop transitive pruning (Top -> Left/Right -> Base, with
      // Left/Right omitted from Candidates).
      CheckEquivalence({Base, Top}, {Top});
      CheckEquivalence({Base, Top}, {});

      // Pruning Top prunes Left, Right, Base, but must still visit Sibling.
      CheckEquivalence({Base, Right, Sibling, Left, Top}, {Top});

      // Pruning Left prunes Base, but must still visit Right and Sibling.
      CheckEquivalence({Base, Right, Sibling, Left}, {Left});

      // Stopping at Top with MaxCandidateRank strictly below omitted
      // transitive dependencies (Right/Base or Base).
      CheckEquivalence({Left, Top}, {Top});
      CheckEquivalence({Right, Top}, {Top});

      // Stopping at Top when Sibling also appears in Candidates.
      CheckEquivalence({Sibling, Top}, {Top});

      RanChecks = true;
    }
  };

  CheckAction Action;
  ASSERT_TRUE(Instance.ExecuteAction(Action));
  ASSERT_FALSE(Diags->hasErrorOccurred());
  EXPECT_TRUE(Action.RanChecks);
}

TEST_F(ModuleManagerVisitSubsetTest, ReverseImportOrderCutoff) {
  // Import Sibling before Top so VisitRank[Sibling] < VisitRank[Top] <
  // VisitRank[Left/Right/Base], exercising MaxCandidateRank cutoff for
  // {Sibling, Top} when stopping at Top.
  buildModule("Base", "export module Base;\nexport int base_v = 1;\n");
  buildModule("Left",
              "export module Left;\nimport Base;\nexport int left_v = 2;\n");
  buildModule("Right",
              "export module Right;\nimport Base;\nexport int right_v = 3;\n");
  buildModule("Top", "export module Top;\nimport Left;\nimport Right;\n"
                     "export int top_v = 4;\n");
  buildModule("Sibling", "export module Sibling;\nexport int sibling_v = 5;\n");

  addFile("tu_rev.cpp", "import Sibling;\nimport Top;\n"
                        "int f() { return top_v + sibling_v; }\n");

  IntrusiveRefCntPtr<llvm::vfs::FileSystem> VFS =
      llvm::vfs::createPhysicalFileSystem();
  DiagnosticOptions DiagOpts;
  IntrusiveRefCntPtr<DiagnosticsEngine> Diags =
      CompilerInstance::createDiagnostics(*VFS, DiagOpts);
  CreateInvocationOptions CIOpts;
  CIOpts.Diags = Diags;
  CIOpts.VFS = VFS;

  std::string PrebuiltPath = "-fprebuilt-module-path=" + TestDir.str().str();
  const char *Args[] = {"clang++",
                        "-std=c++20",
                        "-fsyntax-only",
                        PrebuiltPath.c_str(),
                        "-working-directory",
                        TestDir.c_str(),
                        "tu_rev.cpp"};
  std::shared_ptr<CompilerInvocation> Invocation =
      createInvocation(Args, CIOpts);
  ASSERT_TRUE(Invocation);
  Invocation->getFrontendOpts().DisableFree = false;

  CompilerInstance Instance(std::move(Invocation));
  Instance.setDiagnostics(Diags);

  struct CheckAction : public SyntaxOnlyAction {
    bool RanChecks = false;
    void EndSourceFileAction() override {
      ASTReader *Reader = getCompilerInstance().getASTReader().get();
      ASSERT_NE(Reader, nullptr);
      ModuleManager &MM = Reader->getModuleManager();

      ModuleFile *Base = MM.lookupByModuleName("Base");
      ModuleFile *Left = MM.lookupByModuleName("Left");
      ModuleFile *Right = MM.lookupByModuleName("Right");
      ModuleFile *Top = MM.lookupByModuleName("Top");
      ModuleFile *Sibling = MM.lookupByModuleName("Sibling");
      ASSERT_TRUE(Base && Left && Right && Top && Sibling);

      SmallVector<ModuleFile *, 4> Candidates = {Top, Sibling};
      std::vector<ModuleFile *> SubsetVisited;
      MM.visitSubset(Candidates, [&](ModuleFile &M) {
        SubsetVisited.push_back(&M);
        return &M == Top;
      });
      std::vector<ModuleFile *> FullVisited;
      MM.visit([&](ModuleFile &M) {
        if (&M != Top && &M != Sibling)
          return false;
        FullVisited.push_back(&M);
        return &M == Top;
      });
      EXPECT_EQ(SubsetVisited, FullVisited);
      EXPECT_EQ(SubsetVisited.size(), 2u);
      EXPECT_EQ(SubsetVisited[0], Sibling);
      EXPECT_EQ(SubsetVisited[1], Top);

      // {Sibling, Top, Left} stopping at Top: Top is not the last candidate,
      // so pruning visits Left (rank <= MaxCandidateRank) while cutting off
      // Right and Base (rank > MaxCandidateRank).
      SmallVector<ModuleFile *, 4> CutoffCands = {Left, Top, Sibling};
      std::vector<ModuleFile *> CutoffVisited;
      MM.visitSubset(CutoffCands, [&](ModuleFile &M) {
        CutoffVisited.push_back(&M);
        return &M == Top;
      });
      EXPECT_EQ(CutoffVisited.size(), 2u);
      EXPECT_EQ(CutoffVisited[0], Sibling);
      EXPECT_EQ(CutoffVisited[1], Top);
      RanChecks = true;
    }
  };

  CheckAction Action;
  ASSERT_TRUE(Instance.ExecuteAction(Action));
  ASSERT_FALSE(Diags->hasErrorOccurred());
  EXPECT_TRUE(Action.RanChecks);
}

} // namespace
