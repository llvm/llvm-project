#ifndef LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_OPENWAVE_H
#define LLVM_CLANG_LIB_DRIVER_TOOLCHAINS_OPENWAVE_H

#include "clang/Driver/Tool.h"
#include "clang/Driver/ToolChain.h"

namespace clang {
namespace driver {

namespace tools {
namespace openwave {

class LLVM_LIBRARY_VISIBILITY Linker final : public Tool {
public:
  Linker(const ToolChain &TC)
      : Tool("openwave::Linker", "ld.lld", TC) {}

  bool hasIntegratedCPP() const override { return false; }
  bool isLinkJob() const override { return true; }

  void ConstructJob(
      Compilation &C,
      const JobAction &JA,
      const InputInfo &Output,
      const InputInfoList &Inputs,
      const llvm::opt::ArgList &Args,
      const char *LinkingOutput) const override;
};

} // namespace openwave
} // namespace tools

namespace toolchains {

class LLVM_LIBRARY_VISIBILITY OpenWave : public ToolChain {
public:
  OpenWave(const Driver &D,
           const llvm::Triple &Triple,
           const llvm::opt::ArgList &Args);

  bool HasNativeLLVMSupport() const override {
    return true;
  }

  bool isPICDefault() const override {
    return false;
  }

  bool isPIEDefault(const llvm::opt::ArgList &Args) const override {
    return true;
  }

  bool isPICDefaultForced() const override {
    return false;
  }

  RuntimeLibType GetDefaultRuntimeLibType() const override {
    return ToolChain::RLT_CompilerRT;
  }

  CXXStdlibType GetDefaultCXXStdlibType() const override {
    return ToolChain::CST_Libcxx;
  }

  UnwindLibType GetDefaultUnwindLibType() const override {
    return ToolChain::UNW_CompilerRT;
  }

  const char *getDefaultLinker() const override {
    return "ld.lld";
  }

  std::string computeSysRoot() const override;

  void AddClangSystemIncludeArgs(
      const llvm::opt::ArgList &DriverArgs,
      llvm::opt::ArgStringList &CC1Args) const override;

  void AddClangCXXStdlibIncludeArgs(
      const llvm::opt::ArgList &DriverArgs,
      llvm::opt::ArgStringList &CC1Args) const override;

  void AddCXXStdlibLibArgs(
      const llvm::opt::ArgList &Args,
      llvm::opt::ArgStringList &CmdArgs) const override;

protected:
  Tool *buildLinker() const override;
};

} // namespace toolchains
} // namespace driver
} // namespace clang

#endif 