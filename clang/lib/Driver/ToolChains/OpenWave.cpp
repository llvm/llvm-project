#include "OpenWave.h"
#include "clang/Driver/CommonArgs.h"

#include "clang/Driver/Compilation.h"
#include "clang/Driver/Driver.h"
#include "clang/Driver/Job.h"
#include "clang/Options/Options.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Option/ArgList.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"

using namespace clang;
using namespace clang::driver;
using namespace clang::driver::tools;
using namespace clang::driver::toolchains;
using namespace llvm::opt;

namespace {

static std::string computeOpenWaveSysRoot(const ToolChain &TC) {
  const Driver &D = TC.getDriver();

  if (!D.SysRoot.empty())
    return D.SysRoot;

  SmallString<256> P(D.Dir);

  llvm::sys::path::append(
      P,
      "..",
      "..",
      "..",
      "sysroot");

  llvm::sys::path::append(
      P,
      TC.getArchName());

  if (TC.getVFS().exists(P))
    return std::string(P);

  return {};
}

}

void tools::openwave::Linker::ConstructJob(
    Compilation &C,
    const JobAction &JA,
    const InputInfo &Output,
    const InputInfoList &Inputs,
    const ArgList &Args,
    const char *LinkingOutput) const {

  const ToolChain &TC = getToolChain();
  const Driver &D = TC.getDriver();

  ArgStringList CmdArgs;

  Args.ClaimAllArgs(options::OPT_g_Group);
  Args.ClaimAllArgs(options::OPT_emit_llvm);
  Args.ClaimAllArgs(options::OPT_w);
  Args.ClaimAllArgs(options::OPT_static_pie);
  Args.ClaimAllArgs(options::OPT_pie);
  Args.ClaimAllArgs(options::OPT_no_pie);

  const std::string SysRoot =
      computeOpenWaveSysRoot(TC);

  if (!SysRoot.empty()) {
    CmdArgs.push_back(
        Args.MakeArgString(
            "--sysroot=" + SysRoot));
  }

  const bool IsShared =
      Args.hasArg(options::OPT_shared);

  const bool IsStaticPIE =
      Args.hasArg(options::OPT_static_pie);

  const bool IsStatic =
      Args.hasArg(options::OPT_static) && !IsStaticPIE;

  const bool IsRelocatable =
      Args.hasArg(options::OPT_r);

  if (IsShared) {
    CmdArgs.push_back("-shared");
  } else if (IsStaticPIE) {
    CmdArgs.push_back("-static");
    CmdArgs.push_back("-pie");
    CmdArgs.push_back("--no-dynamic-linker");
    CmdArgs.push_back("-z");
    CmdArgs.push_back("text");
  } else if (IsStatic) {
    CmdArgs.push_back("-static");
  } else if (IsRelocatable) {
    CmdArgs.push_back("-r");
  } else {
    CmdArgs.push_back("-pie");
  }

  if (!IsRelocatable) {
    CmdArgs.push_back("--build-id");
    CmdArgs.push_back("--hash-style=gnu");
    CmdArgs.push_back("--eh-frame-hdr");

    CmdArgs.push_back("-z");
    CmdArgs.push_back("relro");

    CmdArgs.push_back("-z");
    CmdArgs.push_back("now");
  }

  if (!IsStatic &&
      !IsStaticPIE &&
      !IsShared &&
      !IsRelocatable) {
    CmdArgs.push_back("-dynamic-linker");
    CmdArgs.push_back(
        "/lib64/ld-linux-x86-64.so.2");
  }

  if (Args.hasArg(options::OPT_rdynamic))
    CmdArgs.push_back("-export-dynamic");

  if (Args.hasArg(options::OPT_s))
    CmdArgs.push_back("-s");

  CmdArgs.push_back("-o");
  CmdArgs.push_back(Output.getFilename());

  if (!Args.hasArg(options::OPT_nostdlib,
                   options::OPT_nostartfiles,
                   options::OPT_r)) {

    if (!IsShared) {
      const char *CRT1;

      if (IsStaticPIE)
        CRT1 = "rcrt1.o";
      else if (IsStatic)
        CRT1 = "crt1.o";
      else
        CRT1 = "Scrt1.o";

      CmdArgs.push_back(
          Args.MakeArgString(
              TC.GetFilePath(CRT1)));
    }

    CmdArgs.push_back(
        Args.MakeArgString(
            TC.GetFilePath("crti.o")));

    CmdArgs.push_back(
        TC.getCompilerRTArgString(
            Args,
            "crtbegin",
            ToolChain::FT_Object));
  }

  Args.addAllArgs(
      CmdArgs,
      {
          options::OPT_L,
          options::OPT_u,
      });

  TC.AddFilePathLibArgs(
      Args,
      CmdArgs);

  AddLinkerInputs(
      TC,
      Inputs,
      Args,
      CmdArgs,
      JA);

  if (!Args.hasArg(options::OPT_nostdlib,
                   options::OPT_nodefaultlibs,
                   options::OPT_r)) {

    if (D.CCCIsCXX() &&
        TC.ShouldLinkCXXStdlib(Args)) {

      TC.AddCXXStdlibLibArgs(
          Args,
          CmdArgs);

      CmdArgs.push_back("-lm");
    }

    AddRunTimeLibs(
        TC,
        D,
        CmdArgs,
        Args);

    if (!Args.hasArg(options::OPT_nolibc))
      CmdArgs.push_back("-lc");
  }

  if (!Args.hasArg(options::OPT_nostdlib,
                   options::OPT_nostartfiles,
                   options::OPT_r)) {

    CmdArgs.push_back(
        TC.getCompilerRTArgString(
            Args,
            "crtend",
            ToolChain::FT_Object));

    CmdArgs.push_back(
        Args.MakeArgString(
            TC.GetFilePath("crtn.o")));
  }

  const char *Exec =
      Args.MakeArgString(
          TC.GetLinkerPath());

  C.addCommand(
      std::make_unique<Command>(
          JA,
          *this,
          ResponseFileSupport::AtFileCurCP(),
          Exec,
          CmdArgs,
          Inputs,
          Output));
}

OpenWave::OpenWave(
    const Driver &D,
    const llvm::Triple &Triple,
    const ArgList &Args)
    : ToolChain(D, Triple, Args) {

  SelectedMultilibs.push_back(Multilib());
  getProgramPaths().push_back(D.Dir);

  const std::string SysRoot =
      computeOpenWaveSysRoot(*this);

  if (!SysRoot.empty()) {
    getFilePaths().push_back(
        SysRoot + "/usr/lib64");

    getFilePaths().push_back(
        SysRoot + "/lib64");

    getFilePaths().push_back(
        SysRoot + "/usr/lib");

    getFilePaths().push_back(
        SysRoot + "/lib");
  }
}

std::string OpenWave::computeSysRoot() const {
  return computeOpenWaveSysRoot(*this);
}

void OpenWave::AddClangSystemIncludeArgs(
    const ArgList &DriverArgs,
    ArgStringList &CC1Args) const {

  const Driver &D = getDriver();

  if (DriverArgs.hasArg(
          options::OPT_nostdinc))
    return;

  if (!DriverArgs.hasArg(
          options::OPT_nobuiltininc)) {

    SmallString<256> P(
        D.ResourceDir);

    llvm::sys::path::append(
        P,
        "include");

    addSystemInclude(
        DriverArgs,
        CC1Args,
        P);
  }

  if (DriverArgs.hasArg(
          options::OPT_nostdlibinc))
    return;

  const std::string SysRoot =
      computeSysRoot();

  if (!SysRoot.empty()) {
    SmallString<256> P(
        SysRoot);

    llvm::sys::path::append(
        P,
        "usr",
        "include");

    addExternCSystemInclude(
        DriverArgs,
        CC1Args,
        P);
  }
}

void OpenWave::AddClangCXXStdlibIncludeArgs(
    const ArgList &DriverArgs,
    ArgStringList &CC1Args) const {

  if (DriverArgs.hasArg(
          options::OPT_nostdinc,
          options::OPT_nostdlibinc,
          options::OPT_nostdincxx))
    return;

  const std::string SysRoot =
      computeSysRoot();

  if (SysRoot.empty())
    return;

  switch (GetCXXStdlibType(DriverArgs)) {

  case ToolChain::CST_Libcxx: {
    SmallString<256> P(
        SysRoot);

    llvm::sys::path::append(
        P,
        "usr",
        "include",
        "c++",
        "v1");

    addSystemInclude(
        DriverArgs,
        CC1Args,
        P);

    break;
  }

  case ToolChain::CST_Libstdcxx:
    llvm_unreachable(
        "libstdc++ is not supported by OpenWave");
  }
}

void OpenWave::AddCXXStdlibLibArgs(
    const ArgList &Args,
    ArgStringList &CmdArgs) const {

  switch (GetCXXStdlibType(Args)) {

  case ToolChain::CST_Libcxx:
    CmdArgs.push_back("-lc++");
    CmdArgs.push_back("-lc++abi");
    break;

  case ToolChain::CST_Libstdcxx:
    llvm_unreachable(
        "libstdc++ is not supported by OpenWave");
  }
}

Tool *OpenWave::buildLinker() const {
  return new tools::openwave::Linker(*this);
}