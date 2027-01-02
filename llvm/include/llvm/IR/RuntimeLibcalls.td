//===-- llvm/RuntimeLibcallList.td - Describe libcalls --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/IR/RuntimeLibcallsImpl.td"

//--------------------------------------------------------------------
// Utility classes
//--------------------------------------------------------------------

class DuplicateLibcallImplWithPrefix<RuntimeLibcallImpl Impl, string prefix>
    : RuntimeLibcallImpl<Impl.Provides, prefix#Impl.LibCallFuncName>;

def IsOSDarwin : LibcallPredicate<[{TT.isOSDarwin()}]>;
def IsOSOpenBSD : LibcallPredicate<[{TT.isOSOpenBSD()}]>;
def IsOSWindows : LibcallPredicate<[{TT.isOSWindows()}]>;
def IsOSLinux : LibcallPredicate<[{TT.isOSLinux()}]>;
def IsOSFreeBSD : LibcallPredicate<[{TT.isOSFreeBSD()}]>;
def IsOSNetBSD : LibcallPredicate<[{TT.isOSNetBSD()}]>;
def IsOSDragonFly : LibcallPredicate<[{TT.isOSDragonFly()}]>;
def IsOSSolaris : LibcallPredicate<[{TT.isOSSolaris()}]>;
def IsOSHaiku : LibcallPredicate<[{TT.isOSHaiku()}]>;
def IsOSMSVCRT : LibcallPredicate<[{TT.isOSMSVCRT()}]>;
def IsPS : LibcallPredicate<[{TT.isPS()}]>;
def IsMacOSX : LibcallPredicate<[{TT.isMacOSX()}]>;

defvar IsOSBSD = (any_of IsOSFreeBSD, IsOSNetBSD, IsOSOpenBSD, IsOSDragonFly);

def IsWindowsMSVCEnv : LibcallPredicate<[{TT.isWindowsMSVCEnvironment()}]>;
def IsWindowsItaniumEnv
  : LibcallPredicate<[{TT.isWindowsItaniumEnvironment()}]>;
def IsWindowsArm64EC : LibcallPredicate<[{TT.isWindowsArm64EC()}]>;
def IsWindowsCygwinEnv
  : LibcallPredicate<[{TT.isWindowsCygwinEnvironment()}]>;

defvar IsWindowsCRT = (all_of IsOSWindows, (not IsWindowsCygwinEnv));

def IsAndroid : LibcallPredicate<[{TT.isAndroid()}]>;
def IsMusl : LibcallPredicate<[{TT.isMusl()}]>;
def IsGNUEnv : LibcallPredicate<[{TT.isGNUEnvironment()}]>;
def IsGlibc
  : LibcallPredicate<[{TT.isOSLinux() && TT.isGNUEnvironment()}]>;
def IsOSFuchsia : LibcallPredicate<[{TT.isOSFuchsia()}]>;

def IsTargetAEABI : LibcallPredicate<[{TT.isTargetAEABI()}]>;
def IsTargetGNUAEABI : LibcallPredicate<[{TT.isTargetGNUAEABI()}]>;
def IsTargetMuslAEABI : LibcallPredicate<[{TT.isTargetMuslAEABI()}]>;

def IsOSBinFormatMachO : LibcallPredicate<[{TT.isOSBinFormatMachO()}]>;
def IsOSBinFormatELF : LibcallPredicate<[{TT.isOSBinFormatELF()}]>;

def IsAArch64 : LibcallPredicate<[{TT.isAArch64()}]>;
def IsIsiOS : LibcallPredicate<[{TT.isiOS()}]>;
def IsIOS : LibcallPredicate<[{TT.getOS() == Triple::IOS}]>;
def IsTvOS : LibcallPredicate<[{TT.isTvOS()}]>;
def IsWatchOS : LibcallPredicate<[{TT.isWatchOS()}]>;
def IsDriverKit : LibcallPredicate<[{TT.isDriverKit()}]>;
def IsXROS : LibcallPredicate<[{TT.isXROS()}]>;
def IsBridgeOS : LibcallPredicate<[{TT.getOS() == Triple::BridgeOS}]>;

class MacOSXVersionAtLeast<int major, int minor>
  : LibcallPredicate<[{!TT.isMacOSXVersionLT(}] # !cast<string>(major)
                     # [{, }] # !cast<string>(minor) # [{)}]>;
class OSVersionAtLeast<int major, int minor>
  : LibcallPredicate<[{!TT.isOSVersionLT(}] # !cast<string>(major)
                     # [{, }] # !cast<string>(minor) # [{)}]>;

def IsAAPCS_ABI : LibcallPredicate<[{isAAPCS_ABI(TT, ABIName)}]>;

// A numbered EABI (4/5) rather than GNU, i.e. not GNU/Musl AEABI.
def IsEABIVersion
  : LibcallPredicate<[{!TT.isTargetGNUAEABI() && !TT.isTargetMuslAEABI()}]>;

// The format of the C `long double` type, which selects the type of
// the `l`-suffixed libm/compiler-rt entries. At most one holds for a
// module. Targets where long double is another type are not
// implemented.
def IsLongDoubleX87 : LibcallPredicate<[{LongDoubleFormat == LongDoubleFormat::X87DoubleExtended}]>;
def IsLongDoubleF128 : LibcallPredicate<[{LongDoubleFormat == LongDoubleFormat::IEEEquad}]>;
def IsLongDoublePPCF128 : LibcallPredicate<[{LongDoubleFormat == LongDoubleFormat::PPCDoubleDouble}]>;

def IsAMDGPU : LibcallPredicate<[{TT.isAMDGPU()}]>;
def IsARM : LibcallPredicate<[{TT.isARM()}]>;
def IsThumb : LibcallPredicate<[{TT.isThumb()}]>;
def IsAVR : LibcallPredicate<[{TT.getArch() == Triple::avr}]>;
def IsDXIL : LibcallPredicate<[{TT.isDXIL()}]>;
def IsHexagon : LibcallPredicate<[{TT.getArch() == Triple::hexagon}]>;
def IsLanai : LibcallPredicate<[{TT.getArch() == Triple::lanai}]>;
def IsMSP430 : LibcallPredicate<[{TT.getArch() == Triple::msp430}]>;
def IsNVPTX : LibcallPredicate<[{TT.isNVPTX()}]>;

def IsPPC : LibcallPredicate<[{TT.isPPC()}]>;
def IsPPC32 : LibcallPredicate<[{TT.isPPC32()}]>;
def IsPPC64 : LibcallPredicate<[{TT.isPPC64()}]>;
def IsOSAIX : LibcallPredicate<[{TT.isOSAIX()}]>;

def IsRISCV : LibcallPredicate<[{TT.isRISCV()}]>;
def IsRISCV64 : LibcallPredicate<[{TT.isRISCV64()}]>;
def IsSPARC : LibcallPredicate<[{TT.isSPARC()}]>;
def IsSPARC32 : LibcallPredicate<[{TT.isSPARC32()}]>;
def IsSPARC64 : LibcallPredicate<[{TT.isSPARC64()}]>;
def IsSPIRV : LibcallPredicate<[{TT.isSPIRV()}]>;

def IsX86_32 : LibcallPredicate<[{TT.getArch() == Triple::x86}]>;
def IsX86_64 : LibcallPredicate<[{TT.getArch() == Triple::x86_64}]>;
def IsX86 : LibcallPredicate<[{TT.isX86()}]>;
def IsXCore : LibcallPredicate<[{TT.getArch() == Triple::xcore}]>;

def IsOSzOS : LibcallPredicate<[{TT.isOSzOS()}]>;
def IsSystemZ : LibcallPredicate<[{TT.isSystemZ()}]>;
def IsWasm : LibcallPredicate<[{TT.isWasm()}]>;
def IsOSEmscripten : LibcallPredicate<[{TT.isOSEmscripten()}]>;
def IsArch64Bit : LibcallPredicate<[{TT.isArch64Bit()}]>;

def IsOSCygMing : LibcallPredicate<[{TT.isOSCygMing()}]>;
def IsOSWindowsOrUEFI : LibcallPredicate<[{TT.isOSWindowsOrUEFI()}]>;

def IsMIPS : LibcallPredicate<[{TT.isMIPS()}]>;
def IsMIPS32 : LibcallPredicate<[{TT.isMIPS32()}]>;
def IsMipsR6 : LibcallPredicate<[{TT.getSubArch() == Triple::MipsSubArch_r6}]>;
def IsLoongArch : LibcallPredicate<[{TT.isLoongArch()}]>;
def IsLoongArch64 : LibcallPredicate<[{TT.isLoongArch64()}]>;
def IsVE : LibcallPredicate<[{TT.isVE()}]>;
def IsBPF : LibcallPredicate<[{TT.isBPF()}]>;
def IsArchCSKY : LibcallPredicate<[{TT.getArch() == Triple::csky}]>;
def IsArchArc : LibcallPredicate<[{TT.getArch() == Triple::arc}]>;
def IsArchM68k : LibcallPredicate<[{TT.getArch() == Triple::m68k}]>;
def IsArchXtensa : LibcallPredicate<[{TT.getArch() == Triple::xtensa}]>;

/// Libcall Predicates
def isOSDarwin : RuntimeLibcallAvailability<(all_of IsOSDarwin)>;
def isOSOpenBSD : RuntimeLibcallAvailability<(all_of IsOSOpenBSD)>;
def isNotOSOpenBSD : RuntimeLibcallAvailability<(not IsOSOpenBSD)>;

// The i128 helpers apply on 64-bit targets.
def isArch64Bit : RuntimeLibcallAvailability<(all_of IsArch64Bit)>;

// The x86_fp80 compiler-rt helpers apply on all x86, since x86_fp80 is a legal
// IR type there regardless of the C long double format.
def isX86 : RuntimeLibcallAvailability<(all_of IsX86)>;

def isAArch64 : RuntimeLibcallAvailability<(all_of IsAArch64)>;

def isLongDoubleF128 : RuntimeLibcallAvailability<(all_of IsLongDoubleF128)>;
def isLongDoublePPCF128 : RuntimeLibcallAvailability<(all_of IsLongDoublePPCF128)>;
def isLongDoubleWide : RuntimeLibcallAvailability<
  (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128)>;

// The l-suffixed sincos exists only when hasSinCos and the long double type
// matches the width.
def isLongDoubleF128AndHasSinCos : RuntimeLibcallAvailability<
  (all_of IsLongDoubleF128, (any_of IsGNUEnv, IsOSFuchsia, IsAndroid))>;
def isLongDoubleWideAndHasSinCos : RuntimeLibcallAvailability<
  (all_of (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128),
          (any_of IsGNUEnv, IsOSFuchsia, IsAndroid))>;

def isOSWindows : RuntimeLibcallAvailability<(all_of IsOSWindows)>;
def isNotOSWindows : RuntimeLibcallAvailability<(not IsOSWindows)>;
def isOSLinux : RuntimeLibcallAvailability<(all_of IsOSLinux)>;
def isNotOSLinux : RuntimeLibcallAvailability<(not IsOSLinux)>;
def isNotOSMSVCRT : RuntimeLibcallAvailability<(not IsOSMSVCRT)>;
def isPS : RuntimeLibcallAvailability<(all_of IsPS)>;
def isMacOSX : RuntimeLibcallAvailability<(all_of IsMacOSX)>;
def isNotOSWindowsOrIsCygwinMinGW
  : RuntimeLibcallAvailability<(any_of (not IsOSWindows), IsOSCygMing)>;

def isWindowsMSVCEnvironment
  : RuntimeLibcallAvailability<(all_of IsWindowsMSVCEnv)>;

def isNotOSLinuxAndNotOSOpenBSD
  : RuntimeLibcallAvailability<(all_of (not IsOSLinux), (not IsOSOpenBSD))>;

def isNotOSAIXAndNotOSOpenBSD
  : RuntimeLibcallAvailability<(all_of (not IsOSAIX), (not IsOSOpenBSD))>;

def isNotPS : RuntimeLibcallAvailability<(not IsPS)>;

// OpenBSD uses __guard_local. AIX uses __ssp_canary_word, MSVC/Windows
// Itanium uses __security_cookie
def hasStackChkFail : RuntimeLibcallAvailability<
  (all_of (not IsOSOpenBSD), (not IsWindowsMSVCEnv),
          (not IsWindowsItaniumEnv))>;

def isWindowsMSVCOrItaniumEnvironment
  : RuntimeLibcallAvailability<(any_of IsWindowsMSVCEnv, IsWindowsItaniumEnv)>;

def isAndroid : RuntimeLibcallAvailability<(all_of IsAndroid)>;

def isGNUEnvironment : RuntimeLibcallAvailability<(all_of IsGNUEnv)>;
def darwinHasSinCosStret : RuntimeLibcallAvailability<
  (all_of IsOSDarwin, (not IsX86_32),
          (any_of (all_of IsMacOSX, MacOSXVersionAtLeast<10, 9>, IsArch64Bit),
                  (all_of IsIsiOS, OSVersionAtLeast<7, 0>),
                  (all_of (not IsMacOSX), (not IsIsiOS))))>;

def darwinHasExp10 : RuntimeLibcallAvailability<
  (any_of (all_of IsMacOSX, MacOSXVersionAtLeast<10, 9>),
          (all_of IsIOS, OSVersionAtLeast<7, 0>),
          IsDriverKit, IsTvOS, IsWatchOS, IsXROS, IsBridgeOS)>;

// memset_pattern{4,8,16} is only available on iOS 3.0 and Mac OS X
// 10.5 and later. All versions of watchOS support it.
def darwinHasMemsetPattern : RuntimeLibcallAvailability<
  (any_of (all_of IsMacOSX, MacOSXVersionAtLeast<10, 5>),
          (all_of IsIsiOS, OSVersionAtLeast<3, 0>),
          IsWatchOS)>;

defvar HasExp10 = (none_of IsOSDarwin, IsOSBSD, IsAndroid, IsWindowsCRT);
def hasExp10 : RuntimeLibcallAvailability<HasExp10>;

def hasSinCos
  : RuntimeLibcallAvailability<(any_of IsGNUEnv, IsOSFuchsia, IsAndroid)>;

def hasSinCos_f32_f64
  : RuntimeLibcallAvailability<(any_of IsGNUEnv, IsOSFuchsia, IsAndroid, IsPS)>;

def IsExceptionModelNone
  : LibcallPredicate<[{ExceptionModel == ExceptionHandling::None}]>;
def IsExceptionModelSjLj
  : LibcallPredicate<[{ExceptionModel == ExceptionHandling::SjLj}]>;

def ExceptionModelIsNotNone
  : RuntimeLibcallAvailability<(not IsExceptionModelNone)>;

def ExceptionModelHasUnwindResume : RuntimeLibcallAvailability<
  (all_of (not IsExceptionModelNone), (not IsExceptionModelSjLj))>;

def ExceptionModelIsSjLj
  : RuntimeLibcallAvailability<(all_of IsExceptionModelSjLj)>;

def IsExceptionModelWinEH
  : LibcallPredicate<[{ExceptionModel == ExceptionHandling::WinEH}]>;
def IsExceptionModelWasm
  : LibcallPredicate<[{ExceptionModel == ExceptionHandling::Wasm}]>;

def ExceptionModelIsWinEH
  : RuntimeLibcallAvailability<(all_of IsExceptionModelWinEH)>;
def ExceptionModelIsWasm
  : RuntimeLibcallAvailability<(all_of IsExceptionModelWasm)>;

// Exception models using the Itanium-style _v0 personality routines.
def ExceptionModelHasItaniumPersonality : RuntimeLibcallAvailability<
  (all_of (not IsExceptionModelNone), (not IsExceptionModelSjLj),
          (not IsExceptionModelWinEH), (not IsExceptionModelWasm))>;

//--------------------------------------------------------------------
// Declare all kinds of used libcalls
//--------------------------------------------------------------------

class TypeSuffix<string S, FuncArgType Ty> {
  string Suffix = S;
  FuncArgType Type = Ty;
}

class ErrnoMathLibcall<FuncArgType RetType, list<FuncArgType> ArgTypes>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = CommonFnAttrs;
  let Memory = NoMemory;
  let MathErrno = true;
}

class PureLibcall<FuncArgType RetType, list<FuncArgType> ArgTypes>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = CommonFnAttrs;
  let Memory = NoMemory;
}

class NoUnwindLibcall<FuncArgType RetType, list<FuncArgType> ArgTypes = []>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = [NoUnwind];
}

// Integer
foreach IntTy = [TypeSuffix<"I16", Int16>, TypeSuffix<"I32", Int32>,
                 TypeSuffix<"I64", Int64>, TypeSuffix<"I128", Int128>] in {
  def SHL_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, Int]>;
  def SRL_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, Int]>;
  def SRA_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, Int]>;
}

foreach IntTy = [TypeSuffix<"I8", Int8>, TypeSuffix<"I16", Int16>,
                 TypeSuffix<"I32", Int32>, TypeSuffix<"I64", Int64>,
                 TypeSuffix<"I128", Int128>] in {
  def MUL_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, IntTy.Type]>;
  def SDIV_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, IntTy.Type]>;
  def SREM_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, IntTy.Type]>;
}

foreach IntTy = [TypeSuffix<"I8", UInt8>, TypeSuffix<"I16", UInt16>,
                 TypeSuffix<"I32", UInt32>, TypeSuffix<"I64", UInt64>,
                 TypeSuffix<"I128", UInt128>] in {
  def UDIV_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, IntTy.Type]>;
  def UREM_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type, IntTy.Type]>;
}

defvar OutPtrAttrs = [NoAlias, WriteOnly, NonNull, CapturesNone];
defvar ReadPtrAttrs = [ReadOnly, CapturesNone];

foreach IntTy = [TypeSuffix<"I32", Int32>, TypeSuffix<"I64", Int64>,
                 TypeSuffix<"I128", Int128>] in {
  def MULO_#IntTy.Suffix
      : RuntimeLibcall<IntTy.Type, [IntTy.Type, IntTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], [], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, NoneType, Int];
  }
}

foreach IntTy = [TypeSuffix<"I8", Int8>, TypeSuffix<"I16", Int16>,
                 TypeSuffix<"I32", Int32>, TypeSuffix<"I64", Int64>,
                 TypeSuffix<"I128", Int128>] in {
  def SDIVREM_#IntTy.Suffix
      : RuntimeLibcall<IntTy.Type, [IntTy.Type, IntTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], [], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, NoneType, IntTy.Type];
  }
}

foreach IntTy = [TypeSuffix<"I8", UInt8>, TypeSuffix<"I16", UInt16>,
                 TypeSuffix<"I32", UInt32>, TypeSuffix<"I64", UInt64>,
                 TypeSuffix<"I128", UInt128>] in {
  def UDIVREM_#IntTy.Suffix
      : RuntimeLibcall<IntTy.Type, [IntTy.Type, IntTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], [], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, NoneType, IntTy.Type];
  }
}

foreach IntTy = [Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64] in {
  def IntTy#Pair : StructFuncArgType<[IntTy, IntTy]> {
    let InReg = true;
  }
}

// Returns { quotient, remainder } instead of storing the remainder.
class DivRemPairImpl<RuntimeLibcall P, string Name = NAME>
    : RuntimeLibcallImpl<P, Name> {
  defvar IntTy = P.ReturnType;
  let ReturnType = !cast<FuncArgType>(!cast<string>(IntTy) # "Pair");
  let ArgumentTypes = [IntTy, IntTy];
  let Memory = NoMemory;
  let ParamAttrs = [];
  let ParamPointeeTypes = [];
}

foreach IntTy = [TypeSuffix<"I32", Int32>, TypeSuffix<"I64", Int64>] in {
  def NEG_#IntTy.Suffix : PureLibcall<IntTy.Type, [IntTy.Type]>;
}

foreach IntTy = [TypeSuffix<"I32", UInt32>, TypeSuffix<"I64", UInt64>,
                 TypeSuffix<"I128", UInt128>] in {
  def CTLZ_#IntTy.Suffix : PureLibcall<Int, [IntTy.Type]>;
  def CTTZ_#IntTy.Suffix : PureLibcall<Int, [IntTy.Type]>;
  def CTPOP_#IntTy.Suffix : PureLibcall<Int, [IntTy.Type]>;
}

def F32 : TypeSuffix<"F32", Flt>;
def F64 : TypeSuffix<"F64", Dbl>;
def F80 : TypeSuffix<"F80", X86FP80>;
def F128 : TypeSuffix<"F128", FP128>;
def PPCF128 : TypeSuffix<"PPCF128", PPCFP128>;

foreach FPTy = [F32, F64, F80, F128, PPCF128] in {
  def ADD_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FAST_ADD_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;

  def SUB_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FAST_SUB_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;

  def MUL_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FAST_MUL_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;

  def DIV_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FAST_DIV_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;

  def REM_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMA_#FPTy.Suffix
      : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type, FPTy.Type]>;
  def POWI_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, Int]>;

  def SQRT_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]> {
    let RetAttrs = [NoFPClassAttr<"fcNegInf | fcNegSubnormal | fcNegNormal">];
  }
  def FAST_SQRT_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;

  def CBRT_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG2_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG2_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG10_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG10_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP2_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP2_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP10_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXP10_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def SIN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def COS_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def TAN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def SINH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def COSH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def TANH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ASIN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ACOS_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ATAN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ATAN2_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def SINCOS_#FPTy.Suffix : RuntimeLibcall<Void, [FPTy.Type, Ptr, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let MathErrno = true;
    let ParamAttrs = [[], OutPtrAttrs, OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, FPTy.Type, FPTy.Type];
  }
  def REMQUO_#FPTy.Suffix
      : RuntimeLibcall<FPTy.Type, [FPTy.Type, FPTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let MathErrno = true;
    let ParamAttrs = [[], [], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, NoneType, Int];
  }
  def FDIM_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;

  let Emittable = false in {
  def ACOSH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def EXPM1_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOG1P_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def LOGB_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ASINH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ATANH_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ERF_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def ILOGB_#FPTy.Suffix : ErrnoMathLibcall<Int, [FPTy.Type]>;
  def HYPOT_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def NEXTAFTER_#FPTy.Suffix
      : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FABS_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  } // Emittable = false

  def CABS_#FPTy.Suffix : RuntimeLibcall<NoneType, []>;
}

def SINCOS_STRET_F32 : RuntimeLibcall<CFltPair, [Flt]>;
def SINCOS_STRET_F64 : RuntimeLibcall<CDblPair, [Dbl]>;

let Emittable = false in {
def SINCOSPI_STRET_F32 : RuntimeLibcall<CFltPair, [Flt]>;
def SINCOSPI_STRET_F64 : RuntimeLibcall<CDblPair, [Dbl]>;
def SINPI_F32 : ErrnoMathLibcall<Flt, [Flt]>;
def SINPI_F64 : ErrnoMathLibcall<Dbl, [Dbl]>;
def COSPI_F32 : ErrnoMathLibcall<Flt, [Flt]>;
def COSPI_F64 : ErrnoMathLibcall<Dbl, [Dbl]>;

// int __nvvm_reflect(const char *)
def NVVM_REFLECT : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoUnwind];
  let Memory = NoMemory;
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef]];
}
} // Emittable = false

foreach FPTy = [F32, F64, F80, F128, PPCF128] in {
  def POW_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def POW_FINITE_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def CEIL_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def TRUNC_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def RINT_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
  def NEARBYINT_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def ROUND_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def ROUNDEVEN_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def FLOOR_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type]>;
  def COPYSIGN_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMIN_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMAX_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMINIMUM_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMAXIMUM_#FPTy.Suffix : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMINIMUM_NUM_#FPTy.Suffix
      : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def FMAXIMUM_NUM_#FPTy.Suffix
      : PureLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def LROUND_#FPTy.Suffix : ErrnoMathLibcall<Long, [FPTy.Type]>;
  def LLROUND_#FPTy.Suffix : ErrnoMathLibcall<LLong, [FPTy.Type]>;
  def LRINT_#FPTy.Suffix : ErrnoMathLibcall<Long, [FPTy.Type]>;
  def LLRINT_#FPTy.Suffix : ErrnoMathLibcall<LLong, [FPTy.Type]>;
  def LDEXP_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, Int]>;
  def FREXP_#FPTy.Suffix : RuntimeLibcall<FPTy.Type, [FPTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, Int];
  }
  def SINCOSPI_#FPTy.Suffix : RuntimeLibcall<Void, [FPTy.Type, Ptr, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let MathErrno = true;
    let ParamAttrs = [[], OutPtrAttrs, OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, FPTy.Type, FPTy.Type];
  }
  def MODF_#FPTy.Suffix : RuntimeLibcall<FPTy.Type, [FPTy.Type, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], OutPtrAttrs];
    let ParamPointeeTypes = [NoneType, FPTy.Type];
  }
  def NAN_#FPTy.Suffix : RuntimeLibcall<FPTy.Type, [Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemReadOnly;
    let RetAttrs = [NoFPClassAttr<"~fcQNan">];
    let ParamAttrs = [ReadPtrAttrs];
  }
  def NEXTTOWARD_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, LDbl]>;
  def REMAINDER_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, FPTy.Type]>;
  def SCALBLN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, Long]>;
  def SCALBN_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type, Int]>;
  def TGAMMA_#FPTy.Suffix : ErrnoMathLibcall<FPTy.Type, [FPTy.Type]>;
}

// Floating-point libcall families. Each generates the backend selector
// RTLIB::get<base>(EVT) and, for families with an intrinsic, the IR-level
// getLibcallForIntrinsic() mapping. See RuntimeLibcallFamily.
defvar Vec4F32_2F64 = ["V4F32", "V2F64", "NXV4F32", "NXV2F64"];

class StrictFP<string base> {
  list<string> ret = [base, "experimental_constrained_"#base];
}

def : RuntimeLibcallFamily<"POWI", StrictFP<"powi">.ret>;
def : RuntimeLibcallFamily<"POW", StrictFP<"pow">.ret, Vec4F32_2F64>;
def : RuntimeLibcallFamily<"CBRT", [], Vec4F32_2F64>;
def : RuntimeLibcallFamily<"LDEXP", StrictFP<"ldexp">.ret>;
def : RuntimeLibcallFamily<"FREXP", ["frexp"]>;
def : RuntimeLibcallFamily<"SIN", StrictFP<"sin">.ret>;
def : RuntimeLibcallFamily<"COS", StrictFP<"cos">.ret>;
def : RuntimeLibcallFamily<"SINCOS", ["sincos"],
    ["V4F32", "V8F32", "V16F32", "V2F64", "V4F64", "V8F64", "NXV4F32",
     "NXV2F64"]>;
def : RuntimeLibcallFamily<"SINCOSPI", ["sincospi"], Vec4F32_2F64>;
def : RuntimeLibcallFamily<"SINCOS_STRET">;
def : RuntimeLibcallFamily<"MODF", ["modf"], Vec4F32_2F64>;
def : RuntimeLibcallFamily<"REM", [], Vec4F32_2F64>;
def : RuntimeLibcallFamily<"LROUND", StrictFP<"lround">.ret>;
def : RuntimeLibcallFamily<"LLROUND", StrictFP<"llround">.ret>;
def : RuntimeLibcallFamily<"LRINT", StrictFP<"lrint">.ret>;
def : RuntimeLibcallFamily<"LLRINT", StrictFP<"llrint">.ret>;

def : RuntimeLibcallFamily<"SQRT", StrictFP<"sqrt">.ret>;
def : RuntimeLibcallFamily<"FMA", StrictFP<"fma">.ret>;
def : RuntimeLibcallFamily<"TAN", StrictFP<"tan">.ret>;
def : RuntimeLibcallFamily<"ASIN", StrictFP<"asin">.ret>;
def : RuntimeLibcallFamily<"ACOS", StrictFP<"acos">.ret>;
def : RuntimeLibcallFamily<"ATAN", StrictFP<"atan">.ret>;
def : RuntimeLibcallFamily<"ATAN2", StrictFP<"atan2">.ret>;
def : RuntimeLibcallFamily<"SINH", StrictFP<"sinh">.ret>;
def : RuntimeLibcallFamily<"COSH", StrictFP<"cosh">.ret>;
def : RuntimeLibcallFamily<"TANH", StrictFP<"tanh">.ret>;
def : RuntimeLibcallFamily<"LOG", StrictFP<"log">.ret>;
def : RuntimeLibcallFamily<"LOG2", StrictFP<"log2">.ret>;
def : RuntimeLibcallFamily<"LOG10", StrictFP<"log10">.ret>;
def : RuntimeLibcallFamily<"EXP", StrictFP<"exp">.ret>;
def : RuntimeLibcallFamily<"EXP2", StrictFP<"exp2">.ret>;
def : RuntimeLibcallFamily<"EXP10", ["exp10"]>;
def : RuntimeLibcallFamily<"TRUNC", StrictFP<"trunc">.ret>;
def : RuntimeLibcallFamily<"FLOOR", StrictFP<"floor">.ret>;
def : RuntimeLibcallFamily<"CEIL", StrictFP<"ceil">.ret>;
def : RuntimeLibcallFamily<"RINT", StrictFP<"rint">.ret>;
def : RuntimeLibcallFamily<"NEARBYINT", StrictFP<"nearbyint">.ret>;
def : RuntimeLibcallFamily<"ROUND", StrictFP<"round">.ret>;
def : RuntimeLibcallFamily<"ROUNDEVEN", StrictFP<"roundeven">.ret>;
def : RuntimeLibcallFamily<"FMIN", StrictFP<"minnum">.ret>;
def : RuntimeLibcallFamily<"FMAX", StrictFP<"maxnum">.ret>;
def : RuntimeLibcallFamily<"FMINIMUM", StrictFP<"minimum">.ret>;
def : RuntimeLibcallFamily<"FMAXIMUM", StrictFP<"maximum">.ret>;
def : RuntimeLibcallFamily<"FMINIMUM_NUM", ["minimumnum"]>;
def : RuntimeLibcallFamily<"FMAXIMUM_NUM", ["maximumnum"]>;
def : RuntimeLibcallFamily<"COPYSIGN", ["copysign"]>;

defvar F32VectorSuffixes = ["V2F32", "V4F32", "V8F32", "V16F32", "NXV4F32"];
defvar F64VectorSuffixes = ["V2F64", "V4F64", "V8F64", "NXV2F64"];

foreach S = !listconcat(F32VectorSuffixes, F64VectorSuffixes) in {
  defvar VT = !cast<VectorFuncArgType>(S);
  defvar IntVT = VT.IntType;
  def S#Pair : StructFuncArgType<[VT, VT]>;
  defvar VTPair = !cast<FuncArgType>(S#"Pair");
  defm ACOS : VectorMathLibcall<S, VT, [VT]>;
  defm ACOSH : VectorMathLibcall<S, VT, [VT]>;
  defm ASIN : VectorMathLibcall<S, VT, [VT]>;
  defm ASINH : VectorMathLibcall<S, VT, [VT]>;
  defm ATAN : VectorMathLibcall<S, VT, [VT]>;
  defm ATAN2 : VectorMathLibcall<S, VT, [VT, VT]>;
  defm ATANH : VectorMathLibcall<S, VT, [VT]>;
  defm CBRT : VectorMathLibcall<S, VT, [VT]>;
  defm CEIL : VectorMathLibcall<S, VT, [VT]>;
  defm COPYSIGN : VectorMathLibcall<S, VT, [VT, VT]>;
  defm COS : VectorMathLibcall<S, VT, [VT]>;
  defm COSH : VectorMathLibcall<S, VT, [VT]>;
  defm COSPI : VectorMathLibcall<S, VT, [VT]>;
  defm ERFC : VectorMathLibcall<S, VT, [VT]>;
  defm ERFCINV : VectorMathLibcall<S, VT, [VT]>;
  defm ERF : VectorMathLibcall<S, VT, [VT]>;
  defm ERFINV : VectorMathLibcall<S, VT, [VT]>;
  defm EXP : VectorMathLibcall<S, VT, [VT]>;
  defm EXP_FINITE : VectorMathLibcall<S, VT, [VT]>;
  defm EXP10 : VectorMathLibcall<S, VT, [VT]>;
  defm EXP2 : VectorMathLibcall<S, VT, [VT]>;
  defm EXPM1 : VectorMathLibcall<S, VT, [VT]>;
  defm FABS : VectorMathLibcall<S, VT, [VT]>;
  defm FDIM : VectorMathLibcall<S, VT, [VT, VT]>;
  defm FLOOR : VectorMathLibcall<S, VT, [VT]>;
  defm FMA : VectorMathLibcall<S, VT, [VT, VT, VT]>;
  defm FMAX : VectorMathLibcall<S, VT, [VT, VT]>;
  defm FMIN : VectorMathLibcall<S, VT, [VT, VT]>;
  defm REM : VectorMathLibcall<S, VT, [VT, VT]>; // "fmod"
  defm HYPOT : VectorMathLibcall<S, VT, [VT, VT]>;
  defm ILOGB : VectorMathLibcall<S, IntVT, [VT]>;
  defm LDEXP : VectorMathLibcall<S, VT, [VT, IntVT]>;
  defm LGAMMA : VectorMathLibcall<S, VT, [VT]>;
  defm LOG : VectorMathLibcall<S, VT, [VT]>;
  defm LOG_FINITE : VectorMathLibcall<S, VT, [VT]>;
  defm LOG10 : VectorMathLibcall<S, VT, [VT]>;
  defm LOG1P : VectorMathLibcall<S, VT, [VT]>;
  defm LOG2 : VectorMathLibcall<S, VT, [VT]>;
  defm LOGB : VectorMathLibcall<S, VT, [VT]>;
  defm MODF : VectorMathLibcall<S, VT, [VT, Ptr], ArgMemWriteOnly,
                                 [[], OutPtrAttrs], [NoneType, VT]>;
  defm MODF_STRET : VectorMathLibcall<S, VTPair, [VT]>;
  defm NEXTAFTER : VectorMathLibcall<S, VT, [VT, VT]>;
  defm POW : VectorMathLibcall<S, VT, [VT, VT]>;
  defm POW_FINITE : VectorMathLibcall<S, VT, [VT, VT]>;
  defm REMAINDER : VectorMathLibcall<S, VT, [VT, VT]>;
  defm SINCOS : VectorMathLibcall<S, Void, [VT, Ptr, Ptr], ArgMemWriteOnly,
                                   [[], OutPtrAttrs, OutPtrAttrs],
                                   [NoneType, VT, VT]>;
  defm SINCOS_STRET : VectorMathLibcall<S, VTPair, [VT]>;
  defm SINCOSPI : VectorMathLibcall<S, Void, [VT, Ptr, Ptr], ArgMemWriteOnly,
                                     [[], OutPtrAttrs, OutPtrAttrs],
                                     [NoneType, VT, VT]>;
  defm SINCOSPI_STRET : VectorMathLibcall<S, VTPair, [VT]>;
  defm SIN : VectorMathLibcall<S, VT, [VT]>;
  defm SINH : VectorMathLibcall<S, VT, [VT]>;
  defm SINPI : VectorMathLibcall<S, VT, [VT]>;
  defm SQRT : VectorMathLibcall<S, VT, [VT]>;
  defm TAN : VectorMathLibcall<S, VT, [VT]>;
  defm TANH : VectorMathLibcall<S, VT, [VT]>;
  defm TANPI : VectorMathLibcall<S, VT, [VT]>;
  defm TGAMMA : VectorMathLibcall<S, VT, [VT]>;
  defm CDFNORM : VectorMathLibcall<S, VT, [VT]>;
  defm CDFNORMINV : VectorMathLibcall<S, VT, [VT]>;
  defm ROUND : VectorMathLibcall<S, VT, [VT]>;
}

class FEnvLibcall<Attr PtrAccess> : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = InaccessibleOrArgMem;
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, PtrAccess]];
}

def FEGETENV : FEnvLibcall<WriteOnly>;
def FESETENV : FEnvLibcall<ReadOnly>;

def FEGETMODE : FEnvLibcall<WriteOnly>;
def FESETMODE : FEnvLibcall<ReadOnly>;

def FPEXT_BF16_F32 : PureLibcall<Flt, [BFloat]>;
def FPEXT_F32_PPCF128 : PureLibcall<PPCFP128, [Flt]>;
def FPEXT_F64_PPCF128 : PureLibcall<PPCFP128, [Dbl]>;
def FPEXT_F80_F128 : PureLibcall<FP128, [X86FP80]>;
def FPEXT_F64_F128 : PureLibcall<FP128, [Dbl]>;
def FPEXT_F32_F128 : PureLibcall<FP128, [Flt]>;
def FPEXT_F16_F128 : PureLibcall<FP128, [Half]>;
def FPEXT_F16_F80 : PureLibcall<X86FP80, [Half]>;
def FPEXT_F32_F64 : PureLibcall<Dbl, [Flt]>;
def FPEXT_F16_F64 : PureLibcall<Dbl, [Half]>;
def FPEXT_F16_F32 : PureLibcall<Flt, [Half]>;
def FPROUND_F32_F16 : PureLibcall<Half, [Flt]>;
def FPROUND_F64_F16 : PureLibcall<Half, [Dbl]>;
def FPROUND_F80_F16 : PureLibcall<Half, [X86FP80]>;
def FPROUND_F128_F16 : PureLibcall<Half, [FP128]>;
def FPROUND_PPCF128_F16 : PureLibcall<Half, [PPCFP128]>;
def FPROUND_F32_BF16 : PureLibcall<BFloat, [Flt]>;
def FPROUND_F64_BF16 : PureLibcall<BFloat, [Dbl]>;
def FPROUND_F80_BF16 : PureLibcall<BFloat, [X86FP80]>;
def FPROUND_F128_BF16 : PureLibcall<BFloat, [FP128]>;
def FPROUND_F64_F32 : PureLibcall<Flt, [Dbl]>;
def FPROUND_F80_F32 : PureLibcall<Flt, [X86FP80]>;
def FPROUND_F128_F32 : PureLibcall<Flt, [FP128]>;
def FPROUND_PPCF128_F32 : PureLibcall<Flt, [PPCFP128]>;
def FPROUND_F80_F64 : PureLibcall<Dbl, [X86FP80]>;
def FPROUND_F128_F64 : PureLibcall<Dbl, [FP128]>;
def FPROUND_PPCF128_F64 : PureLibcall<Dbl, [PPCFP128]>;
def FPROUND_F128_F80 : PureLibcall<X86FP80, [FP128]>;
def FPTOSINT_F16_I32 : PureLibcall<Int32, [Half]>;
def FPTOSINT_F16_I64 : PureLibcall<Int64, [Half]>;
def FPTOSINT_F16_I128 : PureLibcall<Int128, [Half]>;
def FPTOSINT_F32_I32 : PureLibcall<Int32, [Flt]>;
def FPTOSINT_F32_I64 : PureLibcall<Int64, [Flt]>;
def FPTOSINT_F32_I128 : PureLibcall<Int128, [Flt]>;
def FPTOSINT_F64_I32 : PureLibcall<Int32, [Dbl]>;
def FPTOSINT_F64_I64 : PureLibcall<Int64, [Dbl]>;
def FPTOSINT_F64_I128 : PureLibcall<Int128, [Dbl]>;
def FPTOSINT_F80_I32 : PureLibcall<Int32, [X86FP80]>;
def FPTOSINT_F80_I64 : PureLibcall<Int64, [X86FP80]>;
def FPTOSINT_F80_I128 : PureLibcall<Int128, [X86FP80]>;
def FPTOSINT_F128_I32 : PureLibcall<Int32, [FP128]>;
def FPTOSINT_F128_I64 : PureLibcall<Int64, [FP128]>;
def FPTOSINT_F128_I128 : PureLibcall<Int128, [FP128]>;
def FPTOSINT_PPCF128_I32 : PureLibcall<Int32, [PPCFP128]>;
def FPTOSINT_PPCF128_I64 : PureLibcall<Int64, [PPCFP128]>;
def FPTOSINT_PPCF128_I128 : PureLibcall<Int128, [PPCFP128]>;
def FPTOUINT_F16_I32 : PureLibcall<UInt32, [Half]>;
def FPTOUINT_F16_I64 : PureLibcall<UInt64, [Half]>;
def FPTOUINT_F16_I128 : PureLibcall<UInt128, [Half]>;
def FPTOUINT_F32_I32 : PureLibcall<UInt32, [Flt]>;
def FPTOUINT_F32_I64 : PureLibcall<UInt64, [Flt]>;
def FPTOUINT_F32_I128 : PureLibcall<UInt128, [Flt]>;
def FPTOUINT_F64_I32 : PureLibcall<UInt32, [Dbl]>;
def FPTOUINT_F64_I64 : PureLibcall<UInt64, [Dbl]>;
def FPTOUINT_F64_I128 : PureLibcall<UInt128, [Dbl]>;
def FPTOUINT_F80_I32 : PureLibcall<UInt32, [X86FP80]>;
def FPTOUINT_F80_I64 : PureLibcall<UInt64, [X86FP80]>;
def FPTOUINT_F80_I128 : PureLibcall<UInt128, [X86FP80]>;
def FPTOUINT_F128_I32 : PureLibcall<UInt32, [FP128]>;
def FPTOUINT_F128_I64 : PureLibcall<UInt64, [FP128]>;
def FPTOUINT_F128_I128 : PureLibcall<UInt128, [FP128]>;
def FPTOUINT_PPCF128_I32 : PureLibcall<UInt32, [PPCFP128]>;
def FPTOUINT_PPCF128_I64 : PureLibcall<UInt64, [PPCFP128]>;
def FPTOUINT_PPCF128_I128 : PureLibcall<UInt128, [PPCFP128]>;
def SINTTOFP_I32_F16 : PureLibcall<Half, [Int32]>;
def SINTTOFP_I32_F32 : PureLibcall<Flt, [Int32]>;
def SINTTOFP_I32_F64 : PureLibcall<Dbl, [Int32]>;
def SINTTOFP_I32_F80 : PureLibcall<X86FP80, [Int32]>;
def SINTTOFP_I32_F128 : PureLibcall<FP128, [Int32]>;
def SINTTOFP_I32_PPCF128 : PureLibcall<PPCFP128, [Int32]>;
def SINTTOFP_I64_BF16 : PureLibcall<BFloat, [Int64]>;
def SINTTOFP_I64_F16 : PureLibcall<Half, [Int64]>;
def SINTTOFP_I64_F32 : PureLibcall<Flt, [Int64]>;
def SINTTOFP_I64_F64 : PureLibcall<Dbl, [Int64]>;
def SINTTOFP_I64_F80 : PureLibcall<X86FP80, [Int64]>;
def SINTTOFP_I64_F128 : PureLibcall<FP128, [Int64]>;
def SINTTOFP_I64_PPCF128 : PureLibcall<PPCFP128, [Int64]>;
def SINTTOFP_I128_F16 : PureLibcall<Half, [Int128]>;
def SINTTOFP_I128_F32 : PureLibcall<Flt, [Int128]>;
def SINTTOFP_I128_F64 : PureLibcall<Dbl, [Int128]>;
def SINTTOFP_I128_F80 : PureLibcall<X86FP80, [Int128]>;
def SINTTOFP_I128_F128 : PureLibcall<FP128, [Int128]>;
def SINTTOFP_I128_PPCF128 : PureLibcall<PPCFP128, [Int128]>;
def UINTTOFP_I32_F16 : PureLibcall<Half, [UInt32]>;
def UINTTOFP_I32_F32 : PureLibcall<Flt, [UInt32]>;
def UINTTOFP_I32_F64 : PureLibcall<Dbl, [UInt32]>;
def UINTTOFP_I32_F80 : PureLibcall<X86FP80, [UInt32]>;
def UINTTOFP_I32_F128 : PureLibcall<FP128, [UInt32]>;
def UINTTOFP_I32_PPCF128 : PureLibcall<PPCFP128, [UInt32]>;
def UINTTOFP_I64_BF16 : PureLibcall<BFloat, [UInt64]>;
def UINTTOFP_I64_F16 : PureLibcall<Half, [UInt64]>;
def UINTTOFP_I64_F32 : PureLibcall<Flt, [UInt64]>;
def UINTTOFP_I64_F64 : PureLibcall<Dbl, [UInt64]>;
def UINTTOFP_I64_F80 : PureLibcall<X86FP80, [UInt64]>;
def UINTTOFP_I64_F128 : PureLibcall<FP128, [UInt64]>;
def UINTTOFP_I64_PPCF128 : PureLibcall<PPCFP128, [UInt64]>;
def UINTTOFP_I128_F16 : PureLibcall<Half, [UInt128]>;
def UINTTOFP_I128_F32 : PureLibcall<Flt, [UInt128]>;
def UINTTOFP_I128_F64 : PureLibcall<Dbl, [UInt128]>;
def UINTTOFP_I128_F80 : PureLibcall<X86FP80, [UInt128]>;
def UINTTOFP_I128_F128 : PureLibcall<FP128, [UInt128]>;
def UINTTOFP_I128_PPCF128 : PureLibcall<PPCFP128, [UInt128]>;
def CONVERT_F128_PPCF128 : PureLibcall<PPCFP128, [FP128]>;
def CONVERT_PPCF128_F128 : PureLibcall<FP128, [PPCFP128]>;

// Comparisons.
//
// The O*_F* and UO_F* libcalls return a simple 0/1 boolean value.
//
// The FCMP3_PRED_*_F* libcalls return a three-way (-1/0/1) result, one symbol
// per predicate. FCMP3_F* is a generic three-way compare for ABIs with one
// symbol serving every predicate (e.g. MSP430's __mspabi_cmpd).
foreach FPTy = [F32, F64, F128, PPCF128] in {
  defvar Ty = FPTy.Type;
  defvar CmpTy = !if(!eq(FPTy, PPCF128), Int, CmpResult);

  def OEQ_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def UNE_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def OGE_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def OLT_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def OLE_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def OGT_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
  def UO_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;

  def FCMP3_PRED_OEQ_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;
  def FCMP3_PRED_UNE_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;
  def FCMP3_PRED_OGE_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;
  def FCMP3_PRED_OLT_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;
  def FCMP3_PRED_OLE_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;
  def FCMP3_PRED_OGT_#FPTy.Suffix : PureLibcall<CmpTy, [Ty, Ty]>;

  def FCMP3_#FPTy.Suffix : PureLibcall<Int, [Ty, Ty]>;
}

// Memory

defvar ChkFnAttrs = [NoCallback, NoFree, NoSync, NoUnwind];

class MemCmpLibcall : RuntimeLibcall<Int, [Ptr, Ptr, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [ReadPtrAttrs, ReadPtrAttrs];
}

def MEMCMP : MemCmpLibcall;
def MEMCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned, WriteOnly],
                    [NoAlias, ReadOnly]];
}

def MEMCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = ChkFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, WriteOnly], [NoAlias, ReadOnly, CapturesNone]];
}

def MEMMOVE : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[Returned, WriteOnly], [ReadOnly]];
}

def MEMMOVE_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = ChkFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[WriteOnly], ReadPtrAttrs];
}

def MEMSET : RuntimeLibcall<Ptr, [Ptr, Int, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [[Returned, WriteOnly]];
}

def MEMSET_CHK : RuntimeLibcall<Ptr, [Ptr, Int, SizeT, SizeT]> {
  let FnAttrs = ChkFnAttrs;
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [[WriteOnly]];
}

class PtrAlignAttrs<int alignment> {
  list<Attr> ret = !if(!gt(alignment, 0), [AlignAttr<alignment>], []<Attr>);
}

class VoidMemCpyLibcall<int alignment = 0>
    : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
  defvar Align = PtrAlignAttrs<alignment>.ret;
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [!listconcat([NoAlias, WriteOnly], Align),
                    !listconcat([NoAlias, ReadOnly], Align)];
}

class VoidMemMoveLibcall<int alignment = 0>
    : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
  defvar Align = PtrAlignAttrs<alignment>.ret;
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [!listconcat([WriteOnly], Align),
                    !listconcat([ReadOnly], Align)];
}

class VoidMemSetLibcall<list<FuncArgType> ArgTypes, int alignment = 0>
    : RuntimeLibcall<Void, ArgTypes> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [!listconcat([WriteOnly], PtrAlignAttrs<alignment>.ret)];
}

def UninitAllocKind
    : AllocKindAttr<"AllocFnKind::Alloc | AllocFnKind::Uninitialized">;
def AlignedUninitAllocKind
    : AllocKindAttr<"AllocFnKind::Alloc | AllocFnKind::Uninitialized | "
                    "AllocFnKind::Aligned">;

class MallocLibcall<string family> : RuntimeLibcall<Ptr, [SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 UninitAllocKind,
                 AllocSizeAttr<0>, AllocFamilyAttr<family>];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef]];
}

class CallocLibcall<string family> : RuntimeLibcall<Ptr, [SizeT, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 AllocKindAttr<"AllocFnKind::Alloc | AllocFnKind::Zeroed">,
                 AllocSizeAttr<0, "1">, AllocFamilyAttr<family>];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef], [NoUndef]];
}

class FreeLibcall<string family> : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoUnwind, WillReturn, AllocKindAttr<"AllocFnKind::Free">,
                 AllocFamilyAttr<family>];
  let Memory = InaccessibleOrArgMem;
  let ParamAttrs = [[AllocatedPointer, NoUndef, CapturesNone]];
}

class ReallocLibcall<string family, list<FuncArgType> SizeTypes,
                     AllocSizeAttr allocSize>
    : RuntimeLibcall<Ptr, !listconcat([Ptr], SizeTypes)> {
  let FnAttrs = [NoUnwind, WillReturn, AllocKindAttr<"AllocFnKind::Realloc">,
                 allocSize, AllocFamilyAttr<family>];
  let Memory = InaccessibleOrArgMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = !listconcat([[AllocatedPointer, CapturesNone]],
                               !listsplat([NoUndef], !size(SizeTypes)));
}

def MALLOC : MallocLibcall<"malloc">;
def CALLOC : CallocLibcall<"malloc">;
def FREE : FreeLibcall<"malloc">;

def BZERO : RuntimeLibcall<Void, [Ptr, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [[WriteOnly, CapturesNone]];
}

def STRLEN : RuntimeLibcall<SizeT, [Ptr]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [ReadPtrAttrs];
}

// Element-wise unordered-atomic memory of different sizes
foreach MemSize = [1, 2, 4, 8, 16] in {
  def MEMCPY_ELEMENT_UNORDERED_ATOMIC_#MemSize
      : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemOnly;
    let ParamAttrs = [[NoAlias, WriteOnly], [NoAlias, ReadOnly]];
  }
  def MEMMOVE_ELEMENT_UNORDERED_ATOMIC_#MemSize
      : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemOnly;
    let ParamAttrs = [[WriteOnly], [ReadOnly]];
  }
  def MEMSET_ELEMENT_UNORDERED_ATOMIC_#MemSize
      : RuntimeLibcall<Void, [Ptr, Int, SizeT]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[WriteOnly]];
  }
}

// Exception handling
def UNWIND_RESUME : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoReturn];
}

def UNWIND_RAISE_EXCEPTION : RuntimeLibcall<Int, [Ptr]>;
def UNWIND_REGISTER : NoUnwindLibcall<Void, [Ptr]>;
def UNWIND_UNREGISTER : NoUnwindLibcall<Void, [Ptr]>;
def UNWIND_GET_WASM_LPAD_CONTEXT : RuntimeLibcall<Ptr, []> {
  let FnAttrs = [NoUnwind];
}
def CXA_END_CLEANUP : RuntimeLibcall<Void, []> {
  let FnAttrs = [NoReturn];
}

// Exception personalities
def EH_PERSONALITY_GNU_Ada : RuntimeLibcall;
def EH_PERSONALITY_GNU_CXX : RuntimeLibcall;
def EH_PERSONALITY_GNU_CXX_SjLj : RuntimeLibcall;
def EH_PERSONALITY_GNU_C : RuntimeLibcall;
def EH_PERSONALITY_GNU_C_SjLj : RuntimeLibcall;
def EH_PERSONALITY_GNU_ObjC : RuntimeLibcall;
def EH_PERSONALITY_MSVC_X86SEH : RuntimeLibcall;
def EH_PERSONALITY_MSVC_TableSEH : RuntimeLibcall;
def EH_PERSONALITY_MSVC_CXX : RuntimeLibcall;
def EH_PERSONALITY_CoreCLR : RuntimeLibcall;
def EH_PERSONALITY_Rust : RuntimeLibcall;
def EH_PERSONALITY_Wasm_CXX : RuntimeLibcall;
def EH_PERSONALITY_XL_CXX : RuntimeLibcall;
def EH_PERSONALITY_ZOS_CXX : RuntimeLibcall;

// Note: there are two sets of atomics libcalls; see
// <https://llvm.org/docs/Atomics.html> for more info on the
// difference between them.

class AtomicLibcall<FuncArgType RetType, list<FuncArgType> ArgTypes,
                    list<list<Attr>> paramAttrs>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = paramAttrs;
}

// Atomic '__sync_*' libcalls.
defset list<RuntimeLibcall> LibCalls__sync = {
  def SYNC_SYNCHRONIZE : AtomicLibcall<Void, [], []>;

  foreach IntTy = [TypeSuffix<"1", UInt8>, TypeSuffix<"2", UInt16>,
                  TypeSuffix<"4", UInt32>, TypeSuffix<"8", UInt64>,
                  TypeSuffix<"16", UInt128>] in {
    def SYNC_VAL_COMPARE_AND_SWAP_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, IntTy.Type],
                        [[CapturesNone]]>;
    def SYNC_LOCK_TEST_AND_SET_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_ADD_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_SUB_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_AND_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_OR_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_XOR_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_NAND_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_MAX_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_UMAX_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_MIN_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
    def SYNC_FETCH_AND_UMIN_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type], [[CapturesNone]]>;
  }
}

defset list<RuntimeLibcall> LibCalls__atomic = {
  // Atomic `__atomic_*' libcalls.
  def ATOMIC_EXCHANGE
      : AtomicLibcall<Void, [SizeT, Ptr, Ptr, Ptr, Int],
                      [[], [CapturesNone], ReadPtrAttrs,
                       [WriteOnly, CapturesNone]]>;
  def ATOMIC_COMPARE_EXCHANGE
      : AtomicLibcall<Bool, [SizeT, Ptr, Ptr, Ptr, Int, Int],
                      [[], [CapturesNone], [CapturesNone], ReadPtrAttrs]>;
  foreach IntTy = [TypeSuffix<"1", UInt8>, TypeSuffix<"2", UInt16>,
                  TypeSuffix<"4", UInt32>, TypeSuffix<"8", UInt64>,
                  TypeSuffix<"16", UInt128>] in {
    def ATOMIC_EXCHANGE_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_COMPARE_EXCHANGE_#IntTy.Suffix
        : AtomicLibcall<Bool, [Ptr, Ptr, IntTy.Type, Int, Int],
                        [[CapturesNone], [CapturesNone]]>;
  }

  def ATOMIC_LOAD
      : AtomicLibcall<Void, [SizeT, Ptr, Ptr, Int],
                      [[], [CapturesNone], [WriteOnly, CapturesNone]]>;
  def ATOMIC_STORE
      : AtomicLibcall<Void, [SizeT, Ptr, Ptr, Int],
                      [[], [CapturesNone], ReadPtrAttrs]>;
  foreach IntTy = [TypeSuffix<"1", UInt8>, TypeSuffix<"2", UInt16>,
                  TypeSuffix<"4", UInt32>, TypeSuffix<"8", UInt64>,
                  TypeSuffix<"16", UInt128>] in {
    def ATOMIC_LOAD_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, Int], [[CapturesNone]]>;
    def ATOMIC_STORE_#IntTy.Suffix
        : AtomicLibcall<Void, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
  }

  foreach IntTy = [TypeSuffix<"1", UInt8>, TypeSuffix<"2", UInt16>,
                  TypeSuffix<"4", UInt32>, TypeSuffix<"8", UInt64>,
                  TypeSuffix<"16", UInt128>] in {
    def ATOMIC_FETCH_ADD_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_FETCH_SUB_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_FETCH_AND_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_FETCH_OR_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_FETCH_XOR_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
    def ATOMIC_FETCH_NAND_#IntTy.Suffix
        : AtomicLibcall<IntTy.Type, [Ptr, IntTy.Type, Int], [[CapturesNone]]>;
  }
}

multiclass AtomicOrderSizeLibcall<FuncArgType RetType,
                                  list<FuncArgType> ArgTypes> {
  defvar PtrAttrs = !listconcat(
      !listsplat([]<Attr>, !sub(!size(ArgTypes), 1)), [[CapturesNone]]);
  def _RELAX : AtomicLibcall<RetType, ArgTypes, PtrAttrs>;
  def _ACQ : AtomicLibcall<RetType, ArgTypes, PtrAttrs>;
  def _REL : AtomicLibcall<RetType, ArgTypes, PtrAttrs>;
  def _ACQ_REL : AtomicLibcall<RetType, ArgTypes, PtrAttrs>;
}

multiclass AtomicOrderSizeLibcallImpl<string ProvidesBase> {
  def _relax : RuntimeLibcallImpl<!cast<RuntimeLibcall>(ProvidesBase#"_RELAX")>;
  def _acq : RuntimeLibcallImpl<!cast<RuntimeLibcall>(ProvidesBase#"_ACQ")>;
  def _rel : RuntimeLibcallImpl<!cast<RuntimeLibcall>(ProvidesBase#"_REL")>;
  def _acq_rel : RuntimeLibcallImpl<!cast<RuntimeLibcall>(ProvidesBase#"_ACQ_REL")>;
}

// Out-of-line atomics libcalls
defset list<RuntimeLibcall> LibCalls__OutOfLineAtomic = {
  foreach IntTy = [TypeSuffix<"1", UInt8>, TypeSuffix<"2", UInt16>,
                  TypeSuffix<"4", UInt32>, TypeSuffix<"8", UInt64>,
                  TypeSuffix<"16", UInt128>] in {
    defm OUTLINE_ATOMIC_CAS#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, IntTy.Type, Ptr]>;
    defm OUTLINE_ATOMIC_SWP#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, Ptr]>;
    defm OUTLINE_ATOMIC_LDADD#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, Ptr]>;
    defm OUTLINE_ATOMIC_LDSET#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, Ptr]>;
    defm OUTLINE_ATOMIC_LDCLR#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, Ptr]>;
    defm OUTLINE_ATOMIC_LDEOR#IntTy.Suffix
        : AtomicOrderSizeLibcall<IntTy.Type, [IntTy.Type, Ptr]>;
  }
}

// Stack Protector Fail
def STACKPROTECTOR_CHECK_FAIL : RuntimeLibcall<Void, []> {
  let FnAttrs = [NoReturn, NoUnwind, NoFree];
}
def STACK_SMASH_HANDLER : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoReturn, NoUnwind, NoFree];
}

// Safe stack
def SAFESTACK_POINTER_ADDRESS : NoUnwindLibcall<Ptr>;

// Really a global variable, not a function
def SAFESTACK_UNSAFE_STACK_PTR
    : RuntimeLibcallVariable<AllocaPtr, /*threadLocal=*/true>;

def STACK_PROBE : RuntimeLibcall<Void, []>;
def SECURITY_CHECK_COOKIE : NoUnwindLibcall<Void, [Ptr]>;

// Deoptimization
def DEOPTIMIZE : RuntimeLibcall<Void, [Ellip]>;

// Return address
def RETURN_ADDRESS : NoUnwindLibcall<Ptr, [Int]>;

// GPU profiling
def PROFILE_INSTRUMENT_GPU : NoUnwindLibcall<Void, [Ptr, Ptr, UInt64]>;
def PROFILE_SAMPLING_GPU : NoUnwindLibcall<Int, [UInt32]>;

// Clear cache
class CacheFlushLibcall<FuncArgType RetType, list<FuncArgType> ArgTypes>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def CLEAR_CACHE : CacheFlushLibcall<Void, [Ptr, Ptr]>;
def RISCV_FLUSH_ICACHE : CacheFlushLibcall<Int, [Ptr, Ptr, ULong]>;

// Mips16 calls
def ComplexF32 : StructFuncArgType<[Flt, Flt]>;
def ComplexF64 : StructFuncArgType<[Dbl, Dbl]>;

def MIPS16_RET_DC : NoUnwindLibcall<Void, [ComplexF64]>;
def MIPS16_RET_DF : NoUnwindLibcall<Void, [Dbl]>;
def MIPS16_RET_SC : NoUnwindLibcall<Void, [ComplexF32]>;
def MIPS16_RET_SF : NoUnwindLibcall<Void, [Flt]>;

// Produce libcall impls for all float types. If provided, `rtbasename` should
// contain a `<typesuffix>` that will be replaced with the `f`/`l`/`fX` suffix.
// If not provided, it is appended to the def name.
multiclass LibmLibcallImpls<string libcall_basename = !toupper(NAME),
                            string rtbasename = !strconcat(NAME, "<typesuffix>")> {
  def NAME#"f"
      : RuntimeLibcallImpl<!cast<RuntimeLibcall>(libcall_basename#"_F32"),
                           !subst("<typesuffix>", "f", rtbasename)>;
  def NAME#""
      : RuntimeLibcallImpl<!cast<RuntimeLibcall>(libcall_basename#"_F64"),
                           !subst("<typesuffix>", "", rtbasename)>;
  def NAME#"l"
      : LongDoubleLibcallImpl<libcall_basename,
                              !subst("<typesuffix>", "l", rtbasename)>;
}

// AArch64 calls
defvar SMCompatible = StringFnAttr<"aarch64_pstate_sm_compatible">;
defvar SCFnAttrs = !listconcat([]<Attr>, CommonFnAttrs, [SMCompatible]);

def SC_MEMCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = SCFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned, WriteOnly], [NoAlias, ReadOnly]];
}

def SC_MEMMOVE : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = SCFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [[Returned, WriteOnly], [ReadOnly]];
}

def SC_MEMSET : RuntimeLibcall<Ptr, [Ptr, Int, SizeT]> {
  let FnAttrs = SCFnAttrs;
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [[Returned, WriteOnly]];
}

def SC_MEMCHR : RuntimeLibcall<Ptr, [Ptr, Int, SizeT]> {
  let FnAttrs = SCFnAttrs;
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[ReadOnly]];
}

// AArch64 SME ABI calls
class SMEABILibcall<FuncArgType RetType, list<FuncArgType> ArgTypes = []>
    : RuntimeLibcall<RetType, ArgTypes> {
  let FnAttrs = [NoUnwind, SMCompatible];
}

def SMEState : StructFuncArgType<[UInt64, UInt64]>;
def SMEABI_SME_STATE : SMEABILibcall<SMEState>;
def SMEABI_TPIDR2_SAVE : SMEABILibcall<Void>;
def SMEABI_ZA_DISABLE : SMEABILibcall<Void>;
def SMEABI_TPIDR2_RESTORE : SMEABILibcall<Void, [Ptr]>;
def SMEABI_GET_CURRENT_VG : SMEABILibcall<UInt64>;
def SMEABI_SME_STATE_SIZE : SMEABILibcall<UInt64>;
def SMEABI_SME_SAVE : SMEABILibcall<Void, [Ptr]>;
def SMEABI_SME_RESTORE : SMEABILibcall<Void, [Ptr]>;

// ARM EABI calls
// The AEABI memory functions (RTABI section 5.3.4) return void, and
// __aeabi_memset takes (dest, n, c).
def AEABI_MEMCPY : VoidMemCpyLibcall;
def AEABI_MEMMOVE : VoidMemMoveLibcall;
def AEABI_MEMSET : VoidMemSetLibcall<[Ptr, SizeT, Int]>;
def AEABI_MEMCPY4 : VoidMemCpyLibcall<4>;
def AEABI_MEMCPY8 : VoidMemCpyLibcall<8>;
def AEABI_MEMMOVE4 : VoidMemMoveLibcall<4>;
def AEABI_MEMMOVE8 : VoidMemMoveLibcall<8>;
def AEABI_MEMSET4 : VoidMemSetLibcall<[Ptr, SizeT, Int], 4>;
def AEABI_MEMSET8 : VoidMemSetLibcall<[Ptr, SizeT, Int], 8>;
def AEABI_MEMCLR : VoidMemSetLibcall<[Ptr, SizeT]>;
def AEABI_MEMCLR4 : VoidMemSetLibcall<[Ptr, SizeT], 4>;
def AEABI_MEMCLR8 : VoidMemSetLibcall<[Ptr, SizeT], 8>;

foreach Ty = [Int, LLong] in {
  defvar Suffix = !if(!eq(Ty, Int), "4", "8");
  def AEABI_UREAD#Suffix : RuntimeLibcall<Ty, [Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemReadOnly;
    let ParamAttrs = [ReadPtrAttrs];
  }
  def AEABI_UWRITE#Suffix : RuntimeLibcall<Ty, [Ty, Ptr]> {
    let FnAttrs = CommonFnAttrs;
    let Memory = ArgMemWriteOnly;
    let ParamAttrs = [[], [WriteOnly, CapturesNone]];
  }
}

// Hexagon calls
def HEXAGON_MEMCPY_LIKELY_ALIGNED_MIN32BYTES_MULT8BYTES : VoidMemCpyLibcall;
def HEXAGON_VOLATILE_MEMCPY : RuntimeLibcall<Void, [Ptr, Ptr, UInt]>;

// XCore calls
def MEMCPY_ALIGN_4 : VoidMemCpyLibcall<4>;

// Objective-C calls
class ObjCReturnedLibcall : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoUnwind];
  let ParamAttrs = [[Returned]];
}

def OBJC_AUTORELEASE : ObjCReturnedLibcall;
def OBJC_AUTORELEASEPOOLPOP : NoUnwindLibcall<Void, [Ptr]>;
def OBJC_AUTORELEASEPOOLPUSH : NoUnwindLibcall<Ptr>;
def OBJC_AUTORELEASERETURNVALUE : ObjCReturnedLibcall;
def OBJC_COPYWEAK : NoUnwindLibcall<Void, [Ptr, Ptr]>;
def OBJC_DESTROYWEAK : NoUnwindLibcall<Void, [Ptr]>;
def OBJC_INITWEAK : NoUnwindLibcall<Ptr, [Ptr, Ptr]>;
def OBJC_LOADWEAK : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_LOADWEAKRETAINED : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_MOVEWEAK : NoUnwindLibcall<Void, [Ptr, Ptr]>;
def OBJC_RELEASE : NoUnwindLibcall<Void, [Ptr]>;
def OBJC_RETAIN : ObjCReturnedLibcall;
def OBJC_RETAINAUTORELEASE : ObjCReturnedLibcall;
def OBJC_RETAINAUTORELEASERETURNVALUE : ObjCReturnedLibcall;
def OBJC_RETAINAUTORELEASEDRETURNVALUE : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_CLAIMAUTORELEASEDRETURNVALUE : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_RETAINBLOCK : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_STORESTRONG : NoUnwindLibcall<Void, [Ptr, Ptr]>;
def OBJC_STOREWEAK : NoUnwindLibcall<Ptr, [Ptr, Ptr]>;
def OBJC_UNSAFECLAIMAUTORELEASEDRETURNVALUE : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_RETAINEDOBJECT : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_UNRETAINEDOBJECT : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_UNRETAINEDPOINTER : NoUnwindLibcall<Ptr, [Ptr]>;
def OBJC_RETAIN_AUTORELEASE : ObjCReturnedLibcall;
def OBJC_SYNC_ENTER : NoUnwindLibcall<Int, [Ptr]>;
def OBJC_SYNC_EXIT : NoUnwindLibcall<Int, [Ptr]>;

class PrintfLibcall : RuntimeLibcall<Int, [Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

class SPrintfLibcall : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoAlias, NoUndef, WriteOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

class FPrintfLibcall : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef, ReadOnly]];
}

class OperatorNewLibcall<list<FuncArgType> ArgTypes>
    : RuntimeLibcall<Ptr, ArgTypes> {
  defvar NoThrow = !not(!empty(!filter(Ty, ArgTypes, !eq(Ty, Ptr))));
  let FnAttrs = !listconcat(!if(NoThrow, [NoUnwind], []<Attr>),
                            [AllocSizeAttr<0>]);
  let RetAttrs = !if(NoThrow, [NoUndef], [NonNull, NoUndef]);
  let ParamAttrs = !foreach(Ty, ArgTypes,
                            !if(!eq(Ty, Ptr), [NonNull, NoUndef], [NoUndef]));
}

class OperatorDeleteLibcall<list<FuncArgType> ArgTypes>
    : RuntimeLibcall<Void, ArgTypes> {
  let FnAttrs = [NoUnwind];
  let ParamAttrs = !listconcat(
      [[NoUndef]], !foreach(I, !range(1, !size(ArgTypes)),
                            !if(!eq(ArgTypes[I], Ptr), [NonNull, NoUndef],
                                [NoUndef])));
}

def ABORT : RuntimeLibcall<Void, []> {
  let FnAttrs = [Cold, NoFree, NoReturn, NoUnwind];
}

def ABS : PureLibcall<Int, [Int]>;
let Emittable = false in {
def ACCESS : RuntimeLibcall<Int, [Ptr, Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def ALIGNED_ALLOC : RuntimeLibcall<Ptr, [SizeT, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 AlignedUninitAllocKind,
                 AllocSizeAttr<1>, AllocFamilyAttr<"malloc">];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[AllocAlign, NoUndef], [NoUndef]];
}
} // Emittable = false

def ATEXIT : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree];
}

let Emittable = false in {
def ATOF : RuntimeLibcall<Dbl, [Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone]];
}

def ATOI : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone]];
}

def ATOL : RuntimeLibcall<Long, [Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone]];
}

def ATOLL : RuntimeLibcall<LLong, [Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone]];
}
} // Emittable = false

def BCMP : MemCmpLibcall;
def BCOPY : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
  let FnAttrs = CommonFnAttrs;
  let Memory = ArgMemOnly;
  let ParamAttrs = [ReadPtrAttrs, [WriteOnly, CapturesNone]];
}

let Emittable = false in {
def CHMOD : RuntimeLibcall<Int, [Ptr, IntX]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def CHOWN : RuntimeLibcall<Int, [Ptr, IntX, IntX]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef], [NoUndef]];
}

def CLEARERR : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def CLOSEDIR : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def CTERMID : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}
} // Emittable = false

def CXA_ATEXIT : NoUnwindLibcall<Int, [Ptr, Ptr, Ptr]>;
def CXA_GUARD_ABORT : NoUnwindLibcall<Void, [Ptr]>;
def CXA_GUARD_ACQUIRE : NoUnwindLibcall<Int, [Ptr]>;
def CXA_GUARD_RELEASE : NoUnwindLibcall<Void, [Ptr]>;
def CXA_THROW : RuntimeLibcall<Void, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [Cold, NoReturn];
}

let Emittable = false in {
def DUNDER_ISOC99_SCANF : RuntimeLibcall<Int, [Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def DUNDER_ISOC99_SSCANF : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def DUNDER_STRDUP : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn, AllocFamilyAttr<"malloc">,
                 AllocKindAttr<"AllocFnKind::Alloc">];
  let Memory = InaccessibleOrArgMemOrErrnoWrite;
  let RetAttrs = [NoAlias];
  let ParamAttrs = [[CapturesNone, ReadOnly]];
}

def DUNDER_STRNDUP : RuntimeLibcall<Ptr, [Ptr, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn, AllocFamilyAttr<"malloc">,
                 AllocKindAttr<"AllocFnKind::Alloc">];
  let Memory = InaccessibleOrArgMemOrErrnoWrite;
  let RetAttrs = [NoAlias];
  let ParamAttrs = [[CapturesNone, ReadOnly], [NoUndef]];
}

def DUNDER_STRTOK_R : RuntimeLibcall<Ptr, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind];
  let ParamAttrs = [[], [CapturesNone, ReadOnly]];
}

def EXECL : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree];
}

def EXECLE : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree];
}

def EXECLP : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree];
}

def EXECV : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def EXECVE : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def EXECVP : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def EXECV_P : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def EXECVPE : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def EXIT : RuntimeLibcall<Void, [Int]> {
  let FnAttrs = [NoReturn];
}

def FCLOSE : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FDOPEN : RuntimeLibcall<Ptr, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef, ReadOnly]];
}

def FEOF : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FERROR : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let Memory = ReadOnlyMemory;
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FFLUSH : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}
} // Emittable = false

def FFS : PureLibcall<Int, [Int]>;
let Emittable = false in {
def FFSL : PureLibcall<Int, [Long]>;
def FFSLL : PureLibcall<Int, [LLong]>;
def FGETC : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FGETC_UNLOCKED : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FGETPOS : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef]];
}

def FGETS : RuntimeLibcall<Ptr, [Ptr, Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef, WriteOnly], [NoUndef], [CapturesNone, NoUndef]];
}

def FGETS_UNLOCKED : RuntimeLibcall<Ptr, [Ptr, Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef, WriteOnly], [NoUndef], [CapturesNone, NoUndef]];
}

def FILENO : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}
} // Emittable = false

def FIPRINTF : FPrintfLibcall;
let Emittable = false in {
def FLOCKFILE : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FLS : PureLibcall<Int, [Int]>;
def FLSL : PureLibcall<Int, [Long]>;
def FLSLL : PureLibcall<Int, [LLong]>;
def FOPEN : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def FOPEN64 : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def FORK : RuntimeLibcall<Int, []> {
  let FnAttrs = [NoFree];
}
} // Emittable = false

def FPRINTF : FPrintfLibcall;

def FPUTC : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

let Emittable = false in
def FPUTC_UNLOCKED : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def FPUTS : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

let Emittable = false in {
def FPUTS_UNLOCKED : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def FREAD : RuntimeLibcall<SizeT, [Ptr, SizeT, SizeT, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, WriteOnly], [NoUndef], [NoUndef],
                    [CapturesNone, NoUndef]];
}

def FREAD_UNLOCKED : RuntimeLibcall<SizeT, [Ptr, SizeT, SizeT, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, WriteOnly], [NoUndef], [NoUndef],
                    [CapturesNone, NoUndef]];
}
} // Emittable = false

def FSCANF : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef, ReadOnly]];
}

let Emittable = false in {
def FSEEK : RuntimeLibcall<Int, [Ptr, Long, Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef], [NoUndef]];
}

def FSEEKO : RuntimeLibcall<Int, [Ptr, IntX, Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef], [NoUndef]];
}

def FSEEKO64 : RuntimeLibcall<Int, [Ptr, Int64, Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef], [NoUndef]];
}

def FSETPOS : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef]];
}

def FSTAT : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def FSTAT64 : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def FSTATVFS : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def FSTATVFS64 : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def FTELL : RuntimeLibcall<Long, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FTELLO : RuntimeLibcall<IntPlus, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FTELLO64 : RuntimeLibcall<Int64, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FTRYLOCKFILE : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def FUNLOCKFILE : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}
} // Emittable = false

def FWRITE : RuntimeLibcall<SizeT, [Ptr, SizeT, SizeT, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef], [NoUndef],
                    [CapturesNone, NoUndef]];
}

let Emittable = false in {
def FWRITE_UNLOCKED : RuntimeLibcall<SizeT, [Ptr, SizeT, SizeT, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef], [NoUndef],
                    [CapturesNone, NoUndef]];
}

def GETC : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def GETCHAR : RuntimeLibcall<Int, []> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
}
} // Emittable = false

def GETCHAR_UNLOCKED : RuntimeLibcall<Int, []> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
}

def GETC_UNLOCKED : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef, CapturesNone]];
}

let Emittable = false in {
def GETENV : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let Memory = ReadOnlyMemory;
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def GETITIMER : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def GETLOGIN_R : RuntimeLibcall<Int, [Ptr, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef]];
}

def GETPWNAM : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def GETS : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef]];
}

def GETTIMEOFDAY : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef]];
}

def HTONL : PureLibcall<UInt32, [UInt32]>;
def HTONS : PureLibcall<UInt16, [UInt16]>;
} // Emittable = false
def IPRINTF : PrintfLibcall;
let Emittable = false in {
def ISASCII : RuntimeLibcall<Int, [Int]> {
  let FnAttrs = CommonFnAttrs;
}

def ISDIGIT : RuntimeLibcall<Int, [Int]> {
  let FnAttrs = CommonFnAttrs;
}
} // Emittable = false

def LABS : PureLibcall<Long, [Same]>;
let Emittable = false in
def LCHOWN : RuntimeLibcall<Int, [Ptr, IntX, IntX]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef], [NoUndef]];
}

def LLABS : PureLibcall<LLong, [LLong]>;
let Emittable = false in {
def LSTAT : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def LSTAT64 : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def MEMALIGN : RuntimeLibcall<Ptr, [SizeT, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 AlignedUninitAllocKind,
                 AllocSizeAttr<1>, AllocFamilyAttr<"malloc">];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[AllocAlign]];
}
} // Emittable = false

def MEMCCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, Int, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, WriteOnly], [CapturesNone, NoAlias, ReadOnly]];
}

def MEMCCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, Int, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def MEMCHR : RuntimeLibcall<Ptr, [Ptr, Int, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
}

def MEMPCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, WriteOnly], [CapturesNone, NoAlias, ReadOnly]];
}

def MEMPCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def MEMRCHR : RuntimeLibcall<Ptr, [Ptr, Int, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
}

foreach Size = [4, 8, 16] in {
  def MEMSET_PATTERN#Size : RuntimeLibcall<Void, [Ptr, Ptr, SizeT]> {
    let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
    let Memory = ArgMemOnly;
    let ParamAttrs = [[CapturesNone, WriteOnly], [CapturesNone, ReadOnly]];
  }
}

let Emittable = false in {
def MKDIR : RuntimeLibcall<Int, [Ptr, IntX]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def MKTIME : RuntimeLibcall<IntPlus, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}
} // Emittable = false

def MSVC_DELETE_ARRAY_PTR32 : OperatorDeleteLibcall<[Ptr]>;
def MSVC_DELETE_ARRAY_PTR32_INT : OperatorDeleteLibcall<[Ptr, UInt]>;
def MSVC_DELETE_ARRAY_PTR32_NOTHROW : OperatorDeleteLibcall<[Ptr, Ptr]>;
def MSVC_DELETE_ARRAY_PTR64 : OperatorDeleteLibcall<[Ptr]>;
def MSVC_DELETE_ARRAY_PTR64_LONGLONG : OperatorDeleteLibcall<[Ptr, ULLong]>;
def MSVC_DELETE_ARRAY_PTR64_NOTHROW : OperatorDeleteLibcall<[Ptr, Ptr]>;
def MSVC_DELETE_PTR32 : OperatorDeleteLibcall<[Ptr]>;
def MSVC_DELETE_PTR32_INT : OperatorDeleteLibcall<[Ptr, UInt]>;
def MSVC_DELETE_PTR32_NOTHROW : OperatorDeleteLibcall<[Ptr, Ptr]>;
def MSVC_DELETE_PTR64 : OperatorDeleteLibcall<[Ptr]>;
def MSVC_DELETE_PTR64_LONGLONG : OperatorDeleteLibcall<[Ptr, ULLong]>;
def MSVC_DELETE_PTR64_NOTHROW : OperatorDeleteLibcall<[Ptr, Ptr]>;
def MSVC_NEW_ARRAY_INT : OperatorNewLibcall<[UInt]>;
def MSVC_NEW_ARRAY_INT_NOTHROW : OperatorNewLibcall<[UInt, Ptr]>;
def MSVC_NEW_ARRAY_LONGLONG : OperatorNewLibcall<[ULLong]>;
def MSVC_NEW_ARRAY_LONGLONG_NOTHROW : OperatorNewLibcall<[ULLong, Ptr]>;
def MSVC_NEW_INT : OperatorNewLibcall<[UInt]>;
def MSVC_NEW_INT_NOTHROW : OperatorNewLibcall<[UInt, Ptr]>;
def MSVC_NEW_LONGLONG : OperatorNewLibcall<[ULLong]>;
def MSVC_NEW_LONGLONG_NOTHROW : OperatorNewLibcall<[ULLong, Ptr]>;
let Emittable = false in {
def NTOHL : PureLibcall<UInt32, [UInt32]>;
def NTOHS : PureLibcall<UInt16, [UInt16]>;
def OPEN : RuntimeLibcall<Int, [Ptr, Int, Ellip]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def OPEN64 : RuntimeLibcall<Int, [Ptr, Int, Ellip]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def OPENDIR : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def PCLOSE : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def PERROR : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def POPEN : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def POSIX_MEMALIGN : RuntimeLibcall<Int, [Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn];
  let Memory = InaccessibleOrArgMem;
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, WriteOnly], [NoUndef], [NoUndef]];
}

def PREAD : RuntimeLibcall<SSizeT, [Int, Ptr, SizeT, IntPlus]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef], [NoUndef], [NoUndef]];
}
} // Emittable = false

def PRINTF : PrintfLibcall;

let Emittable = false in
def PUTC : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def PUTCHAR : RuntimeLibcall<Int, [Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef]];
}

def PUTCHAR_UNLOCKED : RuntimeLibcall<Int, [Int]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef]];
}

def PUTC_UNLOCKED : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [NoUndef, CapturesNone]];
}

def PUTS : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

let Emittable = false in {
def PVALLOC : RuntimeLibcall<Ptr, [SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 UninitAllocKind,
                 AllocFamilyAttr<"malloc">];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef]];
}

def PWRITE : RuntimeLibcall<SSizeT, [Int, Ptr, SizeT, IntPlus]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef, ReadOnly], [NoUndef],
                    [NoUndef]];
}

def QSORT : RuntimeLibcall<Void, [Ptr, SizeT, SizeT, Ptr]> {
  let FnAttrs = [NoFree];
  let ParamAttrs = [[NoUndef], [NoUndef], [NoUndef], [CapturesNone, NoUndef]];
}

def READ : RuntimeLibcall<SSizeT, [Int, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef], [NoUndef]];
}

def READLINK : RuntimeLibcall<SSizeT, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef],
                    [NoUndef]];
}
} // Emittable = false

def REALLOC : ReallocLibcall<"malloc", [SizeT], AllocSizeAttr<1>>;
let Emittable = false in {
def REALLOCARRAY
    : ReallocLibcall<"malloc", [SizeT, SizeT], AllocSizeAttr<1, "2">>;
def REALLOCF : ReallocLibcall<"malloc", [SizeT], AllocSizeAttr<1>>;
def REALPATH : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def REMOVE : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def RENAME : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def REWIND : RuntimeLibcall<Void, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def RMDIR : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}
} // Emittable = false

def SCANF : RuntimeLibcall<Int, [Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

let Emittable = false in {
def SETBUF : RuntimeLibcall<Void, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef]];
}

def SETITIMER : RuntimeLibcall<Int, [Int, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef]];
}

def SETVBUF : RuntimeLibcall<Int, [Ptr, Ptr, Int, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef], [NoUndef], [NoUndef]];
}
} // Emittable = false

def SIPRINTF : SPrintfLibcall;
def SizedPtr : StructFuncArgType<[Ptr, SizeT]>;

class SizeReturningNewLibcall<list<FuncArgType> ArgTypes>
    : RuntimeLibcall<SizedPtr, ArgTypes> {
  let RetAttrs = [NoUndef];
  let ParamAttrs = !listsplat([NoUndef], !size(ArgTypes));
}

def SIZE_RETURNING_NEW : SizeReturningNewLibcall<[SizeT]>;
def SIZE_RETURNING_NEW_ALIGNED : SizeReturningNewLibcall<[SizeT, AlignValT]>;
def SIZE_RETURNING_NEW_ALIGNED_HOT_COLD
    : SizeReturningNewLibcall<[SizeT, AlignValT, UInt8]>;
def SIZE_RETURNING_NEW_HOT_COLD : SizeReturningNewLibcall<[SizeT, UInt8]>;
def SMALL_FPRINTF : FPrintfLibcall;
def SMALL_PRINTF : PrintfLibcall;
def SMALL_SPRINTF : SPrintfLibcall;
def SNPRINTF : RuntimeLibcall<Int, [Ptr, SizeT, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoAlias, NoUndef, WriteOnly], [NoUndef],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def SNPRINTF_CHK : RuntimeLibcall<Int, [Ptr, SizeT, Int, SizeT, Ptr, Ellip]> {
  let FnAttrs = [NoFree];
}

def SPRINTF : SPrintfLibcall;

def SPRINTF_CHK : RuntimeLibcall<Int, [Ptr, Int, SizeT, Ptr, Ellip]> {
  let FnAttrs = [NoFree];
}

def SSCANF : RuntimeLibcall<Int, [Ptr, Ptr, Ellip]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

let Emittable = false in {
def STAT : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def STAT64 : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def STATVFS : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}

def STATVFS64 : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [CapturesNone, NoUndef]];
}
} // Emittable = false

def STPCPY : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, WriteOnly], [CapturesNone, NoAlias, ReadOnly]];
}

def STPCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STPNCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, WriteOnly], [CapturesNone, NoAlias, ReadOnly]];
}

def STPNCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRCASECMP : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRCAT : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned], [CapturesNone, NoAlias, ReadOnly]];
}

def STRCAT_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRCHR : RuntimeLibcall<Ptr, [Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
}

def STRCMP : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

let Emittable = false in
def STRCOLL : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRCPY : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned, WriteOnly],
                    [CapturesNone, NoAlias, ReadOnly]];
}

def STRCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRCSPN : RuntimeLibcall<SizeT, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRDUP : RuntimeLibcall<Ptr, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn, AllocFamilyAttr<"malloc">,
                 AllocKindAttr<"AllocFnKind::Alloc">];
  let Memory = InaccessibleOrArgMemOrErrnoWrite;
  let RetAttrs = [NoAlias];
  let ParamAttrs = [[CapturesNone, ReadOnly]];
}

def STRLCAT : RuntimeLibcall<SizeT, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRLCAT_CHK : RuntimeLibcall<SizeT, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRLCPY : RuntimeLibcall<SizeT, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRLCPY_CHK : RuntimeLibcall<SizeT, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

let Emittable = false in
def STRLEN_CHK : RuntimeLibcall<SizeT, [Ptr, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRNCASECMP : RuntimeLibcall<Int, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let Memory = ReadOnlyMemory;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRNCAT : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned], [CapturesNone, NoAlias, ReadOnly]];
}

def STRNCAT_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRNCMP : RuntimeLibcall<Int, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRNCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemOnly;
  let ParamAttrs = [[NoAlias, Returned, WriteOnly],
                    [CapturesNone, NoAlias, ReadOnly]];
}

def STRNCPY_CHK : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT, SizeT]> {
  let FnAttrs = [NoFree];
}

def STRNDUP : RuntimeLibcall<Ptr, [Ptr, SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn, AllocFamilyAttr<"malloc">,
                 AllocKindAttr<"AllocFnKind::Alloc">];
  let Memory = InaccessibleOrArgMemOrErrnoWrite;
  let RetAttrs = [NoAlias];
  let ParamAttrs = [[CapturesNone, ReadOnly], [NoUndef]];
}

let Emittable = false in
def STRNLEN : RuntimeLibcall<SizeT, [Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone]];
}

def STRPBRK : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[], [CapturesNone]];
}

def STRRCHR : RuntimeLibcall<Ptr, [Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
}

def STRSPN : RuntimeLibcall<SizeT, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone], [CapturesNone]];
}

def STRSTR : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[], [CapturesNone]];
}

let Emittable = false in {
def STRTOD : RuntimeLibcall<Dbl, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOF : RuntimeLibcall<Flt, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOK : RuntimeLibcall<Ptr, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[], [CapturesNone, ReadOnly]];
}

def STRTOK_R : RuntimeLibcall<Ptr, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[], [CapturesNone, ReadOnly]];
}

def STRTOL : RuntimeLibcall<Long, [Ptr, Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOLD : RuntimeLibcall<LDbl, [Ptr, Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOLL : RuntimeLibcall<LLong, [Ptr, Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOUL : RuntimeLibcall<ULong, [Ptr, Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRTOULL : RuntimeLibcall<ULLong, [Ptr, Ptr, Int]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[ReadOnly], [CapturesNone]];
}

def STRXFRM : RuntimeLibcall<SizeT, [Ptr, Ptr, SizeT]> {
  let FnAttrs = [NoCallback, NoFree, NoUnwind, WillReturn];
  let ParamAttrs = [[CapturesNone], [CapturesNone, ReadOnly]];
}

def SYSTEM : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}
} // Emittable = false

def TERMINATE : RuntimeLibcall<Void, []> {
  let FnAttrs = [Cold, NoFree, NoReturn];
}

let Emittable = false in {
def TIMES : RuntimeLibcall<IntPlus, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def TMPFILE : RuntimeLibcall<Ptr, []> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
}

def TMPFILE64 : RuntimeLibcall<Ptr, []> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoAlias, NoUndef];
}

def TOASCII : PureLibcall<Int, [Int]>;
def UNAME : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def UNDER_IO_GETC : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef]];
}

def UNDER_IO_PUTC : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def UNGETC : RuntimeLibcall<Int, [Int, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef]];
}

def UNLINK : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def UNSETENV : RuntimeLibcall<Int, [Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly]];
}

def UTIME : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def UTIMES : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly]];
}

def VALLOC : RuntimeLibcall<Ptr, [SizeT]> {
  let FnAttrs = [NoFree, NoUnwind, WillReturn,
                 UninitAllocKind,
                 AllocSizeAttr<0>, AllocFamilyAttr<"malloc">];
  let Memory = InaccessibleMemOrErrnoWrite;
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef]];
}
} // Emittable = false

def VEC_CALLOC : CallocLibcall<"vec_malloc">;
def VEC_FREE : FreeLibcall<"vec_malloc">;
def VEC_MALLOC : MallocLibcall<"vec_malloc">;
def VEC_REALLOC : ReallocLibcall<"vec_malloc", [SizeT], AllocSizeAttr<1>>;
def VFPRINTF : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef, ReadOnly],
                    [NoUndef]];
}

def VFSCANF : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef, ReadOnly],
                    [NoUndef]];
}

def VPRINTF : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def VSCANF : RuntimeLibcall<Int, [Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def VSNPRINTF : RuntimeLibcall<Int, [Ptr, SizeT, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [NoUndef],
                    [CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def VSNPRINTF_CHK : RuntimeLibcall<Int, [Ptr, SizeT, Int, SizeT, Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def VSPRINTF : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef], [CapturesNone, NoUndef, ReadOnly],
                    [NoUndef]];
}

def VSPRINTF_CHK : RuntimeLibcall<Int, [Ptr, Int, SizeT, Ptr, Ptr]> {
  let FnAttrs = [NoFree];
}

def VSSCANF : RuntimeLibcall<Int, [Ptr, Ptr, Ptr]> {
  let FnAttrs = [NoFree, NoUnwind];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[CapturesNone, NoUndef, ReadOnly],
                    [CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def WCSLEN : RuntimeLibcall<SizeT, [Ptr]> {
  let FnAttrs = [NoCallback, NoFree, NoSync, NoUnwind, WillReturn];
  let Memory = ArgMemReadOnly;
  let ParamAttrs = [[CapturesNone]];
}

let Emittable = false in
def WRITE : RuntimeLibcall<SSizeT, [Int, Ptr, SizeT]> {
  let FnAttrs = [NoFree];
  let RetAttrs = [NoUndef];
  let ParamAttrs = [[NoUndef], [CapturesNone, NoUndef, ReadOnly], [NoUndef]];
}

def ZDAPV : OperatorDeleteLibcall<[Ptr]>;
def ZDAPVJ : OperatorDeleteLibcall<[Ptr, UInt]>;
def ZDAPVJST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, UInt, AlignValT]>;
def ZDAPVM : OperatorDeleteLibcall<[Ptr, ULong]>;
def ZDAPVMST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, ULong, AlignValT]>;
def ZDAPVRKST9NOTHROW_T : OperatorDeleteLibcall<[Ptr, Ptr]>;
def ZDAPVST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, AlignValT]>;
def ZDAPVST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorDeleteLibcall<[Ptr, AlignValT, Ptr]>;
def ZDLPV : OperatorDeleteLibcall<[Ptr]>;
def ZDLPVJ : OperatorDeleteLibcall<[Ptr, UInt]>;
def ZDLPVJST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, UInt, AlignValT]>;
def ZDLPVM : OperatorDeleteLibcall<[Ptr, ULong]>;
def ZDLPVMST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, ULong, AlignValT]>;
def ZDLPVRKST9NOTHROW_T : OperatorDeleteLibcall<[Ptr, Ptr]>;
def ZDLPVST11ALIGN_VAL_T : OperatorDeleteLibcall<[Ptr, AlignValT]>;
def ZDLPVST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorDeleteLibcall<[Ptr, AlignValT, Ptr]>;
def ZNAJ : OperatorNewLibcall<[UInt]>;
def ZNAJRKST9NOTHROW_T : OperatorNewLibcall<[UInt, Ptr]>;
def ZNAJST11ALIGN_VAL_T : OperatorNewLibcall<[UInt, AlignValT]>;
def ZNAJST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorNewLibcall<[UInt, AlignValT, Ptr]>;
def ZNAM : OperatorNewLibcall<[ULong]>;
def ZNAM12__HOT_COLD_T : OperatorNewLibcall<[ULong, UInt8]>;
def ZNAMRKST9NOTHROW_T : OperatorNewLibcall<[ULong, Ptr]>;
def ZNAMRKST9NOTHROW_T12__HOT_COLD_T : OperatorNewLibcall<[ULong, Ptr, UInt8]>;
def ZNAMST11ALIGN_VAL_T : OperatorNewLibcall<[ULong, AlignValT]>;
def ZNAMST11ALIGN_VAL_T12__HOT_COLD_T
    : OperatorNewLibcall<[ULong, AlignValT, UInt8]>;
def ZNAMST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorNewLibcall<[ULong, AlignValT, Ptr]>;
def ZNAMST11ALIGN_VAL_TRKST9NOTHROW_T12__HOT_COLD_T
    : OperatorNewLibcall<[ULong, AlignValT, Ptr, UInt8]>;
def ZNWJ : OperatorNewLibcall<[UInt]>;
def ZNWJRKST9NOTHROW_T : OperatorNewLibcall<[UInt, Ptr]>;
def ZNWJST11ALIGN_VAL_T : OperatorNewLibcall<[UInt, AlignValT]>;
def ZNWJST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorNewLibcall<[UInt, AlignValT, Ptr]>;
def ZNWM : OperatorNewLibcall<[ULong]>;
def ZNWM12__HOT_COLD_T : OperatorNewLibcall<[ULong, UInt8]>;
def ZNWMRKST9NOTHROW_T : OperatorNewLibcall<[ULong, Ptr]>;
def ZNWMRKST9NOTHROW_T12__HOT_COLD_T : OperatorNewLibcall<[ULong, Ptr, UInt8]>;
def ZNWMST11ALIGN_VAL_T : OperatorNewLibcall<[ULong, AlignValT]>;
def ZNWMST11ALIGN_VAL_T12__HOT_COLD_T
    : OperatorNewLibcall<[ULong, AlignValT, UInt8]>;
def ZNWMST11ALIGN_VAL_TRKST9NOTHROW_T
    : OperatorNewLibcall<[ULong, AlignValT, Ptr]>;
def ZNWMST11ALIGN_VAL_TRKST9NOTHROW_T12__HOT_COLD_T
    : OperatorNewLibcall<[ULong, AlignValT, Ptr, UInt8]>;
def KMPC_ALLOC_SHARED : RuntimeLibcall<Ptr, [SizeT]> {
  let FnAttrs = [NoUnwind, NoSync,
                 AllocKindAttr<"AllocFnKind::Alloc | AllocFnKind::Uninitialized">,
                 AllocSizeAttr<0>, AllocFamilyAttr<"__kmpc_alloc_shared">];
  let RetAttrs = [NoAlias];
}

def KMPC_FREE_SHARED : RuntimeLibcall<Void, [Ptr, SizeT]> {
  let FnAttrs = [NoUnwind, NoSync, AllocKindAttr<"AllocFnKind::Free">,
                 AllocFamilyAttr<"__kmpc_alloc_shared">];
  let ParamAttrs = [[AllocatedPointer, CapturesNone]];
}

//--------------------------------------------------------------------
// Global variable references
//--------------------------------------------------------------------
//
// TODO: These are not libcalls and probably should be distinguished
// in some way from callable functions.
// --------------------------------------------------------------------

def STACK_CHECK_GUARD : RuntimeLibcallVariable<Ptr>;

//--------------------------------------------------------------------
// Define the implementation libcalls making up runtime libraries.
//--------------------------------------------------------------------

//--------------------------------------------------------------------
// compiler-rt / libgcc
//--------------------------------------------------------------------

defset list<RuntimeLibcallImpl> CompilerRtLibgccImpls = {
def __ashlhi3 : RuntimeLibcallImpl<SHL_I16>;
def __ashlsi3 : RuntimeLibcallImpl<SHL_I32>;
def __ashldi3 : RuntimeLibcallImpl<SHL_I64>;

def __lshrhi3 : RuntimeLibcallImpl<SRL_I16>;
def __lshrsi3 : RuntimeLibcallImpl<SRL_I32>;
def __lshrdi3 : RuntimeLibcallImpl<SRL_I64>;

def __ashrhi3 : RuntimeLibcallImpl<SRA_I16>;
def __ashrsi3 : RuntimeLibcallImpl<SRA_I32>;
def __ashrdi3 : RuntimeLibcallImpl<SRA_I64>;

def __mulqi3 : RuntimeLibcallImpl<MUL_I8>;
def __mulhi3 : RuntimeLibcallImpl<MUL_I16>;
def __mulsi3 : RuntimeLibcallImpl<MUL_I32>;
def __muldi3 : RuntimeLibcallImpl<MUL_I64>;

def __mulosi4 : RuntimeLibcallImpl<MULO_I32>;

def __divqi3 : RuntimeLibcallImpl<SDIV_I8>;
def __divhi3 : RuntimeLibcallImpl<SDIV_I16>;
def __divsi3 : RuntimeLibcallImpl<SDIV_I32>;
def __divdi3 : RuntimeLibcallImpl<SDIV_I64>;
def __divti3 : RuntimeLibcallImpl<SDIV_I128>;

def __udivqi3 : RuntimeLibcallImpl<UDIV_I8>;
def __udivhi3 : RuntimeLibcallImpl<UDIV_I16>;
def __udivsi3 : RuntimeLibcallImpl<UDIV_I32>;
def __udivdi3 : RuntimeLibcallImpl<UDIV_I64>;
def __udivti3 : RuntimeLibcallImpl<UDIV_I128>;

def __modqi3 : RuntimeLibcallImpl<SREM_I8>;
def __modhi3 : RuntimeLibcallImpl<SREM_I16>;
def __modsi3 : RuntimeLibcallImpl<SREM_I32>;
def __moddi3 : RuntimeLibcallImpl<SREM_I64>;
def __modti3 : RuntimeLibcallImpl<SREM_I128>;

def __umodqi3 : RuntimeLibcallImpl<UREM_I8>;
def __umodhi3 : RuntimeLibcallImpl<UREM_I16>;
def __umodsi3 : RuntimeLibcallImpl<UREM_I32>;
def __umoddi3 : RuntimeLibcallImpl<UREM_I64>;
def __umodti3 : RuntimeLibcallImpl<UREM_I128>;

def __negsi2 : RuntimeLibcallImpl<NEG_I32>;
def __negdi2 : RuntimeLibcallImpl<NEG_I64>;

def __clzsi2 : RuntimeLibcallImpl<CTLZ_I32>;
def __clzdi2 : RuntimeLibcallImpl<CTLZ_I64>;
def __clzti2 : RuntimeLibcallImpl<CTLZ_I128>;

def __ctzsi2 : RuntimeLibcallImpl<CTTZ_I32>;
def __ctzdi2 : RuntimeLibcallImpl<CTTZ_I64>;
def __ctzti2 : RuntimeLibcallImpl<CTTZ_I128>;

def __popcountsi2 : RuntimeLibcallImpl<CTPOP_I32>;
def __popcountdi2 : RuntimeLibcallImpl<CTPOP_I64>;
def __popcountti2 : RuntimeLibcallImpl<CTPOP_I128>;

def __addsf3 : RuntimeLibcallImpl<ADD_F32>;
def __adddf3 : RuntimeLibcallImpl<ADD_F64>;
def __addxf3 : RuntimeLibcallImpl<ADD_F80>;
def __addtf3 : RuntimeLibcallImpl<ADD_F128>;
def __gcc_qadd : RuntimeLibcallImpl<ADD_PPCF128>;

def __subsf3 : RuntimeLibcallImpl<SUB_F32>;
def __subdf3 : RuntimeLibcallImpl<SUB_F64>;
def __subxf3 : RuntimeLibcallImpl<SUB_F80>;
def __subtf3 : RuntimeLibcallImpl<SUB_F128>;
def __gcc_qsub : RuntimeLibcallImpl<SUB_PPCF128>;

def __mulsf3 : RuntimeLibcallImpl<MUL_F32>;
def __muldf3 : RuntimeLibcallImpl<MUL_F64>;
def __mulxf3 : RuntimeLibcallImpl<MUL_F80>;
def __multf3 : RuntimeLibcallImpl<MUL_F128>;
def __gcc_qmul : RuntimeLibcallImpl<MUL_PPCF128>;

def __divsf3 : RuntimeLibcallImpl<DIV_F32>;
def __divdf3 : RuntimeLibcallImpl<DIV_F64>;
def __divxf3 : RuntimeLibcallImpl<DIV_F80>;
def __divtf3 : RuntimeLibcallImpl<DIV_F128>;
def __gcc_qdiv : RuntimeLibcallImpl<DIV_PPCF128>;

defset list<RuntimeLibcallImpl> PowiLibcallImpls = {
def __powisf2 : RuntimeLibcallImpl<POWI_F32>;
def __powidf2 : RuntimeLibcallImpl<POWI_F64>;
def __powixf2 : RuntimeLibcallImpl<POWI_F80>;
def __powitf2_f128 : RuntimeLibcallImpl<POWI_F128, "__powitf2">;
def __powitf2_ppc128 : RuntimeLibcallImpl<POWI_PPCF128, "__powitf2">;
}

// Conversion
def __extendbfsf2 : RuntimeLibcallImpl<FPEXT_BF16_F32>;
def __gcc_stoq : RuntimeLibcallImpl<FPEXT_F32_PPCF128>;
def __gcc_dtoq : RuntimeLibcallImpl<FPEXT_F64_PPCF128>;
def __extendxftf2 : RuntimeLibcallImpl<FPEXT_F80_F128>;
def __extenddftf2 : RuntimeLibcallImpl<FPEXT_F64_F128>;
def __extendsftf2 : RuntimeLibcallImpl<FPEXT_F32_F128>;
def __extendhftf2 : RuntimeLibcallImpl<FPEXT_F16_F128>;
def __extendhfxf2 : RuntimeLibcallImpl<FPEXT_F16_F80>;
def __extendsfdf2 : RuntimeLibcallImpl<FPEXT_F32_F64>;
def __extendhfdf2 : RuntimeLibcallImpl<FPEXT_F16_F64>;
def __extendhfsf2 : RuntimeLibcallImpl<FPEXT_F16_F32>;
def __truncsfhf2 : RuntimeLibcallImpl<FPROUND_F32_F16>;
def __truncdfhf2 : RuntimeLibcallImpl<FPROUND_F64_F16>;
def __truncxfhf2 : RuntimeLibcallImpl<FPROUND_F80_F16>;
def __trunctfhf2_f128 : RuntimeLibcallImpl<FPROUND_F128_F16, "__trunctfhf2">;
def __trunctfhf2_ppcf128 : RuntimeLibcallImpl<FPROUND_PPCF128_F16, "__trunctfhf2">;
def __truncsfbf2 : RuntimeLibcallImpl<FPROUND_F32_BF16>;
def __truncdfbf2 : RuntimeLibcallImpl<FPROUND_F64_BF16>;
def __truncxfbf2 : RuntimeLibcallImpl<FPROUND_F80_BF16>;
def __trunctfbf2 : RuntimeLibcallImpl<FPROUND_F128_BF16>;
def __truncdfsf2 : RuntimeLibcallImpl<FPROUND_F64_F32>;
def __truncxfsf2 : RuntimeLibcallImpl<FPROUND_F80_F32>;
def __trunctfsf2 : RuntimeLibcallImpl<FPROUND_F128_F32>;
def __gcc_qtos : RuntimeLibcallImpl<FPROUND_PPCF128_F32>;
def __truncxfdf2 : RuntimeLibcallImpl<FPROUND_F80_F64>;
def __trunctfdf2 : RuntimeLibcallImpl<FPROUND_F128_F64>;
def __gcc_qtod : RuntimeLibcallImpl<FPROUND_PPCF128_F64>;
def __trunctfxf2 : RuntimeLibcallImpl<FPROUND_F128_F80>;
def __fixhfsi : RuntimeLibcallImpl<FPTOSINT_F16_I32>;
def __fixhfdi : RuntimeLibcallImpl<FPTOSINT_F16_I64>;
def __fixhfti : RuntimeLibcallImpl<FPTOSINT_F16_I128>;
def __fixsfsi : RuntimeLibcallImpl<FPTOSINT_F32_I32>;
def __fixsfdi : RuntimeLibcallImpl<FPTOSINT_F32_I64>;
def __fixsfti : RuntimeLibcallImpl<FPTOSINT_F32_I128>;
def __fixdfsi : RuntimeLibcallImpl<FPTOSINT_F64_I32>;
def __fixdfdi : RuntimeLibcallImpl<FPTOSINT_F64_I64>;
def __fixdfti : RuntimeLibcallImpl<FPTOSINT_F64_I128>;
def __fixxfsi : RuntimeLibcallImpl<FPTOSINT_F80_I32>;
def __fixxfdi : RuntimeLibcallImpl<FPTOSINT_F80_I64>;
def __fixxfti : RuntimeLibcallImpl<FPTOSINT_F80_I128>;
def __fixtfsi : RuntimeLibcallImpl<FPTOSINT_F128_I32>;
def __fixtfdi_f128 : RuntimeLibcallImpl<FPTOSINT_F128_I64, "__fixtfdi">;
def __fixtfti_f128 : RuntimeLibcallImpl<FPTOSINT_F128_I128, "__fixtfti">;
def __gcc_qtou : RuntimeLibcallImpl<FPTOSINT_PPCF128_I32>;
def __fixtfdi_ppcf128 : RuntimeLibcallImpl<FPTOSINT_PPCF128_I64, "__fixtfdi">;
def __fixtfti_ppcf128 : RuntimeLibcallImpl<FPTOSINT_PPCF128_I128, "__fixtfti">;
def __fixunshfsi : RuntimeLibcallImpl<FPTOUINT_F16_I32>;
def __fixunshfdi : RuntimeLibcallImpl<FPTOUINT_F16_I64>;
def __fixunshfti : RuntimeLibcallImpl<FPTOUINT_F16_I128>;
def __fixunssfsi : RuntimeLibcallImpl<FPTOUINT_F32_I32>;
def __fixunssfdi : RuntimeLibcallImpl<FPTOUINT_F32_I64>;
def __fixunssfti : RuntimeLibcallImpl<FPTOUINT_F32_I128>;
def __fixunsdfsi : RuntimeLibcallImpl<FPTOUINT_F64_I32>;
def __fixunsdfdi : RuntimeLibcallImpl<FPTOUINT_F64_I64>;
def __fixunsdfti : RuntimeLibcallImpl<FPTOUINT_F64_I128>;
def __fixunsxfsi : RuntimeLibcallImpl<FPTOUINT_F80_I32>;
def __fixunsxfdi : RuntimeLibcallImpl<FPTOUINT_F80_I64>;
def __fixunsxfti : RuntimeLibcallImpl<FPTOUINT_F80_I128>;
def __fixunstfsi_f128 : RuntimeLibcallImpl<FPTOUINT_F128_I32, "__fixunstfsi">;
def __fixunstfdi_f128 : RuntimeLibcallImpl<FPTOUINT_F128_I64, "__fixunstfdi">;
def __fixunstfti_f128 : RuntimeLibcallImpl<FPTOUINT_F128_I128, "__fixunstfti">;
def __fixunstfsi_ppcf128 : RuntimeLibcallImpl<FPTOUINT_PPCF128_I32, "__fixunstfsi">;
def __fixunstfdi_ppcf128 : RuntimeLibcallImpl<FPTOUINT_PPCF128_I64, "__fixunstfdi">;
def __fixunstfti_ppcf128 : RuntimeLibcallImpl<FPTOUINT_PPCF128_I128, "__fixunstfti">;
def __floatsihf : RuntimeLibcallImpl<SINTTOFP_I32_F16>;
def __floatsisf : RuntimeLibcallImpl<SINTTOFP_I32_F32>;
def __floatsidf : RuntimeLibcallImpl<SINTTOFP_I32_F64>;
def __floatsixf : RuntimeLibcallImpl<SINTTOFP_I32_F80>;
def __floatsitf : RuntimeLibcallImpl<SINTTOFP_I32_F128>;
def __gcc_itoq : RuntimeLibcallImpl<SINTTOFP_I32_PPCF128>;
def __floatdibf : RuntimeLibcallImpl<SINTTOFP_I64_BF16>;
def __floatdihf : RuntimeLibcallImpl<SINTTOFP_I64_F16>;
def __floatdisf : RuntimeLibcallImpl<SINTTOFP_I64_F32>;
def __floatdidf : RuntimeLibcallImpl<SINTTOFP_I64_F64>;
def __floatdixf : RuntimeLibcallImpl<SINTTOFP_I64_F80>;
def __floatditf_f128 : RuntimeLibcallImpl<SINTTOFP_I64_F128, "__floatditf">;
def __floatditf_ppcf128 : RuntimeLibcallImpl<SINTTOFP_I64_PPCF128, "__floatditf">;
def __floattihf : RuntimeLibcallImpl<SINTTOFP_I128_F16>;
def __floattisf : RuntimeLibcallImpl<SINTTOFP_I128_F32>;
def __floattidf : RuntimeLibcallImpl<SINTTOFP_I128_F64>;
def __floattixf : RuntimeLibcallImpl<SINTTOFP_I128_F80>;
def __floattitf_f128 : RuntimeLibcallImpl<SINTTOFP_I128_F128, "__floattitf">;
def __floattitf_ppcf128 : RuntimeLibcallImpl<SINTTOFP_I128_PPCF128, "__floattitf">;
def __floatunsihf : RuntimeLibcallImpl<UINTTOFP_I32_F16>;
def __floatunsisf : RuntimeLibcallImpl<UINTTOFP_I32_F32>;
def __floatunsidf : RuntimeLibcallImpl<UINTTOFP_I32_F64>;
def __floatunsixf : RuntimeLibcallImpl<UINTTOFP_I32_F80>;
def __floatunsitf : RuntimeLibcallImpl<UINTTOFP_I32_F128>;
def __gcc_utoq : RuntimeLibcallImpl<UINTTOFP_I32_PPCF128>;
def __floatundibf : RuntimeLibcallImpl<UINTTOFP_I64_BF16>;
def __floatundihf : RuntimeLibcallImpl<UINTTOFP_I64_F16>;
def __floatundisf : RuntimeLibcallImpl<UINTTOFP_I64_F32>;
def __floatundidf : RuntimeLibcallImpl<UINTTOFP_I64_F64>;
def __floatundixf : RuntimeLibcallImpl<UINTTOFP_I64_F80>;
def __floatunditf_f128 : RuntimeLibcallImpl<UINTTOFP_I64_F128, "__floatunditf">;
def __floatunditf_ppcf128 : RuntimeLibcallImpl<UINTTOFP_I64_PPCF128, "__floatunditf">;
def __floatuntihf : RuntimeLibcallImpl<UINTTOFP_I128_F16>;
def __floatuntisf : RuntimeLibcallImpl<UINTTOFP_I128_F32>;
def __floatuntidf : RuntimeLibcallImpl<UINTTOFP_I128_F64>;
def __floatuntixf : RuntimeLibcallImpl<UINTTOFP_I128_F80>;
def __floatuntitf_f128 : RuntimeLibcallImpl<UINTTOFP_I128_F128, "__floatuntitf">;
def __floatuntitf_ppcf128 : RuntimeLibcallImpl<UINTTOFP_I128_PPCF128, "__floatuntitf">;
def __extendkftf2 : RuntimeLibcallImpl<CONVERT_F128_PPCF128>;
def __trunctfkf2 : RuntimeLibcallImpl<CONVERT_PPCF128_F128>;

// Comparison. These return a three-way -1/0/1 result (FCMP3_PRED_*_F*), not a
// boolean.
def __eqsf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F32>;
def __eqdf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F64>;
def __eqtf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F128>;
def __gcc_qeq : RuntimeLibcallImpl<FCMP3_PRED_OEQ_PPCF128>;
def __nesf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F32>;
def __nedf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F64>;
def __netf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F128>;
def __gcc_qne : RuntimeLibcallImpl<FCMP3_PRED_UNE_PPCF128>;
def __gesf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F32>;
def __gedf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F64>;
def __getf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F128>;
def __gcc_qge : RuntimeLibcallImpl<FCMP3_PRED_OGE_PPCF128>;
def __ltsf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F32>;
def __ltdf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F64>;
def __lttf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F128>;
def __gcc_qlt : RuntimeLibcallImpl<FCMP3_PRED_OLT_PPCF128>;
def __lesf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F32>;
def __ledf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F64>;
def __letf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F128>;
def __gcc_qle : RuntimeLibcallImpl<FCMP3_PRED_OLE_PPCF128>;
def __gtsf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F32>;
def __gtdf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F64>;
def __gttf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F128>;
def __gcc_qgt : RuntimeLibcallImpl<FCMP3_PRED_OGT_PPCF128>;
def __unordsf2 : RuntimeLibcallImpl<UO_F32>;
def __unorddf2 : RuntimeLibcallImpl<UO_F64>;
def __unordtf2 : RuntimeLibcallImpl<UO_F128>;
def __gcc_qunord : RuntimeLibcallImpl<UO_PPCF128>;

// Clear cache
def __clear_cache : RuntimeLibcallImpl<CLEAR_CACHE>;
} // End defset CompilerRtLibgccImpls

// Atomic '__sync_*' libcalls.
foreach lc = LibCalls__sync in {
  def __#!tolower(!cast<string>(lc)) : RuntimeLibcallImpl<lc>;
}

class SyncImpls<list<string> ops, list<int> sizes> {
  list<RuntimeLibcallImpl> Impls =
    !foldl([]<RuntimeLibcallImpl>, ops, acc, op,
           !listconcat(acc, !foreach(size, sizes,
             !cast<RuntimeLibcallImpl>("__sync_"#op#"_"#size))));
}

defvar SyncFetchOps = ["fetch_and_add", "fetch_and_sub", "fetch_and_and",
                       "fetch_and_or", "fetch_and_xor", "fetch_and_nand"];
defvar SyncMinMaxOps = ["fetch_and_max", "fetch_and_min", "fetch_and_umax",
                        "fetch_and_umin"];
defvar SyncLibgccOps = !listconcat(SyncFetchOps, ["val_compare_and_swap",
                                                  "lock_test_and_set"]);
defvar SyncOps = !listconcat(SyncLibgccOps, SyncMinMaxOps);

// libatomic
//--------------------------------------------------------------------

// Atomic `__atomic_*' libcalls.
defset list<RuntimeLibcallImpl> LibatomicImpls = {
  foreach lc = LibCalls__atomic in {
    def __#!tolower(!cast<string>(lc)) : RuntimeLibcallImpl<lc>;
  }
}

// LLVM client runtime
//--------------------------------------------------------------------

defset list<RuntimeLibcallImpl> LLVMClientRuntimeImpls = {
  // Element-wise unordered-atomic memory of different sizes
  foreach MemSize = [ 1, 2, 4, 8, 16 ] in {
    def __llvm_memcpy_element_unordered_atomic_#MemSize : RuntimeLibcallImpl<
      !cast<RuntimeLibcall>("MEMCPY_ELEMENT_UNORDERED_ATOMIC_"#MemSize)>;

    def __llvm_memmove_element_unordered_atomic_#MemSize : RuntimeLibcallImpl<
      !cast<RuntimeLibcall>("MEMMOVE_ELEMENT_UNORDERED_ATOMIC_"#MemSize)>;

    def __llvm_memset_element_unordered_atomic_#MemSize : RuntimeLibcallImpl<
      !cast<RuntimeLibcall>("MEMSET_ELEMENT_UNORDERED_ATOMIC_"#MemSize)>;
  }

  // Deoptimization
  def __llvm_deoptimize : RuntimeLibcallImpl<DEOPTIMIZE>;
}

//--------------------------------------------------------------------
// libm
//--------------------------------------------------------------------

/* Standard math.h routines */

defset list<RuntimeLibcallImpl> LibmCoreImpls = {
// Unless specified, all of these have been available since C99.
defm acos : LibmLibcallImpls;
defm acosh : LibmLibcallImpls;
defm asin : LibmLibcallImpls;
defm asinh : LibmLibcallImpls;
defm atan : LibmLibcallImpls;
defm atan2 : LibmLibcallImpls;
defm atanh : LibmLibcallImpls;
defm cbrt : LibmLibcallImpls;
defm ceil : LibmLibcallImpls;
defm copysign : LibmLibcallImpls;
defm cos : LibmLibcallImpls;
defm cosh : LibmLibcallImpls;
defm erf : LibmLibcallImpls;
defm exp : LibmLibcallImpls;
defm exp10 : LibmLibcallImpls; // C23
defm exp2 : LibmLibcallImpls;
defm expm1 : LibmLibcallImpls;
defm fabs : LibmLibcallImpls;
defm fdim : LibmLibcallImpls;
defm floor : LibmLibcallImpls;
defm fma : LibmLibcallImpls;
defm fmax : LibmLibcallImpls;
defm fmin : LibmLibcallImpls;
defm fmod : LibmLibcallImpls<"REM">;
defm frexp : LibmLibcallImpls;
defm hypot : LibmLibcallImpls;
defm ilogb : LibmLibcallImpls;
defm ldexp : LibmLibcallImpls;
defm llrint : LibmLibcallImpls;
defm llround : LibmLibcallImpls;
defm log : LibmLibcallImpls;
defm log10 : LibmLibcallImpls;
defm log1p : LibmLibcallImpls;
defm log2 : LibmLibcallImpls;
defm logb : LibmLibcallImpls;
defm lrint : LibmLibcallImpls;
defm lround : LibmLibcallImpls;
defm modf : LibmLibcallImpls;
defm nan : LibmLibcallImpls;
defm nearbyint : LibmLibcallImpls;
defm nextafter : LibmLibcallImpls;
defm nexttoward : LibmLibcallImpls;
defm pow : LibmLibcallImpls;
defm remainder : LibmLibcallImpls;
defm remquo : LibmLibcallImpls;
defm rint : LibmLibcallImpls;
defm round : LibmLibcallImpls;
defm scalbln : LibmLibcallImpls;
defm scalbn : LibmLibcallImpls;
defm sin : LibmLibcallImpls;
defm sinh : LibmLibcallImpls;
defm sqrt : LibmLibcallImpls;
defm tan : LibmLibcallImpls;
defm tanh : LibmLibcallImpls;
defm tgamma : LibmLibcallImpls;
defm trunc : LibmLibcallImpls;

/* Standard complex.h routines */

// Present since C99
defm cabs : LibmLibcallImpls;

/* Standard fenv.h routines */

// Present since C99
def fegetenv : RuntimeLibcallImpl<FEGETENV>;
def fesetenv : RuntimeLibcallImpl<FESETENV>;

/* fenv.h extensions */

// Floating point control modes, present in glibc
def fegetmode : RuntimeLibcallImpl<FEGETMODE>;
def fesetmode : RuntimeLibcallImpl<FESETMODE>;
} // End defset LibmCoreImpls

// The math functions added in C23 are missing from many math runtimes.
defset list<RuntimeLibcallImpl> LibmC23RoundEvenImpls = {
defm roundeven : LibmLibcallImpls;
} // End defset LibmC23RoundEvenImpls

defset list<RuntimeLibcallImpl> LibmC23MinMaxImpls = {
defm fmaximum : LibmLibcallImpls;
defm fmaximum_num : LibmLibcallImpls;
defm fminimum : LibmLibcallImpls;
defm fminimum_num : LibmLibcallImpls;
} // End defset LibmC23MinMaxImpls

/* math.h extensions */

// The -ffinite-math-only entry points from math-finite.h only exist in glibc.
defset list<RuntimeLibcallImpl> LibmFiniteImpls = {
defm __exp2_finite : LibmLibcallImpls<"EXP2_FINITE", "__exp2<typesuffix>_finite">;
defm __exp_finite : LibmLibcallImpls<"EXP_FINITE", "__exp<typesuffix>_finite">;
defm __log10_finite : LibmLibcallImpls<"LOG10_FINITE", "__log10<typesuffix>_finite">;
defm __log2_finite : LibmLibcallImpls<"LOG2_FINITE", "__log2<typesuffix>_finite">;
defm __log_finite : LibmLibcallImpls<"LOG_FINITE", "__log<typesuffix>_finite">;
defm __pow_finite : LibmLibcallImpls<"POW_FINITE", "__pow<typesuffix>_finite">;
} // End defset LibmFiniteImpls

//--------------------------------------------------------------------
// libc
//--------------------------------------------------------------------

defset list<RuntimeLibcallImpl> LibcCoreImpls = {
// Memory
def memcpy : RuntimeLibcallImpl<MEMCPY>;
def memmove : RuntimeLibcallImpl<MEMMOVE>;
def memset : RuntimeLibcallImpl<MEMSET>;

def __memcpy_chk : RuntimeLibcallImpl<MEMCPY_CHK>;
def __memmove_chk : RuntimeLibcallImpl<MEMMOVE_CHK>;
def __memset_chk : RuntimeLibcallImpl<MEMSET_CHK>;

def malloc : RuntimeLibcallImpl<MALLOC>;

// DSEPass can emit calloc if it finds a pair of malloc/memset
def calloc : RuntimeLibcallImpl<CALLOC>;
def free : RuntimeLibcallImpl<FREE>;
} // End defset LibcCoreImpls

// Stack Protector Fail
def __stack_chk_fail : RuntimeLibcallImpl<STACKPROTECTOR_CHECK_FAIL>;

//--------------------------------------------------------------------
// Other functions from TargetLibraryInfo
//
// TODO: These need to be organized by library and added to relevant
// systems.
///
// --------------------------------------------------------------------

def __cospi : RuntimeLibcallImpl<COSPI_F64>;
def __cospif : RuntimeLibcallImpl<COSPI_F32>;
def __sinpi : RuntimeLibcallImpl<SINPI_F64>;
def __sinpif : RuntimeLibcallImpl<SINPI_F32>;
def __sincospi_stret : RuntimeLibcallImpl<SINCOSPI_STRET_F64>;
def __sincospif_stret : RuntimeLibcallImpl<SINCOSPI_STRET_F32>;
def __nvvm_reflect : RuntimeLibcallImpl<NVVM_REFLECT>;

def __2_YAPAXI_Z : RuntimeLibcallImpl<MSVC_NEW_INT, "??2@YAPAXI@Z">;
def __2_YAPAXIABUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_NEW_INT_NOTHROW,
                         "??2@YAPAXIABUnothrow_t@std@@@Z">;
def __2_YAPEAX_K_Z : RuntimeLibcallImpl<MSVC_NEW_LONGLONG, "??2@YAPEAX_K@Z">;
def __2_YAPEAX_KAEBUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_NEW_LONGLONG_NOTHROW,
                         "??2@YAPEAX_KAEBUnothrow_t@std@@@Z">;
def __3_YAXPAX_Z : RuntimeLibcallImpl<MSVC_DELETE_PTR32, "??3@YAXPAX@Z">;
def __3_YAXPAXABUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_DELETE_PTR32_NOTHROW,
                         "??3@YAXPAXABUnothrow_t@std@@@Z">;
def __3_YAXPAXI_Z : RuntimeLibcallImpl<MSVC_DELETE_PTR32_INT, "??3@YAXPAXI@Z">;
def __3_YAXPEAX_Z : RuntimeLibcallImpl<MSVC_DELETE_PTR64, "??3@YAXPEAX@Z">;
def __3_YAXPEAXAEBUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_DELETE_PTR64_NOTHROW,
                         "??3@YAXPEAXAEBUnothrow_t@std@@@Z">;
def __3_YAXPEAX_K_Z
    : RuntimeLibcallImpl<MSVC_DELETE_PTR64_LONGLONG, "??3@YAXPEAX_K@Z">;
def ___U_YAPAXI_Z : RuntimeLibcallImpl<MSVC_NEW_ARRAY_INT, "??_U@YAPAXI@Z">;
def ___U_YAPAXIABUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_NEW_ARRAY_INT_NOTHROW,
                         "??_U@YAPAXIABUnothrow_t@std@@@Z">;
def ___U_YAPEAX_K_Z
    : RuntimeLibcallImpl<MSVC_NEW_ARRAY_LONGLONG, "??_U@YAPEAX_K@Z">;
def ___U_YAPEAX_KAEBUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_NEW_ARRAY_LONGLONG_NOTHROW,
                         "??_U@YAPEAX_KAEBUnothrow_t@std@@@Z">;
def ___V_YAXPAX_Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR32, "??_V@YAXPAX@Z">;
def ___V_YAXPAXABUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR32_NOTHROW,
                         "??_V@YAXPAXABUnothrow_t@std@@@Z">;
def ___V_YAXPAXI_Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR32_INT, "??_V@YAXPAXI@Z">;
def ___V_YAXPEAX_Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR64, "??_V@YAXPEAX@Z">;
def ___V_YAXPEAXAEBUnothrow_t_std___Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR64_NOTHROW,
                         "??_V@YAXPEAXAEBUnothrow_t@std@@@Z">;
def ___V_YAXPEAX_K_Z
    : RuntimeLibcallImpl<MSVC_DELETE_ARRAY_PTR64_LONGLONG, "??_V@YAXPEAX_K@Z">;
def _IO_getc : RuntimeLibcallImpl<UNDER_IO_GETC>;
def _IO_putc : RuntimeLibcallImpl<UNDER_IO_PUTC>;
def _ZdaPv : RuntimeLibcallImpl<ZDAPV>;
def _ZdaPvRKSt9nothrow_t : RuntimeLibcallImpl<ZDAPVRKST9NOTHROW_T>;
def _ZdaPvSt11align_val_t : RuntimeLibcallImpl<ZDAPVST11ALIGN_VAL_T>;
def _ZdaPvSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZDAPVST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _ZdaPvj : RuntimeLibcallImpl<ZDAPVJ>;
def _ZdaPvjSt11align_val_t : RuntimeLibcallImpl<ZDAPVJST11ALIGN_VAL_T>;
def _ZdaPvm : RuntimeLibcallImpl<ZDAPVM>;
def _ZdaPvmSt11align_val_t : RuntimeLibcallImpl<ZDAPVMST11ALIGN_VAL_T>;
def _ZdlPv : RuntimeLibcallImpl<ZDLPV>;
def _ZdlPvRKSt9nothrow_t : RuntimeLibcallImpl<ZDLPVRKST9NOTHROW_T>;
def _ZdlPvSt11align_val_t : RuntimeLibcallImpl<ZDLPVST11ALIGN_VAL_T>;
def _ZdlPvSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZDLPVST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _ZdlPvj : RuntimeLibcallImpl<ZDLPVJ>;
def _ZdlPvjSt11align_val_t : RuntimeLibcallImpl<ZDLPVJST11ALIGN_VAL_T>;
def _ZdlPvm : RuntimeLibcallImpl<ZDLPVM>;
def _ZdlPvmSt11align_val_t : RuntimeLibcallImpl<ZDLPVMST11ALIGN_VAL_T>;
def _Znaj : RuntimeLibcallImpl<ZNAJ>;
def _ZnajRKSt9nothrow_t : RuntimeLibcallImpl<ZNAJRKST9NOTHROW_T>;
def _ZnajSt11align_val_t : RuntimeLibcallImpl<ZNAJST11ALIGN_VAL_T>;
def _ZnajSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZNAJST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _Znam : RuntimeLibcallImpl<ZNAM>;
def _Znam12__hot_cold_t : RuntimeLibcallImpl<ZNAM12__HOT_COLD_T>;
def _ZnamRKSt9nothrow_t : RuntimeLibcallImpl<ZNAMRKST9NOTHROW_T>;
def _ZnamRKSt9nothrow_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNAMRKST9NOTHROW_T12__HOT_COLD_T>;
def _ZnamSt11align_val_t : RuntimeLibcallImpl<ZNAMST11ALIGN_VAL_T>;
def _ZnamSt11align_val_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNAMST11ALIGN_VAL_T12__HOT_COLD_T>;
def _ZnamSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZNAMST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _ZnamSt11align_val_tRKSt9nothrow_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNAMST11ALIGN_VAL_TRKST9NOTHROW_T12__HOT_COLD_T>;
def _Znwj : RuntimeLibcallImpl<ZNWJ>;
def _ZnwjRKSt9nothrow_t : RuntimeLibcallImpl<ZNWJRKST9NOTHROW_T>;
def _ZnwjSt11align_val_t : RuntimeLibcallImpl<ZNWJST11ALIGN_VAL_T>;
def _ZnwjSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZNWJST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _Znwm : RuntimeLibcallImpl<ZNWM>;
def _Znwm12__hot_cold_t : RuntimeLibcallImpl<ZNWM12__HOT_COLD_T>;
def _ZnwmRKSt9nothrow_t : RuntimeLibcallImpl<ZNWMRKST9NOTHROW_T>;
def _ZnwmRKSt9nothrow_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNWMRKST9NOTHROW_T12__HOT_COLD_T>;
def _ZnwmSt11align_val_t : RuntimeLibcallImpl<ZNWMST11ALIGN_VAL_T>;
def _ZnwmSt11align_val_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNWMST11ALIGN_VAL_T12__HOT_COLD_T>;
def _ZnwmSt11align_val_tRKSt9nothrow_t
    : RuntimeLibcallImpl<ZNWMST11ALIGN_VAL_TRKST9NOTHROW_T>;
def _ZnwmSt11align_val_tRKSt9nothrow_t12__hot_cold_t
    : RuntimeLibcallImpl<ZNWMST11ALIGN_VAL_TRKST9NOTHROW_T12__HOT_COLD_T>;
def __size_returning_new : RuntimeLibcallImpl<SIZE_RETURNING_NEW>;
def __size_returning_new_hot_cold
    : RuntimeLibcallImpl<SIZE_RETURNING_NEW_HOT_COLD>;
def __size_returning_new_aligned
    : RuntimeLibcallImpl<SIZE_RETURNING_NEW_ALIGNED>;
def __size_returning_new_aligned_hot_cold
    : RuntimeLibcallImpl<SIZE_RETURNING_NEW_ALIGNED_HOT_COLD>;
def __cxa_atexit : RuntimeLibcallImpl<CXA_ATEXIT>;
def atexit : RuntimeLibcallImpl<ATEXIT>;
def abort : RuntimeLibcallImpl<ABORT>;
def exit : RuntimeLibcallImpl<EXIT>;
def _Exit : RuntimeLibcallImpl<EXIT>;
def _ZSt9terminatev : RuntimeLibcallImpl<TERMINATE>;
def __cxa_throw : RuntimeLibcallImpl<CXA_THROW>;
def __cxa_guard_abort : RuntimeLibcallImpl<CXA_GUARD_ABORT>;
def __cxa_guard_acquire : RuntimeLibcallImpl<CXA_GUARD_ACQUIRE>;
def __cxa_guard_release : RuntimeLibcallImpl<CXA_GUARD_RELEASE>;
def __isoc99_scanf : RuntimeLibcallImpl<DUNDER_ISOC99_SCANF>;
def __isoc99_sscanf : RuntimeLibcallImpl<DUNDER_ISOC99_SSCANF>;
def __kmpc_alloc_shared : RuntimeLibcallImpl<KMPC_ALLOC_SHARED>;
def __kmpc_free_shared : RuntimeLibcallImpl<KMPC_FREE_SHARED>;
def __memccpy_chk : RuntimeLibcallImpl<MEMCCPY_CHK>;
def __mempcpy_chk : RuntimeLibcallImpl<MEMPCPY_CHK>;
def __small_fprintf : RuntimeLibcallImpl<SMALL_FPRINTF>;
def __small_printf : RuntimeLibcallImpl<SMALL_PRINTF>;
def __small_sprintf : RuntimeLibcallImpl<SMALL_SPRINTF>;
def __snprintf_chk : RuntimeLibcallImpl<SNPRINTF_CHK>;
def __sprintf_chk : RuntimeLibcallImpl<SPRINTF_CHK>;
def __stpcpy_chk : RuntimeLibcallImpl<STPCPY_CHK>;
def __stpncpy_chk : RuntimeLibcallImpl<STPNCPY_CHK>;
def __strcat_chk : RuntimeLibcallImpl<STRCAT_CHK>;
def __strcpy_chk : RuntimeLibcallImpl<STRCPY_CHK>;
def __strdup : RuntimeLibcallImpl<DUNDER_STRDUP>;
def __strlcat_chk : RuntimeLibcallImpl<STRLCAT_CHK>;
def __strlcpy_chk : RuntimeLibcallImpl<STRLCPY_CHK>;
def __strlen_chk : RuntimeLibcallImpl<STRLEN_CHK>;
def __strncat_chk : RuntimeLibcallImpl<STRNCAT_CHK>;
def __strncpy_chk : RuntimeLibcallImpl<STRNCPY_CHK>;
def __strndup : RuntimeLibcallImpl<DUNDER_STRNDUP>;
def __strtok_r : RuntimeLibcallImpl<DUNDER_STRTOK_R>;
def __vsnprintf_chk : RuntimeLibcallImpl<VSNPRINTF_CHK>;
def __vsprintf_chk : RuntimeLibcallImpl<VSPRINTF_CHK>;
def abs : RuntimeLibcallImpl<ABS>;
def access : RuntimeLibcallImpl<ACCESS>;
def aligned_alloc : RuntimeLibcallImpl<ALIGNED_ALLOC>;
def atof : RuntimeLibcallImpl<ATOF>;
def atoi : RuntimeLibcallImpl<ATOI>;
def atol : RuntimeLibcallImpl<ATOL>;
def atoll : RuntimeLibcallImpl<ATOLL>;
def bcmp : RuntimeLibcallImpl<BCMP>;
def bcopy : RuntimeLibcallImpl<BCOPY>;
def chmod : RuntimeLibcallImpl<CHMOD>;
def chown : RuntimeLibcallImpl<CHOWN>;
def clearerr : RuntimeLibcallImpl<CLEARERR>;
def closedir : RuntimeLibcallImpl<CLOSEDIR>;
def ctermid : RuntimeLibcallImpl<CTERMID>;
def execl : RuntimeLibcallImpl<EXECL>;
def execle : RuntimeLibcallImpl<EXECLE>;
def execlp : RuntimeLibcallImpl<EXECLP>;
def execv : RuntimeLibcallImpl<EXECV>;
def execvP : RuntimeLibcallImpl<EXECV_P>;
def execve : RuntimeLibcallImpl<EXECVE>;
def execvp : RuntimeLibcallImpl<EXECVP>;
def execvpe : RuntimeLibcallImpl<EXECVPE>;
def fclose : RuntimeLibcallImpl<FCLOSE>;
def fdopen : RuntimeLibcallImpl<FDOPEN>;
def feof : RuntimeLibcallImpl<FEOF>;
def ferror : RuntimeLibcallImpl<FERROR>;
def fflush : RuntimeLibcallImpl<FFLUSH>;
def ffs : RuntimeLibcallImpl<FFS>;
def ffsl : RuntimeLibcallImpl<FFSL>;
def ffsll : RuntimeLibcallImpl<FFSLL>;
def fgetc : RuntimeLibcallImpl<FGETC>;
def fgetc_unlocked : RuntimeLibcallImpl<FGETC_UNLOCKED>;
def fgetpos : RuntimeLibcallImpl<FGETPOS>;
def fgets : RuntimeLibcallImpl<FGETS>;
def fgets_unlocked : RuntimeLibcallImpl<FGETS_UNLOCKED>;
def fileno : RuntimeLibcallImpl<FILENO>;
def fiprintf : RuntimeLibcallImpl<FIPRINTF>;
def flockfile : RuntimeLibcallImpl<FLOCKFILE>;
def fls : RuntimeLibcallImpl<FLS>;
def flsl : RuntimeLibcallImpl<FLSL>;
def flsll : RuntimeLibcallImpl<FLSLL>;
def fopen : RuntimeLibcallImpl<FOPEN>;
def fopen64 : RuntimeLibcallImpl<FOPEN64>;
def fork : RuntimeLibcallImpl<FORK>;
def fprintf : RuntimeLibcallImpl<FPRINTF>;
def fputc : RuntimeLibcallImpl<FPUTC>;
def fputc_unlocked : RuntimeLibcallImpl<FPUTC_UNLOCKED>;
def fputs : RuntimeLibcallImpl<FPUTS>;
def fputs_unlocked : RuntimeLibcallImpl<FPUTS_UNLOCKED>;
def fread : RuntimeLibcallImpl<FREAD>;
def fread_unlocked : RuntimeLibcallImpl<FREAD_UNLOCKED>;
def fscanf : RuntimeLibcallImpl<FSCANF>;
def fseek : RuntimeLibcallImpl<FSEEK>;
def fseeko : RuntimeLibcallImpl<FSEEKO>;
def fseeko64 : RuntimeLibcallImpl<FSEEKO64>;
def fsetpos : RuntimeLibcallImpl<FSETPOS>;
def fstat : RuntimeLibcallImpl<FSTAT>;
def fstat64 : RuntimeLibcallImpl<FSTAT64>;
def fstatvfs : RuntimeLibcallImpl<FSTATVFS>;
def fstatvfs64 : RuntimeLibcallImpl<FSTATVFS64>;
def ftell : RuntimeLibcallImpl<FTELL>;
def ftello : RuntimeLibcallImpl<FTELLO>;
def ftello64 : RuntimeLibcallImpl<FTELLO64>;
def ftrylockfile : RuntimeLibcallImpl<FTRYLOCKFILE>;
def funlockfile : RuntimeLibcallImpl<FUNLOCKFILE>;
def fwrite : RuntimeLibcallImpl<FWRITE>;
def fwrite_unlocked : RuntimeLibcallImpl<FWRITE_UNLOCKED>;
def getc : RuntimeLibcallImpl<GETC>;
def getc_unlocked : RuntimeLibcallImpl<GETC_UNLOCKED>;
def getchar : RuntimeLibcallImpl<GETCHAR>;
def getchar_unlocked : RuntimeLibcallImpl<GETCHAR_UNLOCKED>;
def getenv : RuntimeLibcallImpl<GETENV>;
def getitimer : RuntimeLibcallImpl<GETITIMER>;
def getlogin_r : RuntimeLibcallImpl<GETLOGIN_R>;
def getpwnam : RuntimeLibcallImpl<GETPWNAM>;
def gets : RuntimeLibcallImpl<GETS>;
def gettimeofday : RuntimeLibcallImpl<GETTIMEOFDAY>;
def htonl : RuntimeLibcallImpl<HTONL>;
def htons : RuntimeLibcallImpl<HTONS>;
def iprintf : RuntimeLibcallImpl<IPRINTF>;
def isascii : RuntimeLibcallImpl<ISASCII>;
def isdigit : RuntimeLibcallImpl<ISDIGIT>;
def labs : RuntimeLibcallImpl<LABS>;
def lchown : RuntimeLibcallImpl<LCHOWN>;
def llabs : RuntimeLibcallImpl<LLABS>;
def lstat : RuntimeLibcallImpl<LSTAT>;
def lstat64 : RuntimeLibcallImpl<LSTAT64>;
def memalign : RuntimeLibcallImpl<MEMALIGN>;
def memccpy : RuntimeLibcallImpl<MEMCCPY>;
def memchr : RuntimeLibcallImpl<MEMCHR>;
def memcmp : RuntimeLibcallImpl<MEMCMP>;
def mempcpy : RuntimeLibcallImpl<MEMPCPY>;
def memrchr : RuntimeLibcallImpl<MEMRCHR>;
def memset_pattern16 : RuntimeLibcallImpl<MEMSET_PATTERN16>;
def memset_pattern4 : RuntimeLibcallImpl<MEMSET_PATTERN4>;
def memset_pattern8 : RuntimeLibcallImpl<MEMSET_PATTERN8>;
def mkdir : RuntimeLibcallImpl<MKDIR>;
def mktime : RuntimeLibcallImpl<MKTIME>;
def ntohl : RuntimeLibcallImpl<NTOHL>;
def ntohs : RuntimeLibcallImpl<NTOHS>;
def open : RuntimeLibcallImpl<OPEN>;
def open64 : RuntimeLibcallImpl<OPEN64>;
def opendir : RuntimeLibcallImpl<OPENDIR>;
def pclose : RuntimeLibcallImpl<PCLOSE>;
def perror : RuntimeLibcallImpl<PERROR>;
def popen : RuntimeLibcallImpl<POPEN>;
def posix_memalign : RuntimeLibcallImpl<POSIX_MEMALIGN>;
def pread : RuntimeLibcallImpl<PREAD>;
def printf : RuntimeLibcallImpl<PRINTF>;
def putc : RuntimeLibcallImpl<PUTC>;
def putc_unlocked : RuntimeLibcallImpl<PUTC_UNLOCKED>;
def putchar : RuntimeLibcallImpl<PUTCHAR>;
def putchar_unlocked : RuntimeLibcallImpl<PUTCHAR_UNLOCKED>;
def puts : RuntimeLibcallImpl<PUTS>;
def pvalloc : RuntimeLibcallImpl<PVALLOC>;
def pwrite : RuntimeLibcallImpl<PWRITE>;
def qsort : RuntimeLibcallImpl<QSORT>;
def read : RuntimeLibcallImpl<READ>;
def readlink : RuntimeLibcallImpl<READLINK>;
def realloc : RuntimeLibcallImpl<REALLOC>;
def reallocf : RuntimeLibcallImpl<REALLOCF>;
def reallocarray : RuntimeLibcallImpl<REALLOCARRAY>;
def realpath : RuntimeLibcallImpl<REALPATH>;
def remove : RuntimeLibcallImpl<REMOVE>;
def rename : RuntimeLibcallImpl<RENAME>;
def rewind : RuntimeLibcallImpl<REWIND>;
def rmdir : RuntimeLibcallImpl<RMDIR>;
def scanf : RuntimeLibcallImpl<SCANF>;
def setbuf : RuntimeLibcallImpl<SETBUF>;
def setitimer : RuntimeLibcallImpl<SETITIMER>;
def setvbuf : RuntimeLibcallImpl<SETVBUF>;
def siprintf : RuntimeLibcallImpl<SIPRINTF>;
def snprintf : RuntimeLibcallImpl<SNPRINTF>;
def sprintf : RuntimeLibcallImpl<SPRINTF>;
def sscanf : RuntimeLibcallImpl<SSCANF>;
def stat : RuntimeLibcallImpl<STAT>;
def stat64 : RuntimeLibcallImpl<STAT64>;
def statvfs : RuntimeLibcallImpl<STATVFS>;
def statvfs64 : RuntimeLibcallImpl<STATVFS64>;
def stpcpy : RuntimeLibcallImpl<STPCPY>;
def stpncpy : RuntimeLibcallImpl<STPNCPY>;
def strcasecmp : RuntimeLibcallImpl<STRCASECMP>;
def strcat : RuntimeLibcallImpl<STRCAT>;
def strchr : RuntimeLibcallImpl<STRCHR>;
def strcmp : RuntimeLibcallImpl<STRCMP>;
def strcoll : RuntimeLibcallImpl<STRCOLL>;
def strcpy : RuntimeLibcallImpl<STRCPY>;
def strcspn : RuntimeLibcallImpl<STRCSPN>;
def strdup : RuntimeLibcallImpl<STRDUP>;
def strlcat : RuntimeLibcallImpl<STRLCAT>;
def strlcpy : RuntimeLibcallImpl<STRLCPY>;
def strlen : RuntimeLibcallImpl<STRLEN>;
def strncasecmp : RuntimeLibcallImpl<STRNCASECMP>;
def strncat : RuntimeLibcallImpl<STRNCAT>;
def strncmp : RuntimeLibcallImpl<STRNCMP>;
def strncpy : RuntimeLibcallImpl<STRNCPY>;
def strndup : RuntimeLibcallImpl<STRNDUP>;
def strnlen : RuntimeLibcallImpl<STRNLEN>;
def strpbrk : RuntimeLibcallImpl<STRPBRK>;
def strrchr : RuntimeLibcallImpl<STRRCHR>;
def strspn : RuntimeLibcallImpl<STRSPN>;
def strstr : RuntimeLibcallImpl<STRSTR>;
def strtod : RuntimeLibcallImpl<STRTOD>;
def strtof : RuntimeLibcallImpl<STRTOF>;
def strtok : RuntimeLibcallImpl<STRTOK>;
def strtok_r : RuntimeLibcallImpl<STRTOK_R>;
def strtol : RuntimeLibcallImpl<STRTOL>;
def strtold : RuntimeLibcallImpl<STRTOLD>;
def strtoll : RuntimeLibcallImpl<STRTOLL>;
def strtoul : RuntimeLibcallImpl<STRTOUL>;
def strtoull : RuntimeLibcallImpl<STRTOULL>;
def strxfrm : RuntimeLibcallImpl<STRXFRM>;
def system : RuntimeLibcallImpl<SYSTEM>;
def times : RuntimeLibcallImpl<TIMES>;
def tmpfile : RuntimeLibcallImpl<TMPFILE>;
def tmpfile64 : RuntimeLibcallImpl<TMPFILE64>;
def toascii : RuntimeLibcallImpl<TOASCII>;
def uname : RuntimeLibcallImpl<UNAME>;
def ungetc : RuntimeLibcallImpl<UNGETC>;
def unlink : RuntimeLibcallImpl<UNLINK>;
def unsetenv : RuntimeLibcallImpl<UNSETENV>;
def utime : RuntimeLibcallImpl<UTIME>;
def utimes : RuntimeLibcallImpl<UTIMES>;
def valloc : RuntimeLibcallImpl<VALLOC>;
def vec_calloc : RuntimeLibcallImpl<VEC_CALLOC>;
def vec_free : RuntimeLibcallImpl<VEC_FREE>;
def vec_malloc : RuntimeLibcallImpl<VEC_MALLOC>;
def vec_realloc : RuntimeLibcallImpl<VEC_REALLOC>;
def vfprintf : RuntimeLibcallImpl<VFPRINTF>;
def vfscanf : RuntimeLibcallImpl<VFSCANF>;
def vprintf : RuntimeLibcallImpl<VPRINTF>;
def vscanf : RuntimeLibcallImpl<VSCANF>;
def vsnprintf : RuntimeLibcallImpl<VSNPRINTF>;
def vsprintf : RuntimeLibcallImpl<VSPRINTF>;
def vsscanf : RuntimeLibcallImpl<VSSCANF>;
def wcslen : RuntimeLibcallImpl<WCSLEN>;
def write : RuntimeLibcallImpl<WRITE>;

//--------------------------------------------------------------------
// compiler-rt/libgcc but 64-bit only, not available by default
//--------------------------------------------------------------------

// Exist in libgcc and compiler-rt for 64-bit targets, or if
// COMPILER_RT_ENABLE_SOFTWARE_INT128.
defset list<RuntimeLibcallImpl> Int128RTLibcalls = {
  def __ashlti3 : RuntimeLibcallImpl<SHL_I128>;
  def __lshrti3 : RuntimeLibcallImpl<SRL_I128>;
  def __ashrti3 : RuntimeLibcallImpl<SRA_I128>;
  def __multi3 : RuntimeLibcallImpl<MUL_I128>;
}

//--------------------------------------------------------------------
// compiler-rt only, not available by default
//--------------------------------------------------------------------

defset list<RuntimeLibcallImpl> CompilerRTOnlyInt64Libcalls = {
  def __mulodi4 : RuntimeLibcallImpl<MULO_I64>;
}

defset list<RuntimeLibcallImpl> CompilerRTOnlyInt128Libcalls = {
  def __muloti4 : RuntimeLibcallImpl<MULO_I128>;
}

//--------------------------------------------------------------------
// Define implementation other libcalls
//--------------------------------------------------------------------

// TODO: Define other custom names targets use to override

// Not specified as of C23 but present in numerous implementations
defm sincos : LibmLibcallImpls;

// Exists in sun math library
defm sincospi : LibmLibcallImpls;

// Exists on Apple targets
def __exp10 : RuntimeLibcallImpl<EXP10_F64>;
def __exp10f : RuntimeLibcallImpl<EXP10_F32>;
def __sincos_stret : RuntimeLibcallImpl<SINCOS_STRET_F64>;
def __sincosf_stret : RuntimeLibcallImpl<SINCOS_STRET_F32>;

def __sincospi : RuntimeLibcallImpl<SINCOSPI_F64>;
def __sincospif : RuntimeLibcallImpl<SINCOSPI_F32>;

def bzero : RuntimeLibcallImpl<BZERO>;
def __bzero : RuntimeLibcallImpl<BZERO>;

// Exception handling
defset list<RuntimeLibcallImpl> DefaultExceptionHandlingLibcalls = {
  def _Unwind_Resume : RuntimeLibcallImpl<UNWIND_RESUME>;
  def _Unwind_RaiseException : RuntimeLibcallImpl<UNWIND_RAISE_EXCEPTION>;
  def __cxa_end_cleanup : RuntimeLibcallImpl<CXA_END_CLEANUP>;
}

defset list<RuntimeLibcallImpl> SjLjExceptionHandlingLibcalls = {
  def _Unwind_SjLj_Resume : RuntimeLibcallImpl<UNWIND_RESUME>;
  def _Unwind_SjLj_RaiseException
      : RuntimeLibcallImpl<UNWIND_RAISE_EXCEPTION>;
  def _Unwind_SjLj_Register : RuntimeLibcallImpl<UNWIND_REGISTER>;
  def _Unwind_SjLj_Unregister : RuntimeLibcallImpl<UNWIND_UNREGISTER>;
}

// Only used on wasm
def _Unwind_GetWasmLPadContext : RuntimeLibcallImpl<UNWIND_GET_WASM_LPAD_CONTEXT>;

// Used on OpenBSD
def __stack_smash_handler : RuntimeLibcallImpl<STACK_SMASH_HANDLER>;

def __riscv_flush_icache : RuntimeLibcallImpl<RISCV_FLUSH_ICACHE>;

def _chkstk : RuntimeLibcallImpl<STACK_PROBE>;
def _alloca : RuntimeLibcallImpl<STACK_PROBE>;

def __chkstk : RuntimeLibcallImpl<STACK_PROBE>;
def ___chkstk_ms : RuntimeLibcallImpl<STACK_PROBE>;
def __chkstk_arm64ec : RuntimeLibcallImpl<STACK_PROBE, "#__chkstk_arm64ec">;

def __security_check_cookie : RuntimeLibcallImpl<SECURITY_CHECK_COOKIE>;
def __security_check_cookie_arm64ec : RuntimeLibcallImpl<SECURITY_CHECK_COOKIE,
  "#__security_check_cookie_arm64ec">;

// Safe stack.
def __safestack_pointer_address : RuntimeLibcallImpl<SAFESTACK_POINTER_ADDRESS>;
def __safestack_unsafe_stack_ptr : RuntimeLibcallImpl<SAFESTACK_UNSAFE_STACK_PTR>;

// Exception personalities
def __gnat_eh_personality : RuntimeLibcallImpl<EH_PERSONALITY_GNU_Ada>;
def __gxx_personality_v0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_CXX>;
def __gxx_personality_seh0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_CXX>;
def __gxx_personality_sj0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_CXX_SjLj>;
def __gcc_personality_v0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_C>;
def __gcc_personality_seh0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_C>;
def __gcc_personality_sj0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_C_SjLj>;
def __objc_personality_v0 : RuntimeLibcallImpl<EH_PERSONALITY_GNU_ObjC>;
def _except_handler3 : RuntimeLibcallImpl<EH_PERSONALITY_MSVC_X86SEH>;
def _except_handler4 : RuntimeLibcallImpl<EH_PERSONALITY_MSVC_X86SEH>;
def __C_specific_handler : RuntimeLibcallImpl<EH_PERSONALITY_MSVC_TableSEH>;
def __CxxFrameHandler3 : RuntimeLibcallImpl<EH_PERSONALITY_MSVC_CXX>;
def ProcessCLRException : RuntimeLibcallImpl<EH_PERSONALITY_CoreCLR>;
def rust_eh_personality : RuntimeLibcallImpl<EH_PERSONALITY_Rust>;
def __gxx_wasm_personality_v0 : RuntimeLibcallImpl<EH_PERSONALITY_Wasm_CXX>;
def __xlcxx_personality_v1 : RuntimeLibcallImpl<EH_PERSONALITY_XL_CXX>;
def __zos_cxx_personality_v2 : RuntimeLibcallImpl<EH_PERSONALITY_ZOS_CXX>;

//===----------------------------------------------------------------------===//
// F128 libm Runtime Libcalls
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> LibmF128Libcalls = {
  def logf128 : RuntimeLibcallImpl<LOG_F128>;
  def log2f128 : RuntimeLibcallImpl<LOG2_F128>;
  def log10f128 : RuntimeLibcallImpl<LOG10_F128>;
  def expf128 : RuntimeLibcallImpl<EXP_F128>;
  def exp2f128 : RuntimeLibcallImpl<EXP2_F128>;
  def exp10f128 : RuntimeLibcallImpl<EXP10_F128>;
  def sinf128 : RuntimeLibcallImpl<SIN_F128>;
  def cosf128 : RuntimeLibcallImpl<COS_F128>;
  def tanf128 : RuntimeLibcallImpl<TAN_F128>;
  def tanhf128 : RuntimeLibcallImpl<TANH_F128>;
  def sincosf128 : RuntimeLibcallImpl<SINCOS_F128>;
  def powf128 : RuntimeLibcallImpl<POW_F128>;
  def fminf128 : RuntimeLibcallImpl<FMIN_F128>;
  def fmaxf128 : RuntimeLibcallImpl<FMAX_F128>;
  def fmodf128 : RuntimeLibcallImpl<REM_F128>;
  def sqrtf128 : RuntimeLibcallImpl<SQRT_F128>;
  def ceilf128 : RuntimeLibcallImpl<CEIL_F128>;
  def floorf128 : RuntimeLibcallImpl<FLOOR_F128>;
  def truncf128 : RuntimeLibcallImpl<TRUNC_F128>;
  def roundf128 : RuntimeLibcallImpl<ROUND_F128>;
  def lroundf128 : RuntimeLibcallImpl<LROUND_F128>;
  def llroundf128 : RuntimeLibcallImpl<LLROUND_F128>;
  def rintf128 : RuntimeLibcallImpl<RINT_F128>;
  def lrintf128 : RuntimeLibcallImpl<LRINT_F128>;
  def llrintf128 : RuntimeLibcallImpl<LLRINT_F128>;
  def nearbyintf128 : RuntimeLibcallImpl<NEARBYINT_F128>;
  def fmaf128 : RuntimeLibcallImpl<FMA_F128>;
  def frexpf128 : RuntimeLibcallImpl<FREXP_F128>;
  def cbrtf128 : RuntimeLibcallImpl<CBRT_F128>;
  def fminimumf128 : RuntimeLibcallImpl<FMINIMUM_F128>;
  def fmaximumf128 : RuntimeLibcallImpl<FMAXIMUM_F128>;
  def fminimum_numf128 : RuntimeLibcallImpl<FMINIMUM_NUM_F128>;
  def fmaximum_numf128 : RuntimeLibcallImpl<FMAXIMUM_NUM_F128>;
  def asinf128 : RuntimeLibcallImpl<ASIN_F128>;
  def acosf128 : RuntimeLibcallImpl<ACOS_F128>;
  def atanf128 : RuntimeLibcallImpl<ATAN_F128>;
  def atan2f128 : RuntimeLibcallImpl<ATAN2_F128>;
  def ldexpf128 : RuntimeLibcallImpl<LDEXP_F128>;
  def roundevenf128 : RuntimeLibcallImpl<ROUNDEVEN_F128>;
  def modff128 : RuntimeLibcallImpl<MODF_F128>;
  def sinhf128 : RuntimeLibcallImpl<SINH_F128>;
  def coshf128 : RuntimeLibcallImpl<COSH_F128>;
  def copysignf128 : RuntimeLibcallImpl<COPYSIGN_F128>;
}

defset list<RuntimeLibcallImpl> LibmF128FiniteLibcalls = {
  def __logf128_finite : RuntimeLibcallImpl<LOG_FINITE_F128>;
  def __log2f128_finite : RuntimeLibcallImpl<LOG2_FINITE_F128>;
  def __log10f128_finite : RuntimeLibcallImpl<LOG10_FINITE_F128>;
  def __expf128_finite : RuntimeLibcallImpl<EXP_FINITE_F128>;
  def __exp2f128_finite : RuntimeLibcallImpl<EXP2_FINITE_F128>;
  def __exp10f128_finite : RuntimeLibcallImpl<EXP10_FINITE_F128>;
  def __powf128_finite : RuntimeLibcallImpl<POW_FINITE_F128>;
}

//--------------------------------------------------------------------
// Global variable references
//--------------------------------------------------------------------

def __stack_chk_guard : RuntimeLibcallImpl<STACK_CHECK_GUARD>;

// Name used on OpenBSD
def __guard_local : RuntimeLibcallImpl<STACK_CHECK_GUARD>;

// Name used with Windows MSVC
def __security_cookie : RuntimeLibcallImpl<STACK_CHECK_GUARD>;

// Name used on AIX
def __ssp_canary_word : RuntimeLibcallImpl<STACK_CHECK_GUARD>;

//===----------------------------------------------------------------------===//
// Address Sanitizer Runtime Libcalls
//===----------------------------------------------------------------------===//

def ASAN_REGISTER_ELF_GLOBALS : NoUnwindLibcall<Void, [SizeT, SizeT, SizeT]>;
def ASAN_UNREGISTER_ELF_GLOBALS : NoUnwindLibcall<Void, [SizeT, SizeT, SizeT]>;
def ASAN_POISON_GLOBALS : NoUnwindLibcall<Void, [SizeT]>;
def ASAN_UNPOISON_GLOBALS : NoUnwindLibcall<Void>;
def ASAN_INIT : NoUnwindLibcall<Void>;

def ASAN_VERSION_MISMATCH_CHECK : NoUnwindLibcall<Void>;

def ASAN_PTR_CMP : NoUnwindLibcall<Void, [SizeT, SizeT]>;
def ASAN_PTR_SUB : NoUnwindLibcall<Void, [SizeT, SizeT]>;
def ASAN_HANDLE_NO_RETURN : NoUnwindLibcall<Void>;

def ASAN_ALLOCA_POISON : NoUnwindLibcall<Void, [SizeT, SizeT]>;
def ASAN_ALLOCAS_UNPOISON : NoUnwindLibcall<Void, [SizeT, SizeT]>;

def ASAN_POISON_STACK_MEMORY : NoUnwindLibcall<Void, [SizeT, SizeT]>;
def ASAN_UNPOISON_STACK_MEMORY : NoUnwindLibcall<Void, [SizeT, SizeT]>;


def __asan_register_elf_globals : RuntimeLibcallImpl<ASAN_REGISTER_ELF_GLOBALS>;
def __asan_unregister_elf_globals
    : RuntimeLibcallImpl<ASAN_UNREGISTER_ELF_GLOBALS>;

foreach Ver = [ 8, 9 ] in {
  def __asan_version_mismatch_check_v#Ver :
    RuntimeLibcallImpl<ASAN_VERSION_MISMATCH_CHECK>;
}

foreach TypeStr = [ "store", "load" ] in {
  foreach ExpStr = [ "exp_", "" ] in {
    foreach EndingStr = [ "_noabort", "" ] in {
      def ASAN_REPORT_#!toupper(ExpStr#TypeStr#"_n"#EndingStr)
          : NoUnwindLibcall<Void, !if(!empty(ExpStr), [SizeT, SizeT],
                                      [SizeT, SizeT, UInt32])>;
    }
  }
}

def __asan_alloca_poison : RuntimeLibcallImpl<ASAN_ALLOCA_POISON>;
def __asan_allocas_unpoison : RuntimeLibcallImpl<ASAN_ALLOCAS_UNPOISON>;

def __asan_poison_stack_memory : RuntimeLibcallImpl<ASAN_POISON_STACK_MEMORY>;
def __asan_unpoison_stack_memory
    : RuntimeLibcallImpl<ASAN_UNPOISON_STACK_MEMORY>;

defset list<RuntimeLibcallImpl> AsanImpls = {
  def __asan_before_dynamic_init : RuntimeLibcallImpl<ASAN_POISON_GLOBALS>;
  def __asan_after_dynamic_init : RuntimeLibcallImpl<ASAN_UNPOISON_GLOBALS>;
  def __asan_init : RuntimeLibcallImpl<ASAN_INIT>;
  def __sanitizer_ptr_cmp : RuntimeLibcallImpl<ASAN_PTR_CMP>;
  def __sanitizer_ptr_sub : RuntimeLibcallImpl<ASAN_PTR_SUB>;
  def __asan_handle_no_return : RuntimeLibcallImpl<ASAN_HANDLE_NO_RETURN>;

  foreach TypeStr = [ "store", "load" ] in {
    foreach ExpStr = [ "exp_", "" ] in {
      foreach EndingStr = [ "_noabort", "" ] in {
        // The runtime does not provide the exp variants of the noabort
        // reports.
        if !or(!empty(ExpStr), !empty(EndingStr)) then
          def __asan_report_#ExpStr#TypeStr#"_n"#EndingStr
              : RuntimeLibcallImpl<!cast<RuntimeLibcall>(
                    "ASAN_REPORT_"#!toupper(ExpStr#TypeStr#"_n"#EndingStr))>;
      }
    }
  }
}

// Targets with an AddressSanitizer runtime in compiler-rt.
defvar AsanArches = (any_of IsX86, IsAArch64, IsARM, IsThumb, IsRISCV64, IsMIPS,
                            IsPPC64, IsSystemZ, IsSPARC, IsHexagon,
                            IsLoongArch64);
defvar AsanOSes = (any_of IsOSLinux, IsOSDarwin, IsOSFreeBSD, IsOSNetBSD,
                          IsOSFuchsia, IsOSSolaris, IsOSHaiku, IsOSWindows);

// The Windows runtime is only built for x86. MSVC, AMDGPU, Emscripten and the
// PlayStation SDK provide their own runtimes.
def isAsanSupported : RuntimeLibcallAvailability<(any_of
  (all_of AsanArches, AsanOSes, (any_of IsX86, (not IsOSWindows)),
          (not IsWindowsCygwinEnv)),
  (all_of IsWindowsMSVCEnv, IsAArch64), IsAMDGPU, IsOSEmscripten, IsPS)>;

// 32-bit Android uses a different ABI version.
def isAndroid32 : RuntimeLibcallAvailability<
    (all_of IsAndroid, (not IsArch64Bit))>;
def isNotAndroid32 : RuntimeLibcallAvailability<
    (any_of (not IsAndroid), IsArch64Bit)>;
def isOSBinFormatELF : RuntimeLibcallAvailability<(all_of IsOSBinFormatELF)>;
def isNotAMDGPU : RuntimeLibcallAvailability<(not IsAMDGPU)>;

def AsanRuntime : LibcallLibrary<"clang_rt.asan",
  (add AsanImpls,
       LibcallImpls<(add __asan_register_elf_globals,
                         __asan_unregister_elf_globals), isOSBinFormatELF>,
       // The AMDGPU runtime does not support stack instrumentation.
       LibcallImpls<(add __asan_alloca_poison, __asan_allocas_unpoison,
                         __asan_poison_stack_memory,
                         __asan_unpoison_stack_memory), isNotAMDGPU>,
       LibcallImpls<(add __asan_version_mismatch_check_v8), isNotAndroid32>,
       LibcallImpls<(add __asan_version_mismatch_check_v9), isAndroid32>),
  isAsanSupported>;

//===----------------------------------------------------------------------===//
// Common Libcall Sets
//===----------------------------------------------------------------------===//

defvar ExceptionModelCalls = (add
  LibcallImpls<(add __cxa_end_cleanup),
               ExceptionModelIsNotNone>,
  LibcallImpls<(add _Unwind_Resume, _Unwind_RaiseException),
               ExceptionModelHasUnwindResume>,
  LibcallImpls<(add SjLjExceptionHandlingLibcalls),
               ExceptionModelIsSjLj>
);

// The unwinder runtime, libunwind or libgcc_eh. Its members are selected by the
// module's exception model.
def ExceptionRuntime : LibcallLibrary<"unwind", ExceptionModelCalls>;

defvar GnuPersonalities = (add
  LibcallImpls<(add __gcc_personality_v0), ExceptionModelHasItaniumPersonality>,
  LibcallImpls<(add __gcc_personality_sj0), ExceptionModelIsSjLj>,
  LibcallImpls<(add __gcc_personality_seh0), ExceptionModelIsWinEH>
);

def isNotWindowsMSVCEnvironment
  : RuntimeLibcallAvailability<(not IsWindowsMSVCEnv)>;

// The C language personality, provided by compiler-rt or libgcc_eh.
def CompilerRtPersonality : LibcallLibrary<"compiler-rt", GnuPersonalities,
                                           isNotWindowsMSVCEnvironment>;

def isOSzOS : RuntimeLibcallAvailability<(all_of IsOSzOS)>;
def isAIX : RuntimeLibcallAvailability<(all_of IsOSAIX)>;
def isWindowsX86_32 : RuntimeLibcallAvailability<
  (all_of IsOSWindows, IsX86_32)>;
def isWindowsNotX86_32 : RuntimeLibcallAvailability<
  (all_of IsOSWindows, (not IsX86_32))>;

// The C++ ABI library, libc++abi or libsupc++.
def CXXABIRuntime : LibcallLibrary<"libc++abi", (add
  LibcallImpls<(add __gxx_personality_v0), ExceptionModelHasItaniumPersonality>,
  LibcallImpls<(add __gxx_personality_sj0), ExceptionModelIsSjLj>,
  LibcallImpls<(add __gxx_personality_seh0), ExceptionModelIsWinEH>,
  LibcallImpls<(add __gxx_wasm_personality_v0), ExceptionModelIsWasm>,
  LibcallImpls<(add __xlcxx_personality_v1), isAIX>,
  LibcallImpls<(add __zos_cxx_personality_v2), isOSzOS>)>;

// The Visual C++ runtime.
def VCRuntime : LibcallLibrary<"vcruntime", (add
  LibcallImpls<(add _except_handler3, _except_handler4), isWindowsX86_32>,
  LibcallImpls<(add __C_specific_handler), isWindowsNotX86_32>,
  LibcallImpls<(add __CxxFrameHandler3), isWindowsMSVCEnvironment>)>;

def ObjCRuntime : LibcallLibrary<"libobjc", (add __objc_personality_v0)>;
def AdaRuntime : LibcallLibrary<"libgnat", (add __gnat_eh_personality)>;
def RustRuntime : LibcallLibrary<"libstd-rust", (add rust_eh_personality)>;
def CoreCLRRuntime : LibcallLibrary<"coreclr", (add ProcessCLRException)>;

// Width-specific slices of the compiler-rt/libgcc body. The core definition
// contains the integer, f32, f64 and f128 helpers, while the f80 and ppcf128
// slices are added separately.
defvar CompilerRtLibgccImpls_f80 =
    !filter(entry, CompilerRtLibgccImpls,
            !match(!cast<string>(entry.Provides), "F80"));

defvar CompilerRtLibgccImpls_ppcf128 =
    !filter(entry, CompilerRtLibgccImpls,
            !match(!cast<string>(entry.Provides), "PPCF128"));

defvar CompilerRtLibgccImpls_core =
    !listremove(
      !listremove(CompilerRtLibgccImpls, CompilerRtLibgccImpls_f80),
                  CompilerRtLibgccImpls_ppcf128);


// TODO: Guessing sincospi added at same time as sincos_stret
defvar DarwinSinCosStret = LibcallImpls<(add __sincosf_stret, __sincos_stret,
                                             __sincospif, __sincospi,
                                             __sincospif_stret, __sincospi_stret,
                                             __sinpif, __sinpi, __cospif, __cospi),
                                        darwinHasSinCosStret>;
defvar DarwinExp10 = LibcallImpls<(add __exp10f, __exp10), darwinHasExp10>;

defvar DarwinMemsetPattern = LibcallImpls<(add memset_pattern4,
                                               memset_pattern8,
                                               memset_pattern16),
                                               darwinHasMemsetPattern>;

defvar MacOSUnlockedIO = LibcallImpls<(add
  getc_unlocked, getchar_unlocked, putc_unlocked, putchar_unlocked),
  isMacOSX>;

defvar SecurityCheckCookieIfWinMSVC =
    LibcallImpls<(add __security_check_cookie, __security_cookie),
                 isWindowsMSVCOrItaniumEnvironment>;

// The Windows CRT security cookie and stack probes are part of libc. UEFI
// follows the Windows ARM64 ABI and uses the same stack probe helper.
def isWindowsAArch64NotArm64EC : RuntimeLibcallAvailability<
  (all_of IsOSWindowsOrUEFI, IsAArch64, (not IsWindowsArm64EC))>;
def isWindowsARM : RuntimeLibcallAvailability<
  (all_of IsOSWindows, (any_of IsARM, IsThumb))>;
def WindowsCRTLibc : LibcallLibrary<"libc", (add SecurityCheckCookieIfWinMSVC)>;
def WindowsCRTLibcAArch64 : LibcallLibrary<"libc",
  (add __chkstk), isWindowsAArch64NotArm64EC>;
def WindowsCRTLibcARM : LibcallLibrary<"libc", (add __chkstk), isWindowsARM>;

defvar LibmHasSincoslF128 =
    LibcallImpls<(add sincosl), isLongDoubleF128AndHasSinCos>;

defvar LibmHasExp10F32 = LibcallImpls<(add exp10f), hasExp10>;
defvar LibmHasExp10F64 = LibcallImpls<(add exp10), hasExp10>;

defvar LibmHasFrexpF32 = LibcallImpls<(add frexpf), isNotOSWindowsOrIsCygwinMinGW>;
defvar LibmHasLdexpF32 = LibcallImpls<(add ldexpf), isNotOSWindowsOrIsCygwinMinGW>;

defvar has__stack_chk_fail = LibcallImpls<(add __stack_chk_fail), hasStackChkFail>;
defvar has__stack_chk_guard =
    LibcallImpls<(add __stack_chk_guard), hasStackChkFail>;
defvar has__stack_smash_handler = LibcallImpls<(add __stack_smash_handler), isOSOpenBSD>;
defvar has___guard_local = LibcallImpls<(add __guard_local), isOSOpenBSD>;

defvar DefaultStackProtector = (add has__stack_chk_fail, has__stack_chk_guard,
    has__stack_smash_handler, has___guard_local);

// The SafeStack runtime globals live in compiler-rt and apply only to targets
// supporting the SafeStack pass. __safestack_pointer_address is further limited
// to Android.
def isSafeStackArch : RuntimeLibcallAvailability<(any_of
    IsAArch64, IsARM, IsThumb, IsHexagon, IsRISCV, IsSPARC, IsX86,
    IsMIPS, IsLoongArch, IsVE, IsBPF, IsArchCSKY, IsArchArc, IsArchM68k,
    IsArchXtensa, (all_of IsSystemZ, (not IsOSzOS)),
    (all_of IsPPC64, IsOSLinux))>;

def isSafeStackPointerAddress : RuntimeLibcallAvailability<
    (all_of (any_of IsAArch64, IsARM, IsThumb, IsX86), IsAndroid)>;

def SafeStackRuntime : LibcallLibrary<"compiler-rt",
  (add __safestack_unsafe_stack_ptr,
       LibcallImpls<(add __safestack_pointer_address),
                    isSafeStackPointerAddress>), isSafeStackArch>;

//===----------------------------------------------------------------------===//
// libm provider library
//===----------------------------------------------------------------------===//

// The long double slice of the libm body. The core holds the f32 and f64
// functions, as well as the complex and fenv entries.
defvar LibmCoreImpls_ldbl =
    !filter(entry, LibmCoreImpls, !isa<LongDoubleLibcallImpl>(entry));
defvar LibmCoreImpls_core = !listremove(LibmCoreImpls, LibmCoreImpls_ldbl);

// The Windows math runtime lacks frexp/ldexp except for f64, so the other widths
// are pulled out of the slices and re-added under a Windows guard.
defvar LibmFrexpLdexpF32 = [frexpf, ldexpf];
defvar LibmFrexpLdexpLDbl = [frexpl, ldexpl];

// exp10 is missing from many math runtimes. Darwin uses __exp10 instead.
defvar LibmExp10F32F64 = [exp10f, exp10];
defvar LibmExp10LDbl = [exp10l];

// C89 only specified the double math functions. The 32-bit x86 MSVC
// math runtime does not have the float versions of them (only inline
// wrappers in the headers) frexpf and ldexpf are missing from every
// Windows runtime and are handled separately.
defvar LibmC89F32 = [acosf, asinf, atan2f, atanf, ceilf, cosf, coshf, expf,
                     floorf, fmodf, log10f, logf, modff, powf, sinf, sinhf,
                     sqrtf, tanf, tanhf];

defvar LibmFiniteLDbl =
    !filter(entry, LibmFiniteImpls, !isa<LongDoubleLibcallImpl>(entry));
defvar LibmFiniteF32F64 = !listremove(LibmFiniteImpls, LibmFiniteLDbl);

defvar LibmC23RoundEvenLDbl =
    !filter(entry, LibmC23RoundEvenImpls, !isa<LongDoubleLibcallImpl>(entry));
defvar LibmC23RoundEvenF32F64 =
    !listremove(LibmC23RoundEvenImpls, LibmC23RoundEvenLDbl);

defvar LibmC23MinMaxLDbl =
    !filter(entry, LibmC23MinMaxImpls, !isa<LongDoubleLibcallImpl>(entry));
defvar LibmC23MinMaxF32F64 =
    !listremove(LibmC23MinMaxImpls, LibmC23MinMaxLDbl);

// The functions with no restrictions beyond the long double format. Everything
// removed here is re-added in LibmImpls under its own availability predicate.
defvar LibmCommonImpls_core =
    !listremove(LibmCoreImpls_core,
                !listconcat(LibmFrexpLdexpF32, LibmExp10F32F64,
                            LibmC89F32));
defvar LibmCommonImpls_ldbl =
    !listremove(!listremove(LibmCoreImpls_ldbl, LibmFrexpLdexpLDbl),
                LibmExp10LDbl);

def isLongDoubleWideNotWinMath : RuntimeLibcallAvailability<
  (all_of (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128),
          (any_of (not IsOSWindows), IsOSCygMing))>;
def isLongDoubleF128NotWinMath : RuntimeLibcallAvailability<
  (all_of IsLongDoubleF128, (any_of (not IsOSWindows), IsOSCygMing))>;

def isNotX86_32WindowsMSVCOrItanium : RuntimeLibcallAvailability<
  (not (all_of IsX86_32, (any_of IsWindowsMSVCEnv, IsWindowsItaniumEnv)))>;
def isGlibc : RuntimeLibcallAvailability<(all_of IsGlibc)>;
def isLongDoubleWideAndGlibc : RuntimeLibcallAvailability<
  (all_of (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128),
          IsGlibc)>;

defvar LibmLacksC23 =
    (any_of IsOSBSD, IsPS, IsMusl, IsAndroid, IsWindowsCRT);
defvar HasC23RoundEven = (not LibmLacksC23);

// FreeBSD 15.2 added the fmaximum and fminimum families, but not roundeven.
defvar HasC23MinMax =
    (any_of HasC23RoundEven, (all_of IsOSFreeBSD, OSVersionAtLeast<15, 2>));
defvar IsLongDoubleWide =
    (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128);

def hasC23RoundEven : RuntimeLibcallAvailability<HasC23RoundEven>;
def hasC23MinMax : RuntimeLibcallAvailability<HasC23MinMax>;
def isLongDoubleWideAndHasC23RoundEven
  : RuntimeLibcallAvailability<(all_of IsLongDoubleWide, HasC23RoundEven)>;
def isLongDoubleWideAndHasC23MinMax
  : RuntimeLibcallAvailability<(all_of IsLongDoubleWide, HasC23MinMax)>;

def isLongDoubleWideAndHasExp10 : RuntimeLibcallAvailability<
  (all_of (any_of IsLongDoubleX87, IsLongDoubleF128, IsLongDoublePPCF128),
          HasExp10)>;
def isLongDoubleF128AndHasExp10 : RuntimeLibcallAvailability<
  (all_of IsLongDoubleF128, HasExp10)>;

// The libm body shared by every libm variant. The `l`-suffixed functions are
// selected by the module's long double format.
defvar LibmImpls =
  (add LibmCommonImpls_core,
       LibcallImpls<(add LibmFrexpLdexpF32), isNotOSWindowsOrIsCygwinMinGW>,
       LibcallImpls<(add LibmExp10F32F64), hasExp10>,
       LibcallImpls<(add LibmCommonImpls_ldbl), isLongDoubleWide>,
       LibcallImpls<(add LibmFrexpLdexpLDbl), isLongDoubleWideNotWinMath>,
       LibcallImpls<(add LibmExp10LDbl), isLongDoubleWideAndHasExp10>,
       LibcallImpls<(add LibmC89F32), isNotX86_32WindowsMSVCOrItanium>,
       LibcallImpls<(add LibmFiniteF32F64), isGlibc>,
       LibcallImpls<(add LibmFiniteLDbl), isLongDoubleWideAndGlibc>,
       LibcallImpls<(add LibmC23RoundEvenF32F64), hasC23RoundEven>,
       LibcallImpls<(add LibmC23RoundEvenLDbl),
                    isLongDoubleWideAndHasC23RoundEven>,
       LibcallImpls<(add LibmC23MinMaxF32F64), hasC23MinMax>,
       LibcallImpls<(add LibmC23MinMaxLDbl), isLongDoubleWideAndHasC23MinMax>,
       LibcallImpls<(add sincosf, sincos), hasSinCos>,
       LibcallImpls<(add sincosl), isLongDoubleWideAndHasSinCos>);

def Libm : LibcallLibrary<"libm", LibmImpls>;

//===----------------------------------------------------------------------===//
// Generic compiler-rt / libgcc and libc provider libraries
//===----------------------------------------------------------------------===//

// MSVCRT lacks __powisf2 and __powidf2.
defvar CompilerRtPowiF32F64 = [__powisf2, __powidf2];
defvar CompilerRtLibgccImpls_core_noPowi =
    !listremove(CompilerRtLibgccImpls_core, CompilerRtPowiF32F64);

// The compiler builtins runtime, compiler-rt or libgcc.
def CompilerRtLibgcc : LibcallLibrary<"compiler-rt",
  (add CompilerRtLibgccImpls_core_noPowi,
       LibcallImpls<(add CompilerRtPowiF32F64), isNotOSMSVCRT>,
       LibcallImpls<(add CompilerRtLibgccImpls_f80), isX86>,
       LibcallImpls<(add CompilerRtLibgccImpls_ppcf128), isLongDoublePPCF128>,
       LibcallImpls<(add Int128RTLibcalls), isArch64Bit>)>;

// The `__atomic_*' runtime: GCC's libatomic, or compiler-rt's clang_rt.atomic.
def Libatomic : LibcallLibrary<"libatomic", (add LibatomicImpls)>;

def LLVMClientRuntime : LibcallLibrary<"llvm-client-runtime",
  (add LLVMClientRuntimeImpls)>;

def Libc : LibcallLibrary<"libc",
  (add LibcCoreImpls, LibcallImpls<(add access), isOSLinux>)>;

// PPC and SPARC provide their own stack protector, and XCore has none.
def isStackProtectorDefault : RuntimeLibcallAvailability<
    (all_of (not IsPPC), (not IsSPARC), (not IsXCore))>;

// The glibc-style stack protector.
def DefaultStackProtectorLibc : LibcallLibrary<"libc", DefaultStackProtector> {
  let Pred = isStackProtectorDefault;
}

// Darwin variants of libm and libc. These merge by name into the generic
// libraries, so only the Darwin extras are emitted under the isOSDarwin guard.
def DarwinLibm : LibcallLibrary<"libm",
  (add LibmImpls, DarwinExp10, DarwinSinCosStret)> {
  let Pred = isOSDarwin;
}
def DarwinLibc : LibcallLibrary<"libc",
  (add LibcCoreImpls, LibcallImpls<(add bzero), isOSDarwin>,
       DarwinMemsetPattern, MacOSUnlockedIO)> {
  let Pred = isOSDarwin;
}

//===----------------------------------------------------------------------===//
// Objective-C Runtime Libcalls
//===----------------------------------------------------------------------===//

def objc_autorelease : RuntimeLibcallImpl<OBJC_AUTORELEASE>;
def objc_autoreleasePoolPop : RuntimeLibcallImpl<OBJC_AUTORELEASEPOOLPOP>;
def objc_autoreleasePoolPush : RuntimeLibcallImpl<OBJC_AUTORELEASEPOOLPUSH>;
def objc_autoreleaseReturnValue : RuntimeLibcallImpl<OBJC_AUTORELEASERETURNVALUE>;
def objc_copyWeak : RuntimeLibcallImpl<OBJC_COPYWEAK>;
def objc_destroyWeak : RuntimeLibcallImpl<OBJC_DESTROYWEAK>;
def objc_initWeak : RuntimeLibcallImpl<OBJC_INITWEAK>;
def objc_loadWeak : RuntimeLibcallImpl<OBJC_LOADWEAK>;
def objc_loadWeakRetained : RuntimeLibcallImpl<OBJC_LOADWEAKRETAINED>;
def objc_moveWeak : RuntimeLibcallImpl<OBJC_MOVEWEAK>;
def objc_release : RuntimeLibcallImpl<OBJC_RELEASE>;
def objc_retain : RuntimeLibcallImpl<OBJC_RETAIN>;
def objc_retainAutorelease : RuntimeLibcallImpl<OBJC_RETAINAUTORELEASE>;
def objc_retainAutoreleaseReturnValue : RuntimeLibcallImpl<OBJC_RETAINAUTORELEASERETURNVALUE>;
def objc_retainAutoreleasedReturnValue : RuntimeLibcallImpl<OBJC_RETAINAUTORELEASEDRETURNVALUE>;
def objc_claimAutoreleasedReturnValue : RuntimeLibcallImpl<OBJC_CLAIMAUTORELEASEDRETURNVALUE>;
def objc_retainBlock : RuntimeLibcallImpl<OBJC_RETAINBLOCK>;
def objc_storeStrong : RuntimeLibcallImpl<OBJC_STORESTRONG>;
def objc_storeWeak : RuntimeLibcallImpl<OBJC_STOREWEAK>;
def objc_unsafeClaimAutoreleasedReturnValue : RuntimeLibcallImpl<OBJC_UNSAFECLAIMAUTORELEASEDRETURNVALUE>;
def objc_retainedObject : RuntimeLibcallImpl<OBJC_RETAINEDOBJECT>;
def objc_unretainedObject : RuntimeLibcallImpl<OBJC_UNRETAINEDOBJECT>;
def objc_unretainedPointer : RuntimeLibcallImpl<OBJC_UNRETAINEDPOINTER>;
def objc_retain_autorelease : RuntimeLibcallImpl<OBJC_RETAIN_AUTORELEASE>;
def objc_sync_enter : RuntimeLibcallImpl<OBJC_SYNC_ENTER>;
def objc_sync_exit : RuntimeLibcallImpl<OBJC_SYNC_EXIT>;

//===----------------------------------------------------------------------===//
// AArch64 Runtime Libcalls
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> AArch64LibcallImpls = {
  foreach MemSize = [1, 2, 4, 8, 16] in {
    defm __aarch64_cas#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_CAS"#MemSize>;
  }

  foreach MemSize = [1, 2, 4, 8] in {
    defm __aarch64_swp#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_SWP"#MemSize>;
    defm __aarch64_ldadd#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_LDADD"#MemSize>;
    defm __aarch64_ldset#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_LDSET"#MemSize>;
    defm __aarch64_ldclr#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_LDCLR"#MemSize>;
    defm __aarch64_ldeor#MemSize
        : AtomicOrderSizeLibcallImpl<"OUTLINE_ATOMIC_LDEOR"#MemSize>;
  }

  def __arm_sc_memcpy : RuntimeLibcallImpl<SC_MEMCPY>;
  def __arm_sc_memmove : RuntimeLibcallImpl<SC_MEMMOVE>;
  def __arm_sc_memset : RuntimeLibcallImpl<SC_MEMSET>;
  def __arm_sc_memchr : RuntimeLibcallImpl<SC_MEMCHR>;
} // End AArch64LibcallImpls

def __arm_sme_state : RuntimeLibcallImpl<SMEABI_SME_STATE>;
def __arm_tpidr2_save : RuntimeLibcallImpl<SMEABI_TPIDR2_SAVE>;
def __arm_za_disable : RuntimeLibcallImpl<SMEABI_ZA_DISABLE>;
def __arm_tpidr2_restore : RuntimeLibcallImpl<SMEABI_TPIDR2_RESTORE>;
def __arm_get_current_vg : RuntimeLibcallImpl<SMEABI_GET_CURRENT_VG>;
def __arm_sme_state_size : RuntimeLibcallImpl<SMEABI_SME_STATE_SIZE>;
def __arm_sme_save : RuntimeLibcallImpl<SMEABI_SME_SAVE>;
def __arm_sme_restore : RuntimeLibcallImpl<SMEABI_SME_RESTORE>;

def SMEABI_LibCalls_PreserveMost_From_X0 : LibcallsWithCC<(add
  __arm_tpidr2_save,
  __arm_za_disable,
  __arm_tpidr2_restore),
  SMEABI_PreserveMost_From_X0>;

def SMEABI_LibCalls_PreserveMost_From_X1 : LibcallsWithCC<(add
  __arm_get_current_vg,
  __arm_sme_state_size,
  __arm_sme_save,
  __arm_sme_restore),
  SMEABI_PreserveMost_From_X1>;

def SMEABI_LibCalls_PreserveMost_From_X2 : LibcallsWithCC<(add
  __arm_sme_state),
  SMEABI_PreserveMost_From_X2>;

def isAArch64_ExceptArm64EC
    : RuntimeLibcallAvailability<(all_of IsAArch64, (not IsWindowsArm64EC))>;

// The Arm SME ABI support routines ship in their own runtime, libsme.
def AArch64SMERuntime : LibcallLibrary<"sme",
  (add SMEABI_LibCalls_PreserveMost_From_X0,
       SMEABI_LibCalls_PreserveMost_From_X1,
       SMEABI_LibCalls_PreserveMost_From_X2),
  isAArch64_ExceptArm64EC>;
def isWindowsArm64EC : RuntimeLibcallAvailability<(all_of IsWindowsArm64EC)>;

// frexpl/ldexpl/exp10l are added separately based on the Target Triple.
defvar AArch64LongDoubleF128Body =
    !listremove(LibmCoreImpls_ldbl, [frexpl, ldexpl, exp10l]);

// AArch64 libm extras.
def AArch64Libm : LibcallLibrary<"libm",
  (add LibmHasFrexpF32, LibmHasLdexpF32, LibmHasSincoslF128,
       // The l-suffixed libm functions are fp128 only when long double is.
       LibcallImpls<(add frexpl, ldexpl), isLongDoubleF128NotWinMath>,
       LibcallImpls<(add AArch64LongDoubleF128Body), isLongDoubleF128>,
       LibmHasExp10F32, LibmHasExp10F64,
       // exp10l is fp128 only when long double is.
       LibcallImpls<(add exp10l), isLongDoubleF128AndHasExp10>),
  isAArch64_ExceptArm64EC>;

// AArch64 outline atomics and streaming-mode mem* helpers.
def AArch64OutlineAtomics : LibcallLibrary<"compiler-rt",
  (add AArch64LibcallImpls),
  isAArch64_ExceptArm64EC>;

def AArch64SystemLibrary : SystemRuntimeLibrary<isAArch64_ExceptArm64EC,
  ["compiler-rt", "libatomic", "llvm-client-runtime", "libm", "libc", "unwind",
   "sme", "clang_rt.asan"]>;

// The Windows runtime lacks the f32 and f64 powi helpers, and frexpf/ldexpf.
defvar Arm64ECCompilerRtImpls =
    !listremove(CompilerRtLibgccImpls_core,
                !listremove(PowiLibcallImpls, [__powitf2_f128, __powitf2_ppc128]));
defvar Arm64ECLibmImpls = !listremove(LibmCoreImpls_core, LibmFrexpLdexpF32);

// Prepend a # to every name
defset list<RuntimeLibcallImpl> WinArm64ECDefaultRuntimeLibcallImpls = {
  foreach libcall = !listconcat(Arm64ECCompilerRtImpls, Arm64ECLibmImpls,
                                LibcCoreImpls) in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }

  foreach libcall = AArch64LibcallImpls in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }
}

defset list<RuntimeLibcallImpl> WinArm64ECLibatomicImpls = {
  foreach libcall = LibatomicImpls in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }
}

defset list<RuntimeLibcallImpl> WinArm64ECLLVMClientRuntimeImpls = {
  foreach libcall = LLVMClientRuntimeImpls in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }
}

def arm64ec___stack_chk_fail : DuplicateLibcallImplWithPrefix<__stack_chk_fail, "#">;

defset list<RuntimeLibcallImpl> WinArm64ECDefaultExceptionHandlingLibcalls = {
  foreach libcall = DefaultExceptionHandlingLibcalls in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }
}

defset list<RuntimeLibcallImpl> WinArm64ECSjLjExceptionHandlingLibcalls = {
  foreach libcall = SjLjExceptionHandlingLibcalls in {
    def arm64ec_#libcall : DuplicateLibcallImplWithPrefix<libcall, "#">;
  }
}

defvar ExceptionModelCallsArm64EC = (add
  LibcallImpls<(add arm64ec___cxa_end_cleanup),
               ExceptionModelIsNotNone>,
  LibcallImpls<(add arm64ec__Unwind_Resume, arm64ec__Unwind_RaiseException),
               ExceptionModelHasUnwindResume>,
  LibcallImpls<(add WinArm64ECSjLjExceptionHandlingLibcalls),
               ExceptionModelIsSjLj>
);

// arm64ec uses '#'-prefixed variants of the libc and unwind symbols.
def Arm64ECLibc : LibcallLibrary<"libc",
  (add AvailableIf<arm64ec___stack_chk_fail, hasStackChkFail>,
       AvailableIf<__stack_chk_guard, hasStackChkFail>,
       LibcallImpls<(add __security_check_cookie_arm64ec, __security_cookie),
                    isWindowsMSVCEnvironment>,
       __chkstk_arm64ec),
  isWindowsArm64EC> {
  // Isolated to save space, rather than merging with the generic libc
  // and excluding all of its normal unprefixed symbols.
  let Isolated = true;
}

def Arm64ECExceptionRuntime : LibcallLibrary<"unwind",
  ExceptionModelCallsArm64EC, isWindowsArm64EC> {
  let Isolated = true;
}

// '#'-prefixed compiler-rt builtins and AArch64 outline atomics.
def Arm64ECRuntime : LibcallLibrary<"compiler-rt",
  (add WinArm64ECDefaultRuntimeLibcallImpls), isWindowsArm64EC> {
  let Isolated = true;
}

def Arm64ECLibatomic : LibcallLibrary<"libatomic",
  (add WinArm64ECLibatomicImpls), isWindowsArm64EC> {
  let Isolated = true;
}

def Arm64ECLLVMClientRuntime : LibcallLibrary<"llvm-client-runtime",
  (add WinArm64ECLLVMClientRuntimeImpls), isWindowsArm64EC> {
  let Isolated = true;
}

def WindowsARM64ECSystemLibrary
    : SystemRuntimeLibrary<isWindowsArm64EC,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libc", "unwind"]>;

//===----------------------------------------------------------------------===//
// AMDGPU Runtime Libcalls
//===----------------------------------------------------------------------===//

def isAMDGPU : RuntimeLibcallAvailability<(all_of IsAMDGPU)>;

def __llvm_profile_instrument_gpu : RuntimeLibcallImpl<PROFILE_INSTRUMENT_GPU>;
def __llvm_profile_sampling_gpu : RuntimeLibcallImpl<PROFILE_SAMPLING_GPU>;

// The GPU profiling runtime, which is separate from the compiler-rt builtins.
def AMDGPUProfileRt : LibcallLibrary<"compiler-rt-profile",
  (add __llvm_profile_instrument_gpu, __llvm_profile_sampling_gpu), isAMDGPU>;

def AMDGPUSystemLibrary
    : SystemRuntimeLibrary<isAMDGPU, ["compiler-rt-profile", "clang_rt.asan"]>;

//===----------------------------------------------------------------------===//
// ARM Runtime Libcalls
//===----------------------------------------------------------------------===//

def isTargetAEABIAndAAPCS_ABI
    : RuntimeLibcallAvailability<(all_of IsTargetAEABI, IsAAPCS_ABI)>;

defvar HasAEABILibcallsDag =
  (any_of IsTargetAEABI, IsTargetGNUAEABI, IsTargetMuslAEABI,
          IsOSFuchsia, IsAndroid);

def hasAEABILibcalls : RuntimeLibcallAvailability<HasAEABILibcallsDag>;

def hasAEABILibcallsAndAAPCS_ABI : RuntimeLibcallAvailability<
  (all_of (any_of IsTargetAEABI, IsTargetGNUAEABI, IsTargetMuslAEABI,
                  IsOSFuchsia, IsAndroid),
          IsAAPCS_ABI)>;

// if (isTargetMachO()) {
// if (Subtarget->isThumb() && Subtarget->hasVFP2Base() &&
//  Subtarget->hasARMOps() && !Subtarget->useSoftFloat()) {

def __addsf3vfp : RuntimeLibcallImpl<ADD_F32>;
def __subsf3vfp : RuntimeLibcallImpl<SUB_F32>;
def __mulsf3vfp : RuntimeLibcallImpl<MUL_F32>;
def __divsf3vfp : RuntimeLibcallImpl<DIV_F32>;

// Double-precision floating-point arithmetic.
def __adddf3vfp : RuntimeLibcallImpl<ADD_F64>;
def __subdf3vfp : RuntimeLibcallImpl<SUB_F64>;
def __muldf3vfp : RuntimeLibcallImpl<MUL_F64>;
def __divdf3vfp : RuntimeLibcallImpl<DIV_F64>;

// Single-precision comparisons.

// TODO: Track setcc type
def __eqsf2vfp : RuntimeLibcallImpl<OEQ_F32>; // CmpInst::ICMP_NE
def __nesf2vfp : RuntimeLibcallImpl<UNE_F32>; // CmpInst::ICMP_NE
def __ltsf2vfp : RuntimeLibcallImpl<OLT_F32>; // CmpInst::ICMP_NE
def __lesf2vfp : RuntimeLibcallImpl<OLE_F32>; // CmpInst::ICMP_NE
def __gesf2vfp : RuntimeLibcallImpl<OGE_F32>; // CmpInst::ICMP_NE
def __gtsf2vfp : RuntimeLibcallImpl<OGT_F32>; // CmpInst::ICMP_NE
def __unordsf2vfp : RuntimeLibcallImpl<UO_F32>; // CmpInst::ICMP_NE

// Double-precision comparisons.
def __eqdf2vfp : RuntimeLibcallImpl<OEQ_F64>; // CmpInst::ICMP_NE
def __nedf2vfp : RuntimeLibcallImpl<UNE_F64>; // CmpInst::ICMP_NE
def __ltdf2vfp : RuntimeLibcallImpl<OLT_F64>; // CmpInst::ICMP_NE
def __ledf2vfp : RuntimeLibcallImpl<OLE_F64>; // CmpInst::ICMP_NE
def __gedf2vfp : RuntimeLibcallImpl<OGE_F64>; // CmpInst::ICMP_NE
def __gtdf2vfp : RuntimeLibcallImpl<OGT_F64>; // CmpInst::ICMP_NE
def __unorddf2vfp : RuntimeLibcallImpl<UO_F64>; // CmpInst::ICMP_NE

// Floating-point to integer conversions.
// i64 conversions are done via library routines even when generating VFP
// instructions, so use the same ones.
def __fixdfsivfp : RuntimeLibcallImpl<FPTOSINT_F64_I32>;
def __fixunsdfsivfp : RuntimeLibcallImpl<FPTOUINT_F64_I32>;
def __fixsfsivfp : RuntimeLibcallImpl<FPTOSINT_F32_I32>;
def __fixunssfsivfp : RuntimeLibcallImpl<FPTOUINT_F32_I32>;

// Conversions between floating types.
def __truncdfsf2vfp : RuntimeLibcallImpl<FPROUND_F64_F32>;
def __extendsfdf2vfp : RuntimeLibcallImpl<FPEXT_F32_F64>;

// Integer to floating-point conversions.
// i64 conversions are done via library routines even when generating VFP
// instructions, so use the same ones.
// FIXME: There appears to be some naming inconsistency in ARM libgcc:
// e.g., __floatunsidf vs. __floatunssidfvfp.
def __floatsidfvfp : RuntimeLibcallImpl<SINTTOFP_I32_F64>;
def __floatunssidfvfp : RuntimeLibcallImpl<UINTTOFP_I32_F64>;
def __floatsisfvfp : RuntimeLibcallImpl<SINTTOFP_I32_F32>;
def __floatunssisfvfp : RuntimeLibcallImpl<UINTTOFP_I32_F32>;

//  // RTLIB
//  if (isAAPCS_ABI() &&
//      (isTargetAEABI() || isTargetGNUAEABI() ||
//       isTargetMuslAEABI() || isTargetAndroid())) {

// TODO: Set CallingConv = ARM_AAPCS

// Double-precision floating-point arithmetic helper functions
// RTABI chapter 4.1.2, Table 2
def __aeabi_dadd : RuntimeLibcallImpl<ADD_F64>; // CallingConv::ARM_AAPCS
def __aeabi_ddiv : RuntimeLibcallImpl<DIV_F64>; // CallingConv::ARM_AAPCS
def __aeabi_dmul : RuntimeLibcallImpl<MUL_F64>; // CallingConv::ARM_AAPCS
def __aeabi_dsub : RuntimeLibcallImpl<SUB_F64>; // CallingConv::ARM_AAPCS

// Unaligned memory access helper functions
// RTABI chapter 5.3.3
def __aeabi_uread4  : RuntimeLibcallImpl<AEABI_UREAD4>;  // CallingConv::ARM_AAPCS
def __aeabi_uread8  : RuntimeLibcallImpl<AEABI_UREAD8>;  // CallingConv::ARM_AAPCS
def __aeabi_uwrite4 : RuntimeLibcallImpl<AEABI_UWRITE4>; // CallingConv::ARM_AAPCS
def __aeabi_uwrite8 : RuntimeLibcallImpl<AEABI_UWRITE8>; // CallingConv::ARM_AAPCS

defvar AEABIOverrides = [
  __eqsf2, __eqdf2,
  __nesf2, __nedf2,
  __ltsf2, __ltdf2,
  __lesf2, __ledf2,
  __gesf2, __gedf2,
  __gtsf2, __gtdf2,
  __unordsf2, __unorddf2,

  __addsf3, __adddf3,
  __divsf3, __divdf3,
  __mulsf3, __muldf3,
  __subsf3, __subdf3,

  __fixdfsi, __fixunsdfsi,
  __fixdfdi, __fixunsdfdi,
  __fixsfsi, __fixunssfsi,
  __fixsfdi, __fixunssfdi,

  __floatsidf, __floatunsidf,
  __floatdidf, __floatundidf,
  __floatsisf, __floatunsisf,
  __floatdisf, __floatundisf,

  __muldi3, __ashldi3,
  __lshrdi3, __ashrdi3,

  __divsi3, __udivsi3

  // Half conversion cases are a mess and handled separately.
  //  __truncdfsf2, __truncdfhf2,
  //  __extendsfdf2,
  //  __truncsfhf2, __extendhfsf2
];

// Double-precision floating-point comparison helper functions
// RTABI chapter 4.1.2, Table 3
def __aeabi_dcmpeq : RuntimeLibcallImpl<OEQ_F64>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_dcmplt : RuntimeLibcallImpl<OLT_F64>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_dcmple : RuntimeLibcallImpl<OLE_F64>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_dcmpge : RuntimeLibcallImpl<OGE_F64>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_dcmpgt : RuntimeLibcallImpl<OGT_F64>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_dcmpun : RuntimeLibcallImpl<UO_F64>; // CallingConv::ARM_AAPCS

// Single-precision floating-point arithmetic helper functions
// RTABI chapter 4.1.2, Table 4
def __aeabi_fadd : RuntimeLibcallImpl<ADD_F32>; // CallingConv::ARM_AAPCS
def __aeabi_fdiv : RuntimeLibcallImpl<DIV_F32>; // CallingConv::ARM_AAPCS
def __aeabi_fmul : RuntimeLibcallImpl<MUL_F32>; // CallingConv::ARM_AAPCS
def __aeabi_fsub : RuntimeLibcallImpl<SUB_F32>; // CallingConv::ARM_AAPCS

// Single-precision floating-point comparison helper functions
// RTABI chapter 4.1.2, Table 5
def __aeabi_fcmpeq : RuntimeLibcallImpl<OEQ_F32>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_fcmplt : RuntimeLibcallImpl<OLT_F32>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_fcmple : RuntimeLibcallImpl<OLE_F32>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_fcmpge : RuntimeLibcallImpl<OGE_F32>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_fcmpgt : RuntimeLibcallImpl<OGT_F32>; // CallingConv::ARM_AAPCS, CmpInst::ICMP_NE
def __aeabi_fcmpun : RuntimeLibcallImpl<UO_F32>; // CallingConv::ARM_AAPCS

// Floating-point to integer conversions.
// RTABI chapter 4.1.2, Table 6
def __aeabi_d2iz : RuntimeLibcallImpl<FPTOSINT_F64_I32>; //  CallingConv::ARM_AAPCS
def __aeabi_d2uiz : RuntimeLibcallImpl<FPTOUINT_F64_I32>; // CallingConv::ARM_AAPCS
def __aeabi_d2lz : RuntimeLibcallImpl<FPTOSINT_F64_I64>; //  CallingConv::ARM_AAPCS
def __aeabi_d2ulz : RuntimeLibcallImpl<FPTOUINT_F64_I64>; // CallingConv::ARM_AAPCS
def __aeabi_f2iz : RuntimeLibcallImpl<FPTOSINT_F32_I32>; //  CallingConv::ARM_AAPCS
def __aeabi_f2uiz : RuntimeLibcallImpl<FPTOUINT_F32_I32>; // CallingConv::ARM_AAPCS
def __aeabi_f2lz : RuntimeLibcallImpl<FPTOSINT_F32_I64>; //  CallingConv::ARM_AAPCS
def __aeabi_f2ulz : RuntimeLibcallImpl<FPTOUINT_F32_I64>; // CallingConv::ARM_AAPCS

// Conversions between floating types.
// RTABI chapter 4.1.2, Table 7
def __aeabi_d2f : RuntimeLibcallImpl<FPROUND_F64_F32>; // CallingConv::ARM_AAPCS
def __aeabi_d2h : RuntimeLibcallImpl<FPROUND_F64_F16>; // CallingConv::ARM_AAPCS
def __aeabi_f2d : RuntimeLibcallImpl<FPEXT_F32_F64>; // CallingConv::ARM_AAPCS

// Integer to floating-point conversions.
// RTABI chapter 4.1.2, Table 8
def __aeabi_i2d : RuntimeLibcallImpl<SINTTOFP_I32_F64>; //  CallingConv::ARM_AAPCS
def __aeabi_ui2d : RuntimeLibcallImpl<UINTTOFP_I32_F64>; // CallingConv::ARM_AAPCS
def __aeabi_l2d : RuntimeLibcallImpl<SINTTOFP_I64_F64>; //  CallingConv::ARM_AAPCS
def __aeabi_ul2d : RuntimeLibcallImpl<UINTTOFP_I64_F64>; // CallingConv::ARM_AAPCS
def __aeabi_i2f : RuntimeLibcallImpl<SINTTOFP_I32_F32>; //  CallingConv::ARM_AAPCS
def __aeabi_ui2f : RuntimeLibcallImpl<UINTTOFP_I32_F32>; // CallingConv::ARM_AAPCS
def __aeabi_l2f : RuntimeLibcallImpl<SINTTOFP_I64_F32>; //  CallingConv::ARM_AAPCS
def __aeabi_ul2f : RuntimeLibcallImpl<UINTTOFP_I64_F32>; // CallingConv::ARM_AAPCS

// Long long helper functions
// RTABI chapter 4.2, Table 9
def __aeabi_lmul : RuntimeLibcallImpl<MUL_I64>; // CallingConv::ARM_AAPCS
def __aeabi_llsl : RuntimeLibcallImpl<SHL_I64>; // CallingConv::ARM_AAPCS
def __aeabi_llsr : RuntimeLibcallImpl<SRL_I64>; // CallingConv::ARM_AAPCS
def __aeabi_lasr : RuntimeLibcallImpl<SRA_I64>; // CallingConv::ARM_AAPCS

// Integer division functions
// RTABI chapter 4.3.1
def __aeabi_idiv : RuntimeLibcallImpl<SDIV_I32>; // CallingConv::ARM_AAPCS
def __aeabi_ldivmod : DivRemPairImpl<SDIVREM_I64>; //  CallingConv::ARM_AAPCS
def __aeabi_uidiv : RuntimeLibcallImpl<UDIV_I32>; // CallingConv::ARM_AAPCS
def __aeabi_uldivmod : DivRemPairImpl<UDIVREM_I64>; // CallingConv::ARM_AAPCS

def __aeabi_idivmod : DivRemPairImpl<SDIVREM_I32>; //  CallingConv::ARM_AAPCS
def __aeabi_uidivmod : DivRemPairImpl<UDIVREM_I32>; //  CallingConv::ARM_AAPCS

// EABI dependent RTLIB

// Memory operations
// RTABI chapter 4.3.4
def __aeabi_memcpy : RuntimeLibcallImpl<AEABI_MEMCPY>; // CallingConv::ARM_AAPCS
def __aeabi_memcpy4 : RuntimeLibcallImpl<AEABI_MEMCPY4>;
def __aeabi_memcpy8 : RuntimeLibcallImpl<AEABI_MEMCPY8>;

def __aeabi_memmove : RuntimeLibcallImpl<AEABI_MEMMOVE>; // CallingConv::ARM_AAPCS
def __aeabi_memmove4 : RuntimeLibcallImpl<AEABI_MEMMOVE4>;
def __aeabi_memmove8 : RuntimeLibcallImpl<AEABI_MEMMOVE8>;

def __aeabi_memset : RuntimeLibcallImpl<AEABI_MEMSET>; // CallingConv::ARM_AAPCS
def __aeabi_memset4 : RuntimeLibcallImpl<AEABI_MEMSET4>;
def __aeabi_memset8 : RuntimeLibcallImpl<AEABI_MEMSET8>;

def __aeabi_memclr : RuntimeLibcallImpl<AEABI_MEMCLR>;
def __aeabi_memclr4 : RuntimeLibcallImpl<AEABI_MEMCLR4>;
def __aeabi_memclr8 : RuntimeLibcallImpl<AEABI_MEMCLR8>;

// isTargetWindows()
defset list<RuntimeLibcallImpl> WindowsFPIntCastLibcalls = {
def __stoi64 : RuntimeLibcallImpl<FPTOSINT_F32_I64>; // CallingConv::ARM_AAPCS_VFP
def __dtoi64 : RuntimeLibcallImpl<FPTOSINT_F64_I64>; // CallingConv::ARM_AAPCS_VFP
def __stou64 : RuntimeLibcallImpl<FPTOUINT_F32_I64>; // CallingConv::ARM_AAPCS_VFP
def __dtou64 : RuntimeLibcallImpl<FPTOUINT_F64_I64>; // CallingConv::ARM_AAPCS_VFP
def __i64tos : RuntimeLibcallImpl<SINTTOFP_I64_F32>; // CallingConv::ARM_AAPCS_VFP
def __i64tod : RuntimeLibcallImpl<SINTTOFP_I64_F64>; // CallingConv::ARM_AAPCS_VFP
def __u64tos : RuntimeLibcallImpl<UINTTOFP_I64_F32>; // CallingConv::ARM_AAPCS_VFP
def __u64tod : RuntimeLibcallImpl<UINTTOFP_I64_F64>; // CallingConv::ARM_AAPCS_VFP
}

def __rt_sdiv : DivRemPairImpl<SDIVREM_I32>; // CallingConv::ARM_AAPCS
def __rt_sdiv64 : DivRemPairImpl<SDIVREM_I64>; // CallingConv::ARM_AAPCS
def __rt_udiv : DivRemPairImpl<UDIVREM_I32>; // CallingConv::ARM_AAPCS
def __rt_udiv64 : DivRemPairImpl<UDIVREM_I64>; // CallingConv::ARM_AAPCS

// Use divmod compiler-rt calls for iOS 5.0 and later.
//  isTargetMachO() &&
// !(isTargetIOS() && isOSVersionLT(5, 0))
def __divmodsi4 : RuntimeLibcallImpl<SDIVREM_I32>;
def __udivmodsi4 : RuntimeLibcallImpl<UDIVREM_I32>;

// FIXME: Change calling convention of FPROUND_F32_F16,
// RTLIB::FPROUND_F64_F16, FPEXT_F16_F32 for !Subtarget->isTargetWatchABI())

// In EABI, these functions have an __aeabi_ prefix, but in GNUEABI they have
// a __gnu_ prefix (which is the default).
// isTargetAEABI()
def __aeabi_f2h : RuntimeLibcallImpl<FPROUND_F32_F16>; // CallingConv::ARM_AAPCS
def __aeabi_h2f : RuntimeLibcallImpl<FPEXT_F16_F32>; // CallingConv::ARM_AAPCS

// !isTargetMachO()
def __gnu_f2h_ieee : RuntimeLibcallImpl<FPROUND_F32_F16> {
  let ReturnType = UInt16;
  let ArgumentTypes = [UInt32];
}
def __gnu_h2f_ieee : RuntimeLibcallImpl<FPEXT_F16_F32> {
  let ReturnType = UInt32;
  let ArgumentTypes = [UInt16];
}

// The half <-> float conversion functions are always soft-float on
// non-watchos platforms, but are needed for some targets which use a
// hard-float calling convention by default.
def ARMHalfConvertLibcallCallingConv : LibcallCallingConv<
  [{TT.isWatchABI() ? static_cast<CallingConv::ID>(DefaultCC) :
    static_cast<CallingConv::ID>(isAAPCS_ABI(TT, ABIName) ? CallingConv::ARM_AAPCS : CallingConv::ARM_APCS)}]
>;

def isNotTargetAEABIAndMachO
    : RuntimeLibcallAvailability<(all_of (not IsTargetAEABI),
                                            IsOSBinFormatMachO)>;
def isNotTargetAEABI : RuntimeLibcallAvailability<(not IsTargetAEABI)>;

def ARMLibgccHalfConvertCalls :
  LibcallImpls<(add __truncsfhf2, __extendhfsf2), isNotTargetAEABIAndMachO> {
  let CallingConv = ARMHalfConvertLibcallCallingConv;
}

// FIXME: These conditions are probably bugged. We're using the
// default libgcc call when the other cases are replaced.
def ARMDoubleToHalfCalls :
  LibcallImpls<(add __truncdfhf2), isNotTargetAEABI> {
  let CallingConv = ARMHalfConvertLibcallCallingConv;
}

// In EABI, these functions have an __aeabi_ prefix, but in GNUEABI
// they have a __gnu_ prefix (which is the default).
def EABIHalfConvertCalls : LibcallImpls<(add __aeabi_f2h, __aeabi_h2f),
                                        isTargetAEABIAndAAPCS_ABI> {
  let CallingConv = ARM_AAPCS;
}

def isNotMachOAndNotTargetAEABI
    : RuntimeLibcallAvailability<(all_of (not IsOSBinFormatMachO),
                                            (not IsTargetAEABI))>;

// Note that these actually pass and return int and short rather than float and
// _Float16. This happens to work with the AAPCS calling convention where they
// are treated equally, but may not work on other platforms. __extendhfsf2 and
// __truncsfhf2 should be used instead on non-GNUEABIHF targets anyway.
def GNUEABIHalfConvertCalls :
  LibcallImpls<(add __gnu_f2h_ieee, __gnu_h2f_ieee),
    isNotMachOAndNotTargetAEABI> {
  let CallingConv = ARMHalfConvertLibcallCallingConv;
}

def WindowARMDivRemCalls : LibcallImpls<
  (add __rt_sdiv, __rt_sdiv64, __rt_udiv, __rt_udiv64),
  isOSWindows> {
  let CallingConv = ARM_AAPCS;
}

def WindowARMFPIntCasts : LibcallImpls<
  (add WindowsFPIntCastLibcalls),
  isOSWindows> {
  let CallingConv = ARM_AAPCS_VFP;
}


// Register based DivRem for AEABI (RTABI 4.2)
def AEABIDivRemCalls : LibcallImpls<
  (add __aeabi_idivmod, __aeabi_ldivmod,
       __aeabi_uidivmod, __aeabi_uldivmod),
  hasAEABILibcalls> {
  let CallingConv = ARM_AAPCS;
}

def AEABICalls : LibcallImpls<
  (add
      // Double-precision floating-point arithmetic helper functions
      // RTABI chapter 4.1.2, Table 2
      __aeabi_dadd,
      __aeabi_ddiv,
      __aeabi_dmul,
      __aeabi_dsub,

      // Double-precision floating-point comparison helper functions
      // RTABI chapter 4.1.2, Table 3
      __aeabi_dcmpeq,
      __aeabi_dcmplt,
      __aeabi_dcmple,
      __aeabi_dcmpge,
      __aeabi_dcmpgt,
      __aeabi_dcmpun,

      // Single-precision floating-point arithmetic helper functions
      // RTABI chapter 4.1.2, Table 4
      __aeabi_fadd,
      __aeabi_fdiv,
      __aeabi_fmul,
      __aeabi_fsub,

      // Single-precision floating-point comparison helper functions
      // RTABI chapter 4.1.2, Table 5
      __aeabi_fcmpeq,
      __aeabi_fcmplt,
      __aeabi_fcmple,
      __aeabi_fcmpge,
      __aeabi_fcmpgt,
      __aeabi_fcmpun,

      // Floating-point to integer conversions.
      // RTABI chapter 4.1.2, Table 6
      __aeabi_d2iz,
      __aeabi_d2uiz,
      __aeabi_d2lz,
      __aeabi_d2ulz,
      __aeabi_f2iz,
      __aeabi_f2uiz,
      __aeabi_f2lz,
      __aeabi_f2ulz,

      // Conversions between floating types.
      // RTABI chapter 4.1.2, Table 7
      __aeabi_d2f,
      __aeabi_f2d,
      //__aeabi_h2f added separately
      //__aeabi_f2h added separately
      __aeabi_d2h,

      // Integer to floating-point conversions.
      // RTABI chapter 4.1.2, Table 8
      __aeabi_i2d,
      __aeabi_ui2d,
      __aeabi_l2d,
      __aeabi_ul2d,
      __aeabi_i2f,
      __aeabi_ui2f,
      __aeabi_l2f,
      __aeabi_ul2f,

      // Long long helper functions
      // RTABI chapter 4.2, Table 9
      __aeabi_lmul,
      __aeabi_llsl,
      __aeabi_llsr,
      __aeabi_lasr,

      // Integer division functions
      // RTABI chapter 4.3.1
      __aeabi_idiv,
      __aeabi_uidiv),
  hasAEABILibcallsAndAAPCS_ABI> {
  let CallingConv = ARM_AAPCS;
}

// EABI dependent RTLIB, Memory operations
// RTABI chapter 4.3.4
def AEABI45MemCalls : LibcallImpls<
  (add __aeabi_memcpy,  __aeabi_memcpy4, __aeabi_memcpy8,
       __aeabi_memmove, __aeabi_memmove4, __aeabi_memmove8,
       __aeabi_memset, __aeabi_memset4, __aeabi_memset8,
       __aeabi_memclr, __aeabi_memclr4, __aeabi_memclr8),
  RuntimeLibcallAvailability<
    (all_of IsEABIVersion,
            (any_of IsTargetAEABI, IsTargetGNUAEABI, IsTargetMuslAEABI,
                    IsOSFuchsia, IsAndroid),
            IsAAPCS_ABI)>> {
  let CallingConv = ARM_AAPCS;
}

// Unaligned Memory read/write operations
// RTABI chapter 5.3.3
def AEABIUnalignedMemCalls : LibcallImpls<
  (add __aeabi_uread4,  __aeabi_uread8,
       __aeabi_uwrite4, __aeabi_uwrite8),
  hasAEABILibcallsAndAAPCS_ABI> {
  let CallingConv = ARM_AAPCS;
}

def isARMOrThumb : RuntimeLibcallAvailability<(any_of IsARM, IsThumb)>;

// Generic compiler-rt calls that ARMCompilerRt re-adds with ARM's own
// predicates and calling conventions.
defvar ARMDefaultOptOut =
    !listconcat([__truncsfhf2, __extendhfsf2, __gnu_f2h_ieee, __gnu_h2f_ieee,
                 __truncdfhf2],
                AEABIOverrides);

// ARM's compiler-rt extras: the AEABI runtime, half conversions and Windows RT
// helpers. These replace the generic helpers in ARMDefaultOptOut.
def ARMCompilerRt : LibcallLibrary<"compiler-rt",
  (add WindowARMDivRemCalls,
       WindowARMFPIntCasts,
       AEABIDivRemCalls,
       AEABICalls,
       AEABI45MemCalls,
       AEABIUnalignedMemCalls,
       ARMLibgccHalfConvertCalls,
       EABIHalfConvertCalls,
       GNUEABIHalfConvertCalls,
       ARMDoubleToHalfCalls,
       LibcallImpls<(add AEABIOverrides), isNotOSWindows>,
       LibcallImpls<(add CompilerRtPowiF32F64), isNotOSMSVCRT>,
       // Use divmod compiler-rt calls for iOS 5.0 and later.
       LibcallImpls<(add __divmodsi4, __udivmodsi4),
                    RuntimeLibcallAvailability<
                      (all_of IsOSBinFormatMachO,
                              (any_of (not IsIsiOS),
                                      OSVersionAtLeast<5, 0>))>>),
  isARMOrThumb>;

// FIXME: compiler-rt only provides the 4 and 8 byte fetch operations, for
// ARMv6K and later on any OS. libgcc only provides these on Linux and FreeBSD,
// without the min and max operations.
def ARMSync : LibcallLibrary<"compiler-rt",
  (add __sync_synchronize, SyncImpls<SyncOps, [1, 2, 4, 8]>.Impls),
  isARMOrThumb>;

// The l-suffixed libm functions are fp128 only when long double is.
def ARMLibm : LibcallLibrary<"libm",
  (add LibcallImpls<(add frexpl, ldexpl, sincosl, exp10l), isLongDoubleF128>),
  isARMOrThumb>;

def ARMSystemLibrary
    : SystemRuntimeLibrary<isARMOrThumb,
      ["compiler-rt", "libatomic", "llvm-client-runtime", "libm", "libc",
       "unwind", "clang_rt.asan"]> {
  let DefaultLibcallCallingConv = LibcallCallingConv<[{
     TT.isOSDarwin() ? CallingConv::C :
        (FloatABI == FloatABI::Hard ? CallingConv::ARM_AAPCS_VFP
                                    : CallingConv::ARM_AAPCS)
  }]>;
}

def : LibraryExclusion<"compiler-rt", isARMOrThumb, ARMDefaultOptOut>;
// ARM excludes the Darwin bzero and unlocked stdio functions.
def : LibraryExclusion<"libc", isARMOrThumb,
  [bzero, getc_unlocked, getchar_unlocked, putc_unlocked, putchar_unlocked]>;

//===----------------------------------------------------------------------===//
// AVR Runtime Libcalls
//===----------------------------------------------------------------------===//

// Several of the runtime library functions use a special calling conv
def __divmodqi4 : DivRemPairImpl<SDIVREM_I8>;
def __divmodhi4 : DivRemPairImpl<SDIVREM_I16>;
def __udivmodqi4 : DivRemPairImpl<UDIVREM_I8>;
def __udivmodhi4 : DivRemPairImpl<UDIVREM_I16>;

def avr___divmodsi4 : DivRemPairImpl<SDIVREM_I32, "__divmodsi4">;
def avr___udivmodsi4 : DivRemPairImpl<UDIVREM_I32, "__udivmodsi4">;

// Standard sinf/cosf name replaced with "sin" and "cos". Define a
// separate Impl so we can set a different type signature.
def avr_sin : RuntimeLibcallImpl<SIN_F32, "sin">;
def avr_cos : RuntimeLibcallImpl<COS_F32, "cos">;

def isAVR : RuntimeLibcallAvailability<(all_of IsAVR)>;

def AVRCompilerRt : LibcallLibrary<"compiler-rt", (add
  LibcallsWithCC<(add __divmodqi4, __divmodhi4, __udivmodqi4,
                     __udivmodhi4),
                 AVR_BUILTIN>,
  avr___divmodsi4, avr___udivmodsi4,
  avr_sin, avr_cos), isAVR>;

// AVR uses the divmod functions instead of these.
defvar AVRCompilerRtOptOut = [
    __divqi3, __divhi3, __divsi3, __udivqi3, __udivhi3, __udivsi3,
    __modqi3, __modhi3, __modsi3, __umodqi3, __umodhi3, __umodsi3
];

// AVR replaces sin and cos with its own, and has no sincos.
defvar AVRLibmOptOut = [sin, cos, sinf, cosf, sincos, sincosf];

def AVRSystemLibrary
    : SystemRuntimeLibrary<isAVR,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind"]>;

def : LibraryExclusion<"compiler-rt", isAVR, AVRCompilerRtOptOut>;
def : LibraryExclusion<"libm", isAVR, AVRLibmOptOut>;

//===----------------------------------------------------------------------===//
// DXIL Runtime Libcalls
//===----------------------------------------------------------------------===//

def isDXIL : RuntimeLibcallAvailability<(all_of IsDXIL)>;

// No calls
def DXILSystemLibrary : SystemRuntimeLibrary<isDXIL, []>;

//===----------------------------------------------------------------------===//
// Hexagon Runtime Libcalls
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> HexagonLibcalls = {
def __hexagon_divsi3 : RuntimeLibcallImpl<SDIV_I32>;
def __hexagon_divdi3 : RuntimeLibcallImpl<SDIV_I64>;
def __hexagon_udivsi3 : RuntimeLibcallImpl<UDIV_I32>;
def __hexagon_udivdi3 : RuntimeLibcallImpl<UDIV_I64>;
def __hexagon_modsi3 : RuntimeLibcallImpl<SREM_I32>;
def __hexagon_moddi3 : RuntimeLibcallImpl<SREM_I64>;
def __hexagon_umodsi3 : RuntimeLibcallImpl<UREM_I32>;
def __hexagon_umoddi3 : RuntimeLibcallImpl<UREM_I64>;

def __hexagon_adddf3 : RuntimeLibcallImpl<ADD_F64>;
def __hexagon_fast_adddf3 : RuntimeLibcallImpl<FAST_ADD_F64>;

def __hexagon_subdf3 : RuntimeLibcallImpl<SUB_F64>;
def __hexagon_fast_subdf3 : RuntimeLibcallImpl<FAST_SUB_F64>;

def __hexagon_muldf3 : RuntimeLibcallImpl<MUL_F64>;
def __hexagon_fast_muldf3 : RuntimeLibcallImpl<FAST_MUL_F64>;

def __hexagon_divdf3 : RuntimeLibcallImpl<DIV_F64>;
def __hexagon_fast_divdf3 : RuntimeLibcallImpl<FAST_DIV_F64>;

def __hexagon_divsf3 : RuntimeLibcallImpl<DIV_F32>;
def __hexagon_fast_divsf3 : RuntimeLibcallImpl<FAST_DIV_F32>;

def __hexagon_sqrtf : RuntimeLibcallImpl<SQRT_F32>;
def __hexagon_fast2_sqrtf : RuntimeLibcallImpl<FAST_SQRT_F32>;

// This is the only fast library function for sqrtd.
def __hexagon_fast2_sqrtdf2 : RuntimeLibcallImpl<FAST_SQRT_F64>;

def __hexagon_memcpy_likely_aligned_min32bytes_mult8bytes
    : RuntimeLibcallImpl<HEXAGON_MEMCPY_LIKELY_ALIGNED_MIN32BYTES_MULT8BYTES>;

def hexagon_memcpy_forward_vp4cp4n2 : RuntimeLibcallImpl<HEXAGON_VOLATILE_MEMCPY>;
}

def isHexagon : RuntimeLibcallAvailability<(all_of IsHexagon)>;

// The generic arithmetic/division helpers (__adddf3, __divsi3, ...) exist in
// Hexagon's compiler-rt alongside the preferred __hexagon_* variants, so both
// are available. Selection of the __hexagon_* variants is handled in
// HexagonSubtarget::initLibcallLoweringInfo.
def HexagonCompilerRt
    : LibcallLibrary<"compiler-rt", (add HexagonLibcalls), isHexagon>;

def HexagonSystemLibrary
    : SystemRuntimeLibrary<isHexagon,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

//===----------------------------------------------------------------------===//
// Lanai Runtime Libcalls
//===----------------------------------------------------------------------===//

def isLanai : RuntimeLibcallAvailability<(all_of IsLanai)>;

// Use fast calling convention for library functions.
def LanaiSystemLibrary
    : SystemRuntimeLibrary<isLanai,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind"]> {
  let DefaultLibcallCallingConv = FASTCC;
}

//===----------------------------------------------------------------------===//
// Mips16 Runtime Libcalls
//===----------------------------------------------------------------------===//

// Hard float libcalls
defset list<RuntimeLibcallImpl> Mips16HardFloatLibcalls = {
  def __mips16_adddf3 : RuntimeLibcallImpl<ADD_F64>;
  def __mips16_addsf3 : RuntimeLibcallImpl<ADD_F32>;
  def __mips16_divdf3 : RuntimeLibcallImpl<DIV_F64>;
  def __mips16_divsf3 : RuntimeLibcallImpl<DIV_F32>;
  def __mips16_eqdf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F64>;
  def __mips16_eqsf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F32>;
  def __mips16_extendsfdf2 : RuntimeLibcallImpl<FPEXT_F32_F64>;
  def __mips16_fix_truncdfsi : RuntimeLibcallImpl<FPTOSINT_F64_I32>;
  def __mips16_fix_truncsfsi : RuntimeLibcallImpl<FPTOSINT_F32_I32>;
  def __mips16_floatsidf : RuntimeLibcallImpl<SINTTOFP_I32_F64>;
  def __mips16_floatsisf : RuntimeLibcallImpl<SINTTOFP_I32_F32>;
  def __mips16_floatunsidf : RuntimeLibcallImpl<UINTTOFP_I32_F64>;
  def __mips16_floatunsisf : RuntimeLibcallImpl<UINTTOFP_I32_F32>;
  def __mips16_gedf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F64>;
  def __mips16_gesf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F32>;
  def __mips16_gtdf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F64>;
  def __mips16_gtsf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F32>;
  def __mips16_ledf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F64>;
  def __mips16_lesf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F32>;
  def __mips16_ltdf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F64>;
  def __mips16_ltsf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F32>;
  def __mips16_muldf3 : RuntimeLibcallImpl<MUL_F64>;
  def __mips16_mulsf3 : RuntimeLibcallImpl<MUL_F32>;
  def __mips16_nedf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F64>;
  def __mips16_nesf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F32>;
  def __mips16_ret_dc : RuntimeLibcallImpl<MIPS16_RET_DC>;
  def __mips16_ret_df : RuntimeLibcallImpl<MIPS16_RET_DF>;
  def __mips16_ret_sc : RuntimeLibcallImpl<MIPS16_RET_SC>;
  def __mips16_ret_sf : RuntimeLibcallImpl<MIPS16_RET_SF>;
  def __mips16_subdf3 : RuntimeLibcallImpl<SUB_F64>;
  def __mips16_subsf3 : RuntimeLibcallImpl<SUB_F32>;
  def __mips16_truncdfsf2 : RuntimeLibcallImpl<FPROUND_F64_F32>;
  def __mips16_unorddf2 : RuntimeLibcallImpl<UO_F64>;
  def __mips16_unordsf2 : RuntimeLibcallImpl<UO_F32>;
}

// libgcc's mips16.S provides these for O32, and not for R6.
def isMips16HardFloat
    : RuntimeLibcallAvailability<(all_of IsMIPS32, (not IsMipsR6))>;

def Mips16CompilerRt : LibcallLibrary<"compiler-rt",
  (add Mips16HardFloatLibcalls), isMips16HardFloat>;

//===----------------------------------------------------------------------===//
// MSP430 Runtime Libcalls
//===----------------------------------------------------------------------===//

// EABI Libcalls - EABI Section 6.2

// Floating point conversions - EABI Table 6
def __mspabi_cvtdf : RuntimeLibcallImpl<FPROUND_F64_F32>;
def __mspabi_cvtfd : RuntimeLibcallImpl<FPEXT_F32_F64>;

// The following is NOT implemented in libgcc
//def __mspabi_fixdi : RuntimeLibcallImpl<FPTOSINT_F64_I16>;
def __mspabi_fixdli : RuntimeLibcallImpl<FPTOSINT_F64_I32>;
def __mspabi_fixdlli : RuntimeLibcallImpl<FPTOSINT_F64_I64>;

// The following is NOT implemented in libgcc
//def __mspabi_fixdu : RuntimeLibcallImpl<FPTOUINT_F64_I16>;
def __mspabi_fixdul : RuntimeLibcallImpl<FPTOUINT_F64_I32>;
def __mspabi_fixdull : RuntimeLibcallImpl<FPTOUINT_F64_I64>;

// The following is NOT implemented in libgcc
//def __mspabi_fixfi : RuntimeLibcallImpl<FPTOSINT_F32_I16>;
def __mspabi_fixfli : RuntimeLibcallImpl<FPTOSINT_F32_I32>;
def __mspabi_fixflli : RuntimeLibcallImpl<FPTOSINT_F32_I64>;

// The following is NOT implemented in libgcc
//def __mspabi_fixfu : RuntimeLibcallImpl<FPTOUINT_F32_I16>;
def __mspabi_fixful : RuntimeLibcallImpl<FPTOUINT_F32_I32>;
def __mspabi_fixfull : RuntimeLibcallImpl<FPTOUINT_F32_I64>;

// TODO The following IS implemented in libgcc
//def __mspabi_fltid : RuntimeLibcallImpl<SINTTOFP_I16_F64>;
def __mspabi_fltlid : RuntimeLibcallImpl<SINTTOFP_I32_F64>;

// TODO The following IS implemented in libgcc but is not in the EABI
def __mspabi_fltllid : RuntimeLibcallImpl<SINTTOFP_I64_F64>;

// TODO The following IS implemented in libgcc
//def __mspabi_fltud : RuntimeLibcallImpl<UINTTOFP_I16_F64>;
def __mspabi_fltuld : RuntimeLibcallImpl<UINTTOFP_I32_F64>;

// The following IS implemented in libgcc but is not in the EABI
def __mspabi_fltulld : RuntimeLibcallImpl<UINTTOFP_I64_F64>;

// TODO The following IS implemented in libgcc
//def __mspabi_fltif : RuntimeLibcallImpl<SINTTOFP_I16_F32>;
def __mspabi_fltlif : RuntimeLibcallImpl<SINTTOFP_I32_F32>;

// TODO The following IS implemented in libgcc but is not in the EABI
def __mspabi_fltllif : RuntimeLibcallImpl<SINTTOFP_I64_F32>;

// TODO The following IS implemented in libgcc
//def __mspabi_fltuf : RuntimeLibcallImpl<UINTTOFP_I16_F32>;
def __mspabi_fltulf : RuntimeLibcallImpl<UINTTOFP_I32_F32>;

// The following IS implemented in libgcc but is not in the EABI
def __mspabi_fltullf : RuntimeLibcallImpl<UINTTOFP_I64_F32>;

// Floating point comparisons - EABI Table 7
// A single three-way compare symbol serves every predicate.
def __mspabi_cmpd : RuntimeLibcallImpl<FCMP3_F64>;
def __mspabi_cmpf : RuntimeLibcallImpl<FCMP3_F32>;

// Floating point arithmetic - EABI Table 8
def __mspabi_addd : RuntimeLibcallImpl<ADD_F64>;
def __mspabi_addf : RuntimeLibcallImpl<ADD_F32>;
def __mspabi_divd : RuntimeLibcallImpl<DIV_F64>;
def __mspabi_divf : RuntimeLibcallImpl<DIV_F32>;
def __mspabi_mpyd : RuntimeLibcallImpl<MUL_F64>;
def __mspabi_mpyf : RuntimeLibcallImpl<MUL_F32>;
def __mspabi_subd : RuntimeLibcallImpl<SUB_F64>;
def __mspabi_subf : RuntimeLibcallImpl<SUB_F32>;

// The following are NOT implemented in libgcc
// def __mspabi_negd : RuntimeLibcallImpl<NEG_F64>;
// def __mspabi_negf : RuntimeLibcallImpl<NEG_F32>;

// Universal Integer Operations - EABI Table 9
def __mspabi_divi : RuntimeLibcallImpl<SDIV_I16>;
def __mspabi_divli : RuntimeLibcallImpl<SDIV_I32>;
def __mspabi_divlli : RuntimeLibcallImpl<SDIV_I64>;
def __mspabi_divu : RuntimeLibcallImpl<UDIV_I16>;
def __mspabi_divul : RuntimeLibcallImpl<UDIV_I32>;
def __mspabi_divull : RuntimeLibcallImpl<UDIV_I64>;
def __mspabi_remi : RuntimeLibcallImpl<SREM_I16>;
def __mspabi_remli : RuntimeLibcallImpl<SREM_I32>;
def __mspabi_remlli : RuntimeLibcallImpl<SREM_I64>;
def __mspabi_remu : RuntimeLibcallImpl<UREM_I16>;
def __mspabi_remul : RuntimeLibcallImpl<UREM_I32>;
def __mspabi_remull : RuntimeLibcallImpl<UREM_I64>;

// Bitwise Operations - EABI Table 10
// TODO: __mspabi_[srli/srai/slli] ARE implemented in libgcc
def __mspabi_srll : RuntimeLibcallImpl<SRL_I32>;
def __mspabi_sral : RuntimeLibcallImpl<SRA_I32>;
def __mspabi_slll : RuntimeLibcallImpl<SHL_I32>;
// __mspabi_[srlll/srall/sllll/rlli/rlll] are NOT implemented in libgcc

// hasHWMult16()
// Integer Multiply - EABI Table 9
//def __mspabi_mpyi_hw : RuntimeLibcallImpl<MUL_I16>;
def __mspabi_mpyl_hw : RuntimeLibcallImpl<MUL_I32>;
def __mspabi_mpyll_hw : RuntimeLibcallImpl<MUL_I64>;
// TODO The __mspabi_mpysl*_hw functions ARE implemented in libgcc
// TODO The __mspabi_mpyul*_hw functions ARE implemented in libgcc

// hasHWMult32()
// Integer Multiply - EABI Table 9
def __mspabi_mpyi_hw : RuntimeLibcallImpl<MUL_I16>;
def __mspabi_mpyl_hw32 : RuntimeLibcallImpl<MUL_I32>;
def __mspabi_mpyll_hw32 : RuntimeLibcallImpl<MUL_I64>;
// TODO The __mspabi_mpysl*_hw32 functions ARE implemented in libgcc
// TODO The __mspabi_mpyul*_hw32 functions ARE implemented in libgcc

// hasHWMultF5()
// Integer Multiply - EABI Table 9
def __mspabi_mpyi_f5hw : RuntimeLibcallImpl<MUL_I16>;
def __mspabi_mpyl_f5hw : RuntimeLibcallImpl<MUL_I32>;
def __mspabi_mpyll_f5hw : RuntimeLibcallImpl<MUL_I64>;
// TODO The __mspabi_mpysl*_f5hw functions ARE implemented in libgcc
// TODO The __mspabi_mpyul*_f5hw functions ARE implemented in libgcc

// NoHWMult
// Integer Multiply - EABI Table 9
def __mspabi_mpyi : RuntimeLibcallImpl<MUL_I16>;
def __mspabi_mpyl : RuntimeLibcallImpl<MUL_I32>;
def __mspabi_mpyll : RuntimeLibcallImpl<MUL_I64>;
// The __mspabi_mpysl* functions are NOT implemented in libgcc
// The __mspabi_mpyul* functions are NOT implemented in libgcc

// setLibcallCallingConv(MUL_I64, CallingConv::MSP430_BUILTIN);

def isMSP430 : RuntimeLibcallAvailability<(all_of IsMSP430)>;

// msp430 libgcc provides the 32-bit logical right shift only under
// the __mspabi_srll name. Everything else in the default list
// coexists in msp430 libgcc alongside its __mspabi_* variant.
defvar MSP430DefaultOptOut = [
  __lshrsi3
];

// EABI Libcalls - EABI Section 6.2
def MSP430CompilerRt : LibcallLibrary<"compiler-rt", (add
      // Floating point conversions - EABI Table 6
      __mspabi_cvtdf,
      __mspabi_cvtfd,
      // The following is NOT implemented in libgcc
      //__mspabi_fixdi,
      __mspabi_fixdli,
      __mspabi_fixdlli,
      // The following is NOT implemented in libgcc
      // __mspabi_fixdu
      __mspabi_fixdul,
      __mspabi_fixdull,
      // The following is NOT implemented in libgcc
      //__mspabi_fixfi,
      __mspabi_fixfli,
      __mspabi_fixflli,
      // The following is NOT implemented in libgcc
      //__mspabi_fixfu,
      __mspabi_fixful,
      __mspabi_fixfull,
      // TODO The following IS implemented in libgcc
      //__mspabi_fltid
      __mspabi_fltlid,
      // TODO The following IS implemented in libgcc but is not in the EABI
      __mspabi_fltllid,
      // TODO The following IS implemented in libgcc
      //__mspabi_fltud,
      __mspabi_fltuld,
      // The following IS implemented in libgcc but is not in the EABI
      __mspabi_fltulld,
      // TODO The following IS implemented in libgcc
      //__mspabi_fltif,
      __mspabi_fltlif,
      // TODO The following IS implemented in libgcc but is not in the EABI
      __mspabi_fltllif,
      // TODO The following IS implemented in libgcc
      //__mspabi_fltuf,
      __mspabi_fltulf,
      // The following IS implemented in libgcc but is not in the EABI
      __mspabi_fltullf,

      // Floating point comparisons - EABI Table 7
      LibcallsWithCC<(add __mspabi_cmpd), MSP430_BUILTIN>,
      __mspabi_cmpf,

      // Floating point arithmetic - EABI Table 8
      LibcallsWithCC<(add __mspabi_addd,
      __mspabi_subd,
      __mspabi_mpyd,
      __mspabi_divd), MSP430_BUILTIN>,

      __mspabi_addf,
      __mspabi_subf,
      __mspabi_mpyf,
      __mspabi_divf,

      // The following are NOT implemented in libgcc
      // __mspabi_negd,
      // __mspabi_negf,

      // Universal Integer Operations - EABI Table 9
      __mspabi_divi,
      __mspabi_divli,
      LibcallsWithCC<(add __mspabi_divlli), MSP430_BUILTIN>,
      __mspabi_divu,
      __mspabi_divul,
      LibcallsWithCC<(add __mspabi_divull), MSP430_BUILTIN>,
      __mspabi_remi,
      __mspabi_remli,
      LibcallsWithCC<(add __mspabi_remlli), MSP430_BUILTIN>,
      __mspabi_remu,
      __mspabi_remul,
      LibcallsWithCC<(add __mspabi_remull), MSP430_BUILTIN>,

      // May not be used depending on subtarget
      LibcallsWithCC<(add __mspabi_mpyll), MSP430_BUILTIN>,

      // Bitwise Operations - EABI Table 10
      // TODO: __mspabi_[srli/srai/slli] ARE implemented in libgcc
      __mspabi_srll,
      __mspabi_sral,
      __mspabi_slll
      // __mspabi_[srlll/srall/sllll/rlli/rlll] are NOT implemented in libgcc
  ), isMSP430>;

def MSP430SystemLibrary
    : SystemRuntimeLibrary<isMSP430,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind"]>;

def : LibraryExclusion<"compiler-rt", isMSP430, MSP430DefaultOptOut>;
def : LibraryExclusion<"libm", isMSP430, [sincos, sincosf]>;

//===----------------------------------------------------------------------===//
// NVPTX Runtime Libcalls
//===----------------------------------------------------------------------===//

def isNVPTX : RuntimeLibcallAvailability<(all_of IsNVPTX)>;

// No calls.
def NVPTXSystemLibrary : SystemRuntimeLibrary<isNVPTX, []>;

//===----------------------------------------------------------------------===//
// PPC Runtime Libcalls
//===----------------------------------------------------------------------===//

// For IEEE quad-precision libcall names, PPC uses "kf" instead of "tf".
defset list<RuntimeLibcallImpl> PPCRuntimeLibcalls = {
  def __addkf3 : RuntimeLibcallImpl<ADD_F128>;
  def __subkf3 : RuntimeLibcallImpl<SUB_F128>;
  def __mulkf3 : RuntimeLibcallImpl<MUL_F128>;
  def __divkf3 : RuntimeLibcallImpl<DIV_F128>;
  def __powikf2 : RuntimeLibcallImpl<POWI_F128>;
  def __extendsfkf2 : RuntimeLibcallImpl<FPEXT_F32_F128>;
  def __extenddfkf2 : RuntimeLibcallImpl<FPEXT_F64_F128>;
  def __trunckfhf2 : RuntimeLibcallImpl<FPROUND_F128_F16>;
  def __trunckfsf2 : RuntimeLibcallImpl<FPROUND_F128_F32>;
  def __trunckfdf2 : RuntimeLibcallImpl<FPROUND_F128_F64>;
  def __fixkfsi : RuntimeLibcallImpl<FPTOSINT_F128_I32>;
  def __fixkfdi : RuntimeLibcallImpl<FPTOSINT_F128_I64>;
  def __fixkfti : RuntimeLibcallImpl<FPTOSINT_F128_I128>;
  def __fixunskfsi : RuntimeLibcallImpl<FPTOUINT_F128_I32>;
  def __fixunskfdi : RuntimeLibcallImpl<FPTOUINT_F128_I64>;
  def __fixunskfti : RuntimeLibcallImpl<FPTOUINT_F128_I128>;
  def __floatsikf : RuntimeLibcallImpl<SINTTOFP_I32_F128>;
  def __floatdikf : RuntimeLibcallImpl<SINTTOFP_I64_F128>;
  def __floattikf : RuntimeLibcallImpl<SINTTOFP_I128_F128>;
  def __floatunsikf : RuntimeLibcallImpl<UINTTOFP_I32_F128>;
  def __floatundikf : RuntimeLibcallImpl<UINTTOFP_I64_F128>;
  def __floatuntikf : RuntimeLibcallImpl<UINTTOFP_I128_F128>;
  def __eqkf2 : RuntimeLibcallImpl<FCMP3_PRED_OEQ_F128>;
  def __nekf2 : RuntimeLibcallImpl<FCMP3_PRED_UNE_F128>;
  def __gekf2 : RuntimeLibcallImpl<FCMP3_PRED_OGE_F128>;
  def __ltkf2 : RuntimeLibcallImpl<FCMP3_PRED_OLT_F128>;
  def __lekf2 : RuntimeLibcallImpl<FCMP3_PRED_OLE_F128>;
  def __gtkf2 : RuntimeLibcallImpl<FCMP3_PRED_OGT_F128>;
  def __unordkf2 : RuntimeLibcallImpl<UO_F128>;
}

defset list<RuntimeLibcallImpl> PPC64AIXCallList = {
  def ___memccpy64 : RuntimeLibcallImpl<MEMCCPY>;
  def ___memcmp64 : RuntimeLibcallImpl<MEMCMP>;
  def ___memmove64 : RuntimeLibcallImpl<MEMMOVE>;
  def ___memset64 : RuntimeLibcallImpl<MEMSET>;
  def ___bzero64 : RuntimeLibcallImpl<BZERO>;
  def ___strcmp64 : RuntimeLibcallImpl<STRCMP>;
  def ___strcpy64 : RuntimeLibcallImpl<STRCPY>;
  def ___strlen64 : RuntimeLibcallImpl<STRLEN>;
  def ___strstr64 : RuntimeLibcallImpl<STRSTR>;
}

defset list<RuntimeLibcallImpl> PPC32AIXCallList = {
  def ___memccpy : RuntimeLibcallImpl<MEMCCPY>;
  def ___memcmp : RuntimeLibcallImpl<MEMCMP>;
  def ___memmove : RuntimeLibcallImpl<MEMMOVE>;
  def ___memset : RuntimeLibcallImpl<MEMSET>;
  def ___bzero : RuntimeLibcallImpl<BZERO>;
  def ___strcmp : RuntimeLibcallImpl<STRCMP>;
  def ___strcpy : RuntimeLibcallImpl<STRCPY>;
  def ___strlen : RuntimeLibcallImpl<STRLEN>;
  def ___strstr : RuntimeLibcallImpl<STRSTR>;
}

def isPPC : RuntimeLibcallAvailability<(all_of IsPPC)>;
def isPPC32 : RuntimeLibcallAvailability<(all_of IsPPC32)>;
def isPPC64 : RuntimeLibcallAvailability<(all_of IsPPC64)>;
def isNotAIX : RuntimeLibcallAvailability<(not IsOSAIX)>;
def isPPC32_AIX : RuntimeLibcallAvailability<(all_of IsPPC32, IsOSAIX)>;
def isPPC64_AIX : RuntimeLibcallAvailability<(all_of IsPPC64, IsOSAIX)>;

def AIX32Calls : LibcallImpls<(add PPC32AIXCallList), isPPC32_AIX>;
def AIX64Calls : LibcallImpls<(add PPC64AIXCallList), isPPC64_AIX>;

def PPCF128CompilerRt
    : LibcallLibrary<"compiler-rt",
                     (add PPCRuntimeLibcalls, CompilerRtLibgccImpls_ppcf128), isPPC>;

// PPC's libc extras. AIX has no memcpy, so it is excluded from the
// generic libc and re-added here for other OSes.
def PPCLibc : LibcallLibrary<"libc",
  (add AIX32Calls, AIX64Calls,
       LibcallImpls<(add vec_calloc, vec_malloc, vec_realloc, vec_free), isAIX>,
       LibcallImpls<(add memcpy), isNotAIX>), isPPC>;

// PPC's f128 and ppcf128 math.
def PPCLibm : LibcallLibrary<"libm",
  (add LibmF128Libcalls, !listremove(LibmCoreImpls_ldbl, LibmExp10LDbl),
       LibcallImpls<(add LibmExp10LDbl), hasExp10>,
       LibcallImpls<(add LibmC23RoundEvenLDbl), hasC23RoundEven>,
       LibcallImpls<(add LibmC23MinMaxLDbl), hasC23MinMax>),
  isPPC>;

// PPC's stack protector, which uses __ssp_canary_word on AIX.
def PPCStackProtectorLibc : LibcallLibrary<"libc",
  (add AvailableIf<__stack_chk_fail, isNotOSOpenBSD>,
       AvailableIf<__stack_chk_guard, isNotOSAIXAndNotOSOpenBSD>,
       AvailableIf<__ssp_canary_word, isAIX>,
       has__stack_smash_handler, has___guard_local), isPPC>;

// PPC implements f128 with the `kf` functions in PPCF128CompilerRt, so drop the
// generic f128 `tf` functions. Some share names with ppcf128 variants PPC
// keeps, so only the f128 records are listed.
defvar PPCReplacedCompilerRtF128 = [
    __addtf3, __subtf3, __multf3, __divtf3,
    __extenddftf2, __extendsftf2, __extendhftf2,
    __trunctfbf2, __trunctfsf2, __trunctfdf2,
    __fixtfsi, __floatsitf, __floatunsitf,
    __eqtf2, __netf2, __getf2, __lttf2, __letf2, __gttf2, __unordtf2,
    __fixtfdi_f128, __fixtfti_f128,
    __fixunstfdi_f128, __fixunstfsi_f128, __fixunstfti_f128,
    __floatditf_f128, __floattitf_f128, __floatunditf_f128, __floatuntitf_f128,
    __powitf2_f128, __trunctfhf2_f128];

def PPCSystemLibrary
    : SystemRuntimeLibrary<isPPC,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libc", "libm", "unwind", "clang_rt.asan"]>;

def : LibraryExclusion<"compiler-rt", isPPC, PPCReplacedCompilerRtF128>;
def : LibraryExclusion<"libc", isPPC, [memcpy]>;

//===----------------------------------------------------------------------===//
// RISCV Runtime Libcalls
//===----------------------------------------------------------------------===//

def isRISCV : RuntimeLibcallAvailability<(all_of IsRISCV)>;
def isRISCV64 : RuntimeLibcallAvailability<(all_of IsRISCV64)>;

def RISCVLibc : LibcallLibrary<"libc", (add __riscv_flush_icache), isRISCV>;

// FIXME: libgcc only provides the 1 and 2 byte operations, without
// __sync_lock_test_and_set. The user provides the rest with +forced-atomics.
def RISCVSync : LibcallLibrary<"compiler-rt",
  (add SyncImpls<SyncOps, [1, 2, 4]>.Impls,
       LibcallImpls<(add SyncImpls<SyncOps, [8]>.Impls), isRISCV64>),
  isRISCV>;

def RISCVSystemLibrary
    : SystemRuntimeLibrary<isRISCV,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

//===----------------------------------------------------------------------===//
// SPARC Runtime Libcalls
//===----------------------------------------------------------------------===//

// Subtarget->useSoftMulDiv()
def sparc_umul : RuntimeLibcallImpl<MUL_I32, ".umul">;
def sparc_div : RuntimeLibcallImpl<SDIV_I32, ".div">;
def sparc_udiv : RuntimeLibcallImpl<UDIV_I32, ".udiv">;
def sparc_rem : RuntimeLibcallImpl<SREM_I32, ".rem">;
def sparc_urem : RuntimeLibcallImpl<UREM_I32, ".urem">;

// SPARC64 && !Subtarget->useSoftFloat()
def _Qp_add : RuntimeLibcallImpl<ADD_F128>;
def _Qp_sub : RuntimeLibcallImpl<SUB_F128>;
def _Qp_mul : RuntimeLibcallImpl<MUL_F128>;
def _Qp_div : RuntimeLibcallImpl<DIV_F128>;
def _Qp_sqrt : RuntimeLibcallImpl<SQRT_F128>;
def _Qp_qtoi : RuntimeLibcallImpl<FPTOSINT_F128_I32>;
def _Qp_qtoui : RuntimeLibcallImpl<FPTOUINT_F128_I32>;
def _Qp_itoq : RuntimeLibcallImpl<SINTTOFP_I32_F128>;
def _Qp_uitoq : RuntimeLibcallImpl<UINTTOFP_I32_F128>;
def _Qp_qtox : RuntimeLibcallImpl<FPTOSINT_F128_I64>;
def _Qp_qtoux : RuntimeLibcallImpl<FPTOUINT_F128_I64>;
def _Qp_xtoq : RuntimeLibcallImpl<SINTTOFP_I64_F128>;
def _Qp_uxtoq : RuntimeLibcallImpl<UINTTOFP_I64_F128>;
def _Qp_stoq : RuntimeLibcallImpl<FPEXT_F32_F128>;
def _Qp_dtoq : RuntimeLibcallImpl<FPEXT_F64_F128>;
def _Qp_qtos : RuntimeLibcallImpl<FPROUND_F128_F32>;
def _Qp_qtod : RuntimeLibcallImpl<FPROUND_F128_F64>;

// SPARC32, with and without soft-float
def _Q_add : RuntimeLibcallImpl<ADD_F128>;
def _Q_sub : RuntimeLibcallImpl<SUB_F128>;
def _Q_mul : RuntimeLibcallImpl<MUL_F128>;
def _Q_div : RuntimeLibcallImpl<DIV_F128>;
def _Q_sqrt : RuntimeLibcallImpl<SQRT_F128>;
def _Q_qtoi : RuntimeLibcallImpl<FPTOSINT_F128_I32>;
def _Q_qtou : RuntimeLibcallImpl<FPTOUINT_F128_I32>;
def _Q_itoq : RuntimeLibcallImpl<SINTTOFP_I32_F128>;
def _Q_utoq : RuntimeLibcallImpl<UINTTOFP_I32_F128>;
def _Q_stoq : RuntimeLibcallImpl<FPEXT_F32_F128>;
def _Q_dtoq : RuntimeLibcallImpl<FPEXT_F64_F128>;
def _Q_qtos : RuntimeLibcallImpl<FPROUND_F128_F32>;
def _Q_qtod : RuntimeLibcallImpl<FPROUND_F128_F64>;

// SPARC32
def _Q_qtoll : RuntimeLibcallImpl<FPTOSINT_F128_I64>;
def _Q_qtoull : RuntimeLibcallImpl<FPTOUINT_F128_I64>;
def _Q_lltoq : RuntimeLibcallImpl<SINTTOFP_I64_F128>;
def _Q_ulltoq : RuntimeLibcallImpl<UINTTOFP_I64_F128>;

def isSPARC : RuntimeLibcallAvailability<(all_of IsSPARC)>;
def isSPARC32 : RuntimeLibcallAvailability<(all_of IsSPARC32)>;
def isSPARC64 : RuntimeLibcallAvailability<(all_of IsSPARC64)>;

defvar SPARC64_MulDivCalls = [
  __mulsi3, __divsi3, __modsi3, __udivsi3, __umodsi3
];

def SparcCompilerRt : LibcallLibrary<"compiler-rt",
  (add sparc_umul, sparc_div, sparc_udiv, sparc_rem, sparc_urem,
       LibcallImpls<(add _Q_qtoll, _Q_qtoull, _Q_lltoq, _Q_ulltoq), isSPARC32>,
       LibcallImpls<(add SPARC64_MulDivCalls), isSPARC64>), isSPARC>;

// SPARC's stack protector, which has no __stack_chk_guard on Linux.
def SPARCStackProtectorLibc : LibcallLibrary<"libc",
  (add has__stack_chk_fail,
       AvailableIf<__stack_chk_guard, isNotOSLinuxAndNotOSOpenBSD>,
       has__stack_smash_handler, has___guard_local), isSPARC>;

def SPARCSystemLibrary
    : SystemRuntimeLibrary<isSPARC,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

def : LibraryExclusion<"compiler-rt", isSPARC, SPARC64_MulDivCalls>;

//===----------------------------------------------------------------------===//
// SPIRV Runtime Libcalls
//===----------------------------------------------------------------------===//

def isSPIRV : RuntimeLibcallAvailability<(all_of IsSPIRV)>;

// No calls FIXME: Add memcpy/memset is a hack to skip
// PreISelIntrinsicLowering in favor of SPIRVPrepareFunctions;
// probably should remove that and just use the default one.
// Isolated so SPIRV gets only memset and memcpy from libc.
def SPIRVLibc : LibcallLibrary<"libc", (add memset, memcpy), isSPIRV> {
  let Isolated = true;
}

def SPIRVSystemLibrary : SystemRuntimeLibrary<isSPIRV, ["libc"]>;

//===----------------------------------------------------------------------===//
// Windows Runtime Libcalls
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> WindowsDivRemMulLibcalls = {
def _alldiv : RuntimeLibcallImpl<SDIV_I64>;
def _aulldiv : RuntimeLibcallImpl<UDIV_I64>;
def _allrem : RuntimeLibcallImpl<SREM_I64>;
def _aullrem : RuntimeLibcallImpl<UREM_I64>;
def _allmul : RuntimeLibcallImpl<MUL_I64>;
}

// FIXME: Should have utility function to filter by known provider.
defvar WindowsDivRemMulLibcallOverrides = [
  __divdi3, __udivdi3, __moddi3, __umoddi3, __muldi3
];

//===----------------------------------------------------------------------===//
// X86 Runtime Libcalls
//===----------------------------------------------------------------------===//

def isCygwinMinGW64
  : RuntimeLibcallAvailability<(all_of IsOSCygMing, IsX86_64)>;
def isCygwinMinGW32
  : RuntimeLibcallAvailability<(all_of IsOSCygMing, IsX86_32)>;

def isWin32NotCygMing : RuntimeLibcallAvailability<
  (all_of IsX86_32, IsOSWindowsOrUEFI, (not IsOSCygMing))>;
def isWin64NotCygMing : RuntimeLibcallAvailability<
  (all_of IsX86_64, IsOSWindowsOrUEFI, (not IsOSCygMing))>;

// X86's Windows CRT stack probes.
def WindowsCRTLibcX86 : LibcallLibrary<"libc",
  (add LibcallImpls<(add ___chkstk_ms), isCygwinMinGW64>,
       LibcallImpls<(add __chkstk), isWin64NotCygMing>,
       LibcallImpls<(add _alloca), isCygwinMinGW32>,
       LibcallImpls<(add _chkstk), isWin32NotCygMing>), isX86>;


// Some darwins have an optimized __bzero/bzero function.
def darwinHas__bzero : RuntimeLibcallAvailability<
  (all_of IsMacOSX, MacOSXVersionAtLeast<10, 6>)>;

// Use the f128 variants of math functions on x86
defvar X86_F128_Libcalls = LibcallImpls<(add LibmF128Libcalls), isGNUEnvironment>;

defvar MemChkLibcalls = [__memcpy_chk, __memset_chk, __memmove_chk];

def isX86_32WindowsMSVCOrItanium : RuntimeLibcallAvailability<
  (all_of IsX86_32, (any_of IsWindowsMSVCEnv, IsWindowsItaniumEnv))>;
def isX86_32NotWindowsMSVCOrItanium : RuntimeLibcallAvailability<
  (all_of IsX86_32, (not IsWindowsMSVCEnv), (not IsWindowsItaniumEnv))>;

// X86's compiler-rt extras. These include the x86_32 div/rem/mul
// helpers that replace the generic ones.
def X86CompilerRt : LibcallLibrary<"compiler-rt",
  (add LibcallImpls<(add __powitf2_f128), isNotOSMSVCRT>,
       LibcallsWithCC<(add WindowsDivRemMulLibcalls), X86_STDCALL,
                      isX86_32WindowsMSVCOrItanium>,
       LibcallImpls<(add WindowsDivRemMulLibcallOverrides),
                    isX86_32NotWindowsMSVCOrItanium>),
  isX86>;

// X86's libc extras. Darwin uses __bzero instead of bzero, and PS has
// no mem*_chk functions.
def X86Libc : LibcallLibrary<"libc",
  (add LibcallImpls<(add __bzero), darwinHas__bzero>,
       LibcallImpls<(add MemChkLibcalls), isNotPS>), isX86>;

// X86's libm extras.
def X86Libm : LibcallLibrary<"libm",
  (add X86_F128_Libcalls,
       LibcallImpls<(add LibmF128FiniteLibcalls), isGlibc>,
       LibcallImpls<(add sincosf, sincos), hasSinCos_f32_f64>,
       // frexpl/ldexpl are available on Windows too.
       LibcallImpls<(add frexpl, ldexpl), isLongDoubleWide>), isX86>;

def X86SystemLibrary
    : SystemRuntimeLibrary<isX86,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

def : LibraryExclusion<"compiler-rt", isX86,
  !listconcat(WindowsDivRemMulLibcallOverrides, [__powitf2_f128])>;
def : LibraryExclusion<"libc", isX86, !listconcat(MemChkLibcalls, [bzero])>;

//===----------------------------------------------------------------------===//
// XCore Runtime Libcalls
//===----------------------------------------------------------------------===//

def __memcpy_4 : RuntimeLibcallImpl<MEMCPY_ALIGN_4>;

def isXCore : RuntimeLibcallAvailability<(all_of IsXCore)>;

def XCoreLibc : LibcallLibrary<"libc",
  (add __memcpy_4, iprintf, siprintf, fiprintf), isXCore>;

// The _Float128 libm functions, provided by glibc.
def XCoreLibm : LibcallLibrary<"libm",
  (add LibcallImpls<(add LibmF128Libcalls, LibmF128FiniteLibcalls),
                    isGNUEnvironment>), isXCore>;

def XCoreSystemLibrary
    : SystemRuntimeLibrary<isXCore,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind"]>;

def : LibraryExclusion<"libm", isXCore, [sincos, sincosf]>;

//===----------------------------------------------------------------------===//
// ZOS Runtime Libcalls
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> ZOSRuntimeLibcalls = {
  def zos___TRNC_B : RuntimeLibcallImpl<TRUNC_F64, "@@TRNC@B">;
  def zos___FTRC_B : RuntimeLibcallImpl<TRUNC_F32, "@@FTRC@B">;
  def zos___LTRC_B : RuntimeLibcallImpl<TRUNC_F128, "@@LTRC@B">;
  def zos___WSQT_B : RuntimeLibcallImpl<SQRT_F64, "@@WSQT@B">;
  def zos___FSQT_B : RuntimeLibcallImpl<SQRT_F32, "@@FSQT@B">;
  def zos___LSQT_B : RuntimeLibcallImpl<SQRT_F128, "@@LSQT@B">;
  def zos___SSIN_B : RuntimeLibcallImpl<SIN_F64, "@@SSIN@B">;
  def zos___FSIN_B : RuntimeLibcallImpl<SIN_F32, "@@FSIN@B">;
  def zos___LSIN_B : RuntimeLibcallImpl<SIN_F128, "@@LSIN@B">;
  def zos___ROUN_B : RuntimeLibcallImpl<ROUND_F64, "@@ROUN@B">;
  def zos___ROUNFB : RuntimeLibcallImpl<ROUND_F32, "@@ROUNFB">;
  def zos___ROUNLB : RuntimeLibcallImpl<ROUND_F128, "@@ROUNLB">;
  def zos___SRNT_B : RuntimeLibcallImpl<RINT_F64, "@@SRNT@B">;
  def zos___RINTFB : RuntimeLibcallImpl<RINT_F32, "@@RINTFB">;
  def zos___RINTLB : RuntimeLibcallImpl<RINT_F128, "@@RINTLB">;
  def zos___WFMD_B : RuntimeLibcallImpl<REM_F64, "@@WFMD@B">;
  def zos___FFMD_B : RuntimeLibcallImpl<REM_F32, "@@FFMD@B">;
  def zos___LFMD_B : RuntimeLibcallImpl<REM_F128, "@@LFMD@B">;
  def zos___WPOW_B : RuntimeLibcallImpl<POW_F64, "@@WPOW@B">;
  def zos___FPOW_B : RuntimeLibcallImpl<POW_F32, "@@FPOW@B">;
  def zos___LPOW_B : RuntimeLibcallImpl<POW_F128, "@@LPOW@B">;
  def zos___NBYI_B : RuntimeLibcallImpl<NEARBYINT_F64, "@@NBYI@B">;
  def zos___NBYIFB : RuntimeLibcallImpl<NEARBYINT_F32, "@@NBYIFB">;
  def zos___NBYILB : RuntimeLibcallImpl<NEARBYINT_F128, "@@NBYILB">;
  def zos___ROND_B : RuntimeLibcallImpl<LROUND_F64, "@@ROND@B">;
  def zos___FRND_B : RuntimeLibcallImpl<LROUND_F32, "@@FRND@B">;
  def zos___LRND_B : RuntimeLibcallImpl<LROUND_F128, "@@LRND@B">;
  def zos___LRNT_B : RuntimeLibcallImpl<LRINT_F64, "@@LRNT@B">;
  def zos___LRNTFB : RuntimeLibcallImpl<LRINT_F32, "@@LRNTFB">;
  def zos___LRNTLB : RuntimeLibcallImpl<LRINT_F128, "@@LRNTLB">;
  def zos___WLOG_B : RuntimeLibcallImpl<LOG_F64, "@@WLOG@B">;
  def zos___FLOG_B : RuntimeLibcallImpl<LOG_F32, "@@FLOG@B">;
  def zos___LLOG_B : RuntimeLibcallImpl<LOG_F128, "@@LLOG@B">;
  def zos___LOG2_B : RuntimeLibcallImpl<LOG2_F64, "@@LOG2@B">;
  def zos___FLG2_B : RuntimeLibcallImpl<LOG2_F32, "@@FLG2@B">;
  def zos___LLG2_B : RuntimeLibcallImpl<LOG2_F128, "@@LLG2@B">;
  def zos___WLG1_B : RuntimeLibcallImpl<LOG10_F64, "@@WLG1@B">;
  def zos___FLG1_B : RuntimeLibcallImpl<LOG10_F32, "@@FLG1@B">;
  def zos___LLG1_B : RuntimeLibcallImpl<LOG10_F128, "@@LLG1@B">;
  def zos___LLRD_B : RuntimeLibcallImpl<LLROUND_F64, "@@LLRD@B">;
  def zos___LLRDFB : RuntimeLibcallImpl<LLROUND_F32, "@@LLRDFB">;
  def zos___LLRDLB : RuntimeLibcallImpl<LLROUND_F128, "@@LLRDLB">;
  def zos___LLRT_B : RuntimeLibcallImpl<LLRINT_F64, "@@LLRT@B">;
  def zos___LLRTFB : RuntimeLibcallImpl<LLRINT_F32, "@@LLRTFB">;
  def zos___LLRTLB : RuntimeLibcallImpl<LLRINT_F128, "@@LLRTLB">;
  def zos___SLXP_B : RuntimeLibcallImpl<LDEXP_F64, "@@SLXP@B">;
  def zos___FLXP_B : RuntimeLibcallImpl<LDEXP_F32, "@@FLXP@B">;
  def zos___LLXP_B : RuntimeLibcallImpl<LDEXP_F128, "@@LLXP@B">;
  def zos___SFXP_B : RuntimeLibcallImpl<FREXP_F64, "@@SFXP@B">;
  def zos___FFXP_B : RuntimeLibcallImpl<FREXP_F32, "@@FFXP@B">;
  def zos___LFXP_B : RuntimeLibcallImpl<FREXP_F128, "@@LFXP@B">;
  def zos___FMIN_B : RuntimeLibcallImpl<FMIN_F64, "@@FMIN@B">;
  def zos___FMINFB : RuntimeLibcallImpl<FMIN_F32, "@@FMINFB">;
  def zos___FMINLB : RuntimeLibcallImpl<FMIN_F128, "@@FMINLB">;
  def zos___FMA_B : RuntimeLibcallImpl<FMA_F64, "@@FMA@B">;
  def zos___FMAFB : RuntimeLibcallImpl<FMA_F32, "@@FMAFB">;
  def zos___FMALB : RuntimeLibcallImpl<FMA_F128, "@@FMALB">;
  def zos___FMAX_B : RuntimeLibcallImpl<FMAX_F64, "@@FMAX@B">;
  def zos___FMAXFB : RuntimeLibcallImpl<FMAX_F32, "@@FMAXFB">;
  def zos___FMAXLB : RuntimeLibcallImpl<FMAX_F128, "@@FMAXLB">;
  def zos___SFLR_B : RuntimeLibcallImpl<FLOOR_F64, "@@SFLR@B">;
  def zos___FFLR_B : RuntimeLibcallImpl<FLOOR_F32, "@@FFLR@B">;
  def zos___LFLR_B : RuntimeLibcallImpl<FLOOR_F128, "@@LFLR@B">;
  def zos___WEXP_B : RuntimeLibcallImpl<EXP_F64, "@@WEXP@B">;
  def zos___FEXP_B : RuntimeLibcallImpl<EXP_F32, "@@FEXP@B">;
  def zos___LEXP_B : RuntimeLibcallImpl<EXP_F128, "@@LEXP@B">;
  def zos___EXP2_B : RuntimeLibcallImpl<EXP2_F64, "@@EXP2@B">;
  def zos___FXP2_B : RuntimeLibcallImpl<EXP2_F32, "@@FXP2@B">;
  def zos___LXP2_B : RuntimeLibcallImpl<EXP2_F128, "@@LXP2@B">;
  def zos___SCOS_B : RuntimeLibcallImpl<COS_F64, "@@SCOS@B">;
  def zos___FCOS_B : RuntimeLibcallImpl<COS_F32, "@@FCOS@B">;
  def zos___LCOS_B : RuntimeLibcallImpl<COS_F128, "@@LCOS@B">;
  def zos___DCPY_B : RuntimeLibcallImpl<COPYSIGN_F64, "@@DCPY@B">;
  def zos___FCPY_B : RuntimeLibcallImpl<COPYSIGN_F32, "@@FCPY@B">;
  def zos___LCPY_B : RuntimeLibcallImpl<COPYSIGN_F128, "@@LCPY@B">;
  def zos___SCEL_B : RuntimeLibcallImpl<CEIL_F64, "@@SCEL@B">;
  def zos___FCEL_B : RuntimeLibcallImpl<CEIL_F32, "@@FCEL@B">;
  def zos___LCEL_B : RuntimeLibcallImpl<CEIL_F128, "@@LCEL@B">;
  def zos___SCRT_B : RuntimeLibcallImpl<CBRT_F64, "@@SCRT@B">;
  def zos___FCBT_B : RuntimeLibcallImpl<CBRT_F32, "@@FCBT@B">;
  def zos___LCBT_B : RuntimeLibcallImpl<CBRT_F128, "@@LCBT@B">;
  def zos___STAN_B : RuntimeLibcallImpl<TAN_F64, "@@STAN@B">;
  def zos___FTAN_B : RuntimeLibcallImpl<TAN_F32, "@@FTAN@B">;
  def zos___LTAN_B : RuntimeLibcallImpl<TAN_F128, "@@LTAN@B">;
  def zos___WASN_B : RuntimeLibcallImpl<ASIN_F64, "@@WASN@B">;
  def zos___FASN_B : RuntimeLibcallImpl<ASIN_F32, "@@FASN@B">;
  def zos___LASN_B : RuntimeLibcallImpl<ASIN_F128, "@@LASN@B">;
  def zos___WACS_B : RuntimeLibcallImpl<ACOS_F64, "@@WACS@B">;
  def zos___FACS_B : RuntimeLibcallImpl<ACOS_F32, "@@FACS@B">;
  def zos___LACS_B : RuntimeLibcallImpl<ACOS_F128, "@@LACS@B">;
  def zos___SATN_B : RuntimeLibcallImpl<ATAN_F64, "@@SATN@B">;
  def zos___FATN_B : RuntimeLibcallImpl<ATAN_F32, "@@FATN@B">;
  def zos___LATN_B : RuntimeLibcallImpl<ATAN_F128, "@@LATN@B">;
  def zos___WAT2_B : RuntimeLibcallImpl<ATAN2_F64, "@@WAT2@B">;
  def zos___FAT2_B : RuntimeLibcallImpl<ATAN2_F32, "@@FAT2@B">;
  def zos___LAT2_B : RuntimeLibcallImpl<ATAN2_F128, "@@LAT2@B">;
  def zos___WSNH_B : RuntimeLibcallImpl<SINH_F64, "@@WSNH@B">;
  def zos___FSNH_B : RuntimeLibcallImpl<SINH_F32, "@@FSNH@B">;
  def zos___LSNH_B : RuntimeLibcallImpl<SINH_F128, "@@LSNH@B">;
  def zos___WCSH_B : RuntimeLibcallImpl<COSH_F64, "@@WCSH@B">;
  def zos___FCSH_B : RuntimeLibcallImpl<COSH_F32, "@@FCSH@B">;
  def zos___LCSH_B : RuntimeLibcallImpl<COSH_F128, "@@LCSH@B">;
  def zos___STNH_B : RuntimeLibcallImpl<TANH_F64, "@@STNH@B">;
  def zos___FTNH_B : RuntimeLibcallImpl<TANH_F32, "@@FTNH@B">;
  def zos___LTNH_B : RuntimeLibcallImpl<TANH_F128, "@@LTNH@B">;
}

def isSystemZZOS : RuntimeLibcallAvailability<(all_of IsSystemZ, IsOSzOS)>;

def ZOSLibc : LibcallLibrary<"libc", (add ZOSRuntimeLibcalls), isSystemZZOS>;

def SystemZZOSSystemLibrary
    : SystemRuntimeLibrary<isSystemZZOS,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind"]>;

//===----------------------------------------------------------------------===//
// WebAssembly Runtime Libcalls
//===----------------------------------------------------------------------===//

// Define the emscripten name for return address helper.
// TODO: when implementing other Wasm backends, make this generic or only do
// this on emscripten depending on what they end up doing.
def emscripten_return_address : RuntimeLibcallImpl<RETURN_ADDRESS>;

def isWasm : RuntimeLibcallAvailability<(all_of IsWasm)>;
def isOSEmscripten : RuntimeLibcallAvailability<(all_of IsOSEmscripten)>;

def WasmLibc : LibcallLibrary<"libc",
  (add LibcallImpls<(add __small_printf, __small_sprintf, __small_fprintf),
                    isOSEmscripten>),
  isWasm>;

// Wasm's compiler-rt extras. Unlike other targets, Wasm provides the i128
// helpers on wasm32 too.
def WasmCompilerRt : LibcallLibrary<"compiler-rt",
  (add Int128RTLibcalls,
       CompilerRTOnlyInt64Libcalls, CompilerRTOnlyInt128Libcalls,
       emscripten_return_address),
  isWasm>;

def WasmExceptionRuntime : LibcallLibrary<"unwind",
  (add _Unwind_GetWasmLPadContext), isWasm>;

def WasmSystemLibrary
    : SystemRuntimeLibrary<isWasm,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

def : LibraryExclusion<"libm", isWasm, [sincos, sincosf, sincosl]>;

//===----------------------------------------------------------------------===//
// Legacy Default Runtime Libcalls
//===----------------------------------------------------------------------===//

// TODO: Should make every target explicit.
def isDefaultLibcallArch : RuntimeLibcallAvailability<
  (any_of IsMIPS, IsLoongArch, IsVE, IsBPF, IsArchCSKY, IsArchArc, IsArchM68k,
          IsArchXtensa, (all_of IsSystemZ, (not IsOSzOS)))>;

// FIXME: libgcc does not provide the min and max operations, or the 8 byte
// operations on 32-bit targets. The user provides them with +forced-atomics.
def MIPSSync : LibcallLibrary<"compiler-rt",
  (add __sync_synchronize, SyncImpls<SyncOps, [1, 2, 4, 8]>.Impls),
  RuntimeLibcallAvailability<(all_of IsMIPS)>>;

def CSKYSync : LibcallLibrary<"compiler-rt",
  (add __sync_synchronize,
       LibcallImpls<(add SyncImpls<SyncLibgccOps, [1, 2, 4]>.Impls),
                    isOSLinux>),
  RuntimeLibcallAvailability<(all_of IsArchCSKY)>>;

// FIXME: libgcc only provides these on Linux, without the min and max
// operations.
def M68kSync : LibcallLibrary<"compiler-rt",
  (add SyncImpls<SyncOps, [1, 2, 4]>.Impls),
  RuntimeLibcallAvailability<(all_of IsArchM68k)>>;

def LegacyDefaultSystemLibrary
    : SystemRuntimeLibrary<isDefaultLibcallArch,
                           ["compiler-rt", "libatomic", "llvm-client-runtime",
                            "libm", "libc", "unwind", "clang_rt.asan"]>;

//===----------------------------------------------------------------------===//
// Vector math libraries
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Accelerate framework functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> ACCELERATE_VECFUNCS = {
  def vacosf : RuntimeLibcallImpl<ACOS_V4F32>;
  def vacoshf : RuntimeLibcallImpl<ACOSH_V4F32>;
  def vasinf : RuntimeLibcallImpl<ASIN_V4F32>;
  def vasinhf : RuntimeLibcallImpl<ASINH_V4F32>;
  def vatan2f : RuntimeLibcallImpl<ATAN2_V4F32>;
  def vatanf : RuntimeLibcallImpl<ATAN_V4F32>;
  def vatanhf : RuntimeLibcallImpl<ATANH_V4F32>;
  def vceilf : RuntimeLibcallImpl<CEIL_V4F32>;
  def vcosf : RuntimeLibcallImpl<COS_V4F32>;
  def vcoshf : RuntimeLibcallImpl<COSH_V4F32>;
  def vexpf : RuntimeLibcallImpl<EXP_V4F32>;
  def vexpm1f : RuntimeLibcallImpl<EXPM1_V4F32>;
  def vfabsf : RuntimeLibcallImpl<FABS_V4F32>;
  def vfloorf : RuntimeLibcallImpl<FLOOR_V4F32>;
  def vlog10f : RuntimeLibcallImpl<LOG10_V4F32>;
  def vlog1pf : RuntimeLibcallImpl<LOG1P_V4F32>;
  def vlogbf : RuntimeLibcallImpl<LOGB_V4F32>;
  def vlogf : RuntimeLibcallImpl<LOG_V4F32>;
  def vsinf : RuntimeLibcallImpl<SIN_V4F32>;
  def vsinhf : RuntimeLibcallImpl<SINH_V4F32>;
  def vsqrtf : RuntimeLibcallImpl<SQRT_V4F32>;
  def vtanf : RuntimeLibcallImpl<TAN_V4F32>;
  def vtanhf : RuntimeLibcallImpl<TANH_V4F32>;
}

//===----------------------------------------------------------------------===//
// Darwin_libsystem_m vector functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> DARWIN_LIBSYSTEM_M_VECFUNCS = {
  def _simd_acos_d2 : RuntimeLibcallImpl<ACOS_V2F64>;
  def _simd_acos_f4 : RuntimeLibcallImpl<ACOS_V4F32>;
  def _simd_acosh_d2 : RuntimeLibcallImpl<ACOSH_V2F64>;
  def _simd_acosh_f4 : RuntimeLibcallImpl<ACOSH_V4F32>;
  def _simd_asin_d2 : RuntimeLibcallImpl<ASIN_V2F64>;
  def _simd_asin_f4 : RuntimeLibcallImpl<ASIN_V4F32>;
  def _simd_asinh_d2 : RuntimeLibcallImpl<ASINH_V2F64>;
  def _simd_asinh_f4 : RuntimeLibcallImpl<ASINH_V4F32>;
  def _simd_atan2_d2 : RuntimeLibcallImpl<ATAN2_V2F64>;
  def _simd_atan2_f4 : RuntimeLibcallImpl<ATAN2_V4F32>;
  def _simd_atan_d2 : RuntimeLibcallImpl<ATAN_V2F64>;
  def _simd_atan_f4 : RuntimeLibcallImpl<ATAN_V4F32>;
  def _simd_atanh_d2 : RuntimeLibcallImpl<ATANH_V2F64>;
  def _simd_atanh_f4 : RuntimeLibcallImpl<ATANH_V4F32>;
  def _simd_cbrt_d2 : RuntimeLibcallImpl<CBRT_V2F64>;
  def _simd_cbrt_f4 : RuntimeLibcallImpl<CBRT_V4F32>;
  def _simd_cos_d2 : RuntimeLibcallImpl<COS_V2F64>;
  def _simd_cos_f4 : RuntimeLibcallImpl<COS_V4F32>;
  def _simd_cosh_d2 : RuntimeLibcallImpl<COSH_V2F64>;
  def _simd_cosh_f4 : RuntimeLibcallImpl<COSH_V4F32>;
  def _simd_cospi_d2 : RuntimeLibcallImpl<COSPI_V2F64>;
  def _simd_cospi_f4 : RuntimeLibcallImpl<COSPI_V4F32>;
  def _simd_erf_d2 : RuntimeLibcallImpl<ERF_V2F64>;
  def _simd_erf_f4 : RuntimeLibcallImpl<ERF_V4F32>;
  def _simd_erfc_d2 : RuntimeLibcallImpl<ERFC_V2F64>;
  def _simd_erfc_f4 : RuntimeLibcallImpl<ERFC_V4F32>;
  def _simd_exp10_d2 : RuntimeLibcallImpl<EXP10_V2F64>;
  def _simd_exp10_f4 : RuntimeLibcallImpl<EXP10_V4F32>;
  def _simd_exp2_d2 : RuntimeLibcallImpl<EXP2_V2F64>;
  def _simd_exp2_f4 : RuntimeLibcallImpl<EXP2_V4F32>;
  def _simd_exp_d2 : RuntimeLibcallImpl<EXP_V2F64>;
  def _simd_exp_f4 : RuntimeLibcallImpl<EXP_V4F32>;
  def _simd_expm1_d2 : RuntimeLibcallImpl<EXPM1_V2F64>;
  def _simd_expm1_f4 : RuntimeLibcallImpl<EXPM1_V4F32>;
  def _simd_hypot_d2 : RuntimeLibcallImpl<HYPOT_V2F64>;
  def _simd_hypot_f4 : RuntimeLibcallImpl<HYPOT_V4F32>;
  def _simd_lgamma_d2 : RuntimeLibcallImpl<LGAMMA_V2F64>;
  def _simd_lgamma_f4 : RuntimeLibcallImpl<LGAMMA_V4F32>;
  def _simd_log10_d2 : RuntimeLibcallImpl<LOG10_V2F64>;
  def _simd_log10_f4 : RuntimeLibcallImpl<LOG10_V4F32>;
  def _simd_log1p_d2 : RuntimeLibcallImpl<LOG1P_V2F64>;
  def _simd_log1p_f4 : RuntimeLibcallImpl<LOG1P_V4F32>;
  def _simd_log2_d2 : RuntimeLibcallImpl<LOG2_V2F64>;
  def _simd_log2_f4 : RuntimeLibcallImpl<LOG2_V4F32>;
  def _simd_log_d2 : RuntimeLibcallImpl<LOG_V2F64>;
  def _simd_log_f4 : RuntimeLibcallImpl<LOG_V4F32>;
  def _simd_nextafter_d2 : RuntimeLibcallImpl<NEXTAFTER_V2F64>;
  def _simd_nextafter_f4 : RuntimeLibcallImpl<NEXTAFTER_V4F32>;
  def _simd_pow_d2 : RuntimeLibcallImpl<POW_V2F64>;
  def _simd_pow_f4 : RuntimeLibcallImpl<POW_V4F32>;
  def _simd_remainder_d2 : RuntimeLibcallImpl<REMAINDER_V2F64>;
  def _simd_remainder_f4 : RuntimeLibcallImpl<REMAINDER_V4F32>;
  def _simd_sin_d2 : RuntimeLibcallImpl<SIN_V2F64>;
  def _simd_sin_f4 : RuntimeLibcallImpl<SIN_V4F32>;
  def _simd_sinh_d2 : RuntimeLibcallImpl<SINH_V2F64>;
  def _simd_sinh_f4 : RuntimeLibcallImpl<SINH_V4F32>;
  def _simd_sinpi_d2 : RuntimeLibcallImpl<SINPI_V2F64>;
  def _simd_sinpi_f4 : RuntimeLibcallImpl<SINPI_V4F32>;
  def _simd_tan_d2 : RuntimeLibcallImpl<TAN_V2F64>;
  def _simd_tan_f4 : RuntimeLibcallImpl<TAN_V4F32>;
  def _simd_tanh_d2 : RuntimeLibcallImpl<TANH_V2F64>;
  def _simd_tanh_f4 : RuntimeLibcallImpl<TANH_V4F32>;
  def _simd_tanpi_d2 : RuntimeLibcallImpl<TANPI_V2F64>;
  def _simd_tanpi_f4 : RuntimeLibcallImpl<TANPI_V4F32>;
  def _simd_tgamma_d2 : RuntimeLibcallImpl<TGAMMA_V2F64>;
  def _simd_tgamma_f4 : RuntimeLibcallImpl<TGAMMA_V4F32>;
}

//===----------------------------------------------------------------------===//
// GLIBC Vector Math library LIBMVEC functions
//===----------------------------------------------------------------------===//

defvar LIBMVECPrefix = "LIBMVEC_";

class LibmvecLibcall<RuntimeLibcall P>
    : RuntimeLibcallImpl<P, !substr(NAME, !size(LIBMVECPrefix))>;

defset list<RuntimeLibcallImpl> LIBMVEC_X86_VECFUNCS = {
  def LIBMVEC__ZGVbN2v___exp_finite : LibmvecLibcall<EXP_FINITE_V2F64>;
  def LIBMVEC__ZGVbN2v___log_finite : LibmvecLibcall<LOG_FINITE_V2F64>;
  def LIBMVEC__ZGVbN2v_acosh : LibmvecLibcall<ACOSH_V2F64>;
  def LIBMVEC__ZGVbN2v_asinh : LibmvecLibcall<ASINH_V2F64>;
  def LIBMVEC__ZGVbN2v_atanh : LibmvecLibcall<ATANH_V2F64>;
  def LIBMVEC__ZGVbN2v_cbrt : LibmvecLibcall<CBRT_V2F64>;
  def LIBMVEC__ZGVbN2v_cos : LibmvecLibcall<COS_V2F64>;
  def LIBMVEC__ZGVbN2v_erf : LibmvecLibcall<ERF_V2F64>;
  def LIBMVEC__ZGVbN2v_erfc : LibmvecLibcall<ERFC_V2F64>;
  def LIBMVEC__ZGVbN2v_exp : LibmvecLibcall<EXP_V2F64>;
  def LIBMVEC__ZGVbN2v_expm1 : LibmvecLibcall<EXPM1_V2F64>;
  def LIBMVEC__ZGVbN2v_log : LibmvecLibcall<LOG_V2F64>;
  def LIBMVEC__ZGVbN2v_log1p : LibmvecLibcall<LOG1P_V2F64>;
  def LIBMVEC__ZGVbN2v_sin : LibmvecLibcall<SIN_V2F64>;
  def LIBMVEC__ZGVbN2v_tan : LibmvecLibcall<TAN_V2F64>;
  def LIBMVEC__ZGVbN2vv___pow_finite : LibmvecLibcall<POW_FINITE_V2F64>;
  def LIBMVEC__ZGVbN2vv_pow : LibmvecLibcall<POW_V2F64>;
  def LIBMVEC__ZGVbN4v___expf_finite : LibmvecLibcall<EXP_FINITE_V4F32>;
  def LIBMVEC__ZGVbN4v___logf_finite : LibmvecLibcall<LOG_FINITE_V4F32>;
  def LIBMVEC__ZGVbN4v_acoshf : LibmvecLibcall<ACOSH_V4F32>;
  def LIBMVEC__ZGVbN4v_asinhf : LibmvecLibcall<ASINH_V4F32>;
  def LIBMVEC__ZGVbN4v_atanhf : LibmvecLibcall<ATANH_V4F32>;
  def LIBMVEC__ZGVbN4v_cbrtf : LibmvecLibcall<CBRT_V4F32>;
  def LIBMVEC__ZGVbN4v_cosf : LibmvecLibcall<COS_V4F32>;
  def LIBMVEC__ZGVbN4v_erfcf : LibmvecLibcall<ERFC_V4F32>;
  def LIBMVEC__ZGVbN4v_erff : LibmvecLibcall<ERF_V4F32>;
  def LIBMVEC__ZGVbN4v_expf : LibmvecLibcall<EXP_V4F32>;
  def LIBMVEC__ZGVbN4v_expm1f : LibmvecLibcall<EXPM1_V4F32>;
  def LIBMVEC__ZGVbN4v_log1pf : LibmvecLibcall<LOG1P_V4F32>;
  def LIBMVEC__ZGVbN4v_logf : LibmvecLibcall<LOG_V4F32>;
  def LIBMVEC__ZGVbN4v_sinf : LibmvecLibcall<SIN_V4F32>;
  def LIBMVEC__ZGVbN4v_tanf : LibmvecLibcall<TAN_V4F32>;
  def LIBMVEC__ZGVbN4vv___powf_finite : LibmvecLibcall<POW_FINITE_V4F32>;
  def LIBMVEC__ZGVbN4vv_powf : LibmvecLibcall<POW_V4F32>;
  def LIBMVEC__ZGVdN4v___exp_finite : LibmvecLibcall<EXP_FINITE_V4F64>;
  def LIBMVEC__ZGVdN4v___log_finite : LibmvecLibcall<LOG_FINITE_V4F64>;
  def LIBMVEC__ZGVdN4v_acosh : LibmvecLibcall<ACOSH_V4F64>;
  def LIBMVEC__ZGVdN4v_asinh : LibmvecLibcall<ASINH_V4F64>;
  def LIBMVEC__ZGVdN4v_atanh : LibmvecLibcall<ATANH_V4F64>;
  def LIBMVEC__ZGVdN4v_cbrt : LibmvecLibcall<CBRT_V4F64>;
  def LIBMVEC__ZGVdN4v_cos : LibmvecLibcall<COS_V4F64>;
  def LIBMVEC__ZGVdN4v_erf : LibmvecLibcall<ERF_V4F64>;
  def LIBMVEC__ZGVdN4v_erfc : LibmvecLibcall<ERFC_V4F64>;
  def LIBMVEC__ZGVdN4v_exp : LibmvecLibcall<EXP_V4F64>;
  def LIBMVEC__ZGVdN4v_expm1 : LibmvecLibcall<EXPM1_V4F64>;
  def LIBMVEC__ZGVdN4v_log : LibmvecLibcall<LOG_V4F64>;
  def LIBMVEC__ZGVdN4v_log1p : LibmvecLibcall<LOG1P_V4F64>;
  def LIBMVEC__ZGVdN4v_sin : LibmvecLibcall<SIN_V4F64>;
  def LIBMVEC__ZGVdN4v_tan : LibmvecLibcall<TAN_V4F64>;
  def LIBMVEC__ZGVdN4vv___pow_finite : LibmvecLibcall<POW_FINITE_V4F64>;
  def LIBMVEC__ZGVdN4vv_pow : LibmvecLibcall<POW_V4F64>;
  def LIBMVEC__ZGVdN8v___expf_finite : LibmvecLibcall<EXP_FINITE_V8F32>;
  def LIBMVEC__ZGVdN8v___logf_finite : LibmvecLibcall<LOG_FINITE_V8F32>;
  def LIBMVEC__ZGVdN8v_acoshf : LibmvecLibcall<ACOSH_V8F32>;
  def LIBMVEC__ZGVdN8v_asinhf : LibmvecLibcall<ASINH_V8F32>;
  def LIBMVEC__ZGVdN8v_atanhf : LibmvecLibcall<ATANH_V8F32>;
  def LIBMVEC__ZGVdN8v_cbrtf : LibmvecLibcall<CBRT_V8F32>;
  def LIBMVEC__ZGVdN8v_cosf : LibmvecLibcall<COS_V8F32>;
  def LIBMVEC__ZGVdN8v_erfcf : LibmvecLibcall<ERFC_V8F32>;
  def LIBMVEC__ZGVdN8v_erff : LibmvecLibcall<ERF_V8F32>;
  def LIBMVEC__ZGVdN8v_expf : LibmvecLibcall<EXP_V8F32>;
  def LIBMVEC__ZGVdN8v_expm1f : LibmvecLibcall<EXPM1_V8F32>;
  def LIBMVEC__ZGVdN8v_log1pf : LibmvecLibcall<LOG1P_V8F32>;
  def LIBMVEC__ZGVdN8v_logf : LibmvecLibcall<LOG_V8F32>;
  def LIBMVEC__ZGVdN8v_sinf : LibmvecLibcall<SIN_V8F32>;
  def LIBMVEC__ZGVdN8v_tanf : LibmvecLibcall<TAN_V8F32>;
  def LIBMVEC__ZGVdN8vv___powf_finite : LibmvecLibcall<POW_FINITE_V8F32>;
  def LIBMVEC__ZGVdN8vv_powf : LibmvecLibcall<POW_V8F32>;
}

defset list<RuntimeLibcallImpl> LIBMVEC_AARCH64_VECFUNCS = {
  def LIBMVEC__ZGVnN2v_acos : LibmvecLibcall<ACOS_V2F64>;
  def LIBMVEC__ZGVnN2v_acosf : LibmvecLibcall<ACOS_V2F32>;
  def LIBMVEC__ZGVnN2v_acosh : LibmvecLibcall<ACOSH_V2F64>;
  def LIBMVEC__ZGVnN2v_acoshf : LibmvecLibcall<ACOSH_V2F32>;
  def LIBMVEC__ZGVnN2v_asin : LibmvecLibcall<ASIN_V2F64>;
  def LIBMVEC__ZGVnN2v_asinf : LibmvecLibcall<ASIN_V2F32>;
  def LIBMVEC__ZGVnN2v_asinh : LibmvecLibcall<ASINH_V2F64>;
  def LIBMVEC__ZGVnN2v_asinhf : LibmvecLibcall<ASINH_V2F32>;
  def LIBMVEC__ZGVnN2v_atan : LibmvecLibcall<ATAN_V2F64>;
  def LIBMVEC__ZGVnN2v_atanf : LibmvecLibcall<ATAN_V2F32>;
  def LIBMVEC__ZGVnN2v_atanh : LibmvecLibcall<ATANH_V2F64>;
  def LIBMVEC__ZGVnN2v_atanhf : LibmvecLibcall<ATANH_V2F32>;
  def LIBMVEC__ZGVnN2v_cbrt : LibmvecLibcall<CBRT_V2F64>;
  def LIBMVEC__ZGVnN2v_cbrtf : LibmvecLibcall<CBRT_V2F32>;
  def LIBMVEC__ZGVnN2v_cos : LibmvecLibcall<COS_V2F64>;
  def LIBMVEC__ZGVnN2v_cosf : LibmvecLibcall<COS_V2F32>;
  def LIBMVEC__ZGVnN2v_cosh : LibmvecLibcall<COSH_V2F64>;
  def LIBMVEC__ZGVnN2v_coshf : LibmvecLibcall<COSH_V2F32>;
  def LIBMVEC__ZGVnN2v_erf : LibmvecLibcall<ERF_V2F64>;
  def LIBMVEC__ZGVnN2v_erfc : LibmvecLibcall<ERFC_V2F64>;
  def LIBMVEC__ZGVnN2v_erfcf : LibmvecLibcall<ERFC_V2F32>;
  def LIBMVEC__ZGVnN2v_erff : LibmvecLibcall<ERF_V2F32>;
  def LIBMVEC__ZGVnN2v_exp : LibmvecLibcall<EXP_V2F64>;
  def LIBMVEC__ZGVnN2v_exp10 : LibmvecLibcall<EXP10_V2F64>;
  def LIBMVEC__ZGVnN2v_exp10f : LibmvecLibcall<EXP10_V2F32>;
  def LIBMVEC__ZGVnN2v_exp2 : LibmvecLibcall<EXP2_V2F64>;
  def LIBMVEC__ZGVnN2v_exp2f : LibmvecLibcall<EXP2_V2F32>;
  def LIBMVEC__ZGVnN2v_expf : LibmvecLibcall<EXP_V2F32>;
  def LIBMVEC__ZGVnN2v_expm1 : LibmvecLibcall<EXPM1_V2F64>;
  def LIBMVEC__ZGVnN2v_expm1f : LibmvecLibcall<EXPM1_V2F32>;
  def LIBMVEC__ZGVnN2v_log : LibmvecLibcall<LOG_V2F64>;
  def LIBMVEC__ZGVnN2v_log10 : LibmvecLibcall<LOG10_V2F64>;
  def LIBMVEC__ZGVnN2v_log10f : LibmvecLibcall<LOG10_V2F32>;
  def LIBMVEC__ZGVnN2v_log1p : LibmvecLibcall<LOG1P_V2F64>;
  def LIBMVEC__ZGVnN2v_log1pf : LibmvecLibcall<LOG1P_V2F32>;
  def LIBMVEC__ZGVnN2v_log2 : LibmvecLibcall<LOG2_V2F64>;
  def LIBMVEC__ZGVnN2v_log2f : LibmvecLibcall<LOG2_V2F32>;
  def LIBMVEC__ZGVnN2v_logf : LibmvecLibcall<LOG_V2F32>;
  def LIBMVEC__ZGVnN2v_sin : LibmvecLibcall<SIN_V2F64>;
  def LIBMVEC__ZGVnN2v_sinf : LibmvecLibcall<SIN_V2F32>;
  def LIBMVEC__ZGVnN2v_sinh : LibmvecLibcall<SINH_V2F64>;
  def LIBMVEC__ZGVnN2v_sinhf : LibmvecLibcall<SINH_V2F32>;
  def LIBMVEC__ZGVnN2v_tan : LibmvecLibcall<TAN_V2F64>;
  def LIBMVEC__ZGVnN2v_tanf : LibmvecLibcall<TAN_V2F32>;
  def LIBMVEC__ZGVnN2v_tanh : LibmvecLibcall<TANH_V2F64>;
  def LIBMVEC__ZGVnN2v_tanhf : LibmvecLibcall<TANH_V2F32>;
  def LIBMVEC__ZGVnN2vv_atan2 : LibmvecLibcall<ATAN2_V2F64>;
  def LIBMVEC__ZGVnN2vv_atan2f : LibmvecLibcall<ATAN2_V2F32>;
  def LIBMVEC__ZGVnN2vv_hypot : LibmvecLibcall<HYPOT_V2F64>;
  def LIBMVEC__ZGVnN2vv_hypotf : LibmvecLibcall<HYPOT_V2F32>;
  def LIBMVEC__ZGVnN2vv_pow : LibmvecLibcall<POW_V2F64>;
  def LIBMVEC__ZGVnN2vv_powf : LibmvecLibcall<POW_V2F32>;
  def LIBMVEC__ZGVnN4v_acosf : LibmvecLibcall<ACOS_V4F32>;
  def LIBMVEC__ZGVnN4v_acoshf : LibmvecLibcall<ACOSH_V4F32>;
  def LIBMVEC__ZGVnN4v_asinf : LibmvecLibcall<ASIN_V4F32>;
  def LIBMVEC__ZGVnN4v_asinhf : LibmvecLibcall<ASINH_V4F32>;
  def LIBMVEC__ZGVnN4v_atanf : LibmvecLibcall<ATAN_V4F32>;
  def LIBMVEC__ZGVnN4v_atanhf : LibmvecLibcall<ATANH_V4F32>;
  def LIBMVEC__ZGVnN4v_cbrtf : LibmvecLibcall<CBRT_V4F32>;
  def LIBMVEC__ZGVnN4v_cosf : LibmvecLibcall<COS_V4F32>;
  def LIBMVEC__ZGVnN4v_coshf : LibmvecLibcall<COSH_V4F32>;
  def LIBMVEC__ZGVnN4v_erfcf : LibmvecLibcall<ERFC_V4F32>;
  def LIBMVEC__ZGVnN4v_erff : LibmvecLibcall<ERF_V4F32>;
  def LIBMVEC__ZGVnN4v_exp10f : LibmvecLibcall<EXP10_V4F32>;
  def LIBMVEC__ZGVnN4v_exp2f : LibmvecLibcall<EXP2_V4F32>;
  def LIBMVEC__ZGVnN4v_expf : LibmvecLibcall<EXP_V4F32>;
  def LIBMVEC__ZGVnN4v_expm1f : LibmvecLibcall<EXPM1_V4F32>;
  def LIBMVEC__ZGVnN4v_log10f : LibmvecLibcall<LOG10_V4F32>;
  def LIBMVEC__ZGVnN4v_log1pf : LibmvecLibcall<LOG1P_V4F32>;
  def LIBMVEC__ZGVnN4v_log2f : LibmvecLibcall<LOG2_V4F32>;
  def LIBMVEC__ZGVnN4v_logf : LibmvecLibcall<LOG_V4F32>;
  def LIBMVEC__ZGVnN4v_sinf : LibmvecLibcall<SIN_V4F32>;
  def LIBMVEC__ZGVnN4v_sinhf : LibmvecLibcall<SINH_V4F32>;
  def LIBMVEC__ZGVnN4v_tanf : LibmvecLibcall<TAN_V4F32>;
  def LIBMVEC__ZGVnN4v_tanhf : LibmvecLibcall<TANH_V4F32>;
  def LIBMVEC__ZGVnN4vv_atan2f : LibmvecLibcall<ATAN2_V4F32>;
  def LIBMVEC__ZGVnN4vv_hypotf : LibmvecLibcall<HYPOT_V4F32>;
  def LIBMVEC__ZGVnN4vv_powf : LibmvecLibcall<POW_V4F32>;
  def LIBMVEC__ZGVsMxv_acos : LibmvecLibcall<ACOS_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_acosf : LibmvecLibcall<ACOS_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_acosh : LibmvecLibcall<ACOSH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_acoshf : LibmvecLibcall<ACOSH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_asin : LibmvecLibcall<ASIN_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_asinf : LibmvecLibcall<ASIN_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_asinh : LibmvecLibcall<ASINH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_asinhf : LibmvecLibcall<ASINH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_atan : LibmvecLibcall<ATAN_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_atanf : LibmvecLibcall<ATAN_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_atanh : LibmvecLibcall<ATANH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_atanhf : LibmvecLibcall<ATANH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_cbrt : LibmvecLibcall<CBRT_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_cbrtf : LibmvecLibcall<CBRT_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_cos : LibmvecLibcall<COS_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_cosf : LibmvecLibcall<COS_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_cosh : LibmvecLibcall<COSH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_coshf : LibmvecLibcall<COSH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_erf : LibmvecLibcall<ERF_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_erfc : LibmvecLibcall<ERFC_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_erfcf : LibmvecLibcall<ERFC_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_erff : LibmvecLibcall<ERF_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_exp : LibmvecLibcall<EXP_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_exp10 : LibmvecLibcall<EXP10_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_exp10f : LibmvecLibcall<EXP10_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_exp2 : LibmvecLibcall<EXP2_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_exp2f : LibmvecLibcall<EXP2_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_expf : LibmvecLibcall<EXP_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_expm1 : LibmvecLibcall<EXPM1_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_expm1f : LibmvecLibcall<EXPM1_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_log : LibmvecLibcall<LOG_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_log10 : LibmvecLibcall<LOG10_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_log10f : LibmvecLibcall<LOG10_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_log1p : LibmvecLibcall<LOG1P_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_log1pf : LibmvecLibcall<LOG1P_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_log2 : LibmvecLibcall<LOG2_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_log2f : LibmvecLibcall<LOG2_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_logf : LibmvecLibcall<LOG_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_sin : LibmvecLibcall<SIN_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_sinf : LibmvecLibcall<SIN_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_sinh : LibmvecLibcall<SINH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_sinhf : LibmvecLibcall<SINH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_tan : LibmvecLibcall<TAN_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_tanf : LibmvecLibcall<TAN_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxv_tanh : LibmvecLibcall<TANH_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxv_tanhf : LibmvecLibcall<TANH_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxvv_atan2 : LibmvecLibcall<ATAN2_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxvv_atan2f : LibmvecLibcall<ATAN2_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxvv_hypot : LibmvecLibcall<HYPOT_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxvv_hypotf : LibmvecLibcall<HYPOT_MASKED_NXV4F32>;
  def LIBMVEC__ZGVsMxvv_pow : LibmvecLibcall<POW_MASKED_NXV2F64>;
  def LIBMVEC__ZGVsMxvv_powf : LibmvecLibcall<POW_MASKED_NXV4F32>;
}

//===----------------------------------------------------------------------===//
// IBM MASS vector library (MASSV) functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> MASSV_VECFUNCS = {
  def __acosd2 : RuntimeLibcallImpl<ACOS_V2F64>;
  def __acosf4 : RuntimeLibcallImpl<ACOS_V4F32>;
  def __acoshd2 : RuntimeLibcallImpl<ACOSH_V2F64>;
  def __acoshf4 : RuntimeLibcallImpl<ACOSH_V4F32>;
  def __asind2 : RuntimeLibcallImpl<ASIN_V2F64>;
  def __asinf4 : RuntimeLibcallImpl<ASIN_V4F32>;
  def __asinhd2 : RuntimeLibcallImpl<ASINH_V2F64>;
  def __asinhf4 : RuntimeLibcallImpl<ASINH_V4F32>;
  def __atan2d2 : RuntimeLibcallImpl<ATAN2_V2F64>;
  def __atan2f4 : RuntimeLibcallImpl<ATAN2_V4F32>;
  def __atand2 : RuntimeLibcallImpl<ATAN_V2F64>;
  def __atanf4 : RuntimeLibcallImpl<ATAN_V4F32>;
  def __atanhd2 : RuntimeLibcallImpl<ATANH_V2F64>;
  def __atanhf4 : RuntimeLibcallImpl<ATANH_V4F32>;
  def __cbrtd2 : RuntimeLibcallImpl<CBRT_V2F64>;
  def __cbrtf4 : RuntimeLibcallImpl<CBRT_V4F32>;
  def __cosd2 : RuntimeLibcallImpl<COS_V2F64>;
  def __cosf4 : RuntimeLibcallImpl<COS_V4F32>;
  def __coshd2 : RuntimeLibcallImpl<COSH_V2F64>;
  def __coshf4 : RuntimeLibcallImpl<COSH_V4F32>;
  def __exp2d2 : RuntimeLibcallImpl<EXP2_V2F64>;
  def __exp2f4 : RuntimeLibcallImpl<EXP2_V4F32>;
  def __expd2 : RuntimeLibcallImpl<EXP_V2F64>;
  def __expf4 : RuntimeLibcallImpl<EXP_V4F32>;
  def __expm1d2 : RuntimeLibcallImpl<EXPM1_V2F64>;
  def __expm1f4 : RuntimeLibcallImpl<EXPM1_V4F32>;
  def __log10d2 : RuntimeLibcallImpl<LOG10_V2F64>;
  def __log10f4 : RuntimeLibcallImpl<LOG10_V4F32>;
  def __log1pd2 : RuntimeLibcallImpl<LOG1P_V2F64>;
  def __log1pf4 : RuntimeLibcallImpl<LOG1P_V4F32>;
  def __log2d2 : RuntimeLibcallImpl<LOG2_V2F64>;
  def __log2f4 : RuntimeLibcallImpl<LOG2_V4F32>;
  def __logd2 : RuntimeLibcallImpl<LOG_V2F64>;
  def __logf4 : RuntimeLibcallImpl<LOG_V4F32>;
  def __powd2 : RuntimeLibcallImpl<POW_V2F64>;
  def __powf4 : RuntimeLibcallImpl<POW_V4F32>;
  def __sind2 : RuntimeLibcallImpl<SIN_V2F64>;
  def __sinf4 : RuntimeLibcallImpl<SIN_V4F32>;
  def __sinhd2 : RuntimeLibcallImpl<SINH_V2F64>;
  def __sinhf4 : RuntimeLibcallImpl<SINH_V4F32>;
  def __tand2 : RuntimeLibcallImpl<TAN_V2F64>;
  def __tanf4 : RuntimeLibcallImpl<TAN_V4F32>;
  def __tanhd2 : RuntimeLibcallImpl<TANH_V2F64>;
  def __tanhf4 : RuntimeLibcallImpl<TANH_V4F32>;
}

//===----------------------------------------------------------------------===//
// Intel SVML library functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> SVML_VECFUNCS = {
  def __svml_cos2 : RuntimeLibcallImpl<COS_V2F64>;
  def __svml_cos4 : RuntimeLibcallImpl<COS_V4F64>;
  def __svml_cos8 : RuntimeLibcallImpl<COS_V8F64>;
  def __svml_cosf16 : RuntimeLibcallImpl<COS_V16F32>;
  def __svml_cosf4 : RuntimeLibcallImpl<COS_V4F32>;
  def __svml_cosf8 : RuntimeLibcallImpl<COS_V8F32>;
  def __svml_exp2 : RuntimeLibcallImpl<EXP_V2F64>;
  def __svml_exp22 : RuntimeLibcallImpl<EXP2_V2F64>;
  def __svml_exp24 : RuntimeLibcallImpl<EXP2_V4F64>;
  def __svml_exp28 : RuntimeLibcallImpl<EXP2_V8F64>;
  def __svml_exp2f16 : RuntimeLibcallImpl<EXP2_V16F32>;
  def __svml_exp2f4 : RuntimeLibcallImpl<EXP2_V4F32>;
  def __svml_exp2f8 : RuntimeLibcallImpl<EXP2_V8F32>;
  def __svml_exp4 : RuntimeLibcallImpl<EXP_V4F64>;
  def __svml_exp8 : RuntimeLibcallImpl<EXP_V8F64>;
  def __svml_expf16 : RuntimeLibcallImpl<EXP_V16F32>;
  def __svml_expf4 : RuntimeLibcallImpl<EXP_V4F32>;
  def __svml_expf8 : RuntimeLibcallImpl<EXP_V8F32>;
  def __svml_log102 : RuntimeLibcallImpl<LOG10_V2F64>;
  def __svml_log104 : RuntimeLibcallImpl<LOG10_V4F64>;
  def __svml_log108 : RuntimeLibcallImpl<LOG10_V8F64>;
  def __svml_log10f16 : RuntimeLibcallImpl<LOG10_V16F32>;
  def __svml_log10f4 : RuntimeLibcallImpl<LOG10_V4F32>;
  def __svml_log10f8 : RuntimeLibcallImpl<LOG10_V8F32>;
  def __svml_log2 : RuntimeLibcallImpl<LOG_V2F64>;
  def __svml_log22 : RuntimeLibcallImpl<LOG2_V2F64>;
  def __svml_log24 : RuntimeLibcallImpl<LOG2_V4F64>;
  def __svml_log28 : RuntimeLibcallImpl<LOG2_V8F64>;
  def __svml_log2f16 : RuntimeLibcallImpl<LOG2_V16F32>;
  def __svml_log2f4 : RuntimeLibcallImpl<LOG2_V4F32>;
  def __svml_log2f8 : RuntimeLibcallImpl<LOG2_V8F32>;
  def __svml_log4 : RuntimeLibcallImpl<LOG_V4F64>;
  def __svml_log8 : RuntimeLibcallImpl<LOG_V8F64>;
  def __svml_logf16 : RuntimeLibcallImpl<LOG_V16F32>;
  def __svml_logf4 : RuntimeLibcallImpl<LOG_V4F32>;
  def __svml_logf8 : RuntimeLibcallImpl<LOG_V8F32>;
  def __svml_pow2 : RuntimeLibcallImpl<POW_V2F64>;
  def __svml_pow4 : RuntimeLibcallImpl<POW_V4F64>;
  def __svml_pow8 : RuntimeLibcallImpl<POW_V8F64>;
  def __svml_powf16 : RuntimeLibcallImpl<POW_V16F32>;
  def __svml_powf4 : RuntimeLibcallImpl<POW_V4F32>;
  def __svml_powf8 : RuntimeLibcallImpl<POW_V8F32>;
  def __svml_sin2 : RuntimeLibcallImpl<SIN_V2F64>;
  def __svml_sin4 : RuntimeLibcallImpl<SIN_V4F64>;
  def __svml_sin8 : RuntimeLibcallImpl<SIN_V8F64>;
  def __svml_sinf16 : RuntimeLibcallImpl<SIN_V16F32>;
  def __svml_sinf4 : RuntimeLibcallImpl<SIN_V4F32>;
  def __svml_sinf8 : RuntimeLibcallImpl<SIN_V8F32>;
  def __svml_sqrt2 : RuntimeLibcallImpl<SQRT_V2F64>;
  def __svml_sqrt4 : RuntimeLibcallImpl<SQRT_V4F64>;
  def __svml_sqrt8 : RuntimeLibcallImpl<SQRT_V8F64>;
  def __svml_sqrtf16 : RuntimeLibcallImpl<SQRT_V16F32>;
  def __svml_sqrtf4 : RuntimeLibcallImpl<SQRT_V4F32>;
  def __svml_sqrtf8 : RuntimeLibcallImpl<SQRT_V8F32>;
  def __svml_tan2 : RuntimeLibcallImpl<TAN_V2F64>;
  def __svml_tan4 : RuntimeLibcallImpl<TAN_V4F64>;
  def __svml_tan8 : RuntimeLibcallImpl<TAN_V8F64>;
  def __svml_tanf16 : RuntimeLibcallImpl<TAN_V16F32>;
  def __svml_tanf4 : RuntimeLibcallImpl<TAN_V4F32>;
  def __svml_tanf8 : RuntimeLibcallImpl<TAN_V8F32>;
}

//===----------------------------------------------------------------------===//
// SIMD Library for Evaluating Elementary Functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> SLEEFGNUABI_VF2_VECFUNCS = {
  def _ZGVnN2v_acos : RuntimeLibcallImpl<ACOS_V2F64>;
  def _ZGVnN2v_acosh : RuntimeLibcallImpl<ACOSH_V2F64>;
  def _ZGVnN2v_asin : RuntimeLibcallImpl<ASIN_V2F64>;
  def _ZGVnN2v_asinh : RuntimeLibcallImpl<ASINH_V2F64>;
  def _ZGVnN2v_atan : RuntimeLibcallImpl<ATAN_V2F64>;
  def _ZGVnN2v_atanh : RuntimeLibcallImpl<ATANH_V2F64>;
  def _ZGVnN2v_cbrt : RuntimeLibcallImpl<CBRT_V2F64>;
  def _ZGVnN2v_cos : RuntimeLibcallImpl<COS_V2F64>;
  def _ZGVnN2v_cosh : RuntimeLibcallImpl<COSH_V2F64>;
  def _ZGVnN2v_cospi : RuntimeLibcallImpl<COSPI_V2F64>;
  def _ZGVnN2v_erf : RuntimeLibcallImpl<ERF_V2F64>;
  def _ZGVnN2v_erfc : RuntimeLibcallImpl<ERFC_V2F64>;
  def _ZGVnN2v_exp : RuntimeLibcallImpl<EXP_V2F64>;
  def _ZGVnN2v_exp10 : RuntimeLibcallImpl<EXP10_V2F64>;
  def _ZGVnN2v_exp2 : RuntimeLibcallImpl<EXP2_V2F64>;
  def _ZGVnN2v_expm1 : RuntimeLibcallImpl<EXPM1_V2F64>;
  def _ZGVnN2v_ilogb : RuntimeLibcallImpl<ILOGB_V2F64>;
  def _ZGVnN2v_lgamma : RuntimeLibcallImpl<LGAMMA_V2F64>;
  def _ZGVnN2v_log : RuntimeLibcallImpl<LOG_V2F64>;
  def _ZGVnN2v_log10 : RuntimeLibcallImpl<LOG10_V2F64>;
  def _ZGVnN2v_log1p : RuntimeLibcallImpl<LOG1P_V2F64>;
  def _ZGVnN2v_log2 : RuntimeLibcallImpl<LOG2_V2F64>;
  def _ZGVnN2v_sin : RuntimeLibcallImpl<SIN_V2F64>;
  def _ZGVnN2v_sinh : RuntimeLibcallImpl<SINH_V2F64>;
  def _ZGVnN2v_sinpi : RuntimeLibcallImpl<SINPI_V2F64>;
  def _ZGVnN2v_sqrt : RuntimeLibcallImpl<SQRT_V2F64>;
  def _ZGVnN2v_tan : RuntimeLibcallImpl<TAN_V2F64>;
  def _ZGVnN2v_tanh : RuntimeLibcallImpl<TANH_V2F64>;
  def _ZGVnN2v_tgamma : RuntimeLibcallImpl<TGAMMA_V2F64>;
  def _ZGVnN2vl8_modf : RuntimeLibcallImpl<MODF_V2F64>;
  def _ZGVnN2vl8l8_sincos : RuntimeLibcallImpl<SINCOS_V2F64>;
  def _ZGVnN2vl8l8_sincospi : RuntimeLibcallImpl<SINCOSPI_V2F64>;
  def _ZGVnN2vv_atan2 : RuntimeLibcallImpl<ATAN2_V2F64>;
  def _ZGVnN2vv_copysign : RuntimeLibcallImpl<COPYSIGN_V2F64>;
  def _ZGVnN2vv_fdim : RuntimeLibcallImpl<FDIM_V2F64>;
  def _ZGVnN2vv_fmax : RuntimeLibcallImpl<FMAX_V2F64>;
  def _ZGVnN2vv_fmin : RuntimeLibcallImpl<FMIN_V2F64>;
  def _ZGVnN2vv_fmod : RuntimeLibcallImpl<REM_V2F64>;
  def _ZGVnN2vv_hypot : RuntimeLibcallImpl<HYPOT_V2F64>;
  def _ZGVnN2vv_ldexp : RuntimeLibcallImpl<LDEXP_V2F64>;
  def _ZGVnN2vv_nextafter : RuntimeLibcallImpl<NEXTAFTER_V2F64>;
  def _ZGVnN2vv_pow : RuntimeLibcallImpl<POW_V2F64>;
  def _ZGVnN2vvv_fma : RuntimeLibcallImpl<FMA_V2F64>;
}

defset list<RuntimeLibcallImpl> SLEEFGNUABI_VF4_VECFUNCS = {
  def _ZGVnN4v_acosf : RuntimeLibcallImpl<ACOS_V4F32>;
  def _ZGVnN4v_acoshf : RuntimeLibcallImpl<ACOSH_V4F32>;
  def _ZGVnN4v_asinf : RuntimeLibcallImpl<ASIN_V4F32>;
  def _ZGVnN4v_asinhf : RuntimeLibcallImpl<ASINH_V4F32>;
  def _ZGVnN4v_atanf : RuntimeLibcallImpl<ATAN_V4F32>;
  def _ZGVnN4v_atanhf : RuntimeLibcallImpl<ATANH_V4F32>;
  def _ZGVnN4v_cbrtf : RuntimeLibcallImpl<CBRT_V4F32>;
  def _ZGVnN4v_cosf : RuntimeLibcallImpl<COS_V4F32>;
  def _ZGVnN4v_coshf : RuntimeLibcallImpl<COSH_V4F32>;
  def _ZGVnN4v_cospif : RuntimeLibcallImpl<COSPI_V4F32>;
  def _ZGVnN4v_erfcf : RuntimeLibcallImpl<ERFC_V4F32>;
  def _ZGVnN4v_erff : RuntimeLibcallImpl<ERF_V4F32>;
  def _ZGVnN4v_exp10f : RuntimeLibcallImpl<EXP10_V4F32>;
  def _ZGVnN4v_exp2f : RuntimeLibcallImpl<EXP2_V4F32>;
  def _ZGVnN4v_expf : RuntimeLibcallImpl<EXP_V4F32>;
  def _ZGVnN4v_expm1f : RuntimeLibcallImpl<EXPM1_V4F32>;
  def _ZGVnN4v_ilogbf : RuntimeLibcallImpl<ILOGB_V4F32>;
  def _ZGVnN4v_lgammaf : RuntimeLibcallImpl<LGAMMA_V4F32>;
  def _ZGVnN4v_log10f : RuntimeLibcallImpl<LOG10_V4F32>;
  def _ZGVnN4v_log1pf : RuntimeLibcallImpl<LOG1P_V4F32>;
  def _ZGVnN4v_log2f : RuntimeLibcallImpl<LOG2_V4F32>;
  def _ZGVnN4v_logf : RuntimeLibcallImpl<LOG_V4F32>;
  def _ZGVnN4v_sinf : RuntimeLibcallImpl<SIN_V4F32>;
  def _ZGVnN4v_sinhf : RuntimeLibcallImpl<SINH_V4F32>;
  def _ZGVnN4v_sinpif : RuntimeLibcallImpl<SINPI_V4F32>;
  def _ZGVnN4v_sqrtf : RuntimeLibcallImpl<SQRT_V4F32>;
  def _ZGVnN4v_tanf : RuntimeLibcallImpl<TAN_V4F32>;
  def _ZGVnN4v_tanhf : RuntimeLibcallImpl<TANH_V4F32>;
  def _ZGVnN4v_tgammaf : RuntimeLibcallImpl<TGAMMA_V4F32>;
  def _ZGVnN4vl4_modff : RuntimeLibcallImpl<MODF_V4F32>;
  def _ZGVnN4vl4l4_sincosf : RuntimeLibcallImpl<SINCOS_V4F32>;
  def _ZGVnN4vl4l4_sincospif : RuntimeLibcallImpl<SINCOSPI_V4F32>;
  def _ZGVnN4vv_atan2f : RuntimeLibcallImpl<ATAN2_V4F32>;
  def _ZGVnN4vv_copysignf : RuntimeLibcallImpl<COPYSIGN_V4F32>;
  def _ZGVnN4vv_fdimf : RuntimeLibcallImpl<FDIM_V4F32>;
  def _ZGVnN4vv_fmaxf : RuntimeLibcallImpl<FMAX_V4F32>;
  def _ZGVnN4vv_fminf : RuntimeLibcallImpl<FMIN_V4F32>;
  def _ZGVnN4vv_fmodf : RuntimeLibcallImpl<REM_V4F32>;
  def _ZGVnN4vv_hypotf : RuntimeLibcallImpl<HYPOT_V4F32>;
  def _ZGVnN4vv_ldexpf : RuntimeLibcallImpl<LDEXP_V4F32>;
  def _ZGVnN4vv_nextafterf : RuntimeLibcallImpl<NEXTAFTER_V4F32>;
  def _ZGVnN4vv_powf : RuntimeLibcallImpl<POW_V4F32>;
  def _ZGVnN4vvv_fmaf : RuntimeLibcallImpl<FMA_V4F32>;
}

defset list<RuntimeLibcallImpl> SLEEFGNUABI_SCALABLE_VECFUNCS = {
  def _ZGVsMxv_acos : RuntimeLibcallImpl<ACOS_MASKED_NXV2F64>;
  def _ZGVsMxv_acosf : RuntimeLibcallImpl<ACOS_MASKED_NXV4F32>;
  def _ZGVsMxv_acosh : RuntimeLibcallImpl<ACOSH_MASKED_NXV2F64>;
  def _ZGVsMxv_acoshf : RuntimeLibcallImpl<ACOSH_MASKED_NXV4F32>;
  def _ZGVsMxv_asin : RuntimeLibcallImpl<ASIN_MASKED_NXV2F64>;
  def _ZGVsMxv_asinf : RuntimeLibcallImpl<ASIN_MASKED_NXV4F32>;
  def _ZGVsMxv_asinh : RuntimeLibcallImpl<ASINH_MASKED_NXV2F64>;
  def _ZGVsMxv_asinhf : RuntimeLibcallImpl<ASINH_MASKED_NXV4F32>;
  def _ZGVsMxv_atan : RuntimeLibcallImpl<ATAN_MASKED_NXV2F64>;
  def _ZGVsMxv_atanf : RuntimeLibcallImpl<ATAN_MASKED_NXV4F32>;
  def _ZGVsMxv_atanh : RuntimeLibcallImpl<ATANH_MASKED_NXV2F64>;
  def _ZGVsMxv_atanhf : RuntimeLibcallImpl<ATANH_MASKED_NXV4F32>;
  def _ZGVsMxv_cbrt : RuntimeLibcallImpl<CBRT_MASKED_NXV2F64>;
  def _ZGVsMxv_cbrtf : RuntimeLibcallImpl<CBRT_MASKED_NXV4F32>;
  def _ZGVsMxv_cos : RuntimeLibcallImpl<COS_MASKED_NXV2F64>;
  def _ZGVsMxv_cosf : RuntimeLibcallImpl<COS_MASKED_NXV4F32>;
  def _ZGVsMxv_cosh : RuntimeLibcallImpl<COSH_MASKED_NXV2F64>;
  def _ZGVsMxv_coshf : RuntimeLibcallImpl<COSH_MASKED_NXV4F32>;
  def _ZGVsMxv_cospi : RuntimeLibcallImpl<COSPI_MASKED_NXV2F64>;
  def _ZGVsMxv_cospif : RuntimeLibcallImpl<COSPI_MASKED_NXV4F32>;
  def _ZGVsMxv_erf : RuntimeLibcallImpl<ERF_MASKED_NXV2F64>;
  def _ZGVsMxv_erfc : RuntimeLibcallImpl<ERFC_MASKED_NXV2F64>;
  def _ZGVsMxv_erfcf : RuntimeLibcallImpl<ERFC_MASKED_NXV4F32>;
  def _ZGVsMxv_erff : RuntimeLibcallImpl<ERF_MASKED_NXV4F32>;
  def _ZGVsMxv_exp : RuntimeLibcallImpl<EXP_MASKED_NXV2F64>;
  def _ZGVsMxv_exp10 : RuntimeLibcallImpl<EXP10_MASKED_NXV2F64>;
  def _ZGVsMxv_exp10f : RuntimeLibcallImpl<EXP10_MASKED_NXV4F32>;
  def _ZGVsMxv_exp2 : RuntimeLibcallImpl<EXP2_MASKED_NXV2F64>;
  def _ZGVsMxv_exp2f : RuntimeLibcallImpl<EXP2_MASKED_NXV4F32>;
  def _ZGVsMxv_expf : RuntimeLibcallImpl<EXP_MASKED_NXV4F32>;
  def _ZGVsMxv_expm1 : RuntimeLibcallImpl<EXPM1_MASKED_NXV2F64>;
  def _ZGVsMxv_expm1f : RuntimeLibcallImpl<EXPM1_MASKED_NXV4F32>;
  def _ZGVsMxv_ilogb : RuntimeLibcallImpl<ILOGB_MASKED_NXV2F64>;
  def _ZGVsMxv_ilogbf : RuntimeLibcallImpl<ILOGB_MASKED_NXV4F32>;
  def _ZGVsMxv_lgamma : RuntimeLibcallImpl<LGAMMA_MASKED_NXV2F64>;
  def _ZGVsMxv_lgammaf : RuntimeLibcallImpl<LGAMMA_MASKED_NXV4F32>;
  def _ZGVsMxv_log : RuntimeLibcallImpl<LOG_MASKED_NXV2F64>;
  def _ZGVsMxv_log10 : RuntimeLibcallImpl<LOG10_MASKED_NXV2F64>;
  def _ZGVsMxv_log10f : RuntimeLibcallImpl<LOG10_MASKED_NXV4F32>;
  def _ZGVsMxv_log1p : RuntimeLibcallImpl<LOG1P_MASKED_NXV2F64>;
  def _ZGVsMxv_log1pf : RuntimeLibcallImpl<LOG1P_MASKED_NXV4F32>;
  def _ZGVsMxv_log2 : RuntimeLibcallImpl<LOG2_MASKED_NXV2F64>;
  def _ZGVsMxv_log2f : RuntimeLibcallImpl<LOG2_MASKED_NXV4F32>;
  def _ZGVsMxv_logf : RuntimeLibcallImpl<LOG_MASKED_NXV4F32>;
  def _ZGVsMxv_sin : RuntimeLibcallImpl<SIN_MASKED_NXV2F64>;
  def _ZGVsMxv_sinf : RuntimeLibcallImpl<SIN_MASKED_NXV4F32>;
  def _ZGVsMxv_sinh : RuntimeLibcallImpl<SINH_MASKED_NXV2F64>;
  def _ZGVsMxv_sinhf : RuntimeLibcallImpl<SINH_MASKED_NXV4F32>;
  def _ZGVsMxv_sinpi : RuntimeLibcallImpl<SINPI_MASKED_NXV2F64>;
  def _ZGVsMxv_sinpif : RuntimeLibcallImpl<SINPI_MASKED_NXV4F32>;
  def _ZGVsMxv_sqrt : RuntimeLibcallImpl<SQRT_MASKED_NXV2F64>;
  def _ZGVsMxv_sqrtf : RuntimeLibcallImpl<SQRT_MASKED_NXV4F32>;
  def _ZGVsMxv_tan : RuntimeLibcallImpl<TAN_MASKED_NXV2F64>;
  def _ZGVsMxv_tanf : RuntimeLibcallImpl<TAN_MASKED_NXV4F32>;
  def _ZGVsMxv_tanh : RuntimeLibcallImpl<TANH_MASKED_NXV2F64>;
  def _ZGVsMxv_tanhf : RuntimeLibcallImpl<TANH_MASKED_NXV4F32>;
  def _ZGVsMxv_tgamma : RuntimeLibcallImpl<TGAMMA_MASKED_NXV2F64>;
  def _ZGVsMxv_tgammaf : RuntimeLibcallImpl<TGAMMA_MASKED_NXV4F32>;
  def _ZGVsMxvv_atan2 : RuntimeLibcallImpl<ATAN2_MASKED_NXV2F64>;
  def _ZGVsMxvv_atan2f : RuntimeLibcallImpl<ATAN2_MASKED_NXV4F32>;
  def _ZGVsMxvv_copysign : RuntimeLibcallImpl<COPYSIGN_MASKED_NXV2F64>;
  def _ZGVsMxvv_copysignf : RuntimeLibcallImpl<COPYSIGN_MASKED_NXV4F32>;
  def _ZGVsMxvv_fdim : RuntimeLibcallImpl<FDIM_MASKED_NXV2F64>;
  def _ZGVsMxvv_fdimf : RuntimeLibcallImpl<FDIM_MASKED_NXV4F32>;
  def _ZGVsMxvv_fmax : RuntimeLibcallImpl<FMAX_MASKED_NXV2F64>;
  def _ZGVsMxvv_fmaxf : RuntimeLibcallImpl<FMAX_MASKED_NXV4F32>;
  def _ZGVsMxvv_fmin : RuntimeLibcallImpl<FMIN_MASKED_NXV2F64>;
  def _ZGVsMxvv_fminf : RuntimeLibcallImpl<FMIN_MASKED_NXV4F32>;
  def _ZGVsMxvv_fmod : RuntimeLibcallImpl<REM_MASKED_NXV2F64>;
  def _ZGVsMxvv_fmodf : RuntimeLibcallImpl<REM_MASKED_NXV4F32>;
  def _ZGVsMxvv_hypot : RuntimeLibcallImpl<HYPOT_MASKED_NXV2F64>;
  def _ZGVsMxvv_hypotf : RuntimeLibcallImpl<HYPOT_MASKED_NXV4F32>;
  def _ZGVsMxvv_ldexp : RuntimeLibcallImpl<LDEXP_MASKED_NXV2F64>;
  def _ZGVsMxvv_ldexpf : RuntimeLibcallImpl<LDEXP_MASKED_NXV4F32>;
  def _ZGVsMxvv_nextafter : RuntimeLibcallImpl<NEXTAFTER_MASKED_NXV2F64>;
  def _ZGVsMxvv_nextafterf : RuntimeLibcallImpl<NEXTAFTER_MASKED_NXV4F32>;
  def _ZGVsMxvv_pow : RuntimeLibcallImpl<POW_MASKED_NXV2F64>;
  def _ZGVsMxvv_powf : RuntimeLibcallImpl<POW_MASKED_NXV4F32>;
  def _ZGVsMxvvv_fma : RuntimeLibcallImpl<FMA_MASKED_NXV2F64>;
  def _ZGVsMxvvv_fmaf : RuntimeLibcallImpl<FMA_MASKED_NXV4F32>;
  def _ZGVsNxvl8_modf : RuntimeLibcallImpl<MODF_NXV2F64>;
  def _ZGVsNxvl4_modff : RuntimeLibcallImpl<MODF_NXV4F32>;
  def _ZGVsNxvl4l4_sincosf : RuntimeLibcallImpl<SINCOS_NXV4F32>;
  def _ZGVsNxvl4l4_sincospif : RuntimeLibcallImpl<SINCOSPI_NXV4F32>;
  def _ZGVsNxvl8l8_sincos : RuntimeLibcallImpl<SINCOS_NXV2F64>;
  def _ZGVsNxvl8l8_sincospi : RuntimeLibcallImpl<SINCOSPI_NXV2F64>;
}

defset list<RuntimeLibcallImpl> SLEEFGNUABI_SCALABLE_VECFUNCS_RISCV = {
  def Sleef_acosdx_u10rvvm2 : RuntimeLibcallImpl<ACOS_NXV2F64>;
  def Sleef_acosfx_u10rvvm2 : RuntimeLibcallImpl<ACOS_NXV4F32>;
  def Sleef_acoshdx_u10rvvm2 : RuntimeLibcallImpl<ACOSH_NXV2F64>;
  def Sleef_acoshfx_u10rvvm2 : RuntimeLibcallImpl<ACOSH_NXV4F32>;
  def Sleef_asindx_u10rvvm2 : RuntimeLibcallImpl<ASIN_NXV2F64>;
  def Sleef_asinfx_u10rvvm2 : RuntimeLibcallImpl<ASIN_NXV4F32>;
  def Sleef_asinhdx_u10rvvm2 : RuntimeLibcallImpl<ASINH_NXV2F64>;
  def Sleef_asinhfx_u10rvvm2 : RuntimeLibcallImpl<ASINH_NXV4F32>;
  def Sleef_atan2dx_u10rvvm2 : RuntimeLibcallImpl<ATAN2_NXV2F64>;
  def Sleef_atan2fx_u10rvvm2 : RuntimeLibcallImpl<ATAN2_NXV4F32>;
  def Sleef_atandx_u10rvvm2 : RuntimeLibcallImpl<ATAN_NXV2F64>;
  def Sleef_atanfx_u10rvvm2 : RuntimeLibcallImpl<ATAN_NXV4F32>;
  def Sleef_atanhdx_u10rvvm2 : RuntimeLibcallImpl<ATANH_NXV2F64>;
  def Sleef_atanhfx_u10rvvm2 : RuntimeLibcallImpl<ATANH_NXV4F32>;
  def Sleef_cbrtdx_u10rvvm2 : RuntimeLibcallImpl<CBRT_NXV2F64>;
  def Sleef_cbrtfx_u10rvvm2 : RuntimeLibcallImpl<CBRT_NXV4F32>;
  def Sleef_copysigndx_rvvm2 : RuntimeLibcallImpl<COPYSIGN_NXV2F64>;
  def Sleef_copysignfx_rvvm2 : RuntimeLibcallImpl<COPYSIGN_NXV4F32>;
  def Sleef_cosdx_u10rvvm2 : RuntimeLibcallImpl<COS_NXV2F64>;
  def Sleef_cosfx_u10rvvm2 : RuntimeLibcallImpl<COS_NXV4F32>;
  def Sleef_coshdx_u10rvvm2 : RuntimeLibcallImpl<COSH_NXV2F64>;
  def Sleef_coshfx_u10rvvm2 : RuntimeLibcallImpl<COSH_NXV4F32>;
  def Sleef_cospidx_u05rvvm2 : RuntimeLibcallImpl<COSPI_NXV2F64>;
  def Sleef_cospifx_u05rvvm2 : RuntimeLibcallImpl<COSPI_NXV4F32>;
  def Sleef_erfcdx_u15rvvm2 : RuntimeLibcallImpl<ERFC_NXV2F64>;
  def Sleef_erfcfx_u15rvvm2 : RuntimeLibcallImpl<ERFC_NXV4F32>;
  def Sleef_erfdx_u10rvvm2 : RuntimeLibcallImpl<ERF_NXV2F64>;
  def Sleef_erffx_u10rvvm2 : RuntimeLibcallImpl<ERF_NXV4F32>;
  def Sleef_exp10dx_u10rvvm2 : RuntimeLibcallImpl<EXP10_NXV2F64>;
  def Sleef_exp10fx_u10rvvm2 : RuntimeLibcallImpl<EXP10_NXV4F32>;
  def Sleef_exp2dx_u10rvvm2 : RuntimeLibcallImpl<EXP2_NXV2F64>;
  def Sleef_exp2fx_u10rvvm2 : RuntimeLibcallImpl<EXP2_NXV4F32>;
  def Sleef_expdx_u10rvvm2 : RuntimeLibcallImpl<EXP_NXV2F64>;
  def Sleef_expfx_u10rvvm2 : RuntimeLibcallImpl<EXP_NXV4F32>;
  def Sleef_expm1dx_u10rvvm2 : RuntimeLibcallImpl<EXPM1_NXV2F64>;
  def Sleef_expm1fx_u10rvvm2 : RuntimeLibcallImpl<EXPM1_NXV4F32>;
  def Sleef_fdimdx_rvvm2 : RuntimeLibcallImpl<FDIM_NXV2F64>;
  def Sleef_fdimfx_rvvm2 : RuntimeLibcallImpl<FDIM_NXV4F32>;
  def Sleef_fmadx_rvvm2 : RuntimeLibcallImpl<FMA_NXV2F64>;
  def Sleef_fmafx_rvvm2 : RuntimeLibcallImpl<FMA_NXV4F32>;
  def Sleef_fmaxdx_rvvm2 : RuntimeLibcallImpl<FMAX_NXV2F64>;
  def Sleef_fmaxfx_rvvm2 : RuntimeLibcallImpl<FMAX_NXV4F32>;
  def Sleef_fmindx_u10rvvm2 : RuntimeLibcallImpl<FMIN_NXV2F64>;
  def Sleef_fminfx_u10rvvm2 : RuntimeLibcallImpl<FMIN_NXV4F32>;
  def Sleef_fmoddx_rvvm2 : RuntimeLibcallImpl<REM_NXV2F64>;
  def Sleef_fmodfx_rvvm2 : RuntimeLibcallImpl<REM_NXV4F32>;
  def Sleef_hypotdx_u05rvvm2 : RuntimeLibcallImpl<HYPOT_NXV2F64>;
  def Sleef_hypotfx_u05rvvm2 : RuntimeLibcallImpl<HYPOT_NXV4F32>;
  def Sleef_ilogbdx_rvvm2 : RuntimeLibcallImpl<ILOGB_NXV2F64>;
  def Sleef_ldexpdx_rvvm2 : RuntimeLibcallImpl<LDEXP_NXV2F64>;
  def Sleef_lgammadx_u10rvvm2 : RuntimeLibcallImpl<LGAMMA_NXV2F64>;
  def Sleef_lgammafx_u10rvvm2 : RuntimeLibcallImpl<LGAMMA_NXV4F32>;
  def Sleef_log10dx_u10rvvm2 : RuntimeLibcallImpl<LOG10_NXV2F64>;
  def Sleef_log10fx_u10rvvm2 : RuntimeLibcallImpl<LOG10_NXV4F32>;
  def Sleef_log1pdx_u10rvvm2 : RuntimeLibcallImpl<LOG1P_NXV2F64>;
  def Sleef_log1pfx_u10rvvm2 : RuntimeLibcallImpl<LOG1P_NXV4F32>;
  def Sleef_log2dx_u10rvvm2 : RuntimeLibcallImpl<LOG2_NXV2F64>;
  def Sleef_log2fx_u10rvvm2 : RuntimeLibcallImpl<LOG2_NXV4F32>;
  def Sleef_logdx_u10rvvm2 : RuntimeLibcallImpl<LOG_NXV2F64>;
  def Sleef_logfx_u10rvvm2 : RuntimeLibcallImpl<LOG_NXV4F32>;
  def Sleef_modfdx_rvvm2 : RuntimeLibcallImpl<MODF_NXV2F64>;
  def Sleef_modffx_rvvm2 : RuntimeLibcallImpl<MODF_NXV4F32>;
  def Sleef_nextafterdx_rvvm2 : RuntimeLibcallImpl<NEXTAFTER_NXV2F64>;
  def Sleef_nextafterfx_rvvm2 : RuntimeLibcallImpl<NEXTAFTER_NXV4F32>;
  def Sleef_powdx_u10rvvm2 : RuntimeLibcallImpl<POW_NXV2F64>;
  def Sleef_powfx_u10rvvm2 : RuntimeLibcallImpl<POW_NXV4F32>;
  def Sleef_sincosdx_u10rvvm2 : RuntimeLibcallImpl<SINCOS_NXV2F64>;
  def Sleef_sincosfx_u10rvvm2 : RuntimeLibcallImpl<SINCOS_NXV4F32>;
  def Sleef_sincospidx_u10rvvm2 : RuntimeLibcallImpl<SINCOSPI_NXV2F64>;
  def Sleef_sincospifx_u10rvvm2 : RuntimeLibcallImpl<SINCOSPI_NXV4F32>;
  def Sleef_sindx_u10rvvm2 : RuntimeLibcallImpl<SIN_NXV2F64>;
  def Sleef_sinfx_u10rvvm2 : RuntimeLibcallImpl<SIN_NXV4F32>;
  def Sleef_sinhdx_u10rvvm2 : RuntimeLibcallImpl<SINH_NXV2F64>;
  def Sleef_sinhfx_u10rvvm2 : RuntimeLibcallImpl<SINH_NXV4F32>;
  def Sleef_sinpidx_u05rvvm2 : RuntimeLibcallImpl<SINPI_NXV2F64>;
  def Sleef_sinpifx_u05rvvm2 : RuntimeLibcallImpl<SINPI_NXV4F32>;
  def Sleef_sqrtdx_u05rvvm2 : RuntimeLibcallImpl<SQRT_NXV2F64>;
  def Sleef_sqrtfx_u05rvvm2 : RuntimeLibcallImpl<SQRT_NXV4F32>;
  def Sleef_tandx_u10rvvm2 : RuntimeLibcallImpl<TAN_NXV2F64>;
  def Sleef_tanfx_u10rvvm2 : RuntimeLibcallImpl<TAN_NXV4F32>;
  def Sleef_tanhdx_u10rvvm2 : RuntimeLibcallImpl<TANH_NXV2F64>;
  def Sleef_tanhfx_u10rvvm2 : RuntimeLibcallImpl<TANH_NXV4F32>;
  def Sleef_tgammadx_u10rvvm2 : RuntimeLibcallImpl<TGAMMA_NXV2F64>;
  def Sleef_tgammafx_u10rvvm2 : RuntimeLibcallImpl<TGAMMA_NXV4F32>;
}

//===----------------------------------------------------------------------===//
// Arm Performance Libraries (ARMPL) functions
//===----------------------------------------------------------------------===//

defset list<RuntimeLibcallImpl> ARMPL_VECFUNCS = {
  def armpl_svacos_f32_x : RuntimeLibcallImpl<ACOS_MASKED_NXV4F32>;
  def armpl_svacos_f64_x : RuntimeLibcallImpl<ACOS_MASKED_NXV2F64>;
  def armpl_svacosh_f32_x : RuntimeLibcallImpl<ACOSH_MASKED_NXV4F32>;
  def armpl_svacosh_f64_x : RuntimeLibcallImpl<ACOSH_MASKED_NXV2F64>;
  def armpl_svasin_f32_x : RuntimeLibcallImpl<ASIN_MASKED_NXV4F32>;
  def armpl_svasin_f64_x : RuntimeLibcallImpl<ASIN_MASKED_NXV2F64>;
  def armpl_svasinh_f32_x : RuntimeLibcallImpl<ASINH_MASKED_NXV4F32>;
  def armpl_svasinh_f64_x : RuntimeLibcallImpl<ASINH_MASKED_NXV2F64>;
  def armpl_svatan2_f32_x : RuntimeLibcallImpl<ATAN2_MASKED_NXV4F32>;
  def armpl_svatan2_f64_x : RuntimeLibcallImpl<ATAN2_MASKED_NXV2F64>;
  def armpl_svatan_f32_x : RuntimeLibcallImpl<ATAN_MASKED_NXV4F32>;
  def armpl_svatan_f64_x : RuntimeLibcallImpl<ATAN_MASKED_NXV2F64>;
  def armpl_svatanh_f32_x : RuntimeLibcallImpl<ATANH_MASKED_NXV4F32>;
  def armpl_svatanh_f64_x : RuntimeLibcallImpl<ATANH_MASKED_NXV2F64>;
  def armpl_svcbrt_f32_x : RuntimeLibcallImpl<CBRT_MASKED_NXV4F32>;
  def armpl_svcbrt_f64_x : RuntimeLibcallImpl<CBRT_MASKED_NXV2F64>;
  def armpl_svcopysign_f32_x : RuntimeLibcallImpl<COPYSIGN_MASKED_NXV4F32>;
  def armpl_svcopysign_f64_x : RuntimeLibcallImpl<COPYSIGN_MASKED_NXV2F64>;
  def armpl_svcos_f32_x : RuntimeLibcallImpl<COS_MASKED_NXV4F32>;
  def armpl_svcos_f64_x : RuntimeLibcallImpl<COS_MASKED_NXV2F64>;
  def armpl_svcosh_f32_x : RuntimeLibcallImpl<COSH_MASKED_NXV4F32>;
  def armpl_svcosh_f64_x : RuntimeLibcallImpl<COSH_MASKED_NXV2F64>;
  def armpl_svcospi_f32_x : RuntimeLibcallImpl<COSPI_MASKED_NXV4F32>;
  def armpl_svcospi_f64_x : RuntimeLibcallImpl<COSPI_MASKED_NXV2F64>;
  def armpl_sverf_f32_x : RuntimeLibcallImpl<ERF_MASKED_NXV4F32>;
  def armpl_sverf_f64_x : RuntimeLibcallImpl<ERF_MASKED_NXV2F64>;
  def armpl_sverfc_f32_x : RuntimeLibcallImpl<ERFC_MASKED_NXV4F32>;
  def armpl_sverfc_f64_x : RuntimeLibcallImpl<ERFC_MASKED_NXV2F64>;
  def armpl_svexp10_f32_x : RuntimeLibcallImpl<EXP10_MASKED_NXV4F32>;
  def armpl_svexp10_f64_x : RuntimeLibcallImpl<EXP10_MASKED_NXV2F64>;
  def armpl_svexp2_f32_x : RuntimeLibcallImpl<EXP2_MASKED_NXV4F32>;
  def armpl_svexp2_f64_x : RuntimeLibcallImpl<EXP2_MASKED_NXV2F64>;
  def armpl_svexp_f32_x : RuntimeLibcallImpl<EXP_MASKED_NXV4F32>;
  def armpl_svexp_f64_x : RuntimeLibcallImpl<EXP_MASKED_NXV2F64>;
  def armpl_svexpm1_f32_x : RuntimeLibcallImpl<EXPM1_MASKED_NXV4F32>;
  def armpl_svexpm1_f64_x : RuntimeLibcallImpl<EXPM1_MASKED_NXV2F64>;
  def armpl_svfdim_f32_x : RuntimeLibcallImpl<FDIM_MASKED_NXV4F32>;
  def armpl_svfdim_f64_x : RuntimeLibcallImpl<FDIM_MASKED_NXV2F64>;
  def armpl_svfma_f32_x : RuntimeLibcallImpl<FMA_MASKED_NXV4F32>;
  def armpl_svfma_f64_x : RuntimeLibcallImpl<FMA_MASKED_NXV2F64>;
  def armpl_svfmax_f32_x : RuntimeLibcallImpl<FMAX_MASKED_NXV4F32>;
  def armpl_svfmax_f64_x : RuntimeLibcallImpl<FMAX_MASKED_NXV2F64>;
  def armpl_svfmin_f32_x : RuntimeLibcallImpl<FMIN_MASKED_NXV4F32>;
  def armpl_svfmin_f64_x : RuntimeLibcallImpl<FMIN_MASKED_NXV2F64>;
  def armpl_svfmod_f32_x : RuntimeLibcallImpl<REM_MASKED_NXV4F32>;
  def armpl_svfmod_f64_x : RuntimeLibcallImpl<REM_MASKED_NXV2F64>;
  def armpl_svhypot_f32_x : RuntimeLibcallImpl<HYPOT_MASKED_NXV4F32>;
  def armpl_svhypot_f64_x : RuntimeLibcallImpl<HYPOT_MASKED_NXV2F64>;
  def armpl_svilogb_f32_x : RuntimeLibcallImpl<ILOGB_MASKED_NXV4F32>;
  def armpl_svilogb_f64_x : RuntimeLibcallImpl<ILOGB_MASKED_NXV2F64>;
  def armpl_svldexp_f32_x : RuntimeLibcallImpl<LDEXP_MASKED_NXV4F32>;
  def armpl_svldexp_f64_x : RuntimeLibcallImpl<LDEXP_MASKED_NXV2F64>;
  def armpl_svlgamma_f32_x : RuntimeLibcallImpl<LGAMMA_MASKED_NXV4F32>;
  def armpl_svlgamma_f64_x : RuntimeLibcallImpl<LGAMMA_MASKED_NXV2F64>;
  def armpl_svlog10_f32_x : RuntimeLibcallImpl<LOG10_MASKED_NXV4F32>;
  def armpl_svlog10_f64_x : RuntimeLibcallImpl<LOG10_MASKED_NXV2F64>;
  def armpl_svlog1p_f32_x : RuntimeLibcallImpl<LOG1P_MASKED_NXV4F32>;
  def armpl_svlog1p_f64_x : RuntimeLibcallImpl<LOG1P_MASKED_NXV2F64>;
  def armpl_svlog2_f32_x : RuntimeLibcallImpl<LOG2_MASKED_NXV4F32>;
  def armpl_svlog2_f64_x : RuntimeLibcallImpl<LOG2_MASKED_NXV2F64>;
  def armpl_svlog_f32_x : RuntimeLibcallImpl<LOG_MASKED_NXV4F32>;
  def armpl_svlog_f64_x : RuntimeLibcallImpl<LOG_MASKED_NXV2F64>;
  def armpl_svmodf_f32_x : RuntimeLibcallImpl<MODF_MASKED_NXV4F32>;
  def armpl_svmodf_f64_x : RuntimeLibcallImpl<MODF_MASKED_NXV2F64>;
  def armpl_svmodf_f32_stret_x : RuntimeLibcallImpl<MODF_STRET_MASKED_NXV4F32>;
  def armpl_svmodf_f64_stret_x : RuntimeLibcallImpl<MODF_STRET_MASKED_NXV2F64>;
  def armpl_svnextafter_f32_x : RuntimeLibcallImpl<NEXTAFTER_MASKED_NXV4F32>;
  def armpl_svnextafter_f64_x : RuntimeLibcallImpl<NEXTAFTER_MASKED_NXV2F64>;
  def armpl_svpow_f32_x : RuntimeLibcallImpl<POW_MASKED_NXV4F32>;
  def armpl_svpow_f64_x : RuntimeLibcallImpl<POW_MASKED_NXV2F64>;
  def armpl_svsin_f32_x : RuntimeLibcallImpl<SIN_MASKED_NXV4F32>;
  def armpl_svsin_f64_x : RuntimeLibcallImpl<SIN_MASKED_NXV2F64>;
  def armpl_svsincos_f32_x : RuntimeLibcallImpl<SINCOS_MASKED_NXV4F32>;
  def armpl_svsincos_f64_x : RuntimeLibcallImpl<SINCOS_MASKED_NXV2F64>;
  def armpl_svsincospi_f32_x : RuntimeLibcallImpl<SINCOSPI_MASKED_NXV4F32>;
  def armpl_svsincospi_f64_x : RuntimeLibcallImpl<SINCOSPI_MASKED_NXV2F64>;
  def armpl_svcexpi_f32_x : RuntimeLibcallImpl<SINCOS_STRET_MASKED_NXV4F32>;
  def armpl_svcexpi_f64_x : RuntimeLibcallImpl<SINCOS_STRET_MASKED_NXV2F64>;
  def armpl_svcexpipi_f32_x : RuntimeLibcallImpl<SINCOSPI_STRET_MASKED_NXV4F32>;
  def armpl_svcexpipi_f64_x : RuntimeLibcallImpl<SINCOSPI_STRET_MASKED_NXV2F64>;
  def armpl_svsinh_f32_x : RuntimeLibcallImpl<SINH_MASKED_NXV4F32>;
  def armpl_svsinh_f64_x : RuntimeLibcallImpl<SINH_MASKED_NXV2F64>;
  def armpl_svsinpi_f32_x : RuntimeLibcallImpl<SINPI_MASKED_NXV4F32>;
  def armpl_svsinpi_f64_x : RuntimeLibcallImpl<SINPI_MASKED_NXV2F64>;
  def armpl_svsqrt_f32_x : RuntimeLibcallImpl<SQRT_MASKED_NXV4F32>;
  def armpl_svsqrt_f64_x : RuntimeLibcallImpl<SQRT_MASKED_NXV2F64>;
  def armpl_svtan_f32_x : RuntimeLibcallImpl<TAN_MASKED_NXV4F32>;
  def armpl_svtan_f64_x : RuntimeLibcallImpl<TAN_MASKED_NXV2F64>;
  def armpl_svtanh_f32_x : RuntimeLibcallImpl<TANH_MASKED_NXV4F32>;
  def armpl_svtanh_f64_x : RuntimeLibcallImpl<TANH_MASKED_NXV2F64>;
  def armpl_svtgamma_f32_x : RuntimeLibcallImpl<TGAMMA_MASKED_NXV4F32>;
  def armpl_svtgamma_f64_x : RuntimeLibcallImpl<TGAMMA_MASKED_NXV2F64>;
  def armpl_vacoshq_f32 : RuntimeLibcallImpl<ACOSH_V4F32>;
  def armpl_vacoshq_f64 : RuntimeLibcallImpl<ACOSH_V2F64>;
  def armpl_vacosq_f32 : RuntimeLibcallImpl<ACOS_V4F32>;
  def armpl_vacosq_f64 : RuntimeLibcallImpl<ACOS_V2F64>;
  def armpl_vasinhq_f32 : RuntimeLibcallImpl<ASINH_V4F32>;
  def armpl_vasinhq_f64 : RuntimeLibcallImpl<ASINH_V2F64>;
  def armpl_vasinq_f32 : RuntimeLibcallImpl<ASIN_V4F32>;
  def armpl_vasinq_f64 : RuntimeLibcallImpl<ASIN_V2F64>;
  def armpl_vatan2q_f32 : RuntimeLibcallImpl<ATAN2_V4F32>;
  def armpl_vatan2q_f64 : RuntimeLibcallImpl<ATAN2_V2F64>;
  def armpl_vatanhq_f32 : RuntimeLibcallImpl<ATANH_V4F32>;
  def armpl_vatanhq_f64 : RuntimeLibcallImpl<ATANH_V2F64>;
  def armpl_vatanq_f32 : RuntimeLibcallImpl<ATAN_V4F32>;
  def armpl_vatanq_f64 : RuntimeLibcallImpl<ATAN_V2F64>;
  def armpl_vcbrtq_f32 : RuntimeLibcallImpl<CBRT_V4F32>;
  def armpl_vcbrtq_f64 : RuntimeLibcallImpl<CBRT_V2F64>;
  def armpl_vcopysignq_f32 : RuntimeLibcallImpl<COPYSIGN_V4F32>;
  def armpl_vcopysignq_f64 : RuntimeLibcallImpl<COPYSIGN_V2F64>;
  def armpl_vcoshq_f32 : RuntimeLibcallImpl<COSH_V4F32>;
  def armpl_vcoshq_f64 : RuntimeLibcallImpl<COSH_V2F64>;
  def armpl_vcospiq_f32 : RuntimeLibcallImpl<COSPI_V4F32>;
  def armpl_vcospiq_f64 : RuntimeLibcallImpl<COSPI_V2F64>;
  def armpl_vcosq_f32 : RuntimeLibcallImpl<COS_V4F32>;
  def armpl_vcosq_f64 : RuntimeLibcallImpl<COS_V2F64>;
  def armpl_verfcq_f32 : RuntimeLibcallImpl<ERFC_V4F32>;
  def armpl_verfcq_f64 : RuntimeLibcallImpl<ERFC_V2F64>;
  def armpl_verfq_f32 : RuntimeLibcallImpl<ERF_V4F32>;
  def armpl_verfq_f64 : RuntimeLibcallImpl<ERF_V2F64>;
  def armpl_vexp10q_f32 : RuntimeLibcallImpl<EXP10_V4F32>;
  def armpl_vexp10q_f64 : RuntimeLibcallImpl<EXP10_V2F64>;
  def armpl_vexp2q_f32 : RuntimeLibcallImpl<EXP2_V4F32>;
  def armpl_vexp2q_f64 : RuntimeLibcallImpl<EXP2_V2F64>;
  def armpl_vexpm1q_f32 : RuntimeLibcallImpl<EXPM1_V4F32>;
  def armpl_vexpm1q_f64 : RuntimeLibcallImpl<EXPM1_V2F64>;
  def armpl_vexpq_f32 : RuntimeLibcallImpl<EXP_V4F32>;
  def armpl_vexpq_f64 : RuntimeLibcallImpl<EXP_V2F64>;
  def armpl_vfdimq_f32 : RuntimeLibcallImpl<FDIM_V4F32>;
  def armpl_vfdimq_f64 : RuntimeLibcallImpl<FDIM_V2F64>;
  def armpl_vfmaq_f32 : RuntimeLibcallImpl<FMA_V4F32>;
  def armpl_vfmaq_f64 : RuntimeLibcallImpl<FMA_V2F64>;
  def armpl_vfmaxq_f32 : RuntimeLibcallImpl<FMAX_V4F32>;
  def armpl_vfmaxq_f64 : RuntimeLibcallImpl<FMAX_V2F64>;
  def armpl_vfminq_f32 : RuntimeLibcallImpl<FMIN_V4F32>;
  def armpl_vfminq_f64 : RuntimeLibcallImpl<FMIN_V2F64>;
  def armpl_vfmodq_f32 : RuntimeLibcallImpl<REM_V4F32>;
  def armpl_vfmodq_f64 : RuntimeLibcallImpl<REM_V2F64>;
  def armpl_vhypotq_f32 : RuntimeLibcallImpl<HYPOT_V4F32>;
  def armpl_vhypotq_f64 : RuntimeLibcallImpl<HYPOT_V2F64>;
  def armpl_vilogbq_f32 : RuntimeLibcallImpl<ILOGB_V4F32>;
  def armpl_vilogbq_f64 : RuntimeLibcallImpl<ILOGB_V2F64>;
  def armpl_vldexpq_f32 : RuntimeLibcallImpl<LDEXP_V4F32>;
  def armpl_vldexpq_f64 : RuntimeLibcallImpl<LDEXP_V2F64>;
  def armpl_vlgammaq_f32 : RuntimeLibcallImpl<LGAMMA_V4F32>;
  def armpl_vlgammaq_f64 : RuntimeLibcallImpl<LGAMMA_V2F64>;
  def armpl_vlog10q_f32 : RuntimeLibcallImpl<LOG10_V4F32>;
  def armpl_vlog10q_f64 : RuntimeLibcallImpl<LOG10_V2F64>;
  def armpl_vlog1pq_f32 : RuntimeLibcallImpl<LOG1P_V4F32>;
  def armpl_vlog1pq_f64 : RuntimeLibcallImpl<LOG1P_V2F64>;
  def armpl_vlog2q_f32 : RuntimeLibcallImpl<LOG2_V4F32>;
  def armpl_vlog2q_f64 : RuntimeLibcallImpl<LOG2_V2F64>;
  def armpl_vlogq_f32 : RuntimeLibcallImpl<LOG_V4F32>;
  def armpl_vlogq_f64 : RuntimeLibcallImpl<LOG_V2F64>;
  def armpl_vmodfq_f32 : RuntimeLibcallImpl<MODF_V4F32>;
  def armpl_vmodfq_f64 : RuntimeLibcallImpl<MODF_V2F64>;
  def armpl_vmodfq_f32_stret : RuntimeLibcallImpl<MODF_STRET_V4F32>;
  def armpl_vmodfq_f64_stret : RuntimeLibcallImpl<MODF_STRET_V2F64>;
  def armpl_vnextafterq_f32 : RuntimeLibcallImpl<NEXTAFTER_V4F32>;
  def armpl_vnextafterq_f64 : RuntimeLibcallImpl<NEXTAFTER_V2F64>;
  def armpl_vpowq_f32 : RuntimeLibcallImpl<POW_V4F32>;
  def armpl_vpowq_f64 : RuntimeLibcallImpl<POW_V2F64>;
  def armpl_vsincospiq_f32 : RuntimeLibcallImpl<SINCOSPI_V4F32>;
  def armpl_vsincospiq_f64 : RuntimeLibcallImpl<SINCOSPI_V2F64>;
  def armpl_vsincosq_f32 : RuntimeLibcallImpl<SINCOS_V4F32>;
  def armpl_vsincosq_f64 : RuntimeLibcallImpl<SINCOS_V2F64>;
  def armpl_vcexpiq_f32 : RuntimeLibcallImpl<SINCOS_STRET_V4F32>;
  def armpl_vcexpiq_f64 : RuntimeLibcallImpl<SINCOS_STRET_V2F64>;
  def armpl_vcexpipiq_f32 : RuntimeLibcallImpl<SINCOSPI_STRET_V4F32>;
  def armpl_vcexpipiq_f64 : RuntimeLibcallImpl<SINCOSPI_STRET_V2F64>;
  def armpl_vsinhq_f32 : RuntimeLibcallImpl<SINH_V4F32>;
  def armpl_vsinhq_f64 : RuntimeLibcallImpl<SINH_V2F64>;
  def armpl_vsinpiq_f32 : RuntimeLibcallImpl<SINPI_V4F32>;
  def armpl_vsinpiq_f64 : RuntimeLibcallImpl<SINPI_V2F64>;
  def armpl_vsinq_f32 : RuntimeLibcallImpl<SIN_V4F32>;
  def armpl_vsinq_f64 : RuntimeLibcallImpl<SIN_V2F64>;
  def armpl_vsqrtq_f32 : RuntimeLibcallImpl<SQRT_V4F32>;
  def armpl_vsqrtq_f64 : RuntimeLibcallImpl<SQRT_V2F64>;
  def armpl_vtanhq_f32 : RuntimeLibcallImpl<TANH_V4F32>;
  def armpl_vtanhq_f64 : RuntimeLibcallImpl<TANH_V2F64>;
  def armpl_vtanq_f32 : RuntimeLibcallImpl<TAN_V4F32>;
  def armpl_vtanq_f64 : RuntimeLibcallImpl<TAN_V2F64>;
  def armpl_vtgammaq_f32 : RuntimeLibcallImpl<TGAMMA_V4F32>;
  def armpl_vtgammaq_f64 : RuntimeLibcallImpl<TGAMMA_V2F64>;
}

//===----------------------------------------------------------------------===//
// AMD vector math library (AMDLIBM) functions
//===----------------------------------------------------------------------===//

class VectorAlignedOutPtrsImpl<RuntimeLibcall P, string Name = NAME>
    : RuntimeLibcallImpl<P, Name> {
  let AlignPointeesToElementType = false;
}

defset list<RuntimeLibcallImpl> AMDLIBM_VECFUNCS = {
  def amd_vrd2_acos : RuntimeLibcallImpl<ACOS_V2F64>;
  def amd_vrd2_asin : RuntimeLibcallImpl<ASIN_V2F64>;
  def amd_vrd2_atan : RuntimeLibcallImpl<ATAN_V2F64>;
  def amd_vrd2_atan2 : RuntimeLibcallImpl<ATAN2_V2F64>;
  def amd_vrd2_cbrt : RuntimeLibcallImpl<CBRT_V2F64>;
  def amd_vrd2_cos : RuntimeLibcallImpl<COS_V2F64>;
  def amd_vrd2_cosh : RuntimeLibcallImpl<COSH_V2F64>;
  def amd_vrd2_erf : RuntimeLibcallImpl<ERF_V2F64>;
  def amd_vrd2_exp : RuntimeLibcallImpl<EXP_V2F64>;
  def amd_vrd2_exp10 : RuntimeLibcallImpl<EXP10_V2F64>;
  def amd_vrd2_exp2 : RuntimeLibcallImpl<EXP2_V2F64>;
  def amd_vrd2_log : RuntimeLibcallImpl<LOG_V2F64>;
  def amd_vrd2_log10 : RuntimeLibcallImpl<LOG10_V2F64>;
  def amd_vrd2_log1p : RuntimeLibcallImpl<LOG1P_V2F64>;
  def amd_vrd2_log2 : RuntimeLibcallImpl<LOG2_V2F64>;
  def amd_vrd2_pow : RuntimeLibcallImpl<POW_V2F64>;
  def amd_vrd2_sin : RuntimeLibcallImpl<SIN_V2F64>;
  def amd_vrd2_sincos : VectorAlignedOutPtrsImpl<SINCOS_V2F64>;
  def amd_vrd2_tan : RuntimeLibcallImpl<TAN_V2F64>;
  def amd_vrd2_tanh : RuntimeLibcallImpl<TANH_V2F64>;
  def amd_vrd4_acos : RuntimeLibcallImpl<ACOS_V4F64>;
  def amd_vrd4_asin : RuntimeLibcallImpl<ASIN_V4F64>;
  def amd_vrd4_atan : RuntimeLibcallImpl<ATAN_V4F64>;
  def amd_vrd4_atan2 : RuntimeLibcallImpl<ATAN2_V4F64>;
  def amd_vrd4_cos : RuntimeLibcallImpl<COS_V4F64>;
  def amd_vrd4_cosh : RuntimeLibcallImpl<COSH_V4F64>;
  def amd_vrd4_erf : RuntimeLibcallImpl<ERF_V4F64>;
  def amd_vrd4_exp : RuntimeLibcallImpl<EXP_V4F64>;
  def amd_vrd4_exp10 : RuntimeLibcallImpl<EXP10_V4F64>;
  def amd_vrd4_exp2 : RuntimeLibcallImpl<EXP2_V4F64>;
  def amd_vrd4_log : RuntimeLibcallImpl<LOG_V4F64>;
  def amd_vrd4_log2 : RuntimeLibcallImpl<LOG2_V4F64>;
  def amd_vrd4_pow : RuntimeLibcallImpl<POW_V4F64>;
  def amd_vrd4_sin : RuntimeLibcallImpl<SIN_V4F64>;
  def amd_vrd4_sincos : VectorAlignedOutPtrsImpl<SINCOS_V4F64>;
  def amd_vrd4_tan : RuntimeLibcallImpl<TAN_V4F64>;
  def amd_vrd4_tanh : RuntimeLibcallImpl<TANH_V4F64>;
  def amd_vrd8_acos : RuntimeLibcallImpl<ACOS_V8F64>;
  def amd_vrd8_asin : RuntimeLibcallImpl<ASIN_V8F64>;
  def amd_vrd8_atan : RuntimeLibcallImpl<ATAN_V8F64>;
  def amd_vrd8_atan2 : RuntimeLibcallImpl<ATAN2_V8F64>;
  def amd_vrd8_cos : RuntimeLibcallImpl<COS_V8F64>;
  def amd_vrd8_cosh : RuntimeLibcallImpl<COSH_V8F64>;
  def amd_vrd8_erf : RuntimeLibcallImpl<ERF_V8F64>;
  def amd_vrd8_exp : RuntimeLibcallImpl<EXP_V8F64>;
  def amd_vrd8_exp10 : RuntimeLibcallImpl<EXP10_V8F64>;
  def amd_vrd8_exp2 : RuntimeLibcallImpl<EXP2_V8F64>;
  def amd_vrd8_log : RuntimeLibcallImpl<LOG_V8F64>;
  def amd_vrd8_log2 : RuntimeLibcallImpl<LOG2_V8F64>;
  def amd_vrd8_pow : RuntimeLibcallImpl<POW_V8F64>;
  def amd_vrd8_sin : RuntimeLibcallImpl<SIN_V8F64>;
  def amd_vrd8_sincos : VectorAlignedOutPtrsImpl<SINCOS_V8F64>;
  def amd_vrd8_tan : RuntimeLibcallImpl<TAN_V8F64>;
  def amd_vrd8_tanh : RuntimeLibcallImpl<TANH_V8F64>;
  def amd_vrd2_erfinv : RuntimeLibcallImpl<ERFINV_V2F64>;
  def amd_vrd4_erfinv : RuntimeLibcallImpl<ERFINV_V4F64>;
  def amd_vrd8_erfinv : RuntimeLibcallImpl<ERFINV_V8F64>;
  def amd_vrd2_erfcinv : RuntimeLibcallImpl<ERFCINV_V2F64>;
  def amd_vrd4_erfcinv : RuntimeLibcallImpl<ERFCINV_V4F64>;
  def amd_vrd8_erfcinv : RuntimeLibcallImpl<ERFCINV_V8F64>;
  def amd_vrd2_erfc : RuntimeLibcallImpl<ERFC_V2F64>;
  def amd_vrd4_erfc : RuntimeLibcallImpl<ERFC_V4F64>;
  def amd_vrd8_erfc : RuntimeLibcallImpl<ERFC_V8F64>;
  def amd_vrs4_erfcf : RuntimeLibcallImpl<ERFC_V4F32>;
  def amd_vrs8_erfcf : RuntimeLibcallImpl<ERFC_V8F32>;
  def amd_vrs16_erfcf : RuntimeLibcallImpl<ERFC_V16F32>;
  def amd_vrs16_acosf : RuntimeLibcallImpl<ACOS_V16F32>;
  def amd_vrs16_asinf : RuntimeLibcallImpl<ASIN_V16F32>;
  def amd_vrs16_atanf : RuntimeLibcallImpl<ATAN_V16F32>;
  def amd_vrs16_cosf : RuntimeLibcallImpl<COS_V16F32>;
  def amd_vrs16_coshf : RuntimeLibcallImpl<COSH_V16F32>;
  def amd_vrs16_erff : RuntimeLibcallImpl<ERF_V16F32>;
  def amd_vrs16_exp10f : RuntimeLibcallImpl<EXP10_V16F32>;
  def amd_vrs16_exp2f : RuntimeLibcallImpl<EXP2_V16F32>;
  def amd_vrs16_expf : RuntimeLibcallImpl<EXP_V16F32>;
  def amd_vrs16_log10f : RuntimeLibcallImpl<LOG10_V16F32>;
  def amd_vrs16_log2f : RuntimeLibcallImpl<LOG2_V16F32>;
  def amd_vrs16_logf : RuntimeLibcallImpl<LOG_V16F32>;
  def amd_vrs16_powf : RuntimeLibcallImpl<POW_V16F32>;
  def amd_vrs16_sincosf : VectorAlignedOutPtrsImpl<SINCOS_V16F32>;
  def amd_vrs16_sinf : RuntimeLibcallImpl<SIN_V16F32>;
  def amd_vrs16_tanf : RuntimeLibcallImpl<TAN_V16F32>;
  def amd_vrs16_tanhf : RuntimeLibcallImpl<TANH_V16F32>;
  def amd_vrs4_acosf : RuntimeLibcallImpl<ACOS_V4F32>;
  def amd_vrs4_asinf : RuntimeLibcallImpl<ASIN_V4F32>;
  def amd_vrs4_atanf : RuntimeLibcallImpl<ATAN_V4F32>;
  def amd_vrs4_cbrtf : RuntimeLibcallImpl<CBRT_V4F32>;
  def amd_vrs4_cosf : RuntimeLibcallImpl<COS_V4F32>;
  def amd_vrs4_coshf : RuntimeLibcallImpl<COSH_V4F32>;
  def amd_vrs4_erff : RuntimeLibcallImpl<ERF_V4F32>;
  def amd_vrs4_exp10f : RuntimeLibcallImpl<EXP10_V4F32>;
  def amd_vrs4_exp2f : RuntimeLibcallImpl<EXP2_V4F32>;
  def amd_vrs4_expf : RuntimeLibcallImpl<EXP_V4F32>;
  def amd_vrs4_expm1f : RuntimeLibcallImpl<EXPM1_V4F32>;
  def amd_vrs4_log10f : RuntimeLibcallImpl<LOG10_V4F32>;
  def amd_vrs4_log1pf : RuntimeLibcallImpl<LOG1P_V4F32>;
  def amd_vrs4_log2f : RuntimeLibcallImpl<LOG2_V4F32>;
  def amd_vrs4_logf : RuntimeLibcallImpl<LOG_V4F32>;
  def amd_vrs4_powf : RuntimeLibcallImpl<POW_V4F32>;
  def amd_vrs4_sincosf : VectorAlignedOutPtrsImpl<SINCOS_V4F32>;
  def amd_vrs4_sinf : RuntimeLibcallImpl<SIN_V4F32>;
  def amd_vrs4_tanf : RuntimeLibcallImpl<TAN_V4F32>;
  def amd_vrs4_tanhf : RuntimeLibcallImpl<TANH_V4F32>;
  def amd_vrs8_acosf : RuntimeLibcallImpl<ACOS_V8F32>;
  def amd_vrs8_asinf : RuntimeLibcallImpl<ASIN_V8F32>;
  def amd_vrs8_atanf : RuntimeLibcallImpl<ATAN_V8F32>;
  def amd_vrs8_cbrtf : RuntimeLibcallImpl<CBRT_V8F32>;
  def amd_vrs8_cosf : RuntimeLibcallImpl<COS_V8F32>;
  def amd_vrs8_coshf : RuntimeLibcallImpl<COSH_V8F32>;
  def amd_vrs8_erff : RuntimeLibcallImpl<ERF_V8F32>;
  def amd_vrs8_exp10f : RuntimeLibcallImpl<EXP10_V8F32>;
  def amd_vrs8_exp2f : RuntimeLibcallImpl<EXP2_V8F32>;
  def amd_vrs8_expf : RuntimeLibcallImpl<EXP_V8F32>;
  def amd_vrs8_log10f : RuntimeLibcallImpl<LOG10_V8F32>;
  def amd_vrs8_log2f : RuntimeLibcallImpl<LOG2_V8F32>;
  def amd_vrs8_logf : RuntimeLibcallImpl<LOG_V8F32>;
  def amd_vrs8_powf : RuntimeLibcallImpl<POW_V8F32>;
  def amd_vrs8_sincosf : VectorAlignedOutPtrsImpl<SINCOS_V8F32>;
  def amd_vrs8_sinf : RuntimeLibcallImpl<SIN_V8F32>;
  def amd_vrs8_tanf : RuntimeLibcallImpl<TAN_V8F32>;
  def amd_vrs8_tanhf : RuntimeLibcallImpl<TANH_V8F32>;
  def amd_vrd2_cdfnorm : RuntimeLibcallImpl<CDFNORM_V2F64>;
  def amd_vrd4_cdfnorm : RuntimeLibcallImpl<CDFNORM_V4F64>;
  def amd_vrd8_cdfnorm : RuntimeLibcallImpl<CDFNORM_V8F64>;
  def amd_vrd2_cdfnorminv : RuntimeLibcallImpl<CDFNORMINV_V2F64>;
  def amd_vrd4_cdfnorminv : RuntimeLibcallImpl<CDFNORMINV_V4F64>;
  def amd_vrd8_cdfnorminv : RuntimeLibcallImpl<CDFNORMINV_V8F64>;
  def amd_vrs4_roundf : RuntimeLibcallImpl<ROUND_V4F32>;
  def amd_vrs8_roundf : RuntimeLibcallImpl<ROUND_V8F32>;
  def amd_vrs16_roundf : RuntimeLibcallImpl<ROUND_V16F32>;
  def amd_vrd2_round : RuntimeLibcallImpl<ROUND_V2F64>;
  def amd_vrd4_round : RuntimeLibcallImpl<ROUND_V4F64>;
  def amd_vrd8_round : RuntimeLibcallImpl<ROUND_V8F64>;
}

//===----------------------------------------------------------------------===//
// Vector math libraries
//===----------------------------------------------------------------------===//

def SLEEFGNUABIAArch64Library : LibcallLibrary<"sleefgnuabi",
  (add SLEEFGNUABI_VF2_VECFUNCS, SLEEFGNUABI_VF4_VECFUNCS,
       SLEEFGNUABI_SCALABLE_VECFUNCS), isAArch64>;

def SLEEFGNUABIRISCVLibrary : LibcallLibrary<"sleefgnuabi",
  (add SLEEFGNUABI_SCALABLE_VECFUNCS_RISCV), isRISCV64>;

def ArmPLLibrary : LibcallLibrary<"armpl",
  (add LibcallsWithCC<(add !filter(entry, ARMPL_VECFUNCS,
                                   !match(entry.LibCallFuncName, "^armpl_v"))),
                      AARCH64_VECTORCALL>,
       !filter(entry, ARMPL_VECFUNCS,
               !match(entry.LibCallFuncName, "^armpl_sv"))), isAArch64>;

def AMDLIBMLibrary : LibcallLibrary<"amdlibm", (add AMDLIBM_VECFUNCS)>;

def AccelerateLibrary : LibcallLibrary<"accelerate", (add ACCELERATE_VECFUNCS)>;

def DarwinLibSystemMLibrary : LibcallLibrary<"darwin_libsystem_m",
  (add DARWIN_LIBSYSTEM_M_VECFUNCS)>;

def LIBMVECX86Library : LibcallLibrary<"libmvec",
  (add LIBMVEC_X86_VECFUNCS), isX86>;

def LIBMVECAArch64Library : LibcallLibrary<"libmvec",
  (add LibcallsWithCC<(add !filter(entry, LIBMVEC_AARCH64_VECFUNCS,
                                   !match(entry.LibCallFuncName, "^_ZGVnN"))),
                      AARCH64_VECTORCALL>,
       !filter(entry, LIBMVEC_AARCH64_VECFUNCS,
               !match(entry.LibCallFuncName, "^_ZGVsMx"))), isAArch64>;

def MASSVLibrary : LibcallLibrary<"massv", (add MASSV_VECFUNCS)>;

def SVMLLibrary : LibcallLibrary<"svml", (add SVML_VECFUNCS)>;
