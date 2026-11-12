//===- RuntimeLibcalls.cpp - Interface for runtime libcalls -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/IR/RuntimeLibcalls.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/SystemLibraries.h"
#include "llvm/IR/Type.h"
#include "llvm/TargetParser/ARMTargetParser.h"

#define DEBUG_TYPE "runtime-libcalls-info"

using namespace llvm;
using namespace RTLIB;

#define GET_RUNTIME_LIBCALLS_INFO
#define GET_INIT_RUNTIME_LIBCALL_NAMES
#define GET_INIT_RUNTIME_LIBCALL_SIGNATURES
#define GET_RUNTIME_LIBCALL_ATTRIBUTES
#define GET_RUNTIME_LIBCALL_MASKED_VECTOR_LIBCALL_MAPPING
#define GET_SET_TARGET_RUNTIME_LIBCALL_SETS
#define DEFINE_GET_LOOKUP_LIBCALL_IMPL_NAME
#define GET_RUNTIME_LIBCALL_INTRINSIC_TO_LIBCALL
#include "llvm/IR/RuntimeLibcalls.inc"

static RuntimeLibrary getVectorRuntimeLibrary(VectorLibrary VecLib) {
  switch (VecLib) {
  case VectorLibrary::NoLibrary:
    break;
  case VectorLibrary::Accelerate:
    return RuntimeLibrary::accelerate;
  case VectorLibrary::DarwinLibSystemM:
    return RuntimeLibrary::darwin_libsystem_m;
  case VectorLibrary::LIBMVEC:
    return RuntimeLibrary::libmvec;
  case VectorLibrary::MASSV:
    return RuntimeLibrary::massv;
  case VectorLibrary::SVML:
    return RuntimeLibrary::svml;
  case VectorLibrary::SLEEFGNUABI:
    return RuntimeLibrary::sleefgnuabi;
  case VectorLibrary::ArmPL:
    return RuntimeLibrary::armpl;
  case VectorLibrary::AMDLIBM:
    return RuntimeLibrary::amdlibm;
  }

  llvm_unreachable("no RuntimeLibrary for VectorLibrary");
}

RuntimeLibcallsInfo::RuntimeLibcallsInfo(
    const Triple &TT, ExceptionHandling ExceptionModel, unsigned WCharSize,
    FloatABI::ABIType FloatABI, std::optional<LongDoubleFormat> LDblFormat,
    StringRef ABIName, VectorLibrary VecLib, bool NonLazyBind)
    : WCharSize(WCharSize ? WCharSize : TT.getDefaultWCharSize()),
      LongDoubleFmt(LDblFormat.value_or(TT.getDefaultLongDoubleFormat())),
      MathErrno(TT.supportsMathErrno()), NonLazyBind(NonLazyBind),
      ABIName(ABIName) {
  // Only an unspecified model resolves to the triple default; None is left as
  // an explicit disable.
  if (ExceptionModel == ExceptionHandling::Default)
    ExceptionModel = TT.getDefaultExceptionHandling();

  initLibcalls(TT, ExceptionModel, FloatABI, ABIName, LongDoubleFmt);

  if (VecLib != VectorLibrary::NoLibrary) {
    setAvailableLibraryLibcalls(getVectorRuntimeLibrary(VecLib), TT,
                                ExceptionModel, FloatABI, ABIName,
                                LongDoubleFmt);
  }
}

// TODO: Consider the remaining module flags.
RuntimeLibcallsInfo::RuntimeLibcallsInfo(const Module &M, StringRef ABIName,
                                         VectorLibrary VecLib)
    : RuntimeLibcallsInfo(M.getTargetTriple(), M.getExceptionModel(),
                          M.getWCharSize(), M.getFloatABI(),
                          M.getLongDoubleFormat(), ABIName, VecLib,
                          M.getRtLibUseGOT()) {}

RTLIB::Libcall RuntimeLibcallsInfo::selectLongDoubleLibcall(
    RTLIB::Libcall F80, RTLIB::Libcall F128, RTLIB::Libcall PPCF128) const {
  switch (LongDoubleFmt) {
  case LongDoubleFormat::X87DoubleExtended:
    return F80;
  case LongDoubleFormat::IEEEquad:
    return F128;
  case LongDoubleFormat::PPCDoubleDouble:
    return PPCF128;
  case LongDoubleFormat::IEEEsingle:
  case LongDoubleFormat::IEEEdouble:
    // These long double formats aren't properly handled, but we also don't emit
    // calls for them. TODO: We could fix the avr_sin/avr_cos hack if we handled
    // the float case.
    return RTLIB::UNKNOWN_LIBCALL;
  }

  llvm_unreachable("unhandled long double format");
}

bool RuntimeLibcallsInfo::isLibraryAvailable(RuntimeLibrary Library) const {
  // TODO: Drive this from module-level state (e.g. the linked runtime). For now
  // every named library is reported as available.
  return true;
}

void RuntimeLibcallsInfo::setTargetRuntimeLibcallSets(
    const Triple &TT, ExceptionHandling ExceptionModel,
    FloatABI::ABIType FloatABI, StringRef ABIName,
    LongDoubleFormat LongDoubleFormat) {
  CallingConv::ID DefaultCC = getDefaultLibcallCallingConv(
      TT, ExceptionModel, FloatABI, ABIName, LongDoubleFormat);
  if (DefaultCC != CallingConv::C)
    llvm::fill(LibcallImplCallingConvs, DefaultCC);

  for (RTLIB::RuntimeLibrary Library : getDefaultRuntimeLibraries(TT)) {
    if (isLibraryAvailable(Library))
      setAvailableLibraryLibcalls(Library, TT, ExceptionModel, FloatABI,
                                  ABIName, LongDoubleFormat);
  }
}

/// Set default libcall names. If a target wants to opt-out of a libcall it
/// should be placed here.
void RuntimeLibcallsInfo::initLibcalls(const Triple &TT,
                                       ExceptionHandling ExceptionModel,
                                       FloatABI::ABIType FloatABI,
                                       StringRef ABIName,
                                       LongDoubleFormat LongDoubleFormat) {
  setTargetRuntimeLibcallSets(TT, ExceptionModel, FloatABI, ABIName,
                              LongDoubleFormat);
}

LLVM_ATTRIBUTE_ALWAYS_INLINE
RTLIB::RuntimeSymbolRange
RuntimeLibcallsInfo::libcallImplNameHit(uint16_t NameOffsetEntry,
                                        uint16_t StrOffset) {
  unsigned NumAliases = 1;
  for (uint16_t Entry : ArrayRef(RuntimeLibcallNameOffsetTable)
                            .drop_front(NameOffsetEntry + 1)) {
    if (Entry != StrOffset)
      break;
    ++NumAliases;
  }

  return RTLIB::runtime_symbols(NameOffsetEntry, NameOffsetEntry + NumAliases);
}

RTLIB::RuntimeSymbolRange
RuntimeLibcallsInfo::lookupSymbolNameImpl(StringRef Name) {
  return lookupSymbolRange(Name);
}

iota_range<RTLIB::LibcallImpl>
RuntimeLibcallsInfo::lookupLibcallImplNameImpl(StringRef Name) {
  RTLIB::RuntimeSymbolRange Syms = lookupSymbolRange(Name);
  if (Syms.empty() || !(*Syms.begin()).isEmittable())
    return enum_seq(RTLIB::Unsupported, RTLIB::Unsupported);

  RTLIB::LibcallImpl First = (*Syms.begin()).getLibcallImpl();
  return enum_seq(First, static_cast<RTLIB::LibcallImpl>(First + size(Syms)));
}

bool RuntimeLibcallsInfo::isAAPCS_ABI(const Triple &TT, StringRef ABIName) {
  const ARM::ARMABI TargetABI = ARM::computeTargetABI(TT, ABIName);
  return TargetABI == ARM::ARM_ABI_AAPCS || TargetABI == ARM::ARM_ABI_AAPCS16;
}

// PowerPC64, Sparc64, SystemZ, VE need signext/zeroext on i32 parameters and
// returns corresponding to C-level ints and unsigned ints.
static bool shouldExtI32(const Triple &T) {
  return T.isPPC64() || T.getArch() == Triple::sparcv9 ||
         T.getArch() == Triple::systemz || T.getArch() == Triple::ve;
}

// LoongArch, Mips, and riscv64, on the other hand, need signext on i32
// parameters corresponding to both signed and unsigned ints.
static bool shouldSignExtI32Param(const Triple &T) {
  return T.isLoongArch() || T.isMIPS() || T.isRISCV64();
}

// LoongArch and riscv64 need signext on i32 returns corresponding to both
// signed and unsigned ints.
static bool shouldSignExtI32Return(const Triple &T) {
  return T.isLoongArch() || T.isRISCV64();
}

void RuntimeLibcallsInfo::initExtensionsForTriple(bool &ShouldExtI32Param,
                                                  bool &ShouldExtI32Return,
                                                  bool &ShouldSignExtI32Param,
                                                  bool &ShouldSignExtI32Return,
                                                  const Triple &T) {
  ShouldExtI32Param = ShouldExtI32Return = shouldExtI32(T);
  ShouldSignExtI32Param = shouldSignExtI32Param(T);
  ShouldSignExtI32Return = shouldSignExtI32Return(T);
}

static bool shouldZExtBool(const Triple &T) {
  return !T.isAArch64() && !T.isOSDarwin();
}

void RuntimeLibcallsInfo::initBoolExtensionsForTriple(
    bool &ShouldZExtBoolParam, bool &ShouldZExtBoolReturn, const Triple &T) {
  ShouldZExtBoolParam = ShouldZExtBoolReturn = shouldZExtBool(T);
}

/// TODO: There is really no guarantee that sizeof(size_t) is equal to the index
/// size of the default address space. This matches TargetLibraryInfo and should
/// be kept in sync.
static IntegerType *getSizeTType(LLVMContext &Ctx, const DataLayout &DL) {
  return DL.getIndexType(Ctx, /*AddressSpace=*/0);
}

static unsigned getIntSize(const Triple &TT) {
  return RuntimeLibcallsInfo::getIntSize(TT);
}

static unsigned getLongSize(const Triple &TT, const DataLayout &DL) {
  if (TT.isOSWindowsOrUEFI() && !TT.isWindowsCygwinEnvironment())
    return 32;
  return std::max(32u, DL.getPointerSizeInBits(/*AS=*/0));
}

// TODO: NoCallback probably unsafe in general
static constexpr Attribute::AttrKind CommonFnAttrs[] = {
    Attribute::NoCallback, Attribute::NoFree, Attribute::NoSync,
    Attribute::NoUnwind, Attribute::WillReturn};

static Type *getLongDoubleType(LLVMContext &Ctx, LongDoubleFormat Format) {
  switch (Format) {
  case LongDoubleFormat::IEEEsingle:
    return Type::getFloatTy(Ctx);
  case LongDoubleFormat::IEEEdouble:
    return Type::getDoubleTy(Ctx);
  case LongDoubleFormat::X87DoubleExtended:
    return Type::getX86_FP80Ty(Ctx);
  case LongDoubleFormat::IEEEquad:
    return Type::getFP128Ty(Ctx);
  case LongDoubleFormat::PPCDoubleDouble:
    return Type::getPPC_FP128Ty(Ctx);
  }

  llvm_unreachable("unhandled long double format");
}

static Type *getInt128Type(LLVMContext &Ctx, const Triple &TT) {
  if (TT.isOSWindowsOrUEFI() && TT.isX86_64())
    return FixedVectorType::get(Type::getInt64Ty(Ctx), 2);
  return Type::getInt128Ty(Ctx);
}

static Type *convertToIRType(FuncArgTypeID ID, LLVMContext &Ctx,
                             const Triple &TT, const DataLayout &DL,
                             unsigned WCharSize, LongDoubleFormat LdblFormat) {
  // FIXME: Use the llvm/ABI library to get accurate IR types and attributes.
  switch (ID) {
  case Void:
    return Type::getVoidTy(Ctx);
  case Bool:
    return IntegerType::get(Ctx, 1);
  case Int8:
  case UInt8:
    return IntegerType::get(Ctx, 8);
  case Int16:
  case UInt16:
    return IntegerType::get(Ctx, 16);
  case Int32:
  case UInt32:
    return IntegerType::get(Ctx, 32);
  case Int:
  case UInt:
  case IntPlus:
  case UIntPlus:
  case IntX:
  case UIntX:
    return IntegerType::get(Ctx, getIntSize(TT));
  case Long:
  case ULong:
    return IntegerType::get(Ctx, getLongSize(TT, DL));
  case Int64:
  case UInt64:
  case LLong:
  case ULLong:
    return IntegerType::get(Ctx, 64);
  case Int128:
  case UInt128:
    return getInt128Type(Ctx, TT);
  case SizeT:
  case SSizeT:
    return getSizeTType(Ctx, DL);
  case WChar:
    return IntegerType::get(Ctx, WCharSize * 8);
  case CmpResult:
    if (TT.isAArch64() || TT.isAMDGPU() || TT.isWasm())
      return Type::getInt32Ty(Ctx);
    if (TT.isAVR())
      return Type::getInt8Ty(Ctx);
    return IntegerType::get(Ctx, TT.getArchPointerBitWidth());
  case Half:
    return Type::getHalfTy(Ctx);
  case BFloat:
    return Type::getBFloatTy(Ctx);
  case Flt:
  case Floating:
    return Type::getFloatTy(Ctx);
  case Dbl:
    return Type::getDoubleTy(Ctx);
  case LDbl:
    return getLongDoubleType(Ctx, LdblFormat);
  case X86FP80:
    return Type::getX86_FP80Ty(Ctx);
  case FP128:
    return Type::getFP128Ty(Ctx);
  case PPCFP128:
    return Type::getPPC_FP128Ty(Ctx);
  case Ptr:
    return PointerType::get(Ctx, 0);
  case AllocaPtr:
    return DL.getAllocaPtrType(Ctx);
  case V2F32:
    return FixedVectorType::get(Type::getFloatTy(Ctx), 2);
  case V4F32:
    return FixedVectorType::get(Type::getFloatTy(Ctx), 4);
  case V8F32:
    return FixedVectorType::get(Type::getFloatTy(Ctx), 8);
  case V16F32:
    return FixedVectorType::get(Type::getFloatTy(Ctx), 16);
  case NXV4F32:
    return ScalableVectorType::get(Type::getFloatTy(Ctx), 4);
  case V2F64:
    return FixedVectorType::get(Type::getDoubleTy(Ctx), 2);
  case V4F64:
    return FixedVectorType::get(Type::getDoubleTy(Ctx), 4);
  case V8F64:
    return FixedVectorType::get(Type::getDoubleTy(Ctx), 8);
  case NXV2F64:
    return ScalableVectorType::get(Type::getDoubleTy(Ctx), 2);
  case NXV2I1:
    return ScalableVectorType::get(Type::getInt1Ty(Ctx), 2);
  case NXV4I1:
    return ScalableVectorType::get(Type::getInt1Ty(Ctx), 4);
  case V2I32:
    return FixedVectorType::get(Type::getInt32Ty(Ctx), 2);
  case V4I32:
    return FixedVectorType::get(Type::getInt32Ty(Ctx), 4);
  case V8I32:
    return FixedVectorType::get(Type::getInt32Ty(Ctx), 8);
  case V16I32:
    return FixedVectorType::get(Type::getInt32Ty(Ctx), 16);
  case NXV2I32:
    return ScalableVectorType::get(Type::getInt32Ty(Ctx), 2);
  case NXV4I32:
    return ScalableVectorType::get(Type::getInt32Ty(Ctx), 4);
  default:
    break;
  }

  ArrayRef<FuncArgTypeID> EltIDs = getStructElementTypes(ID);
  if (EltIDs.empty())
    return nullptr;

  SmallVector<Type *, 2> EltTys;
  for (FuncArgTypeID EltID : EltIDs)
    EltTys.push_back(
        convertToIRType(EltID, Ctx, TT, DL, WCharSize, LdblFormat));
  return StructType::get(Ctx, EltTys);
}

static std::optional<bool> isSignedIntArgType(FuncArgTypeID ID) {
  switch (ID) {
  case Int8:
  case Int16:
  case Int32:
  case Int:
  case IntPlus:
  case Long:
  case Int64:
  case LLong:
  case Int128:
  case SSizeT:
    return true;
  case UInt8:
  case UInt16:
  case UInt32:
  case UInt:
  case UIntPlus:
  case ULong:
  case UIntX:
  case UInt64:
  case ULLong:
  case UInt128:
  case SizeT:
    return false;
  default:
    return std::nullopt;
  }
}

/// Returns the extension attribute needed for an int/unsigned parameter of a
/// libcall. May be zeroext, signext, or none.
static Attribute::AttrKind getExtAttrForIntParam(const Triple &T,
                                                 bool IsSigned) {
  // 64-bit targets tend to extend int/unsigned parameters to register width.
  // Some targets ignore type signedness and sign-extend.
  if (shouldSignExtI32Param(T))
    return Attribute::SExt;
  // A few others extend according to type signedness.
  if (shouldExtI32(T))
    return IsSigned ? Attribute::SExt : Attribute::ZExt;
  // The rest either don't extend or don't need to extend because the type is
  // already register-sized.
  return Attribute::None;
}

// wchar_t is just an alias to some integer type and passed the same way.
// Module records wchar_t size, but not its sign, so we have to guess it.
Attribute::AttrKind
RuntimeLibcallsInfo::getExtAttrForWCharParam(const Triple &T,
                                             unsigned WCharWidth) {
  unsigned IntWidth = getIntSize(T);

  if (WCharWidth < IntWidth) {
    // A wchar_t narrower than int is unsigned on every supported platform,
    // either by default or because of -fshort-wchar.
    if (T.isOSWindowsOrUEFI() && T.isX86_64())
      return Attribute::None;
    if (T.isAArch64() && !T.isOSDarwin())
      return Attribute::None;
    // NOTE: It is safe to add an extension attribute to a parameter that does
    // not need one. The callee assumes the extension bits are garbage and will
    // never inspect them.
    return Attribute::ZExt;
  }
  if (WCharWidth == IntWidth) {
    // A wchar_t of int width is signed on most platforms.
    bool IsSigned = !T.isOSAIX() && !T.isOSzOS() && !T.isVE();
    return getExtAttrForIntParam(T, IsSigned);
  }
  return Attribute::None;
}

static Attribute::AttrKind getIntExtAttr(FuncArgTypeID ID, Type *Ty,
                                         const Triple &TT, bool IsReturn) {
  if (ID == Bool)
    return shouldZExtBool(TT) ? Attribute::ZExt : Attribute::None;
  if (ID == WChar) {
    assert(!IsReturn && "No known function returns wchar_t");
    return RuntimeLibcallsInfo::getExtAttrForWCharParam(
        TT, Ty->getIntegerBitWidth());
  }

  std::optional<bool> Signed = isSignedIntArgType(ID);
  if (!Signed || !Ty->isIntegerTy())
    return Attribute::None;

  // All targets currently extend types narrower than int according to their
  // signedness, but this could become target dependent if a target needs it.
  unsigned Bits = Ty->getIntegerBitWidth();
  unsigned IntBits = getIntSize(TT);

  if (Bits < IntBits)
    return *Signed ? Attribute::SExt : Attribute::ZExt;
  if (Bits != 32 || IntBits != 32)
    return Attribute::None;
  if (shouldExtI32(TT))
    return *Signed ? Attribute::SExt : Attribute::ZExt;
  if (IsReturn ? shouldSignExtI32Return(TT) : shouldSignExtI32Param(TT))
    return Attribute::SExt;
  return Attribute::None;
}

static FuncArgTypeID getCPairElementType(FuncArgTypeID ID) {
  switch (ID) {
  case CFltPair:
    return Flt;
  case CDblPair:
    return Dbl;
  default:
    return NoFuncArgType;
  }
}

std::pair<Type *, Type *>
RuntimeLibcallsInfo::lowerCPairReturn(const Triple &TT, Type *EltTy) const {
  Type *PairTy = StructType::get(EltTy, EltTy);
  // These return small structs in memory.
  if (TT.isX86_32() ||
      ((TT.isARM() || TT.isThumb()) && !isAAPCS_ABI(TT, ABIName)))
    return {Type::getVoidTy(EltTy->getContext()), PairTy};
  // x86-64 SysV returns a pair of floats packed in one SSE register.
  if (TT.isX86_64() && !TT.isOSWindows() && EltTy->isFloatTy())
    return {FixedVectorType::get(EltTy, 2), nullptr};
  return {PairTy, nullptr};
}

std::pair<FunctionType *, AttributeList>
RuntimeLibcallsInfo::getDefaultFunctionTy(
    LLVMContext &Ctx, const Triple &TT, const DataLayout &DL,
    RTLIB::RuntimeSymbol LibcallImpl) const {
  const FuncArgTypeID *ProtoTypes =
      &SignatureTable[SignatureOffset[LibcallImpl]];

  if (ProtoTypes[0] == NoFuncArgType || ProtoTypes[0] == Variable ||
      ProtoTypes[0] == ThreadLocalVariable)
    return {};

  FuncArgTypeID LastID = ProtoTypes[0];
  SmallVector<Type *, 4> ArgTys;
  SmallVector<AttributeSet, 4> ArgAttrs;
  Type *RetTy;
  AttributeSet RetAttrs;
  if (FuncArgTypeID EltID = getCPairElementType(LastID);
      EltID != NoFuncArgType) {
    Type *EltTy = convertToIRType(EltID, Ctx, TT, DL, WCharSize, LongDoubleFmt);
    Type *SRetTy;
    std::tie(RetTy, SRetTy) = lowerCPairReturn(TT, EltTy);
    if (SRetTy) {
      AttrBuilder SRetAttrs(Ctx);
      SRetAttrs.addStructRetAttr(SRetTy);
      SRetAttrs.addAlignmentAttr(DL.getABITypeAlign(SRetTy));
      ArgTys.push_back(DL.getAllocaPtrType(Ctx));
      ArgAttrs.push_back(AttributeSet::get(Ctx, SRetAttrs));
    }
  } else {
    RetTy = convertToIRType(LastID, Ctx, TT, DL, WCharSize, LongDoubleFmt);
    if (Attribute::AttrKind AK =
            getIntExtAttr(LastID, RetTy, TT, /*IsReturn=*/true))
      RetAttrs = AttributeSet::get(Ctx, Attribute::get(Ctx, AK));
    if (isInRegStruct(LastID))
      RetAttrs = RetAttrs.addAttribute(Ctx, Attribute::InReg);
  }
  RetAttrs = RetAttrs.addAttributes(
      Ctx, getLibcallImplRetAttributes(Ctx, LibcallImpl));

  unsigned FirstArgNo = ArgTys.size();
  bool IsVarArg = false;
  unsigned Idx = 1;
  for (FuncArgTypeID TyID = ProtoTypes[Idx]; TyID != NoFuncArgType;
       TyID = ProtoTypes[++Idx]) {
    if (TyID == Ellip) {
      // The ellipsis ends the protoype list so it must be followed by
      // NoFuncArgType.
      assert(ProtoTypes[Idx + 1] == NoFuncArgType);
      IsVarArg = true;
      break;
    }

    if (TyID == Same)
      TyID = LastID;
    else
      LastID = TyID;

    Type *ArgTy = convertToIRType(TyID, Ctx, TT, DL, WCharSize, LongDoubleFmt);
    ArgTys.push_back(ArgTy);

    AttributeSet ArgAttrSet;
    if (Attribute::AttrKind AK =
            getIntExtAttr(TyID, ArgTy, TT, /*IsReturn=*/false))
      ArgAttrSet = AttributeSet::get(Ctx, Attribute::get(Ctx, AK));
    ArgAttrs.push_back(ArgAttrSet);
  }

  for (const LibcallArgAttrs &Static :
       getLibcallImplArgAttributes(LibcallImpl)) {
    assert(FirstArgNo + Static.ArgNo < ArgAttrs.size() &&
           "attributes for nonexistent argument");
    AttributeSet StaticAttrs = getLibcallArgAttributeSet(Ctx, Static.AttrSetID);
    if (Static.PointeeType != NoFuncArgType) {
      Type *PointeeTy = convertToIRType(Static.PointeeType, Ctx, TT, DL,
                                        WCharSize, LongDoubleFmt);
      Type *AlignTy =
          Static.AlignToElement ? PointeeTy->getScalarType() : PointeeTy;
      SmallVector<Attribute, 2> PointeeAttrs = {
          Attribute::getWithAlignment(Ctx, DL.getABITypeAlign(AlignTy))};
      TypeSize Size = DL.getTypeStoreSize(PointeeTy);
      if (!Size.isScalable()) {
        PointeeAttrs.push_back(
            Attribute::getWithDereferenceableBytes(Ctx, Size.getFixedValue()));
      }

      StaticAttrs = StaticAttrs.addSortedAttributes(Ctx, PointeeAttrs);
    }

    AttributeSet &ArgAttrSet = ArgAttrs[FirstArgNo + Static.ArgNo];
    ArgAttrSet = ArgAttrSet.addAttributes(Ctx, StaticAttrs);
  }

  AttributeList Attrs = AttributeList::get(
      Ctx, getLibcallImplFnAttributes(Ctx, LibcallImpl, MathErrno), RetAttrs,
      ArgAttrs);
  if (NonLazyBind)
    Attrs = Attrs.addFnAttribute(Ctx, Attribute::NonLazyBind);

  return {FunctionType::get(RetTy, ArgTys, IsVarArg), Attrs};
}

Type *
RuntimeLibcallsInfo::getVariableType(LLVMContext &Ctx, const Triple &TT,
                                     const DataLayout &DL,
                                     RTLIB::RuntimeSymbol LibcallImpl) const {
  const FuncArgTypeID *ProtoTypes =
      &SignatureTable[SignatureOffset[LibcallImpl]];
  if (ProtoTypes[0] != Variable && ProtoTypes[0] != ThreadLocalVariable)
    return nullptr;
  return convertToIRType(ProtoTypes[1], Ctx, TT, DL, WCharSize, LongDoubleFmt);
}

FunctionCallee
RuntimeLibcallsInfo::getOrInsertFunctionDecl(Module &M,
                                             RTLIB::RuntimeSymbol Sym) const {
  assert(!isVariable(Sym) && "not a function declaration");

  FunctionType *FuncTy;
  AttributeList FuncAttrs;
  std::tie(FuncTy, FuncAttrs) = getFunctionTy(
      M.getContext(), M.getTargetTriple(), M.getDataLayout(), Sym);

  // TODO: Every libcall should have a known signature.
  if (!FuncTy) {
    FuncTy = FunctionType::get(Type::getVoidTy(M.getContext()), {},
                               /*IsVarArg=*/true);
  }

  return M.getOrInsertFunction(
      getLibcallImplName(Sym), FuncTy, [&](Function &F) {
        F.setAttributes(FuncAttrs);
        F.setCallingConv(getLibcallImplCallingConv(Sym));
      });
}

FunctionCallee RuntimeLibcallsInfo::getOrInsertLibcallDecl(
    Module &M, RTLIB::LibcallImpl LibcallImpl) const {
  return getOrInsertFunctionDecl(M, LibcallImpl);
}

GlobalValue *RuntimeLibcallsInfo::getOrInsertImplGlobal(
    Module &M, RTLIB::LibcallImpl LibcallImpl) const {
  assert(isVariable(LibcallImpl) && "not a variable declaration");
  return getOrInsertSymbolDecl(M, LibcallImpl);
}

GlobalValue *
RuntimeLibcallsInfo::getOrInsertSymbolDecl(Module &M,
                                           RTLIB::RuntimeSymbol Sym) const {
  if (!isVariable(Sym))
    return cast<GlobalValue>(getOrInsertFunctionDecl(M, Sym).getCallee());

  StringRef Name = getLibcallImplName(Sym);
  if (GlobalValue *GV = M.getNamedValue(Name))
    return GV;

  Type *VarTy = getVariableType(M.getContext(), M.getTargetTriple(),
                                M.getDataLayout(), Sym);
  return new GlobalVariable(
      M, VarTy, /*isConstant=*/false, GlobalValue::ExternalLinkage, nullptr,
      Name, nullptr,
      isThreadLocalVariable(Sym) ? GlobalValue::InitialExecTLSModel
                                 : GlobalValue::NotThreadLocal);
}

std::pair<FunctionType *, AttributeList>
RuntimeLibcallsInfo::getFunctionTy(LLVMContext &Ctx, const Triple &TT,
                                   const DataLayout &DL,
                                   RTLIB::RuntimeSymbol LibcallImpl) const {
  switch (LibcallImpl) {
  case RTLIB::impl___sincos_stret:
  case RTLIB::impl___sincosf_stret:
  case RTLIB::sym___sincospi_stret:
  case RTLIB::sym___sincospif_stret: {
    auto [FuncTy, Attrs] = getDefaultFunctionTy(Ctx, TT, DL, LibcallImpl);
    bool UseSRet = FuncTy->getNumParams() != 0 &&
                   Attrs.hasParamAttr(0, Attribute::StructRet);
    AttrBuilder FuncAttrBuilder(Ctx);
    for (Attribute::AttrKind Attr : CommonFnAttrs)
      FuncAttrBuilder.addAttribute(Attr);
    FuncAttrBuilder.addMemoryAttr(MemoryEffects::argMemOnly(
        UseSRet ? ModRefInfo::Mod : ModRefInfo::NoModRef));
    return {FuncTy, Attrs.addFnAttributes(Ctx, FuncAttrBuilder)};
  }
  default:
    break;
  }

  return getDefaultFunctionTy(Ctx, TT, DL, LibcallImpl);
}
