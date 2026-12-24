//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/IR/RuntimeLibcalls.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "gtest/gtest.h"
using namespace llvm;

namespace {

TEST(RuntimeLibcallsTest, LibcallImplByName) {
  EXPECT_TRUE(RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("").empty());
  EXPECT_TRUE(
      RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("unknown").empty());
  EXPECT_TRUE(
      RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("Unsupported").empty());
  EXPECT_TRUE(
      RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("unsupported").empty());

  for (RTLIB::LibcallImpl LC : RTLIB::libcall_impls()) {
    StringRef Name = RTLIB::RuntimeLibcallsInfo::getLibcallImplName(LC);
    EXPECT_TRUE(is_contained(
        RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName(Name), LC));
  }

  // Test first libcall name
  EXPECT_EQ(
      RTLIB::impl_arm64ec__Unwind_Resume,
      *RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("#_Unwind_Resume")
           .begin());
  // Test longest libcall names
  EXPECT_EQ(RTLIB::impl___hexagon_memcpy_likely_aligned_min32bytes_mult8bytes,
            *RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName(
                 "__hexagon_memcpy_likely_aligned_min32bytes_mult8bytes")
                 .begin());

  {
    auto SquirtleSquad =
        RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("sqrtl");
    ASSERT_EQ(size(SquirtleSquad), 1);
    EXPECT_EQ(*SquirtleSquad.begin(), RTLIB::impl_sqrtl);
  }

  // Last libcall
  {
    auto Truncs = RTLIB::RuntimeLibcallsInfo::lookupLibcallImplName("truncl");
    ASSERT_EQ(size(Truncs), 1);
    EXPECT_EQ(*Truncs.begin(), RTLIB::impl_truncl);
  }
}

TEST(RuntimeLibcallsTest, RuntimeSymbol) {
  using Info = RTLIB::RuntimeLibcallsInfo;

  EXPECT_TRUE(RTLIB::isEmittableLibcall(RTLIB::MEMCPY));
  EXPECT_FALSE(RTLIB::isEmittableLibcall(RTLIB::ACCESS));
  EXPECT_FALSE(RTLIB::isEmittableLibcall(RTLIB::UNKNOWN_LIBCALL));

  // Symbols the compiler never introduces a reference to are not found as
  // libcall implementations.
  EXPECT_TRUE(Info::lookupLibcallImplName("access").empty());
  EXPECT_TRUE(Info::lookupSymbolName("").empty());
  EXPECT_TRUE(Info::lookupSymbolName("unknown").empty());

  auto Access = Info::lookupSymbolName("access");
  ASSERT_EQ(size(Access), 1u);
  EXPECT_EQ(*Access.begin(), RTLIB::sym_access);
  EXPECT_FALSE(RTLIB::sym_access.isEmittable());
  EXPECT_EQ(Info::getLibcallImplName(RTLIB::sym_access), "access");

  auto Memcpy = Info::lookupSymbolName("memcpy");
  ASSERT_EQ(size(Memcpy), 1u);
  EXPECT_EQ(*Memcpy.begin(), RTLIB::impl_memcpy);
  EXPECT_TRUE((*Memcpy.begin()).isEmittable());
  EXPECT_EQ((*Memcpy.begin()).getLibcallImpl(), RTLIB::impl_memcpy);

  EXPECT_FALSE(RTLIB::RuntimeSymbol().isEmittable());

  Triple TT("x86_64-unknown-linux-gnu");
  Info RTLCI(TT);
  for (RTLIB::RuntimeSymbol Sym : RTLIB::runtime_symbols()) {
    StringRef Name = Info::getLibcallImplName(Sym);
    EXPECT_TRUE(is_contained(Info::lookupSymbolName(Name), Sym));

    RTLIB::Libcall LC = RTLCI.getLibcallFromImpl(Sym);
    if (LC != RTLIB::UNKNOWN_LIBCALL)
      EXPECT_EQ(Sym.isEmittable(), RTLIB::isEmittableLibcall(LC));

    if (!Sym.isEmittable())
      EXPECT_TRUE(Info::lookupLibcallImplName(Name).empty());
  }

  EXPECT_EQ(RTLCI.getLibcallFromImpl(RTLIB::sym_access), RTLIB::ACCESS);
  EXPECT_EQ(RTLCI.getSupportedSymbol("memcpy"), RTLIB::impl_memcpy);
  EXPECT_TRUE(RTLCI.isAvailable(RTLIB::sym_access));
  EXPECT_EQ(RTLCI.getSupportedSymbol("access"), RTLIB::sym_access);
  RTLCI.setUnavailable(RTLIB::sym_access);
  EXPECT_FALSE(RTLCI.isAvailable(RTLIB::sym_access));
  EXPECT_EQ(RTLCI.getSupportedSymbol("access"), RTLIB::Unsupported);
  RTLCI.setAvailable(RTLIB::sym_access);
  EXPECT_TRUE(RTLCI.isAvailable(RTLIB::sym_access));

  // The early exit on the name size applies to every symbol lookup.
  EXPECT_TRUE(Info::lookupSymbolName(std::string(1024, 'a')).empty());

  LLVMContext Ctx;
  DataLayout DL("e-p:64:64");
  FunctionType *AccessTy =
      RTLCI.getFunctionTy(Ctx, TT, DL, RTLIB::sym_access).first;
  Type *Int32Ty = Type::getInt32Ty(Ctx);
  EXPECT_EQ(AccessTy, FunctionType::get(
                          Int32Ty, {PointerType::get(Ctx, 0), Int32Ty}, false));

  Module M("test", Ctx);
  M.setTargetTriple(TT);
  M.setDataLayout(DL);
  GlobalValue *AccessDecl = RTLCI.getOrInsertSymbolDecl(M, RTLIB::sym_access);
  EXPECT_EQ(AccessDecl, M.getFunction("access"));
  EXPECT_TRUE(AccessDecl->isDeclaration());
  EXPECT_EQ(AccessDecl->getValueType(), AccessTy);
  EXPECT_EQ(RTLCI.getOrInsertSymbolDecl(M, RTLIB::sym_access), AccessDecl);
}

TEST(RuntimeLibcallsTest, DefaultRuntimeLibraries) {
  using Info = RTLIB::RuntimeLibcallsInfo;
  const RTLIB::RuntimeLibrary X86Libs[] = {
      RTLIB::RuntimeLibrary::clang_rt_asan,
      RTLIB::RuntimeLibrary::clang_rt_safestack,
      RTLIB::RuntimeLibrary::compiler_rt,
      RTLIB::RuntimeLibrary::libatomic,
      RTLIB::RuntimeLibrary::libc,
      RTLIB::RuntimeLibrary::libm,
      RTLIB::RuntimeLibrary::llvm_client_runtime,
      RTLIB::RuntimeLibrary::unwind};
  const RTLIB::RuntimeLibrary AArch64Libs[] = {
      RTLIB::RuntimeLibrary::clang_rt_asan,
      RTLIB::RuntimeLibrary::clang_rt_safestack,
      RTLIB::RuntimeLibrary::compiler_rt,
      RTLIB::RuntimeLibrary::libatomic,
      RTLIB::RuntimeLibrary::libc,
      RTLIB::RuntimeLibrary::libm,
      RTLIB::RuntimeLibrary::llvm_client_runtime,
      RTLIB::RuntimeLibrary::sme,
      RTLIB::RuntimeLibrary::unwind};
  const RTLIB::RuntimeLibrary Arm64ECLibs[] = {
      RTLIB::RuntimeLibrary::compiler_rt, RTLIB::RuntimeLibrary::libatomic,
      RTLIB::RuntimeLibrary::libc, RTLIB::RuntimeLibrary::llvm_client_runtime,
      RTLIB::RuntimeLibrary::unwind};
  const RTLIB::RuntimeLibrary PPCLibs[] = {
      RTLIB::RuntimeLibrary::clang_rt_asan,
      RTLIB::RuntimeLibrary::clang_rt_safestack,
      RTLIB::RuntimeLibrary::compiler_rt,
      RTLIB::RuntimeLibrary::libatomic,
      RTLIB::RuntimeLibrary::libc,
      RTLIB::RuntimeLibrary::libm,
      RTLIB::RuntimeLibrary::llvm_client_runtime,
      RTLIB::RuntimeLibrary::unwind};
  const RTLIB::RuntimeLibrary AMDGPULibs[] = {
      RTLIB::RuntimeLibrary::clang_rt_asan,
      RTLIB::RuntimeLibrary::compiler_rt_profile};
  const RTLIB::RuntimeLibrary SPIRVLibs[] = {RTLIB::RuntimeLibrary::libc};

  EXPECT_EQ(
      Info::getDefaultRuntimeLibraries(Triple("x86_64-unknown-linux-gnu")),
      ArrayRef(X86Libs));
  EXPECT_EQ(
      Info::getDefaultRuntimeLibraries(Triple("aarch64-unknown-linux-gnu")),
      ArrayRef(AArch64Libs));
  EXPECT_EQ(Info::getDefaultRuntimeLibraries(Triple("arm64ec-pc-windows-msvc")),
            ArrayRef(Arm64ECLibs));
  EXPECT_EQ(
      Info::getDefaultRuntimeLibraries(Triple("powerpc64le-unknown-linux-gnu")),
      ArrayRef(PPCLibs));
  EXPECT_EQ(Info::getDefaultRuntimeLibraries(Triple("amdgcn-amd-amdhsa")),
            ArrayRef(AMDGPULibs));
  EXPECT_EQ(Info::getDefaultRuntimeLibraries(Triple("spirv64-unknown-unknown")),
            ArrayRef(SPIRVLibs));
  EXPECT_TRUE(
      Info::getDefaultRuntimeLibraries(Triple("nvptx64-nvidia-cuda")).empty());
}

TEST(RuntimeLibcallsTest, LibcallForIntrinsic) {
  LLVMContext Ctx;
  using Info = RTLIB::RuntimeLibcallsInfo;
  auto UnarySig = [&](Type *Ty) { return FunctionType::get(Ty, {Ty}, false); };
  auto BinarySig = [&](Type *Ty) {
    return FunctionType::get(Ty, {Ty, Ty}, false);
  };
  auto FpIntSig = [&](Type *Ty) {
    return FunctionType::get(Ty, {Ty, Type::getInt32Ty(Ctx)}, false);
  };
  auto ConstrainedUnarySig = [&](Type *Ty) {
    return FunctionType::get(
        Ty, {Ty, Type::getMetadataTy(Ctx), Type::getMetadataTy(Ctx)}, false);
  };
  auto ConstrainedFmaSig = [&](Type *Ty) {
    return FunctionType::get(
        Ty, {Ty, Ty, Ty, Type::getMetadataTy(Ctx), Type::getMetadataTy(Ctx)},
        false);
  };

  // Per-type resolution.
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sin,
                                         UnarySig(Type::getFloatTy(Ctx))),
            RTLIB::SIN_F32);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sin,
                                         UnarySig(Type::getDoubleTy(Ctx))),
            RTLIB::SIN_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sin,
                                         UnarySig(Type::getFP128Ty(Ctx))),
            RTLIB::SIN_F128);

  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::cos,
                                         UnarySig(Type::getDoubleTy(Ctx))),
            RTLIB::COS_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::pow,
                                         BinarySig(Type::getFloatTy(Ctx))),
            RTLIB::POW_F32);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::ldexp,
                                         FpIntSig(Type::getDoubleTy(Ctx))),
            RTLIB::LDEXP_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sqrt,
                                         UnarySig(Type::getFloatTy(Ctx))),
            RTLIB::SQRT_F32);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::exp,
                                         UnarySig(Type::getDoubleTy(Ctx))),
            RTLIB::EXP_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::log,
                                         UnarySig(Type::getX86_FP80Ty(Ctx))),
            RTLIB::LOG_F80);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::copysign,
                                         BinarySig(Type::getDoubleTy(Ctx))),
            RTLIB::COPYSIGN_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::maxnum,
                                         BinarySig(Type::getDoubleTy(Ctx))),
            RTLIB::FMAX_F64);

  // Constrained variants resolve to the same libcall as their plain twin.
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(Intrinsic::experimental_constrained_sin,
                                   ConstrainedUnarySig(Type::getFloatTy(Ctx))),
      RTLIB::SIN_F32);
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(Intrinsic::experimental_constrained_fma,
                                   ConstrainedFmaSig(Type::getDoubleTy(Ctx))),
      RTLIB::FMA_F64);
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(Intrinsic::experimental_constrained_pow,
                                   ConstrainedUnarySig(Type::getDoubleTy(Ctx))),
      RTLIB::POW_F64);

  // Intrinsics whose result is not the floating-point type resolve from the
  // first floating-point argument instead.
  Type *Dbl = Type::getDoubleTy(Ctx);
  EXPECT_EQ(Info::getLibcallForIntrinsic(
                Intrinsic::lround,
                FunctionType::get(Type::getInt32Ty(Ctx), {Dbl}, false)),
            RTLIB::LROUND_F64);
  EXPECT_EQ(Info::getLibcallForIntrinsic(
                Intrinsic::llround,
                FunctionType::get(Type::getInt64Ty(Ctx), {Dbl}, false)),
            RTLIB::LLROUND_F64);
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(
          Intrinsic::frexp,
          FunctionType::get(StructType::get(Ctx, {Dbl, Type::getInt32Ty(Ctx)}),
                            {Dbl}, false)),
      RTLIB::FREXP_F64);
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(
          Intrinsic::sincos,
          FunctionType::get(StructType::get(Ctx, {Dbl, Dbl}), {Dbl}, false)),
      RTLIB::SINCOS_F64);
  EXPECT_EQ(
      Info::getLibcallForIntrinsic(
          Intrinsic::modf,
          FunctionType::get(StructType::get(Ctx, {Dbl, Dbl}), {Dbl}, false)),
      RTLIB::MODF_F64);

  // Unmapped intrinsic.
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::fabs,
                                         UnarySig(Type::getDoubleTy(Ctx))),
            RTLIB::UNKNOWN_LIBCALL);

  // Mapped intrinsic, but a type with no matching libcall.
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sin,
                                         UnarySig(Type::getHalfTy(Ctx))),
            RTLIB::UNKNOWN_LIBCALL);

  // Vectors are not currently mapped.
  EXPECT_EQ(Info::getLibcallForIntrinsic(
                Intrinsic::sin,
                UnarySig(FixedVectorType::get(Type::getFloatTy(Ctx), 4))),
            RTLIB::UNKNOWN_LIBCALL);

  // Mapped intrinsic, but a signature with no floating-point argument/result.
  auto *NonFPSig =
      FunctionType::get(Type::getVoidTy(Ctx), {Type::getInt32Ty(Ctx)}, false);
  EXPECT_EQ(Info::getLibcallForIntrinsic(Intrinsic::sin, NonFPSig),
            RTLIB::UNKNOWN_LIBCALL);
}

} // namespace
