// RUN: llvm-tblgen -gen-runtime-libcalls -I %p/../../include %s | FileCheck %s

// Check that libcalls which are not emittable are numbered after the emittable
// libcalls, and their implementations are not RTLIB::LibcallImpls.

include "llvm/IR/RuntimeLibcallsImpl.td"

let Emittable = false in {
def ACCESS : RuntimeLibcall<Int, [Ptr, Int]>;
def FABS_F80 : RuntimeLibcall<X86FP80, [X86FP80]>;
def FABS_F128 : RuntimeLibcall<FP128, [FP128]>;
def FABS_PPCF128 : RuntimeLibcall<PPCFP128, [PPCFP128]>;
}

def MEMCPY : RuntimeLibcall<Ptr, [Ptr, Ptr, SizeT]>;

let Emittable = false in
def ZZZ_OTHER : RuntimeLibcall<Void, []>;

def SQRT_F64 : RuntimeLibcall<Dbl, [Dbl]>;

def access : RuntimeLibcallImpl<ACCESS>;
def fabsl : LongDoubleLibcallImpl<"FABS">;
def memcpy : RuntimeLibcallImpl<MEMCPY>;
def sqrt : RuntimeLibcallImpl<SQRT_F64>;
def aaa_other : RuntimeLibcallImpl<ZZZ_OTHER>;

def IsTargetArch : LibcallPredicate<[{TT.isTargetArch()}]>;
def IsFoo : LibcallPredicate<[{TT.isFoo()}]>;
def isTargetArch : RuntimeLibcallAvailability<(all_of IsTargetArch)>;
def isFoo : RuntimeLibcallAvailability<(all_of IsFoo)>;

def Libc : LibcallLibrary<"libc",
  (add memcpy, sqrt, access, LibcallImpls<(add fabsl), isFoo>,
       LibcallsWithCC<(add aaa_other), FASTCC, isFoo>)>;

def : LibraryExclusion<"libc", isFoo, [access, sqrt]>;

def TheSystemLibrary : SystemRuntimeLibrary<isTargetArch, ["libc"]>;

// CHECK: enum Libcall : unsigned short {
// CHECK-NEXT:   UNKNOWN_LIBCALL = 0,
// CHECK-NEXT:   MEMCPY = 1,
// CHECK-NEXT:   SQRT_F64 = 2,
// CHECK-NEXT:   ACCESS = 3,
// CHECK-NEXT:   FABS_F80 = 4,
// CHECK-NEXT:   FABS_F128 = 5,
// CHECK-NEXT:   FABS_PPCF128 = 6,
// CHECK-NEXT:   ZZZ_OTHER = 7,
// CHECK-NEXT: };
// CHECK-NEXT: constexpr size_t NumLibcalls = 8;
// CHECK-NEXT: constexpr size_t NumEmittableLibcalls = 3;
// CHECK-EMPTY:
// CHECK-NEXT: enum LibcallImpl : unsigned short {
// CHECK-NEXT:   Unsupported = 0,
// CHECK-NEXT:   impl_memcpy = 1, // memcpy
// CHECK-NEXT:   impl_sqrt = 2, // sqrt
// CHECK-NEXT: };
// CHECK-NEXT: constexpr size_t NumLibcallImpls = 3;
// CHECK-NEXT: constexpr size_t NumRuntimeSymbols = 6;

// CHECK: #ifdef GET_RUNTIME_SYMBOLS
// CHECK: inline constexpr RuntimeSymbol sym_aaa_other = RuntimeSymbol::fromIndex(3); // aaa_other
// CHECK-NEXT: inline constexpr RuntimeSymbol sym_access = RuntimeSymbol::fromIndex(4); // access
// CHECK-NEXT: inline constexpr RuntimeSymbol sym_fabsl = RuntimeSymbol::fromIndex(5); // fabsl

// The tables describing the implementations cover every symbol.
// CHECK: const uint8_t RTLIB::RuntimeLibcallsInfo::RuntimeLibcallNameSizeTable[] = {
// CHECK-NEXT:   0,
// CHECK-NEXT:   6,
// CHECK-NEXT:   4,
// CHECK-NEXT:   9,
// CHECK-NEXT:   6,
// CHECK-NEXT:   5,
// CHECK-NEXT: };

// CHECK: const RTLIB::Libcall llvm::RTLIB::RuntimeLibcallsInfo::ImplToLibcall[RTLIB::NumRuntimeSymbols] = {
// CHECK-NEXT:   RTLIB::UNKNOWN_LIBCALL, // RTLIB::Unsupported
// CHECK-NEXT:   RTLIB::MEMCPY, // RTLIB::impl_memcpy
// CHECK-NEXT:   RTLIB::SQRT_F64, // RTLIB::impl_sqrt
// CHECK-NEXT:   RTLIB::ZZZ_OTHER, // RTLIB::sym_aaa_other
// CHECK-NEXT:   RTLIB::ACCESS, // RTLIB::sym_access
// CHECK-NEXT:   RTLIB::UNKNOWN_LIBCALL, // RTLIB::sym_fabsl
// CHECK-NEXT: };

// CHECK: RTLIB::Libcall llvm::RTLIB::RuntimeLibcallsInfo::getLibcallFromImpl(RTLIB::RuntimeSymbol Impl) const {
// CHECK-NEXT:   switch (Impl) {
// CHECK-NEXT:   case RTLIB::sym_fabsl:
// CHECK-NEXT:     return selectLongDoubleLibcall(RTLIB::FABS_F80, RTLIB::FABS_F128, RTLIB::FABS_PPCF128);

// CHECK: const uint16_t RTLIB::RuntimeLibcallsInfo::SignatureOffset[] = {
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::Unsupported
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::impl_memcpy
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::impl_sqrt
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::sym_aaa_other
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::sym_access
// CHECK-NEXT:   {{[0-9]+}}, // RTLIB::sym_fabsl
// CHECK-NEXT: };

// The other symbols are made available through their own table.
// CHECK: void llvm::RTLIB::RuntimeLibcallsInfo::setAvailableLibFuncs_libc(
// CHECK:       static const RTLIB::LibcallImpl LibraryCalls[] = {
// CHECK-NEXT:       RTLIB::impl_memcpy, // memcpy
// CHECK-NEXT:       RTLIB::impl_sqrt, // sqrt
// CHECK-NEXT:   };
// CHECK-EMPTY:
// CHECK-NEXT:   for (const RTLIB::LibcallImpl Impl : LibraryCalls) {
// CHECK-NEXT:     setAvailable(Impl);
// CHECK-NEXT:   }
// CHECK-EMPTY:
// CHECK-NEXT:   static const RTLIB::RuntimeSymbol LibrarySymbols[] = {
// CHECK-NEXT:       RTLIB::sym_access, // access
// CHECK-NEXT:   };
// CHECK-EMPTY:
// CHECK-NEXT:   for (const RTLIB::RuntimeSymbol Impl : LibrarySymbols) {
// CHECK-NEXT:     setAvailable(Impl);
// CHECK-NEXT:   }
// CHECK-EMPTY:
// CHECK-NEXT:   if (TT.isFoo()) {
// CHECK-NEXT:     static const RTLIB::RuntimeSymbol LibrarySymbols_isFoo[] = {
// CHECK-NEXT:         RTLIB::sym_fabsl, // fabsl
// CHECK-NEXT:     };
// CHECK-EMPTY:
// CHECK-NEXT:     for (const RTLIB::RuntimeSymbol Impl : LibrarySymbols_isFoo) {
// CHECK-NEXT:       setAvailable(Impl);
// CHECK-NEXT:     }

// A calling convention may be set for a symbol which is not emittable.
// CHECK:     if (TT.isFoo()) {
// CHECK-NEXT:     static const RTLIB::RuntimeSymbol LibrarySymbols_isFoo_FASTCC[] = {
// CHECK-NEXT:         RTLIB::sym_aaa_other, // aaa_other
// CHECK-NEXT:     };
// CHECK-EMPTY:
// CHECK-NEXT:     for (const RTLIB::RuntimeSymbol Impl : LibrarySymbols_isFoo_FASTCC) {
// CHECK-NEXT:       setAvailable(Impl);
// CHECK-NEXT:       setLibcallImplCallingConv(Impl, CallingConv::Fast);
// CHECK-NEXT:     }

// CHECK:   if (TT.isFoo()) {
// CHECK-NEXT:     setUnavailable(RTLIB::sym_access); // access
// CHECK-NEXT:     setUnavailable(RTLIB::impl_sqrt); // sqrt
// CHECK-NEXT:   }
