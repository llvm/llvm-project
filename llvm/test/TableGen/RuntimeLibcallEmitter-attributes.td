// RUN: llvm-tblgen -gen-runtime-libcalls -I %p/../../include %s | FileCheck %s

include "llvm/IR/RuntimeLibcallsImpl.td"

def SIN_F32 : RuntimeLibcall<Flt, [Flt]>;
def SINCOS_V4F32 : RuntimeLibcall<Void, [V4F32, Ptr, Ptr]> {
  let FnAttrs = [WillReturn, NoUnwind];
  let Memory = ArgMemWriteOnly;
  let ParamAttrs = [[], [NoAlias, NonNull], [NoAlias, NonNull]];
  let ParamPointeeTypes = [NoneType, V4F32, V4F32];
}

def MODF_V4F32 : RuntimeLibcall<V4F32, [V4F32, Ptr]> {
  let FnAttrs = [NoUnwind, WillReturn];
  let ParamAttrs = [[], [NonNull, NoAlias]];
}

def LOG_F32 : RuntimeLibcall<Flt, [Flt]> {
  let FnAttrs = [NoUnwind, WillReturn];
  let Memory = NoMemory;
  let MathErrno = true;
}

def MALLOC : RuntimeLibcall<Ptr, [SizeT]> {
  let FnAttrs = [NoUnwind, AllocKindAttr<"AllocFnKind::Alloc">,
                 AllocSizeAttr<0>, AllocFamilyAttr<"malloc">];
  let RetAttrs = [NoAlias, NoUndef];
  let ParamAttrs = [[NoUndef]];
}

def FREE : RuntimeLibcall<Void, [Ptr]> {
  let ParamAttrs = [[NoUndef, CapturesNone]];
}

def sinf : RuntimeLibcallImpl<SIN_F32>;
def logf : RuntimeLibcallImpl<LOG_F32>;
def malloc : RuntimeLibcallImpl<MALLOC>;
def free : RuntimeLibcallImpl<FREE>;
def vsincosf : RuntimeLibcallImpl<SINCOS_V4F32>;
def vsincosf_alt : RuntimeLibcallImpl<SINCOS_V4F32>;
def vsincosf_vecalign : RuntimeLibcallImpl<SINCOS_V4F32> {
  let AlignPointeesToElementType = false;
}
def vmodff : RuntimeLibcallImpl<MODF_V4F32>;

// CHECK-LABEL: #ifdef GET_RUNTIME_LIBCALL_ATTRIBUTES
// CHECK-NEXT: #undef GET_RUNTIME_LIBCALL_ATTRIBUTES
// CHECK-EMPTY:
// CHECK-NEXT: static AttributeSet getLibcallFnAttributeSet(LLVMContext &C, unsigned ID) {
// CHECK-NEXT:   switch (ID) {
// CHECK-NEXT:   default:
// CHECK-NEXT:     llvm_unreachable("invalid libcall attribute set");
// CHECK-NEXT:   case 0:
// CHECK-NEXT:     return AttributeSet();
// CHECK-NEXT:   case 1:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUnwind),
// CHECK-NEXT:       Attribute::get(C, Attribute::WillReturn),
// CHECK-NEXT:       Attribute::getWithMemoryEffects(C, MemoryEffects::createFromIntValue(32)),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 2:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUnwind),
// CHECK-NEXT:       Attribute::get(C, Attribute::WillReturn),
// CHECK-NEXT:       Attribute::getWithMemoryEffects(C, MemoryEffects::createFromIntValue(0)),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 3:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, "alloc-family", "malloc"),
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUnwind),
// CHECK-NEXT:       Attribute::getWithAllocKind(C, AllocFnKind::Alloc),
// CHECK-NEXT:       Attribute::getWithAllocSizeArgs(C, 0, std::nullopt),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 4:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUnwind),
// CHECK-NEXT:       Attribute::get(C, Attribute::WillReturn),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 5:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUnwind),
// CHECK-NEXT:       Attribute::get(C, Attribute::WillReturn),
// CHECK-NEXT:       Attribute::getWithMemoryEffects(C, MemoryEffects::createFromIntValue(2)),
// CHECK-NEXT:     });
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK-EMPTY:
// CHECK-NEXT: static AttributeSet getLibcallArgAttributeSet(LLVMContext &C, unsigned ID) {
// CHECK-NEXT:   switch (ID) {
// CHECK-NEXT:   default:
// CHECK-NEXT:     llvm_unreachable("invalid libcall attribute set");
// CHECK-NEXT:   case 0:
// CHECK-NEXT:     return AttributeSet();
// CHECK-NEXT:   case 1:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUndef),
// CHECK-NEXT:       Attribute::getWithCaptureInfo(C, CaptureInfo::none()),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 2:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoAlias),
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUndef),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 3:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoUndef),
// CHECK-NEXT:     });
// CHECK-NEXT:   case 4:
// CHECK-NEXT:     return AttributeSet::get(C, {
// CHECK-NEXT:       Attribute::get(C, Attribute::NoAlias),
// CHECK-NEXT:       Attribute::get(C, Attribute::NonNull),
// CHECK-NEXT:     });
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK-EMPTY:
// CHECK-NEXT: namespace {
// CHECK-NEXT: struct LibcallArgAttrs {
// CHECK-NEXT:   uint8_t ArgNo;
// CHECK-NEXT:   uint8_t AttrSetID;
// CHECK-NEXT:   RTLIB::FuncArgTypeID PointeeType;
// CHECK-NEXT:   bool AlignToElement;
// CHECK-NEXT: };
// CHECK-NEXT: } // namespace
// CHECK-EMPTY:
// CHECK-NEXT: static constexpr LibcallArgAttrs LibcallArgAttrTable[] = {
// CHECK-NEXT:   /* 0 */ {0, 1, RTLIB::NoFuncArgType, false},
// CHECK-NEXT:   /* 1 */ {0, 3, RTLIB::NoFuncArgType, false},
// CHECK-NEXT:   /* 2 */ {1, 4, RTLIB::NoFuncArgType, false},
// CHECK-NEXT:   /* 3 */ {1, 4, RTLIB::V4F32, false}, {2, 4, RTLIB::V4F32, false},
// CHECK-NEXT:   /* 5 */ {1, 4, RTLIB::V4F32, true}, {2, 4, RTLIB::V4F32, true},
// CHECK-NEXT: };
// CHECK-EMPTY:
// CHECK-NEXT: static constexpr struct {
// CHECK-NEXT:   uint8_t Start;
// CHECK-NEXT:   uint8_t Size;
// CHECK-NEXT: } LibcallArgAttrSeqs[] = {
// CHECK-NEXT:   {0, 0},
// CHECK-NEXT:   {0, 1},
// CHECK-NEXT:   {1, 1},
// CHECK-NEXT:   {2, 1},
// CHECK-NEXT:   {5, 2},
// CHECK-NEXT:   {3, 2},
// CHECK-NEXT: };
// CHECK-EMPTY:
// CHECK-NEXT: static constexpr struct {
// CHECK-NEXT:   uint8_t FnAttrSetID;
// CHECK-NEXT:   uint8_t NoMathErrnoFnAttrSetID;
// CHECK-NEXT:   uint8_t RetAttrSetID;
// CHECK-NEXT:   uint8_t ArgAttrSeqID;
// CHECK-NEXT: } LibcallImplAttrIDs[] = {
// CHECK-NEXT:   {0, 0, 0, 0}, // RTLIB::Unsupported
// CHECK-NEXT:   {0, 0, 0, 1}, // RTLIB::impl_free
// CHECK-NEXT:   {1, 2, 0, 0}, // RTLIB::impl_logf
// CHECK-NEXT:   {3, 3, 2, 2}, // RTLIB::impl_malloc
// CHECK-NEXT:   {0, 0, 0, 0}, // RTLIB::impl_sinf
// CHECK-NEXT:   {4, 4, 0, 3}, // RTLIB::impl_vmodff
// CHECK-NEXT:   {5, 5, 0, 4}, // RTLIB::impl_vsincosf
// CHECK-NEXT:   {5, 5, 0, 4}, // RTLIB::impl_vsincosf_alt
// CHECK-NEXT:   {5, 5, 0, 5}, // RTLIB::impl_vsincosf_vecalign
// CHECK-NEXT: };
// CHECK-EMPTY:
// CHECK-NEXT: static AttributeSet getLibcallImplFnAttributes(LLVMContext &C,
// CHECK-NEXT:     RTLIB::RuntimeSymbol Impl, bool MathErrno) {
// CHECK-NEXT:   return getLibcallFnAttributeSet(C, MathErrno
// CHECK-NEXT:       ? LibcallImplAttrIDs[Impl].FnAttrSetID
// CHECK-NEXT:       : LibcallImplAttrIDs[Impl].NoMathErrnoFnAttrSetID);
// CHECK-NEXT: }
// CHECK-EMPTY:
// CHECK-NEXT: static AttributeSet getLibcallImplRetAttributes(LLVMContext &C,
// CHECK-NEXT:     RTLIB::RuntimeSymbol Impl) {
// CHECK-NEXT:   return getLibcallArgAttributeSet(C, LibcallImplAttrIDs[Impl].RetAttrSetID);
// CHECK-NEXT: }
// CHECK-EMPTY:
// CHECK-NEXT: static ArrayRef<LibcallArgAttrs>
// CHECK-NEXT: getLibcallImplArgAttributes(RTLIB::RuntimeSymbol Impl) {
// CHECK-NEXT:   auto [Start, Size] =
// CHECK-NEXT:       LibcallArgAttrSeqs[LibcallImplAttrIDs[Impl].ArgAttrSeqID];
// CHECK-NEXT:   return ArrayRef(LibcallArgAttrTable).slice(Start, Size);
// CHECK-NEXT: }
// CHECK-EMPTY:
// CHECK-NEXT: #endif // GET_RUNTIME_LIBCALL_ATTRIBUTES
