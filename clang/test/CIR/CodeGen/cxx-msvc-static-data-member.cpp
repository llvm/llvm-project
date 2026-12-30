// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR \
// RUN:   --implicit-check-not='@"?unused@S@@2HB"' \
// RUN:   --implicit-check-not='@"?def_notref@R@@2HB"'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM \
// RUN:   --implicit-check-not='@"?unused@S@@2HB"' \
// RUN:   --implicit-check-not='@"?def_notref@R@@2HB"'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -emit-llvm %s -o %t.ogcg.ll
// RUN: FileCheck --input-file=%t.ogcg.ll %s --check-prefix=LLVM \
// RUN:   --implicit-check-not='@"?unused@S@@2HB"' \
// RUN:   --implicit-check-not='@"?def_notref@R@@2HB"'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fms-extensions -fclangir -emit-cir -verify -DDLLIMPORT %s -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fms-extensions -fclangir -emit-cir -verify -DDLLEXPORT_AFTER_USE %s -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fms-extensions -fclangir -emit-cir -verify -DDLLEXPORT_CLASS_AFTER_USE %s -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-cir -verify -DDYNAMIC_ONDEMAND %s -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-cir -verify -DDYNAMIC_EAGER %s -o /dev/null
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-cir -verify -DDYNAMIC_INLINE_VARIABLE %s -o /dev/null

#if defined(DLLIMPORT)

struct Imported {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: DLL storage class on MS static data member inline definition}}
  __declspec(dllimport) static const int n = 42;
};

const int *get_imported() { return &Imported::n; }

#elif defined(DLLEXPORT_AFTER_USE)

template <class T>
struct ExportAfterUse {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: DLL storage class on MS static data member inline definition}}
  inline static const int n = 42;
};

const int *get_exported_after_use() { return &ExportAfterUse<int>::n; }
template __declspec(dllexport) const int ExportAfterUse<int>::n;

#elif defined(DLLEXPORT_CLASS_AFTER_USE)

template <class T>
struct ExportedClass {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: DLL storage class on MS static data member inline definition}}
  static const int n = 1;
  ExportedClass &operator=(const ExportedClass &) = delete;
};

const int *get_exported_class_n() { return &ExportedClass<int>::n; }
template struct __declspec(dllexport) ExportedClass<int>;

#elif defined(DYNAMIC_ONDEMAND)

extern int seed;

template <typename T>
struct DynTmpl {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: emitCXXGlobalVarDeclInitFunc: MS ABI initialization of a weak or linkonce global}}
  inline static T n = seed;
};

int *get_dyn() { return &DynTmpl<int>::n; }

#elif defined(DYNAMIC_EAGER)

extern int init() noexcept;

struct DynEager {
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: emitCXXGlobalVarDeclInitFunc: MS ABI initialization of a weak or linkonce global}}
  inline static int n = init();
};

#elif defined(DYNAMIC_INLINE_VARIABLE)

extern int init() noexcept;

// expected-error@+1 {{ClangIR code gen Not Yet Implemented: emitCXXGlobalVarDeclInitFunc: MS ABI initialization of a weak or linkonce global}}
inline int dyn_inline = init();

#else

struct S {
  static const int x = 42;
  static const bool flag = true;
  enum Kind : unsigned char { A = 7 };
  static const Kind k = A;
  [[gnu::used, clang::annotate("tag")]] inline static const int eager = 100;
  static const int unused = 99;
};

const int *get_x_addr() { return &S::x; }
const bool *get_flag_addr() { return &S::flag; }
const S::Kind *get_k_addr() { return &S::k; }

const int *global_ptr = &S::x;

void take_ref(const int &) noexcept;
void call_ref() { take_ref(S::x); }

template <typename T>
struct Tmpl {
  static const T val = 13;
};

const int *get_tmpl_addr() { return &Tmpl<int>::val; }

struct R {
  static const int def_ref = 5;
  static const int def_notref = 5;
};

const int *get_def_ref() { return &R::def_ref; }

const int R::def_ref;
const int R::def_notref;

struct M {
  inline static int m = 5;
  static constexpr int c = 3;
};

int *get_m_addr() { return &M::m; }
const int *get_c_addr() { return &M::c; }

namespace {
struct Internal {
  static const int x = 1;
};
}

const int *internal_ptr = &Internal::x;

struct Self {
  inline static const long long self = (long long)&Self::self;
};

const long long *get_self_addr() { return &Self::self; }

// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?eager@S@@2HB" = #cir.int<100> : !s32i [#cir.annotation<"tag">] align(4)
// CIR-DAG: cir.global "private" appending  @llvm.used = #cir.const_array<[#cir.global_view<@"?eager@S@@2HB"> : !cir.ptr<!void>]> : !cir.array<!cir.ptr<!void> x 1> section("llvm.metadata")
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?x@S@@2HB" = #cir.int<42> : !s32i align(4)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?flag@S@@2_NB" = #true align(1)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?k@S@@2W4Kind@1@B" = #cir.int<7> : !u8i align(1)
// CIR-DAG: cir.global external dso_local @"?global_ptr@@3PEBHEB" = #cir.global_view<@"?x@S@@2HB"> : !cir.ptr<!s32i> align(8)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?val@?$Tmpl@H@@2HB" = #cir.int<13> : !s32i align(4)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?def_ref@R@@2HB" = #cir.int<5> : !s32i align(4)
// CIR-DAG: cir.global linkonce_odr comdat dso_local @"?m@M@@2HA" = #cir.int<5> : !s32i align(4)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?c@M@@2HB" = #cir.int<3> : !s32i align(4)
// CIR-DAG: cir.global "private" constant internal dso_local @"?x@Internal@?A0x{{.*}}@@2HB" = #cir.int<1> : !s32i align(4)
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @"?self@Self@@2_JB" = #cir.global_view<@"?self@Self@@2_JB"> : !s64i align(8)

// CIR-LABEL: cir.func {{.*}}@"?get_x_addr@@YAPEBHXZ"() -> (!cir.ptr<!s32i>
// CIR:         %{{.*}} = cir.get_global @"?x@S@@2HB" : !cir.ptr<!s32i>
// CIR:         cir.return %{{.*}} : !cir.ptr<!s32i>

// CIR-LABEL: cir.func {{.*}}@"?get_flag_addr@@YAPEB_NXZ"() -> (!cir.ptr<!cir.bool>
// CIR:         %{{.*}} = cir.get_global @"?flag@S@@2_NB" : !cir.ptr<!cir.bool>
// CIR:         cir.return %{{.*}} : !cir.ptr<!cir.bool>

// CIR-LABEL: cir.func {{.*}}@"?get_k_addr@@YAPEBW4Kind@S@@XZ"() -> (!cir.ptr<!u8i>
// CIR:         %{{.*}} = cir.get_global @"?k@S@@2W4Kind@1@B" : !cir.ptr<!u8i>
// CIR:         cir.return %{{.*}} : !cir.ptr<!u8i>

// CIR-LABEL: cir.func {{.*}}@"?call_ref@@YAXXZ"()
// CIR:         %[[X:.*]] = cir.get_global @"?x@S@@2HB" : !cir.ptr<!s32i>
// CIR:         cir.call @"?take_ref@@YAXAEBH@Z"(%[[X]])

// CIR-LABEL: cir.func {{.*}}@"?get_tmpl_addr@@YAPEBHXZ"() -> (!cir.ptr<!s32i>
// CIR:         %{{.*}} = cir.get_global @"?val@?$Tmpl@H@@2HB" : !cir.ptr<!s32i>
// CIR:         cir.return %{{.*}} : !cir.ptr<!s32i>

// LLVM-DAG: $"?eager@S@@2HB" = comdat any
// LLVM-DAG: $"?x@S@@2HB" = comdat any
// LLVM-DAG: $"?flag@S@@2_NB" = comdat any
// LLVM-DAG: $"?k@S@@2W4Kind@1@B" = comdat any
// LLVM-DAG: $"?val@?$Tmpl@H@@2HB" = comdat any
// LLVM-DAG: $"?def_ref@R@@2HB" = comdat any
// LLVM-DAG: $"?m@M@@2HA" = comdat any
// LLVM-DAG: $"?c@M@@2HB" = comdat any
// LLVM-DAG: $"?self@Self@@2_JB" = comdat any

// LLVM-DAG: @"?eager@S@@2HB" = linkonce_odr dso_local constant i32 100, comdat, align 4
// LLVM-DAG: @"?x@S@@2HB" = linkonce_odr dso_local constant i32 42, comdat, align 4
// LLVM-DAG: @"?flag@S@@2_NB" = linkonce_odr dso_local constant i8 1, comdat, align 1
// LLVM-DAG: @"?k@S@@2W4Kind@1@B" = linkonce_odr dso_local constant i8 7, comdat, align 1
// LLVM-DAG: @"?global_ptr@@3PEBHEB" = dso_local global ptr @"?x@S@@2HB", align 8
// LLVM-DAG: @"?val@?$Tmpl@H@@2HB" = linkonce_odr dso_local constant i32 13, comdat, align 4
// LLVM-DAG: @"?def_ref@R@@2HB" = linkonce_odr dso_local constant i32 5, comdat, align 4
// LLVM-DAG: @"?m@M@@2HA" = linkonce_odr dso_local global i32 5, comdat, align 4
// LLVM-DAG: @"?c@M@@2HB" = linkonce_odr dso_local constant i32 3, comdat, align 4
// LLVM-DAG: @"?x@Internal@?A0x{{.*}}@@2HB" = internal constant i32 1, align 4
// LLVM-DAG: @"?self@Self@@2_JB" = linkonce_odr dso_local constant i64 ptrtoint (ptr @"?self@Self@@2_JB" to i64), comdat, align 8
// LLVM-DAG: @llvm.used = appending global [{{[0-9]+}} x ptr] [ptr @"?eager@S@@2HB"

// LLVM-LABEL: define dso_local noundef ptr @"?get_x_addr@@YAPEBHXZ"()
// LLVM:         ret ptr @"?x@S@@2HB"

// LLVM-LABEL: define dso_local noundef ptr @"?get_flag_addr@@YAPEB_NXZ"()
// LLVM:         ret ptr @"?flag@S@@2_NB"

// LLVM-LABEL: define dso_local noundef ptr @"?get_k_addr@@YAPEBW4Kind@S@@XZ"()
// LLVM:         ret ptr @"?k@S@@2W4Kind@1@B"

// LLVM-LABEL: define dso_local void @"?call_ref@@YAXXZ"()
// LLVM:         call void @"?take_ref@@YAXAEBH@Z"(ptr noundef nonnull align 4 dereferenceable(4) @"?x@S@@2HB")

// LLVM-LABEL: define dso_local noundef ptr @"?get_tmpl_addr@@YAPEBHXZ"()
// LLVM:         ret ptr @"?val@?$Tmpl@H@@2HB"

#endif
