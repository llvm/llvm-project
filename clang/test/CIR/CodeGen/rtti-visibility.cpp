// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

namespace std {
class type_info {
public:
  virtual ~type_info();
};
} // namespace std

struct __attribute__((visibility("hidden"))) Hidden {
  virtual void f();
};
struct __attribute__((visibility("protected"))) Protected {
  virtual void f();
};
struct Default {
  virtual void f();
};

const void *hidden = &typeid(Hidden);
const void *prot = &typeid(Protected);
const void *def = &typeid(Default);

void Hidden::f() {}
// CIR-DAG: cir.global hidden constant external dso_local @_ZTV6Hidden =
// CIR-DAG: cir.global hidden constant external dso_local @_ZTS6Hidden =
// CIR-DAG: cir.global hidden constant external dso_local @_ZTI6Hidden =

// LLVM-DAG: @_ZTV6Hidden = hidden constant { [3 x ptr] }
// LLVM-DAG: @_ZTS6Hidden = hidden constant [8 x i8]
// LLVM-DAG: @_ZTI6Hidden = hidden constant { ptr, ptr }
void Protected::f() {}
// CIR-DAG: cir.global protected constant external dso_local @_ZTV9Protected =
// CIR-DAG: cir.global protected constant external dso_local @_ZTS9Protected =
// CIR-DAG: cir.global protected constant external dso_local @_ZTI9Protected =

// LLVM-DAG: @_ZTV9Protected = protected constant { [3 x ptr] }
// LLVM-DAG: @_ZTS9Protected = protected constant [11 x i8]
// LLVM-DAG: @_ZTI9Protected = protected constant { ptr, ptr }
void Default::f() {}
// CIR-DAG: cir.global constant external @_ZTV7Default =
// CIR-DAG: cir.global constant external @_ZTS7Default =
// CIR-DAG: cir.global constant external @_ZTI7Default =

// LLVM-DAG: @_ZTV7Default = constant { [3 x ptr] }
// LLVM-DAG: @_ZTS7Default = constant [9 x i8]
// LLVM-DAG: @_ZTI7Default = constant { ptr, ptr }


// The type_info class that the descriptor of a class refers to is defined here,
// after the descriptor made a declaration of its vtable with a different type.
struct Derived : Default {
  void f() override;
};
void Derived::f() {}
namespace __cxxabiv1 {
class __si_class_type_info {
public:
  virtual ~__si_class_type_info();
};
__si_class_type_info::~__si_class_type_info() {}
} // namespace __cxxabiv1
// CIR-DAG: cir.global constant external @_ZTVN10__cxxabiv120__si_class_type_infoE = #cir.vtable<
// CIR-DAG: cir.global constant external @_ZTI7Derived = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv120__si_class_type_infoE, 16, inbounds true>

// LLVM-DAG: @_ZTVN10__cxxabiv120__si_class_type_infoE = constant { [4 x ptr] }
// LLVM-DAG: @_ZTI7Derived = constant { ptr, ptr, ptr } { ptr getelementptr {{.*}}(i8, ptr @_ZTVN10__cxxabiv120__si_class_type_infoE, i64 16), ptr @_ZTS7Derived, ptr @_ZTI7Default }, align 8

// The same for the type_info of a class that is the one the runtime's own is
// of, whose vtable is defined here rather than declared as an array of
// pointers: the type_info refers to its address point with a byte offset, which
// is valid for any type the global has.
namespace __cxxabiv1 {
class __class_type_info {
public:
  virtual ~__class_type_info();
};
__class_type_info::~__class_type_info() {}
} // namespace __cxxabiv1
// CIR-DAG: cir.global constant external @_ZTVN10__cxxabiv117__class_type_infoE = #cir.vtable<
// CIR-DAG: cir.global constant external @_ZTIN10__cxxabiv117__class_type_infoE = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 16, inbounds true>

// LLVM-DAG: @_ZTVN10__cxxabiv117__class_type_infoE = constant { [4 x ptr] }
// LLVM-DAG: @_ZTIN10__cxxabiv117__class_type_infoE = constant { ptr, ptr } { ptr getelementptr {{.*}}(i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr @_ZTSN10__cxxabiv117__class_type_infoE }, align 8
