// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir %s -o - | FileCheck --check-prefixes=CIR,CIR-AUTO-IMPORT %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir -fno-auto-import %s -o - | FileCheck --check-prefixes=CIR,CIR-NO-AUTO-IMPORT %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-cir %s -o - | FileCheck --check-prefixes=CIR,CIR-AUTO-IMPORT %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-cir -fno-auto-import %s -o - | FileCheck --check-prefixes=CIR,CIR-NO-AUTO-IMPORT %s

// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=LLVM,AUTO-IMPORT %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm %s -o - | FileCheck --check-prefixes=LLVM,AUTO-IMPORT %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=LLVM,NO-AUTO-IMPORT %s
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=LLVM,NO-AUTO-IMPORT %s

// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=LLVM,AUTO-IMPORT %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm %s -o - | FileCheck --check-prefixes=LLVM,AUTO-IMPORT %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -fclangir -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=LLVM,NO-AUTO-IMPORT %s
// RUN: %clang_cc1 -triple aarch64-w64-windows-gnu -emit-llvm -fno-auto-import %s -o - | FileCheck --check-prefixes=LLVM,NO-AUTO-IMPORT %s

struct A {
  int x = 1;
  virtual void f() {}
};

struct B : virtual A {
  int y = 2;
  void f() override {}
};

B global_b;

// CIR-DAG: cir.global external dso_local @global_b = #cir.zero
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTI1A =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTI1B =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTS1A =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTS1B =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local unnamed_addr @_ZTT1B =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTV1A =
// CIR-DAG: cir.global constant linkonce_odr comdat dso_local @_ZTV1B =
// CIR-AUTO-IMPORT-DAG: cir.global "private" external @_ZTVN10__cxxabiv117__class_type_infoE :
// CIR-AUTO-IMPORT-DAG: cir.global "private" external @_ZTVN10__cxxabiv121__vmi_class_type_infoE :
// CIR-NO-AUTO-IMPORT-DAG: cir.global "private" external dso_local @_ZTVN10__cxxabiv117__class_type_infoE :
// CIR-NO-AUTO-IMPORT-DAG: cir.global "private" external dso_local @_ZTVN10__cxxabiv121__vmi_class_type_infoE :

// LLVM-DAG: @global_b = dso_local global %struct.B zeroinitializer
// LLVM-DAG: @_ZTI1A = linkonce_odr dso_local constant
// LLVM-DAG: @_ZTI1B = linkonce_odr dso_local constant
// LLVM-DAG: @_ZTS1A = linkonce_odr dso_local constant
// LLVM-DAG: @_ZTS1B = linkonce_odr dso_local constant
// LLVM-DAG: @_ZTT1B = linkonce_odr dso_local unnamed_addr constant
// LLVM-DAG: @_ZTV1A = linkonce_odr dso_local constant
// LLVM-DAG: @_ZTV1B = linkonce_odr dso_local constant
// AUTO-IMPORT-DAG: @_ZTVN10__cxxabiv117__class_type_infoE = external global
// AUTO-IMPORT-DAG: @_ZTVN10__cxxabiv121__vmi_class_type_infoE = external global
// NO-AUTO-IMPORT-DAG: @_ZTVN10__cxxabiv117__class_type_infoE = external dso_local global
// NO-AUTO-IMPORT-DAG: @_ZTVN10__cxxabiv121__vmi_class_type_infoE = external dso_local global
