// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple arm64-apple-macosx14.0.0 -std=c++17 -O2 -disable-llvm-passes -emit-llvm -o - %t/sink.cpp | FileCheck %s

// Functions declared in decl-only.h aren't marked, those only declared in
// sink.cpp are. Only the first declaration is checked, so functions that
// late-decl.h redeclares after their definitions are still marked (a known,
// accepted gap).

// CHECK-DAG: define linkonce_odr {{.*}} @_Z15crossTUTemplateIiET_S0_({{.*}}) #[[OFF:[0-9]+]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z13crossTUInlinei({{.*}}) #[[OFFINL:[0-9]+]]
// CHECK-DAG: define linkonce_odr {{.*}} @_ZN7HdrType6methodEv({{.*}}) #[[OFFINL]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z13localTemplateIiET_S0_({{.*}}) #[[ON:[0-9]+]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z11localInlinei({{.*}}) #[[ONINL:[0-9]+]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z12lateTemplateIiET_S0_({{.*}}) #[[ON]]
// CHECK-DAG: define linkonce_odr {{.*}} @_Z10lateInlinei({{.*}}) #[[ONINL]]
// CHECK-DAG: attributes #[[OFF]] = { mustprogress nounwind {{.*}}}
// CHECK-DAG: attributes #[[OFFINL]] = { inlinehint mustprogress nounwind {{.*}}}
// CHECK-DAG: attributes #[[ON]] = { likely_module_local mustprogress nounwind {{.*}}}
// CHECK-DAG: attributes #[[ONINL]] = { inlinehint likely_module_local mustprogress nounwind {{.*}}}

//--- decl-only.h
// Declared only; the definitions live in sink.cpp.
template <typename T> T crossTUTemplate(T x);
inline int crossTUInline(int x);
struct HdrType {
  int method();
};
int sink(int);

//--- late-decl.h
template <typename T> T lateTemplate(T x);
inline int lateInline(int x);

//--- sink.cpp
#include "decl-only.h"
template <typename T> T crossTUTemplate(T x) { return x; }
inline int crossTUInline(int x) { return x + 1; }
inline int HdrType::method() { return 2; }
template <typename T> T localTemplate(T x) { return x + 3; }
inline int localInline(int x) { return x + 4; }
template <typename T> T lateTemplate(T x) { return x + 5; }
inline int lateInline(int x) { return x + 6; }
#include "late-decl.h"
int sink(int v) {
  return crossTUTemplate(v) + crossTUInline(v) + HdrType().method() +
         localTemplate(v) + localInline(v) + lateTemplate(v) + lateInline(v);
}
