// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR \
// RUN:   --implicit-check-not='@"?count@Config@@2HA"' \
// RUN:   --implicit-check-not='@"?version@Config@@2HB"'
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -std=c++17 -fms-extensions -fclangir -emit-cir -verify -DEMIT_EXPORTED %s -o - \
// RUN:   | FileCheck %s --check-prefix=EXPORTED \
// RUN:       --implicit-check-not='@"?skipped@?$Exported@H@@2HB"'

struct Point {
  int x;
  int y;
};

int get_x(Point *p) {
  return p->x;
}

class Config {
public:
  inline static double scale = 2.5;
  inline static int count = 42;
  static const int version = 3;
};

double get_scale() {
  return Config::scale;
}

int get_version() {
  return Config::version;
}

// CIR-DAG: !rec_Point = !cir.struct<"Point" {data !s32i, data !s32i}>
// CIR: cir.global linkonce_odr comdat dso_local @"?scale@Config@@2NA" = #cir.fp<2.500000e+00> : !cir.double align(8)

// CIR-LABEL: cir.func {{.*}}@"?get_x@@YAHPEAUPoint@@@Z"(%arg0: !cir.ptr<!rec_Point>
// CIR:         cir.get_member %{{.*}}[0] {name = "x"} : !cir.ptr<!rec_Point> -> !cir.ptr<!s32i>
// CIR:         cir.return %{{.*}} : !s32i

// CIR-LABEL: cir.func {{.*}}@"?get_scale@@YANXZ"() -> (!cir.double
// CIR:         %[[SCALE:.*]] = cir.get_global @"?scale@Config@@2NA" : !cir.ptr<!cir.double>
// CIR:         %[[VAL:.*]] = cir.load align(8) %[[SCALE]] : !cir.ptr<!cir.double>, !cir.double
// CIR:         cir.return %{{.*}} : !cir.double

// CIR-LABEL: cir.func {{.*}}@"?get_version@@YAHXZ"() -> (!s32i
// CIR:         %[[THREE:.*]] = cir.const #cir.int<3> : !s32i
// CIR:         cir.return %{{.*}} : !s32i

#ifdef EMIT_EXPORTED
template <typename T>
class Exported {
public:
  // expected-error@+1 {{ClangIR code gen Not Yet Implemented: getOrCreateCIRGlobal: MS static data member inline definition}}
  __declspec(dllexport) static const int n = 42;
  static const int skipped = 7;
};

static_assert(sizeof(Exported<int>) > 0);

// EXPORTED: cir.global constant weak_odr comdat dso_local @"?n@?$Exported@H@@2HB" = #cir.int<42> : !s32i align(4)
#endif
