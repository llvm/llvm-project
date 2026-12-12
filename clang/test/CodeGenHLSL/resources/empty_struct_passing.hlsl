// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -finclude-default-header -emit-llvm \
// RUN:   -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK

struct EmptyStruct {
};

struct MyStruct {
  EmptyStruct ES;
  float EA[0];
  EmptyStruct ESA[5];
};

struct WrappaStruct {
  MyStruct s[2];
};

struct DerivStruct : MyStruct {
};

MyStruct gs;
WrappaStruct gw;
DerivStruct gd;

cbuffer CB {
  MyStruct cbs;
  WrappaStruct cbw;
  DerivStruct cbd;
}

// Struct types (default address space)
// CHECK-DAG: %struct.MyStruct = type <{ i8, [0 x float], [5 x %struct.EmptyStruct] }>
// CHECK-DAG: %struct.EmptyStruct = type { i8 }
// CHECK-DAG: %struct.WrappaStruct = type { [2 x %struct.MyStruct] }
// CHECK-DAG: %struct.DerivStruct = type { %struct.MyStruct }

// None of these operations should involve constant buffer address space

// CHECK-NOT: addrspace(2)

void useMyStruct(MyStruct s) {}

void useWrappaStruct(WrappaStruct w) {}

void useDerivStruct(DerivStruct d) {}

void test() {
  MyStruct s1 = gs;
  MyStruct s2 = cbs;

  MyStruct s;
  s = gs;
  s = cbs;

  useMyStruct(gs); 
  useMyStruct(cbs); 

  WrappaStruct w1 = gw;
  WrappaStruct w2 = cbw;

  WrappaStruct w;
  w = gw;
  w = cbw;

  useWrappaStruct(gw);
  useWrappaStruct(cbw);

  DerivStruct d1 = gd;
  DerivStruct d2 = cbd;

  DerivStruct d;
  d = gd;
  d = cbd;

  useDerivStruct(gd);
  useDerivStruct(cbd);

  s = gw.s[0];
  s = cbw.s[1];
  s = gd;
  s = cbd;

  s = gw.s[0];
  s = cbw.s[1];
  s = gd;
  s = cbd;

  useMyStruct(gw.s[0]);
  useMyStruct(cbw.s[1]);
  useMyStruct(gd);
  useMyStruct(cbd);
}
