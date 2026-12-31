// RUN: llvm-tblgen -gen-register-info -I %p/../../include %s | FileCheck %s

include "llvm/Target/Target.td"

def Test : Target;

foreach I = 0-5 in
  def V#I : Register<"v"#I>;

// M0 creates the set first. Use the shortest preserved name for the shared
// set, even though M0 is shorter.
def M0 : RegisterClass<"Test", [i32], 32, (add V0)>;
let PreservePressureSet = true in {
  def MaskZero : RegisterClass<"Test", [i32], 32, (add V0)>;
  def VM0 : RegisterClass<"Test", [i32], 32, (add V0)>;
  def VM0Alias : RegisterClass<"Test", [i32], 32, (add V0)>;
}

def sub0 : SubRegIndex<32>;
def sub1 : SubRegIndex<32, 32>;
def sub2 : SubRegIndex<32, 64>;
def sub3 : SubRegIndex<32, 96>;

// The synthesized subclass for V0_V1 must not inherit PreservePressureSet.
def Pairs : RegisterTuples<[sub0, sub1], [(add V0, V2, V4), (add V1, V3, V5)]>;
def Pair : RegisterClass<"Test", [i64], 64, (add Pairs)> {
  let PreservePressureSet = true;
}

// Without preservation, pruning merges the sets of sizes 1, 2, 3, 4 and 6.
// PreservedQ must keep its name when it absorbs QS and survive the second
// pruning pass even though Pair has only two more units.
def Triple : RegisterTuples<[sub0, sub1, sub2], [(add V0), (add V1), (add V2)]>;
def Quad : RegisterTuples<[sub0, sub1, sub2, sub3],
                          [(add V0), (add V1), (add V2), (add V3)]>;
def QS : RegisterClass<"Test", [v3i32], 32, (add Triple)>;
def PreservedQ : RegisterClass<"Test", [v4i32], 32, (add Quad)> {
  let PreservePressureSet = true;
}

// CHECK: Pair_with_sub0_in_{{.*}}RegClassID =
// CHECK-LABEL: PressureLimitTable[] = {
// CHECK-NEXT:    1, // 0: VM0
// CHECK-NEXT:    4, // 1: PreservedQ
// CHECK-NEXT:    6, // 2: Pair
// CHECK-NEXT:  };
