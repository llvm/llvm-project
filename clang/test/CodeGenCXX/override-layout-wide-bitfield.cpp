// RUN: %clang_cc1 -std=c++17 -w -triple=x86_64-unknown-linux-gnu -fdump-record-layouts-simple -foverride-record-layout=%S/Inputs/override-layout-wide-bitfield.layout %s | FileCheck %s

struct BF {
  int a : 26;
  int : 38;
  unsigned long long d : 47;
};
BF bf;

// CHECK: Type: struct BF
// CHECK:   FieldOffsets: [0, 26, 64]