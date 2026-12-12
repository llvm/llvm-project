// clang-format off
// REQUIRES: lld, x86

// Make sure we can read zero-initialized data beyond the raw PE section data.
// RUN: %clang_cl --target=x86_64-windows-msvc -Od -Z7 -c /Fo%t.obj -- %s
// RUN: lld-link -debug:full -nodefaultlib -entry:main %t.obj -out:%t.exe -pdb:%t.pdb
// RUN: llvm-readobj -S %t.exe | FileCheck --check-prefix=BSS %s
// RUN: %lldb -b -f %t.exe \
// RUN:   -o 'target variable GlobalVariable' \
// RUN:   -o 'memory read --size 1 --count 2 --format x &padding.last' \
// RUN:   2>&1 | FileCheck --implicit-check-not='not all bytes' %s

struct Padding {
  unsigned char first[4095];
  unsigned char last;
};

volatile Padding padding = {{1}, 0x5a};
static_assert(sizeof(padding) == 4096, "unexpected padding size");
int GlobalVariable = 0;

int main(int argc, char **argv) {
  return 0;
}

// BSS:       Name: .data
// BSS-NEXT:  VirtualSize: 0x1004
// BSS-NEXT:  VirtualAddress:
// BSS-NEXT:  RawDataSize: 0x1000

// CHECK: (int) GlobalVariable = 0
// CHECK: {{0x[0-9a-fA-F]+}}: 0x5a 0x00
