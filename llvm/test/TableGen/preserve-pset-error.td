// RUN: not llvm-tblgen -gen-register-info -I %p/../../include %s 2>&1 \
// RUN:   | FileCheck %s

include "llvm/Target/Target.td"

def Test : Target;
def R : Register<"r">;

// CHECK: [[@LINE+1]]:5: error: PreservePressureSet requires GeneratePressureSet
def RC : RegisterClass<"Test", [i32], 32, (add R)> {
  let GeneratePressureSet = false;
  let PreservePressureSet = true;
}
