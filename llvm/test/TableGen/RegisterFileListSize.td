// RUN: llvm-tblgen -gen-subtarget -I %p/../../include %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MISMATCH
// RUN: llvm-tblgen -gen-subtarget -I %p/../../include %s -DVALID -o /dev/null 2>&1 | FileCheck %s --allow-empty --implicit-check-not=warning:
include "llvm/Target/Target.td"

def MyTarget : Target;

def R0 : Register<"R0">;
def R1 : Register<"R1">;

def RC0 : RegisterClass<"MyTarget", [i32], 32, (add R0)>;
def RC1 : RegisterClass<"MyTarget", [i32], 32, (add R1)>;

def TestModel : SchedMachineModel {
  let CompleteModel = 0;
}

let SchedModel = TestModel in {
#ifdef VALID
  def ValidEmpty : RegisterFile<32, [RC0, RC1]>;
#else
  // Two register classes, but only one cost.
  def BadCosts : RegisterFile<32, [RC0, RC1], [1]>;

  // Two register classes, but only one move-elimination entry.
  def BadMoveElim : RegisterFile<32, [RC0, RC1], [], [0]>;
#endif
}

def TestProcessor : ProcessorModel<"test", TestModel, []>;

// MISMATCH: warning: RegisterFile RegCosts and RegClasses lists have different sizes
// MISMATCH: warning: RegisterFile AllowMoveElimination and RegClasses lists have different sizes
