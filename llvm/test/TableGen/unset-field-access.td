// RUN: llvm-tblgen %s | FileCheck %s

// Accessing a field of a record value that resolves to `?` results in `?`.

class Y {
  string str = ?;
}
def Y1 : Y {
  let str = "y1";
}

class FromArg<Y y> {
  string yStr = y.str;
  bit yStrIsSet = !initialized(y.str);
}

defvar V = FromArg<?>.yStr;

// CHECK-LABEL: def FromSetArg {
// CHECK:   string yStr = "y1";
// CHECK:   bit yStrIsSet = 1;
// CHECK-LABEL: def FromUnsetArg {
// CHECK:   string yStr = ?;
// CHECK:   bit yStrIsSet = 0;
// CHECK-LABEL: def FromUnsetArgDefvar {
// CHECK:   string yStr = ?;
def FromUnsetArg : FromArg<?>;
def FromSetArg : FromArg<Y1>;
def FromUnsetArgDefvar {
  string yStr = V;
}
