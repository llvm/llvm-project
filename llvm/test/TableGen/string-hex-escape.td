// RUN: llvm-tblgen %s | FileCheck %s
// RUN: not llvm-tblgen -DBAD_FIRST %s 2>&1 | FileCheck --check-prefix=BAD-FIRST %s
// RUN: not llvm-tblgen -DBAD_SECOND %s 2>&1 | FileCheck --check-prefix=BAD-SECOND %s
// RUN: not llvm-tblgen -DONE_DIGIT %s 2>&1 | FileCheck --check-prefix=ONE-DIGIT %s
// RUN: not llvm-tblgen -DNO_DIGITS %s 2>&1 | FileCheck --check-prefix=NO-DIGITS %s
// RUN: not llvm-tblgen %S/Inputs/string-hex-escape-eof.td 2>&1 | FileCheck --check-prefix=EOF %s

class Str<string s> {
  string S = s;
  int Size = !size(s);
}

// CHECK: def Lower
// CHECK-NEXT: string S = "{{.}}mcount";
// CHECK-NEXT: int Size = 7;
def Lower : Str<"\x01mcount">;

// CHECK: def Mixed
// CHECK-NEXT: string S = "A:z";
// CHECK-NEXT: int Size = 3;
def Mixed : Str<"\x41\x3a\x7A">;

#ifdef BAD_FIRST
// BAD-FIRST: [[@LINE+1]]:22: error: \x escape requires two hex digits
def BadFirst : Str<"\xg1">;
#endif

#ifdef BAD_SECOND
// BAD-SECOND: [[@LINE+1]]:23: error: \x escape requires two hex digits
def BadSecond : Str<"\x1g">;
#endif

#ifdef ONE_DIGIT
// ONE-DIGIT: [[@LINE+1]]:22: error: \x escape requires two hex digits
def OneDigit : Str<"\x1">;
#endif

#ifdef NO_DIGITS
// NO-DIGITS: [[@LINE+1]]:22: error: \x escape requires two hex digits
def NoDigits : Str<"\x">;
#endif

// The escape at the end of the buffer must not read past it.
// EOF: string-hex-escape-eof.td:1:22: error: \x escape requires two hex digits
