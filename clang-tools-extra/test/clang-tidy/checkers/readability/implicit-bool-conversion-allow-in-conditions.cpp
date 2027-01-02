// No suffix: *both* options are set.
//
// RUN: %check_clang_tidy %s readability-implicit-bool-conversion %t \
// RUN: -config='{CheckOptions: \
// RUN:  {readability-implicit-bool-conversion.AllowIntegerConditions: true, \
// RUN:   readability-implicit-bool-conversion.AllowPointerConditions: true}}'
//
// Suffixes INT and PTR: exactly *one* of the two options is set.
//
// RUN: %check_clang_tidy -check-suffixes=,INT %s readability-implicit-bool-conversion %t \
// RUN: -config='{CheckOptions: \
// RUN:  {readability-implicit-bool-conversion.AllowIntegerConditions: true}}'
// RUN: %check_clang_tidy -check-suffixes=,PTR %s readability-implicit-bool-conversion %t \
// RUN: -config='{CheckOptions: \
// RUN:  {readability-implicit-bool-conversion.AllowPointerConditions: true}}'
//
// To have some coverage of the claim that 'AllowLogicalOp.Conv.' has an effect
// in C only (there's an assert in the application code under test):
//
// RUN: %check_clang_tidy %s readability-implicit-bool-conversion %t \
// RUN: -config='{CheckOptions: \
// RUN:  {readability-implicit-bool-conversion.AllowLogicalOperatorConversion: true, \
// RUN:   readability-implicit-bool-conversion.AllowIntegerConditions: true, \
// RUN:   readability-implicit-bool-conversion.AllowPointerConditions: true}}'

#include <string>

template<typename T>
void functionTaking(T);

int functionReturningInt();
int* functionReturningPointer();
void* functionReturningPointerWithStringArg(const std::string&);

struct Struct {
  int member;
  unsigned bitfield : 1;
  bool boolfield : 1;
};


void regularImplicitConversionIntegerToBoolIsNotIgnored() {
  int integer = 0;
  functionTaking<bool>(integer);
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: implicit conversion 'int' -> 'bool' [readability-implicit-bool-conversion]
  // CHECK-FIXES: functionTaking<bool>(integer != 0);
}

namespace WithTheRespectiveOption {
void implicitConversionIntOrPtrToBoolInConditionalsIsAllowed() {
  Struct s = {};

  if (s.member) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:7: warning: implicit conversion 'int' -> 'bool'
  if (!s.member) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:8: warning: implicit conversion 'int' -> 'bool'
  if (s.bitfield) {}
  if (!s.bitfield) {}
  if (s.boolfield == true) {}
  if (s.boolfield != true) {}

  if (functionReturningInt()) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:7: warning: implicit conversion 'int' -> 'bool'
  if (!functionReturningInt()) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:8: warning: implicit conversion 'int' -> 'bool'
  if (functionReturningInt() && functionReturningPointer()) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:7: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:33: warning: implicit conversion 'int *' -> 'bool'
  if (!functionReturningInt() && !functionReturningPointer()) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:8: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:35: warning: implicit conversion 'int *' -> 'bool'

  for (; functionReturningInt(); ) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:10: warning: implicit conversion 'int' -> 'bool'
  for (; functionReturningPointer(); ) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:10: warning: implicit conversion 'int *' -> 'bool'
  for (; functionReturningInt() && !functionReturningPointer() || (!functionReturningInt() && functionReturningPointer()); ) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:10: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:37: warning: implicit conversion 'int *' -> 'bool'
  // CHECK-MESSAGES-PTR: :[[@LINE-3]]:69: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-4]]:95: warning: implicit conversion 'int *' -> 'bool'

  while (functionReturningInt()) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:10: warning: implicit conversion 'int' -> 'bool'
  while (functionReturningPointer()) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:10: warning: implicit conversion 'int *' -> 'bool'
  while (functionReturningInt() && !functionReturningPointer() || (!functionReturningInt() && functionReturningPointer())) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:10: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:37: warning: implicit conversion 'int *' -> 'bool'
  // CHECK-MESSAGES-PTR: :[[@LINE-3]]:69: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-4]]:95: warning: implicit conversion 'int *' -> 'bool'

  do {} while (functionReturningInt());
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:16: warning: implicit conversion 'int' -> 'bool'
  do {} while (functionReturningPointer());
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:16: warning: implicit conversion 'int *' -> 'bool'
  do {} while (functionReturningInt() && !functionReturningPointer() || (!functionReturningInt() && functionReturningPointer()));
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:16: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:43: warning: implicit conversion 'int *' -> 'bool'
  // CHECK-MESSAGES-PTR: :[[@LINE-3]]:75: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-4]]:101: warning: implicit conversion 'int *' -> 'bool'

  int value1 = functionReturningInt() ? 1 : 2;
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:16: warning: implicit conversion 'int' -> 'bool'
  int value2 = !functionReturningInt() ? 1 : 2;
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:17: warning: implicit conversion 'int' -> 'bool'
  int value3 = (functionReturningInt() && functionReturningPointer() || !functionReturningInt()) ? 1 : 2;
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:17: warning: implicit conversion 'int' -> 'bool'
  // CHECK-MESSAGES-INT: :[[@LINE-2]]:43: warning: implicit conversion 'int *' -> 'bool'
  // CHECK-MESSAGES-PTR: :[[@LINE-3]]:74: warning: implicit conversion 'int' -> 'bool'
  int value4 = functionReturningInt() ?: value3;
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:16: warning: implicit conversion 'int' -> 'bool'
  int *p1 = functionReturningPointer() ?: &value3;
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:13: warning: implicit conversion 'int *' -> 'bool'
}
} // namespace WithTheRespectiveOption

void implicitConversionIntOrPtrToBoolInOtherPartsOfConditionalsIsNotIgnored() {
  // The structure here is that the undesired conversions happen within language
  // entities that are considered "allowed", but in syntactic parts *other than*
  // conditions. Expectation: clang-tidy always diagnoses these cases.

  Struct s = {};
  bool b = false;

  // FIXME: these should be warned regardless of the 'Allow*Conditions' options.

  {
    int i = 0;

    // GNU ternary: only the last CHECK line is interesting for the purpose of
    // this test case. Sema applies C-style promotion unless both operands are
    // lvalues of the same type.
    static_cast<void>(b ?: !i);
    // CHECK-MESSAGES: :[[@LINE-1]]:23: warning: implicit conversion 'bool' -> 'int'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:23: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES: :[[@LINE-3]]:28: warning: implicit conversion 'bool' -> 'int'
    // CHECK-MESSAGES-PTR: :[[@LINE-4]]:29: warning: implicit conversion 'int' -> 'bool'

    static_cast<void>(b ? !i : false);
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:28: warning: implicit conversion 'int' -> 'bool'

    static_cast<void>(b ? true : !i);
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:35: warning: implicit conversion 'int' -> 'bool'

    if (b) i && s.member;
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:12: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:17: warning: implicit conversion 'int' -> 'bool'

    if (b) {} else i && s.member;
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:20: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:25: warning: implicit conversion 'int' -> 'bool'

    for (i || s.member ;;) {}
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:10: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:15: warning: implicit conversion 'int' -> 'bool'

    for (;; i || s.member) {}
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:13: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:18: warning: implicit conversion 'int' -> 'bool'

    while (true) i && s.member;
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:18: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:23: warning: implicit conversion 'int' -> 'bool'

    do i || s.member; while (true);
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:8: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:13: warning: implicit conversion 'int' -> 'bool'
  }

  {
    Struct *ps1 = &s, *ps2 = nullptr;

    // GNU ternary: only the last CHECK line is interesting (see 'int' branch above).
    static_cast<void>(b ?: !ps1);
    // CHECK-MESSAGES: :[[@LINE-1]]:23: warning: implicit conversion 'bool' -> 'int'
    // CHECK-MESSAGES-PTR: :[[@LINE-2]]:23: warning: implicit conversion 'int' -> 'bool'
    // CHECK-MESSAGES: :[[@LINE-3]]:28: warning: implicit conversion 'bool' -> 'int'
    // CHECK-MESSAGES-INT: :[[@LINE-4]]:29: warning: implicit conversion 'Struct *' -> 'bool'

    static_cast<void>(b ? !ps1 : false);
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:28: warning: implicit conversion 'Struct *' -> 'bool'

    static_cast<void>(b ? true : !ps2);
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:35: warning: implicit conversion 'Struct *' -> 'bool'

    if (b) ps1 && ps2;
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:12: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:19: warning: implicit conversion 'Struct *' -> 'bool'

    if (b) {} else ps1 && ps2;
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:20: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:27: warning: implicit conversion 'Struct *' -> 'bool'

    for (ps1 || ps2 ;;) {}
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:10: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:17: warning: implicit conversion 'Struct *' -> 'bool'

    for (;; ps1 || ps2) {}
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:13: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:20: warning: implicit conversion 'Struct *' -> 'bool'

    while (true) ps1 && ps2;
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:18: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:25: warning: implicit conversion 'Struct *' -> 'bool'

    do ps1 || ps2; while (true);
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:8: warning: implicit conversion 'Struct *' -> 'bool'
    // CHECK-MESSAGES-INT: :[[@LINE-2]]:15: warning: implicit conversion 'Struct *' -> 'bool'
  }
}

void implicitConversionIntOrPtrToBoolInConditionalsFurtherOutsideIsNotIgnored() {
  // The structure here is 'if statement' --condition--> 'ternary expr'
  // --2nd-operand--> undesired implicit conversion.
  //
  // Thus, on one hand it is an 'OtherParts' kind of test, but going further, we
  // wish to test that the *outer* context (which is one of the "allowed" ones)
  // does not silence the diagnostic.

  bool b = false, c = true;

  // FIXME: these should be warned regardless of the 'Allow*Conditions' options.

  {
    int i = 0;
    if (b ? !i : c) {}
    // CHECK-MESSAGES-PTR: :[[@LINE-1]]:14: warning: implicit conversion 'int' -> 'bool'
  }

  {
    Struct *ps = nullptr;
    if (b ? !ps : c) {}
    // CHECK-MESSAGES-INT: :[[@LINE-1]]:14: warning: implicit conversion 'Struct *' -> 'bool'
  }
}

// Also see the same-named function in 'implicit-bool-conversion.cpp'.
// This one is duplicated with CHECK lines adapted, and as such also covers
// options 'Allow*Conditions'.
void ignoreImplicitConversionToBoolWhenDeclaringVariableInControlStatements() {
  if (int integer = functionReturningInt()) {}
  if (int* pointer = functionReturningPointer()) {}

  while (int integer = functionReturningInt()) {}
  while (int* pointer = functionReturningPointer()) {}

  // But:
  // TODO: at one point, address this inconsistency?
  for (; int integer = functionReturningInt(); ) {}
  // CHECK-MESSAGES-PTR: :[[@LINE-1]]:14: warning: implicit conversion 'int' -> 'bool'
  for (; int* pointer = functionReturningPointer(); ) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:15: warning: implicit conversion 'int *' -> 'bool'
}

void regularImplicitConversionPointerToBoolIsNotIgnored() {
  int* pointer = nullptr;
  functionTaking<bool>(pointer);
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: implicit conversion 'int *' -> 'bool'
  // CHECK-FIXES: functionTaking<bool>(pointer != nullptr);

  int Struct::* memberPointer = &Struct::member;
  functionTaking<bool>(memberPointer);
  // CHECK-MESSAGES: :[[@LINE-1]]:24: warning: implicit conversion 'int Struct::*' -> 'bool'
  // CHECK-FIXES: functionTaking<bool>(memberPointer != nullptr);
}

namespace WithAllowPointerConditions {
void implicitConversionPointerToBoolInConditionalsIsAllowed() {
  if (functionReturningPointer()) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:7: warning: implicit conversion 'int *' -> 'bool'
  if (not functionReturningPointer()) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:11: warning: implicit conversion 'int *' -> 'bool'
  int value1 = functionReturningPointer() ? 1 : 2;
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:16: warning: implicit conversion 'int *' -> 'bool'
  int value2 = (not functionReturningPointer()) ? 1 : 2;
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:21: warning: implicit conversion 'int *' -> 'bool'

  int Struct::* memberPointer = &Struct::member;
  if (memberPointer) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:7: warning: implicit conversion 'int Struct::*' -> 'bool'
  if (not memberPointer) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:11: warning: implicit conversion 'int Struct::*' -> 'bool'
  int value3 = memberPointer ? 1 : 2;
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:16: warning: implicit conversion 'int Struct::*' -> 'bool'
  int value4 = (not memberPointer) ? 1 : 2;
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:21: warning: implicit conversion 'int Struct::*' -> 'bool'

  // Passing a string literal creates a temporary std::string, which causes
  // Clang to wrap the condition in ExprWithCleanups. This should still be
  // allowed when AllowPointerConditions is true.
  if (functionReturningPointerWithStringArg("input")) {}
  // CHECK-MESSAGES-INT: :[[@LINE-1]]:7: warning: implicit conversion 'void *' -> 'bool'
}
} // namespace WithAllowPointerConditions

void implicitConversionIntOrPtrToBoolInStaticAssertIsNotIgnored() {
  constexpr void *Nullptr = nullptr;
  constexpr int TwoUpTen = 1024;

  static_assert(TwoUpTen, "");
  // CHECK-MESSAGES: :[[@LINE-1]]:17: warning: implicit conversion 'int' -> 'bool'
  // CHECK-FIXES: static_assert(TwoUpTen != 0, "");

  static_assert(!Nullptr, "");
  // CHECK-MESSAGES: :[[@LINE-1]]:18: warning: implicit conversion 'void *' -> 'bool'
  // CHECK-FIXES: static_assert(Nullptr == nullptr, "");
}
