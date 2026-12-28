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

void implicitConversionIntegerToBoolInConditionalsIsAllowed() {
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
