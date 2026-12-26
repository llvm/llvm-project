// RUN: rm -rf %t && mkdir -p %t
// RUN: clang-doc --pretty-json --output=%t --format=json --executor=standalone %s
// RUN: FileCheck %s < %t/json/GlobalNamespace/_ZTV7Derived.json

// Check that the methods a class inherits are listed under its "Bases".

struct Grandparent {
  bool fromGrandparent();
};

class Parent : public Grandparent {
public:
  int fromParent(int Value);

protected:
  void protectedFromParent();

private:
  void privateFromParent();
};

class Derived : public Parent {};

// CHECK:       "Bases": [
// CHECK-NEXT:    {
// CHECK-NEXT:      "Access": "public",
// CHECK-NEXT:      "HasProtectedMethods": true,
// CHECK-NEXT:      "HasPublicMethods": true,
// CHECK-NOT:       privateFromParent
// CHECK:           "Name": "Parent",
// CHECK:           "ProtectedMethods": [
// CHECK:               "Name": "protectedFromParent",
// CHECK:           "PublicMethods": [
// CHECK:               "Name": "fromParent",
// CHECK:               "Params": [
// CHECK-NEXT:            {
// CHECK-NEXT:              "Name": "Value",
// CHECK:                   "Type": {
// CHECK-NEXT:                "Name": "int",
// CHECK:               "ReturnType": {
// CHECK:                 "Name": "int",
// CHECK-NOT:       privateFromParent
// CHECK:           "IsParent": false,
// CHECK:           "Name": "Grandparent",
// CHECK:           "PublicMethods": [
// CHECK:               "Name": "fromGrandparent",
// CHECK:       "Contexts": [
