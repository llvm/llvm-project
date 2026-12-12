// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/base.m -verify
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/extras.m -verify

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary-lsv.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -fmodule-file=MyLibrary=%t/MyLibrary-lsv.pcm %t/base.m -verify
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fblocks -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -fmodule-file=MyLibrary=%t/MyLibrary-lsv.pcm %t/extras.m -verify

// Sema checks that depend on a class's categories and class extensions only
// count the visible ones. base.m doesn't import the Extras submodule, so the
// category and class extension in MyObject+Extras.h aren't visible to it.

//--- module.modulemap
module MyLibrary {
  module MyObject {
    header "MyObject.h"
    export *
  }
  module Extras {
    header "MyObject+Extras.h"
    export *
  }
}

//--- MyObject.h
@protocol BaseProtocol
@end

__attribute__((objc_root_class))
@interface Box<__covariant T>
@end

__attribute__((objc_root_class))
@interface MyObject
- (void)takeObjectBox:(Box<MyObject *> *)box;
@end

@interface MyObject (Base) <BaseProtocol>
@end

//--- MyObject+Extras.h
#import <MyObject.h>

@protocol ExtraProtocol
@end

@interface MyObject (Extras) <ExtraProtocol>
@end

@interface MyObject ()
@property int extensionProperty;
@end

//--- base.m
// expected-no-diagnostics
#import <MyObject.h>

// The class extension in MyObject+Extras.h isn't visible, so this isn't a
// redeclaration.
@interface MyObject ()
@property int extensionProperty;
@end

// Converting id<BaseProtocol> to MyObject * requires every protocol that
// MyObject adopts to be in BaseProtocol, so these conversions are only
// incompatible when the Extras category, which adopts ExtraProtocol, is
// visible.
Box<MyObject *> *test_return(Box<id<BaseProtocol>> *box) {
  return box;
}

void test_type_arguments(MyObject *object, Box<id<BaseProtocol>> *box,
                         Box<Box<id<BaseProtocol>> *> *nested) {
  Box<MyObject *> *objectBox = box;
  [object takeObjectBox:box];
  Box<Box<MyObject *> *> *nestedObjectBox = nested;
}

void test_function_pointers(void (*fn)(id<BaseProtocol>),
                            void (*boxFn)(Box<id<BaseProtocol>> *)) {
  void (*objectFn)(MyObject *) = fn;
  void (*objectBoxFn)(Box<MyObject *> *) = boxFn;
}

void test_blocks(id<BaseProtocol> (^block)(void)) {
  MyObject *(^objectBlock)(void) = block;
}

//--- extras.m
#import <MyObject+Extras.h>

@interface MyObject ()
@property int extensionProperty; // expected-error {{property has a previous declaration}}
                                 // expected-note@MyObject+Extras.h:* {{property declared here}}
@end

Box<MyObject *> *test_return(Box<id<BaseProtocol>> *box) {
  return box; // expected-error {{incompatible pointer types returning 'Box<id<BaseProtocol>> *' from a function with result type 'Box<MyObject *> *'}}
}

void test_type_arguments(MyObject *object, Box<id<BaseProtocol>> *box,
                         Box<Box<id<BaseProtocol>> *> *nested) {
  Box<MyObject *> *objectBox = box; // expected-error {{incompatible pointer types initializing 'Box<MyObject *> *' with an expression of type 'Box<id<BaseProtocol>> *'}}
  [object takeObjectBox:box]; // expected-error {{incompatible pointer types sending 'Box<id<BaseProtocol>> *' to parameter of type 'Box<MyObject *> *'}}
                              // expected-note@MyObject.h:* {{passing argument to parameter 'box' here}}
  Box<Box<MyObject *> *> *nestedObjectBox = nested; // expected-error {{incompatible pointer types initializing 'Box<Box<MyObject *> *> *' with an expression of type 'Box<Box<id<BaseProtocol>> *> *'}}
}

void test_function_pointers(void (*fn)(id<BaseProtocol>),
                            void (*boxFn)(Box<id<BaseProtocol>> *)) {
  void (*objectFn)(MyObject *) = fn; // expected-error {{incompatible function pointer types initializing 'void (*)(MyObject *)' with an expression of type 'void (*)(id<BaseProtocol>)'}}
  void (*objectBoxFn)(Box<MyObject *> *) = boxFn; // expected-error {{incompatible function pointer types initializing 'void (*)(Box<MyObject *> *)' with an expression of type 'void (*)(Box<id<BaseProtocol>> *)'}}
}

void test_blocks(id<BaseProtocol> (^block)(void)) {
  MyObject *(^objectBlock)(void) = block; // expected-error {{incompatible block pointer types initializing 'MyObject *(^)(void)' with an expression of type 'id<BaseProtocol> (^)(void)'}}
}
