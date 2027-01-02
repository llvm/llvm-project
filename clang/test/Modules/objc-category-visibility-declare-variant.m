// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/base.m -verify
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/extras.m -verify

// Matching an OpenMP variant function with its base function checks that their
// types are compatible. Converting MyObject * to id<BaseProtocol> requires
// every protocol that MyObject adopts to be in BaseProtocol, so the types are
// only incompatible when the Extras category, which adopts ExtraProtocol, is
// visible. base.m doesn't import the Extras submodule. See
// objc-category-visibility-declare-variant.mm for Objective-C++.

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
@interface MyObject
@end

@interface MyObject (Base) <BaseProtocol>
@end

//--- MyObject+Extras.h
#import <MyObject.h>

@protocol ExtraProtocol
@end

@interface MyObject (Extras) <ExtraProtocol>
@end

//--- base.m
// expected-no-diagnostics
#import <MyObject.h>

void variant(id<BaseProtocol> object);
#pragma omp declare variant(variant) match(implementation = {vendor(llvm)})
void takes_object(MyObject *object);

//--- extras.m
#import <MyObject+Extras.h>

void variant(id<BaseProtocol> object);
#pragma omp declare variant(variant) match(implementation = {vendor(llvm)}) // expected-error {{variant in '#pragma omp declare variant' with type 'void (id<BaseProtocol>)' is incompatible with type 'void (MyObject *)'}}
void takes_object(MyObject *object);
