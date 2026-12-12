// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -triple arm64-apple-macosx -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary.pcm
// RUN: %clang_cc1 -triple arm64-apple-macosx -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm -emit-llvm %t/extras.m -o - | FileCheck %s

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
@interface MyObject
@end

//--- MyObject+Extras.h
#import <MyObject.h>

@protocol ExtraProtocol
@end

@interface MyObject (Category) <ExtraProtocol>
@end

//--- extras.m
#import <MyObject+Extras.h>

// The category's protocols come from its interface in the Extras module.
// CHECK: @"_OBJC_CATEGORY_PROTOCOLS_$_MyObject_$_Category" = internal global {{.*}} @"_OBJC_PROTOCOL_$_ExtraProtocol"
// CHECK: @"_OBJC_$_CATEGORY_MyObject_$_Category" = internal global %struct._category_t { {{.*}} @"_OBJC_CATEGORY_PROTOCOLS_$_MyObject_$_Category"
@implementation MyObject (Category)
@end
