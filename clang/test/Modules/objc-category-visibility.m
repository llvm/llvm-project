// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/base.m -verify
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/extras.m -verify

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -x objective-c -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary-lsv.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -fmodule-file=MyLibrary=%t/MyLibrary-lsv.pcm %t/base.m -verify
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fmodule-map-file=%t/module.modulemap -fmodules-local-submodule-visibility -I %t -fmodule-file=MyLibrary=%t/MyLibrary-lsv.pcm %t/extras.m -verify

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
__attribute__((objc_root_class))
@interface MyObject
@end

//--- MyObject+Extras.h
#import <MyObject.h>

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

//--- extras.m
#import <MyObject+Extras.h>

@interface MyObject ()
@property int extensionProperty; // expected-error {{property has a previous declaration}}
                                 // expected-note@MyObject+Extras.h:* {{property declared here}}
@end
