// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -x objective-c++ -emit-module -fmodule-name=MyLibrary %t/module.modulemap -o %t/MyLibrary.pcm
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/base.mm -verify -ast-dump | FileCheck %s --check-prefix=BASE
// RUN: %clang_cc1 -fmodules -fno-implicit-modules -fopenmp -fmodule-map-file=%t/module.modulemap -I %t -fmodule-file=MyLibrary=%t/MyLibrary.pcm %t/extras.mm -verify -ast-dump | FileCheck %s --check-prefix=EXTRAS

// Matching an OpenMP variant function with its base function checks that their
// types are compatible. Converting MyObject * to id<BaseProtocol> requires
// every protocol that MyObject adopts to be in BaseProtocol, so the types are
// only incompatible when the Extras category, which adopts ExtraProtocol, is
// visible. base.mm doesn't import the Extras submodule. See
// objc-category-visibility-declare-variant.m for Objective-C.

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

//--- base.mm
// expected-no-diagnostics
#import <MyObject.h>

// The variant definition is matched with its base function, so no implicit
// base function is declared.
void takes_id(id<BaseProtocol> object);
#pragma omp begin declare variant match(implementation = {vendor(llvm)})
void takes_id(MyObject *object) {}
#pragma omp end declare variant
// BASE-LABEL: FunctionDecl {{.*}} takes_id 'void (id<BaseProtocol>)'
// BASE-NEXT:  ParmVarDecl
// BASE-NEXT:  OMPDeclareVariantAttr

// The call uses the variant.
void call_base(MyObject *object);
#pragma omp begin declare variant match(implementation = {vendor(llvm)})
void call_base(id<BaseProtocol> object) {}
#pragma omp end declare variant
void use_call(MyObject *object) { call_base(object); }
// BASE-LABEL: FunctionDecl {{.*}} use_call
// BASE:       PseudoObjectExpr
// BASE:       DeclRefExpr {{.*}} 'call_base[implementation={vendor(llvm)}]'

// The call uses the instantiated variant.
template <typename T> void tmpl_base(id<BaseProtocol> object, T) {}
#pragma omp begin declare variant match(implementation = {extension(allow_templates)})
template <typename T> void tmpl_base(MyObject *object, T) {}
#pragma omp end declare variant
void use_tmpl(id<BaseProtocol> object) { tmpl_base(object, 0); }
// BASE-LABEL: FunctionDecl {{.*}} use_tmpl
// BASE:       PseudoObjectExpr
// BASE:       DeclRefExpr {{.*}} 'tmpl_base[implementation={extension(allow_templates)}]'

//--- extras.mm
// expected-no-diagnostics
#import <MyObject+Extras.h>

// The variant definition isn't matched with its base function, so an implicit
// base function is declared for it.
void takes_id(id<BaseProtocol> object);
#pragma omp begin declare variant match(implementation = {vendor(llvm)})
void takes_id(MyObject *object) {}
#pragma omp end declare variant
// EXTRAS-LABEL: FunctionDecl {{.*}} takes_id 'void (id<BaseProtocol>)'
// EXTRAS-NEXT:  ParmVarDecl
// EXTRAS-NEXT:  FunctionDecl {{.*}} implicit takes_id 'void (MyObject *)'
// EXTRAS-NEXT:  ParmVarDecl
// EXTRAS-NEXT:  OMPDeclareVariantAttr

// The call doesn't use the variant.
void call_base(MyObject *object);
#pragma omp begin declare variant match(implementation = {vendor(llvm)})
void call_base(id<BaseProtocol> object) {}
#pragma omp end declare variant
void use_call(MyObject *object) { call_base(object); }
// EXTRAS-LABEL: FunctionDecl {{.*}} use_call
// EXTRAS-NOT:   PseudoObjectExpr

// The call doesn't use the instantiated variant.
template <typename T> void tmpl_base(id<BaseProtocol> object, T) {}
#pragma omp begin declare variant match(implementation = {extension(allow_templates)})
template <typename T> void tmpl_base(MyObject *object, T) {}
#pragma omp end declare variant
void use_tmpl(id<BaseProtocol> object) { tmpl_base(object, 0); }
// EXTRAS-LABEL: FunctionDecl {{.*}} use_tmpl
// EXTRAS-NOT:   PseudoObjectExpr
