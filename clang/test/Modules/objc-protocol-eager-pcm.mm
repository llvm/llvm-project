// Check that eagerly loading a PCM (-fmodule-file=<file> without a module name)
// that contains a forward declaration of 'Protocol' does not leave two
// unrelated 'Protocol' declarations in the AST: the implicit one that Sema
// creates when it initializes, and the one the AST reader links the PCM's
// '@class Protocol' to. With two of them, lookup of 'Protocol' is ambiguous.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -triple x86_64-apple-macosx10.15 -x objective-c++ \
// RUN:   -fmodules -fno-implicit-modules -emit-module -fmodule-name=A \
// RUN:   %t/module.modulemap -o %t/A.pcm
// RUN: %clang_cc1 -triple x86_64-apple-macosx10.15 -x objective-c++ \
// RUN:   -fmodules -fno-implicit-modules -emit-module -fmodule-name=B \
// RUN:   -fmodule-file=%t/A.pcm %t/module.modulemap -o %t/B.pcm

//--- a.h
@class Protocol;

//--- b.h
Protocol *gp;

//--- module.modulemap
module A { header "a.h" }
module B { header "b.h" }
