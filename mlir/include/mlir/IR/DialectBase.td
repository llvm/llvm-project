//===-- DialectBase.td - Base Dialect definition file ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the base set of constructs for defining Dialect classes.
//
//===----------------------------------------------------------------------===//

#ifndef DIALECTBASE_TD
#define DIALECTBASE_TD

include "mlir/IR/Utils.td"

//===----------------------------------------------------------------------===//
// Dialect definitions
//===----------------------------------------------------------------------===//

class Dialect {
  // The name of the dialect.
  string name = ?;

  // Short summary of the dialect.
  string summary = ?;

  // The description of the dialect.
  string description = ?;

  // A list of dialects this dialect will load on construction as dependencies.
  // These are dialects that this dialect may involve in canonicalization
  // pattern or interfaces.
  list<string> dependentDialects = [];

  // A list of key/value pair representing an attribute type and a name.
  // This will generate helper classes on the dialect to be able to
  // manage discardable attributes on operations in a type safe way.
  dag discardableAttrs = (ins);
  assert !foldl(true, !range(!size(discardableAttrs)), named, i,
                !and(named, !initialized(!getdagname(discardableAttrs, i)))),
         "discardable attributes must be named";

  // The C++ namespace that ops of this dialect should be placed into.
  //
  // By default, uses the name of the dialect as the only namespace. To avoid
  // placing in any namespace, use "". To specify nested namespaces, use "::"
  // as the delimiter, e.g., given "A::B", ops will be placed in
  // `namespace A { namespace B { <ops> } }`.
  //
  // Note that this works in conjunction with dialect C++ code. Depending on how
  // the generated files are included into the dialect, you may want to specify
  // a full namespace path or a partial one.
  string cppNamespace = name;

  // An optional code block containing extra declarations to place in the
  // dialect declaration.
  code extraClassDeclaration = "";

  // Require declarative parsers for property-backed operations to bind every
  // inherent attribute and property directly in the custom assembly format,
  // or otherwise cover them with `prop-dict`.
  // Deprecated: setting this to 0 temporarily opts into legacy behavior that
  // mixes inherent and discardable attributes in `attr-dict`.
  bit useStrictPropertiesInAssemblyFormat = 1;

  // If this dialect overrides the hook for materializing constants.
  bit hasConstantMaterializer = 0;

  /// If the dialect definition provides a non-default destructor.
  /// If false, a default destructor implementation will be generated.
  bit hasNonDefaultDestructor = 0;

  // If this dialect overrides the hook for verifying operation attributes.
  bit hasOperationAttrVerify = 0;

  // If this dialect overrides the hook for verifying region argument
  // attributes.
  bit hasRegionArgAttrVerify = 0;

  // If this dialect overrides the hook for verifying region result attributes.
  bit hasRegionResultAttrVerify = 0;

  // If this dialect overrides the hook for op interface fallback.
  bit hasOperationInterfaceFallback = 0;

  // If this dialect has an `initialize` method, which the generated dialect
  // constructor calls after registering the attributes, types and operations.
  // Dialects without further initialization can set this to 0, in which case
  // `initialize` is neither declared nor called.
  bit hasInitializer = 1;

  // If this dialect has attributes defined in ODS. Provides the default of
  // `useDefaultAttributeRegistration` and `useDefaultAttributePrinterParser`.
  bit hasAttributes = 0;

  // If this dialect has types defined in ODS. Provides the default of
  // `useDefaultTypeRegistration` and `useDefaultTypePrinterParser`.
  bit hasTypes = 0;

  // If the generated dialect constructor should register the attributes defined
  // in ODS by calling `register<DialectClass>Attributes`.
  // The definition is usually provided by the attribute definitions
  // generator (`-gen-attrdef-defs`).
  bit useDefaultAttributeRegistration = hasAttributes;

  // If the generated dialect constructor should register the types defined in
  // ODS by calling `register<DialectClass>Types`.
  // The definition is usually provided by the type definitions generator
  // (`-gen-typedef-defs`).
  bit useDefaultTypeRegistration = hasTypes;

  // If the generated dialect constructor should register the operations
  // defined in ODS by calling `register<DialectClass>Operations`.
  // The definition is provided by the op definitions generator
  // (`-gen-op-defs`), which only generates the registration hooks if this is
  // set. The operations must then not be registered again in `initialize`.
  bit useDefaultOperationRegistration = 0;

  // If this dialect should use default generated attribute parser boilerplate.
  // When set, ODS will generate declarations for the attribute parsing and
  // printing hooks in the dialect and default implementations that dispatch to
  // each individual attribute directly.
  bit useDefaultAttributePrinterParser = hasAttributes;

  // If this dialect should use default generated type parser boilerplate:
  // When set, ODS will generate declarations for the type parsing and printing
  // hooks in the dialect and default implementations that dispatch to each
  // individual type directly.
  bit useDefaultTypePrinterParser = hasTypes;

  // If this dialect overrides the hook for canonicalization patterns.
  bit hasCanonicalizer = 0;

  // If this dialect can be extended at runtime with new operations or types.
  bit isExtensible = 0;
}

// A partition of the definitions of a dialect, for "logical sharding" of their
// generated declarations and definitions. See `Op::partition` and
// `AttrOrTypeDef::partition`.
class Partition<string name> {
  // The name of the partition, a C++ identifier. Generators select a partition
  // by this name, e.g. `-gen-op-decls` and `-gen-op-defs` with
  // `-op-partition=...`.
  string partitionName = name;

  assert !match(partitionName, "^[A-Za-z_][A-Za-z0-9_]*$"),
         "partition name '" # partitionName # "' is not a C++ identifier";
}

#endif // DIALECTBASE_TD
