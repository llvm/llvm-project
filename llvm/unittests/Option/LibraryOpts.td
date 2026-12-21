//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def TestLibraryOptions : OptionsStruct<"test", prefix = "lib-">;

defm : BoolField<"lib-enable", "false", "A bool">;
def InBuild : BuildCondition<"__cplusplus">;
def NotInBuild : BuildCondition<"__cplusplus < 201103L">;
let Condition = InBuild in
defm : BoolField<"lib-in-build", "false", "Available">;
let Condition = NotInBuild in
defm : BoolField<"lib-not-in-build", "false", "Unavailable">;
defm : ValueField<"lib-count", "unsigned", "3", "An unsigned">;
defm : OptionalValueField<"lib-limit", "unsigned", "An optional">;
defm : ListField<"lib-list", "unsigned", "A list">;
defm : RepeatedField<"lib-arg", "StringRef", "A repeated string">;
defm : EnumField<"lib-mode", "test::Mode", "test::Mode::A", "a,b",
  ["test::Mode::A", "test::Mode::B"], "An enum">;
defm : EnumListField<"lib-modes", "test::Mode", "a,b",
  ["test::Mode::A", "test::Mode::B"], "An enum list">;
defm : OptionalBoolField<"lib-override", "An optional bool">;
defm : FlagOrEnumField<"lib-print", "std::optional<test::Mode>", "std::nullopt",
  "a,b", ["test::Mode::A", "test::Mode::B"], "test::Mode::B",
  "A flag or enum">;
defm : ValueField<"lib-ratio", "double", "0.5", "A double">;
defm : BoolOrEnumField<"lib-trace", "std::optional<test::Mode>", "std::nullopt",
  "a,b", ["test::Mode::A", "test::Mode::B"], "test::Mode::B", "test::Mode::A",
  "A bool or enum">;
defm : DefaultOnOffField<"lib-tristate", "A tri-state">;
defm Path : ValueField<"lib-path", "StringRef", "\"p\"", "A string">;
def : AliasOf<"lib-disable", "lib-enable=false">;
def : AliasOf<"lib-number", "lib-count">;
def : AliasOf<"lib-old-mode", "lib-mode">;
def : AliasOf<"lib-mode-b", "lib-mode=b">;
