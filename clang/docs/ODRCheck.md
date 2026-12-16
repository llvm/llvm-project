# Experimental link-time ODR diagnostics

Clang can emit AST fingerprints for selected C++ definitions, allowing ELF LLD
to diagnose conflicting definitions across translation units.

| Compiler option | Hash policy | Collected definitions |
| --- | --- | --- |
| `-fodr-type-check` | `TypeLayout` | Externally visible C++ records and named enums |
| `-fodr-check` | `FullDefinition` | The same types plus externally visible function definitions |

If both options are supplied, full checking takes precedence. Without either
option Clang does not generate a checker table. Existing module/PCH ODR hashing
behavior is unchanged, including hashing macro-expanded expressions.

The new `TypeLayout` policy compares selected member declarations and
canonical types. It intentionally has a narrower scope than full language ODR
checking. Equal fingerprints do not establish ODR compliance or ABI equivalence.

## Compile and link

Use the same compiler version and consistent target settings for participating
translation units:

```sh
clang++ -c first.cpp -o first.o -fodr-type-check
clang++ -c second.cpp -o second.o -fodr-type-check
ld.lld -shared first.o second.o -o libexample.so --odr-report=odr.json
```

When linking through the compiler driver, forward the LLD option with `-Wl,`:

```sh
clang++ -fuse-ld=lld -shared first.o second.o -o libexample.so \
  -Wl,--odr-report=odr.json
```

LLD compares recognized ODR tables in the object files participating in the link.
A mangled type name with different fingerprints produces a warning by default.
`--odr-error` makes definition conflicts errors; `--no-odr-error` restores
warnings. Malformed tables are warned about and skipped independently of this
ODR severity setting.

`--odr-whitelist=<path>` suppresses ODR conflict diagnostics for exact mangled
names or demangled names. A type's demangled name omits `typeinfo name for `.
Text lists contain one name per line, allow whitespace and `#` comments, and
do not support wildcards. A JSON report with a `violations` array can also be
used directly: each entry's `mangled` name is preferred, falling back to
`symbol` when absent or empty. All entries must validate before import.
All violations in such a report become whitelist entries, regardless of their
old `whitelisted` value. Repeating the option uses the last file.

```sh
ld.lld -shared first.o second.o -o libexample.so --odr-error \
  --odr-whitelist=baseline.json --odr-report=current.json
```

Whitelisting suppresses diagnostics only. It does not remove records, repair an
ODR violation, suppress undefined-symbol errors, or suppress coverage warnings.
The exemption applies to that name across both modes and to future different
hashes of the same name. Use a reviewed subset of a report for a narrower
baseline.

`--odr-report=<path>` writes a JSON report containing each conflicting entity,
its mangled name, and its definitions grouped by fingerprint. Each definition
includes its source location and input object file. The report retains all
definition records for a conflicting entity, including definitions that share a
fingerprint.
Each violation also includes `hash_mode` and `whitelisted`.
`whitelisted_violations` counts suppressed per-entity, per-mode conflicts.

The report is written before the ODR diagnostic, so it is also available when an
ODR error fails the link. `symbols_checked` counts distinct mangled names with
accepted entries. `odr_check_performed` does not mean every input was instrumented.
An empty report cannot establish consistency for uninstrumented inputs.

The report path is opened directly, replacing previous contents on each open.
Opening, writing and closing failures follow `--noinhibit-exec`: normally an
error, or a warning when forced output is requested. `--odr-report=-` writes to
standard output without closing it.

## TypeLayout comparison

The type collection path records complete, externally visible C++ record
definitions and named enum definitions outside system headers. It records the
first entry when CodeGen encounters the same mangled name repeatedly in one
translation unit. Types in anonymous namespaces are excluded.

TypeLayout hashing canonicalizes all nonempty `AddQualType` inputs, allowing
equivalent typedef and type-alias spellings to compare equally. This is new
logic in this patch; bare `AddType` paths and layout attributes are not fully
covered by it. The policy excludes static data members,
methods, and several other declaration kinds. Default member initializer
presence and expressions do not contribute to the fingerprint. References to
static data members in other expressions are excluded as well.

Constant bit-field widths are hashed by their evaluated values, so `8`, `4 + 4`,
and a macro expanding to `8` compare equally. Value-dependent widths retain AST
profiling. These reductions apply only to `TypeLayout`; `FullDefinition` retains
native expression profiling.

When this fingerprint policy changes, rebuild all checked objects and their
derived archives and relocatable outputs together. The mode flag does not
identify a hash-policy version.

Fields and bases are compared using selected AST information rather than a
complete target-computed layout. The original full policy remains in use
by existing module/PCH consumers.

## Full comparison and mixed modes

Full mode reuses `CXXRecordDecl` and `EnumDecl` native ODR caches. Function
fingerprints preserve the native template-origin selection but are recomputed
from completed definitions, avoiding hashes cached before a function body was
available. Unsupported function specializations are excluded. For member
function templates, the template definition's lexical context is also checked
so an early instantiation does not make an out-of-line definition look inline.
Supported inline member function-template instantiations use the template
definition, matching native class comparison and avoiding call-site-dependent
default argument state.
It compares the AST information selected by the existing full policy,
including method bodies, static members and enumerators. The name does not imply
complete coverage of all C++ ODR rules or all AST declaration kinds.

Function checker identities are produced by `MangleContext::mangleName`, not
CodeGen's final IR-name selection. A C-linkage function's checker identity may
therefore differ from its IR symbol name. Multiversion definitions sharing one
checker identity retain the first visited definition's record; changes confined
to later variants can go undetected. Rebuild full-check inputs and regenerate
affected whitelist baselines when the function fingerprint policy changes or
when switching from the earlier CodeGen-name prototype.

FullDefinition and TypeLayout fingerprints are stored and compared separately. A link
containing accepted records in both modes emits one coverage warning, even if
the entity names are disjoint. Cross-mode definitions are never compared.
Compile participating inputs consistently to obtain useful coverage.

## Metadata and LTO

Clang records the checking identity, source file name, source line, 32-bit
fingerprint and associated IR symbol (empty for types) in `llvm.odrtab`
(TypeLayout) or `llvm.odrtab.full` (FullDefinition) named metadata.
The ELF backend groups entries by source file and emits `.llvm.odr` sections
with type `SHT_LLVM_ODRTAB`:

- `SHF_LLVM_ODR_CHECK` identifies checker tables. `SHF_LLVM_ODR_MODE` selects
  TypeLayout; without it the policy is FullDefinition.
- Counts, lengths, lines and fingerprints are big-endian 32-bit integers.
  File names, checking identities and ELF symbol names are length-prefixed.
- When zlib is available, `SHF_COMPRESSED` selects a standard target-endian
  `Elf32_Chdr` or `Elf64_Chdr` followed by exactly one complete zlib stream.
- One section holds one complete table. Distinct modes use distinct section
  identities even when Full LTO merges them into one module.
- Names can be changed without affecting decoding. This checker accepts only
  check-only role flags and does not read embedded or combined tables.
- Legacy sections and mode headers must be regenerated with this format.

LLD validates checker tables during serial object parsing and publishes
accepted entries directly to the shared comparison map. ODR sections are discarded
from final executables and shared libraries. Relocatable (`-r`) links rebuild
complete tables for each mode, preserving every definition including suppressed
conflicts for a subsequent link. A malformed section contributes no entries, even if an
initial prefix was valid. Each section is limited to 512 MiB of uncompressed
payload, 512 MiB of decoded strings, and five million entries.

Full LTO retains named metadata when modules are merged. ThinLTO importing does
not copy an entire source module's ODR table into the importing backend module;
the original module remains responsible for emitting that table.

## Coverage and compatibility limits

- Inline member function-template instantiations use their template definitions;
  differences arising only in instantiated bodies are outside this comparison.
- Class template specializations can have table entries even when their
  structural hash inputs were skipped. Such entries do not establish structural
  equivalence.
- TypeLayout enum hashing excludes enumerator declarations, so differences
  confined to enumerator values are not detected.
- Virtual-function behavior, packing, alignment, and other ABI attributes need
  dedicated coverage.
- Macro-expanded expressions are hashed in both modes. In particular,
  macro-expanded bit-field widths are not filtered away.
- Referenced types are identified by canonical type and name rather than by
  recursively hashing every referenced definition.
- Fingerprints are 32-bit and may collide. There is no generator compatibility
  version in the format, and comparison across compiler versions is unsupported.
- Only instrumented inputs contribute entries. Unextracted archive members and
  definitions inside separately linked shared libraries are outside the check.
- ELF is the supported object format. Existing C and Objective-C hash helpers do
  not imply complete collection support for those languages.

Hash policy, format versioning, and handling of incompatible inputs require
further evaluation before this experimental interface can provide stable
cross-version guarantees.
