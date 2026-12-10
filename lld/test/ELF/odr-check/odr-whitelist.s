# REQUIRES: x86

# Two objects carry conflicting hashes for Foo, Bar and ns::baz(int).
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux --defsym=HASH=17 %s -o %t.a.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux --defsym=HASH=34 %s -o %t.b.o

# Raw names suppress errors, while JSON retains all three conflicts.
# RUN: %python -c "open(r'%t.raw.txt', 'w').write('_ZTS3Foo\n_ZTS3Bar\n_ZN2ns3bazEi\n')"
# RUN: ld.lld --entry=0 --odr-error --odr-whitelist=%t.raw.txt --odr-report=%t.raw.json %t.a.o %t.b.o -o %t.raw 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected" --implicit-check-not="error:"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.raw.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi
# SUPPRESSED: ODR check completed: no unsuppressed violations detected (3 symbols checked, 3 whitelisted violations)

# Reports always replace old contents, even if another auxiliary output opened
# the same path earlier in this link.
# RUN: %python -c "open(r'%t.replace.json', 'w').write('old contents must be replaced')"
# RUN: ld.lld --entry=0 --odr-whitelist=%t.raw.txt --why-extract=%t.replace.json --odr-report=%t.replace.json %t.a.o %t.b.o -o %t.replace
# RUN: %python %p/Inputs/check-whitelist-report.py %t.replace.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi

# Demangled names, whitespace, comments, CRLF, duplicates and no final newline.
# RUN: %python -c "open(r'%t formatted list.txt', 'wb').write(b' \tFoo # known conflict\r\n\r\n # comment\r\nBar\r\nns::baz(int)\r\nFoo\r\nUnknownSymbol')"
# RUN: ld.lld --entry=0 --odr-error --fatal-warnings "--odr-whitelist=%t formatted list.txt" --odr-report=%t.formatted.json %t.a.o %t.b.o -o %t.formatted 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected" --implicit-check-not="error:"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.formatted.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi
# RUN: ld.lld --entry=0 --odr-whitelist=%t.raw.txt %t.a.o %t.b.o -o %t.warning 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected"

# Exact matching: a function name prefix does not exempt its full signature.
# RUN: %python -c "open(r'%t.partial.txt', 'w').write('Foo\nns::baz\n')"
# RUN: not ld.lld --entry=0 --odr-error --odr-whitelist=%t.partial.txt --odr-report=%t.partial.json %t.a.o %t.b.o -o %t.partial 2>&1 | FileCheck %s --check-prefix=PARTIAL --implicit-check-not="Foo" --implicit-check-not="ODR check completed"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.partial.json _ZTS3Foo
# PARTIAL-DAG: error: ODR violation detected:
# PARTIAL-DAG: Bar [_ZTS3Bar]
# PARTIAL-DAG: ns::baz(int) [_ZN2ns3bazEi]

# An empty list does not suppress errors. The last option takes precedence.
# RUN: %python -c "open(r'%t.empty.txt', 'w').write('\n# comment\n')"
# RUN: not ld.lld --entry=0 --odr-error --odr-whitelist=%t.empty.txt --odr-report=%t.empty.json %t.a.o %t.b.o -o %t.empty 2>&1 | FileCheck %s --check-prefix=ERROR
# RUN: %python %p/Inputs/check-whitelist-report.py %t.empty.json
# RUN: not ld.lld --entry=0 --odr-error --odr-whitelist=%t.raw.txt --odr-whitelist=%t.empty.txt %t.a.o %t.b.o -o %t.last 2>&1 | FileCheck %s --check-prefix=ERROR
# ERROR: error: ODR violation detected:

# Import a generated report, regardless of its old whitelist status.
# RUN: ld.lld --entry=0 --odr-error --fatal-warnings --odr-whitelist=%t.empty.json --odr-report=%t.reused.json %t.a.o %t.b.o -o %t.reused 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected" --implicit-check-not="error:"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.reused.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi

# Content detection supports a missing extension, UTF-8 BOM and duplicates.
# RUN: %python -c "import json; r=json.load(open(r'%t.empty.json')); r['violations'] *= 2; open(r'%t.baseline', 'wb').write(b'\xef\xbb\xbf \n' + json.dumps(r).encode())"
# RUN: ld.lld --entry=0 --odr-error --odr-whitelist=%t.baseline --odr-report=%t.baseline.json %t.a.o %t.b.o -o %t.baseline.elf 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.baseline.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi

# A subset of a report only suppresses its listed conflicts.
# RUN: %python -c "import json; r=json.load(open(r'%t.empty.json')); r['violations'] = [v for v in r['violations'] if v['mangled'] == '_ZTS3Foo']; json.dump(r, open(r'%t.subset.json', 'w'))"
# RUN: not ld.lld --entry=0 --odr-error --odr-whitelist=%t.subset.json --odr-report=%t.subset-output.json %t.a.o %t.b.o -o %t.subset 2>&1 | FileCheck %s --check-prefix=PARTIAL --implicit-check-not="Foo"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.subset-output.json _ZTS3Foo

# Prefer mangled names when demangled names disagree.
# RUN: %python -c "import json; r=json.load(open(r'%t.empty.json')); [v.update(symbol='UnrelatedName') for v in r['violations']]; json.dump(r, open(r'%t.preferred.json', 'w'))"
# RUN: ld.lld --entry=0 --odr-error --odr-whitelist=%t.preferred.json %t.a.o %t.b.o -o %t.preferred 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected"

# Fall back to symbol for a missing or empty mangled field.
# RUN: %python -c "import json; r=json.load(open(r'%t.empty.json')); [v.pop('mangled') for v in r['violations']]; r['violations'][0]['mangled'] = ''; json.dump(r, open(r'%t.fallback.json', 'w'))"
# RUN: ld.lld --entry=0 --odr-error --odr-whitelist=%t.fallback.json --odr-report=%t.fallback-output.json %t.a.o %t.b.o -o %t.fallback 2>&1 | FileCheck %s --check-prefix=SUPPRESSED --implicit-check-not="ODR violation detected"
# RUN: %python %p/Inputs/check-whitelist-report.py %t.fallback-output.json _ZTS3Foo _ZTS3Bar _ZN2ns3bazEi

# A clean report is an empty whitelist and cannot suppress new conflicts.
# RUN: ld.lld --entry=0 --odr-report=%t.clean.json %t.a.o -o %t.clean
# RUN: not ld.lld --entry=0 --odr-error --odr-whitelist=%t.clean.json %t.a.o %t.b.o -o %t.new-conflicts 2>&1 | FileCheck %s --check-prefix=ERROR

# Invalid JSON, schema and missing symbols fail explicitly.
# RUN: %python -c "open(r'%t.broken.json', 'w').write('not json')"
# RUN: not ld.lld --entry=0 --odr-whitelist=%t.broken.json %t.a.o -o %t.broken 2>&1 | FileCheck %s --check-prefix=BROKEN-JSON
# BROKEN-JSON: error: --odr-whitelist={{.*}}.broken.json:
# RUN: %python -c "open(r'%t.schema.json', 'w').write('{}')"
# RUN: not ld.lld --entry=0 --odr-whitelist=%t.schema.json %t.a.o -o %t.schema 2>&1 | FileCheck %s --check-prefix=SCHEMA
# SCHEMA: error: --odr-whitelist={{.*}}.schema.json: expected a JSON object with a 'violations' array
# RUN: %python -c "import json; json.dump({'violations': [{'mangled': '_ZTS3Foo'}, {}]}, open(r'%t.bad-item.json', 'w'))"
# RUN: not ld.lld --entry=0 --odr-whitelist=%t.bad-item.json %t.a.o -o %t.bad-item 2>&1 | FileCheck %s --check-prefix=BAD-ITEM
# BAD-ITEM: error: --odr-whitelist={{.*}}.bad-item.json: violations[1] must contain a non-empty 'mangled' or 'symbol' string
# RUN: %python -c "open(r'%t.array.json', 'w').write('[]')"
# RUN: not ld.lld --entry=0 --odr-whitelist=%t.array.json %t.a.o -o %t.array 2>&1 | FileCheck %s --check-prefix=ARRAY
# ARRAY: error: --odr-whitelist={{.*}}.array.json: expected a JSON object with a 'violations' array

# An unreadable whitelist file fails explicitly.
# RUN: not ld.lld --entry=0 --odr-whitelist=%t.missing.txt %t.a.o -o %t.missing 2>&1 | FileCheck %s --check-prefix=MISSING
# MISSING: error: cannot open {{.*}}.missing.txt:
# RUN: not ld.lld --entry=0 --odr-whitelist= %t.a.o -o %t.empty-path 2>&1 | FileCheck %s --check-prefix=EMPTY-PATH
# EMPTY-PATH: error: cannot open

# Whitelisting does not suppress undefined-symbol diagnostics.
# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux --defsym=HASH=17 --defsym=REF=1 %s -o %t.ref.o
# RUN: not ld.lld --odr-error --odr-whitelist=%t.raw.txt %t.ref.o -o %t.ref 2>&1 | FileCheck %s --check-prefix=UNDEFINED
# UNDEFINED: error: undefined symbol:

        .text
        .ifdef REF
        .globl _start
_start:
        call _ZTS3Foo
        .endif
        .section .llvm.odr,"0x2400000",@llvm_odrtab
        .byte 0, 0, 0, 1
        .byte 0, 0, 0, 13
        .ascii "whitelist.cpp"
        .byte 0, 0, 0, 3
        .byte 0, 0, 0, 1
        .byte 0, 0, 0, HASH
        .byte 0, 0, 0, 8
        .ascii "_ZTS3Foo"
        .byte 0, 0, 0, 0
        .byte 0, 0, 0, 2
        .byte 0, 0, 0, HASH
        .byte 0, 0, 0, 8
        .ascii "_ZTS3Bar"
        .byte 0, 0, 0, 0
        .byte 0, 0, 0, 3
        .byte 0, 0, 0, HASH
        .byte 0, 0, 0, 12
        .ascii "_ZN2ns3bazEi"
        .byte 0, 0, 0, 12
        .ascii "_ZN2ns3bazEi"
