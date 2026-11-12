# REQUIRES: aarch64
## Swift classes with a generic or resilient superclass get their metadata at
## run time. They are not in __objc_classlist, and nothing but their Swift type
## descriptor (in __swift5_types) leads to their class_ro_t. Metadata discovery
## follows the descriptor's singleton metadata initialization: the incomplete
## class object, or the resilient pattern's class_ro_t and metaclass. The list
## labels avoid the compiler's names, so name-based discovery finds none.
# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos13 %t/input.s -o %t/input.o
# RUN: %no-arg-lld -dylib -arch arm64 -platform_version macos 13 13 \
# RUN:   -no_fixup_chains -undefined dynamic_lookup \
# RUN:   --objc-method-list-metadata-discovery %t/input.o -o %t/meta.dylib
# RUN: %python %t/lists.py %t/meta.dylib | FileCheck %s --check-prefix=META
# RUN: %no-arg-lld -dylib -arch arm64 -platform_version macos 13 13 \
# RUN:   -no_fixup_chains -undefined dynamic_lookup %t/input.o -o %t/names.dylib
# RUN: %python %t/lists.py %t/names.dylib | FileCheck %s --check-prefix=NAMES

## Singleton metadata initialization: IncompleteMetadata is the class object at
## its address point; its isa is the metaclass.
# META-DAG: mlist_singleton_inst __objc_methlist REL n=1 alpha
# META-DAG: mlist_singleton_meta __objc_methlist REL n=1 beta
## Resilient superclass: the pattern names the class_ro_t and the metaclass.
# META-DAG: mlist_resilient_inst __objc_methlist REL n=1 alpha
# META-DAG: mlist_resilient_meta __objc_methlist REL n=1 beta
## A record can point at the descriptor indirectly (TypeReferenceKind 1).
# META-DAG: mlist_indirect __objc_methlist REL n=1 alpha
## Generic classes (found through __objc_clsrolist instead) and classes without
## singleton metadata initialization (found through __objc_classlist) are not
## followed from their descriptors.
# META-DAG: mlist_generic __objc_const ABS n=1 alpha
# META-DAG: mlist_fixed __objc_const ABS n=1 alpha

# NAMES-NOT: __objc_methlist

#--- input.s
.text
.globl _imp_a, _imp_b
.p2align 2
_imp_a:
  ret
_imp_b:
  ret

.section __TEXT,__objc_methname,cstring_literals
Lsel_a:
  .asciz "alpha"
Lsel_b:
  .asciz "beta"
.section __TEXT,__objc_methtype,cstring_literals
Ltypes:
  .asciz "v16@0:8"
.section __TEXT,__cstring,cstring_literals
Lname:
  .asciz "Foo"

.macro mlist sel, imp
  .long 24
  .long 1
  .quad \sel
  .quad Ltypes
  .quad \imp
.endm
.macro ro flags, list
  .long \flags, 8, 8, 0
  .quad 0, Lname, \list, 0, 0, 0, 0
.endm

.section __DATA,__objc_const
.p2align 3
mlist_singleton_inst:
  mlist Lsel_a, _imp_a
mlist_singleton_meta:
  mlist Lsel_b, _imp_b
mlist_resilient_inst:
  mlist Lsel_a, _imp_a
mlist_resilient_meta:
  mlist Lsel_b, _imp_b
mlist_indirect:
  mlist Lsel_a, _imp_a
mlist_generic:
  mlist Lsel_a, _imp_a
mlist_fixed:
  mlist Lsel_a, _imp_a
ro_singleton:
  ro 0x80, mlist_singleton_inst
ro_singleton_meta:
  ro 0x81, mlist_singleton_meta
ro_resilient:
  ro 0x80, mlist_resilient_inst
ro_resilient_meta:
  ro 0x81, mlist_resilient_meta
ro_indirect:
  ro 0x80, mlist_indirect
ro_generic:
  ro 0x80, mlist_generic
ro_fixed:
  ro 0x80, mlist_fixed

## Full metadata: destroy and value witnesses, then class_t at the address
## point. The data field carries the Swift class bit.
.section __DATA,__objc_data
.p2align 3
full_singleton:
  .quad 0, 0
  .quad meta_singleton, 0, 0, 0, ro_singleton + 2
meta_singleton:
  .quad 0, 0, 0, 0, ro_singleton_meta
meta_resilient:
  .quad 0, 0, 0, 0, ro_resilient_meta
full_indirect:
  .quad 0, 0
  .quad 0, 0, 0, 0, ro_indirect + 2
full_generic:
  .quad 0, 0
  .quad 0, 0, 0, 0, ro_generic + 2
full_fixed:
  .quad 0, 0
  .quad 0, 0, 0, 0, ro_fixed + 2

## TargetResilientClassMetadataPattern: RelocationFunction, Destroy,
## IVarDestroyer, Flags, Data, Metaclass.
.section __TEXT,__const
.p2align 2
pattern_resilient:
  .long 0, 0, 0, 0
  .long ro_resilient - .
  .long meta_resilient - .

## TargetClassDescriptor (11 words), then the optional resilient superclass,
## then SingletonMetadataInitialization {cache, metadata or pattern, completion}.
## Flags: kind 16 (class) | unique; high half: metadata initialization 1, bit 13
## resilient superclass; 0x80 marks a generic class.
.section __TEXT,__constg_swiftt
.p2align 2
desc_singleton:
  .long 0x00010050
  .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  .long 0, full_singleton + 16 - ., 0
desc_resilient:
  .long 0x20010050
  .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  .long 0
  .long 0, pattern_resilient - ., 0
desc_indirect:
  .long 0x00010050
  .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  .long 0, full_indirect + 16 - ., 0
desc_generic:
  .long 0x000100d0
  .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  .long 0, full_generic + 16 - ., 0
desc_fixed:
  .long 0x00000050
  .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  .long 0, full_fixed + 16 - ., 0

.section __DATA,__const
.p2align 3
desc_indirect_ref:
  .quad desc_indirect

.section __TEXT,__swift5_types
.p2align 2
record_singleton:
  .long desc_singleton - .
record_resilient:
  .long desc_resilient - .
record_generic:
  .long desc_generic - .
record_fixed:
  .long desc_fixed - .
.section __TEXT,__swift5_types2
.p2align 2
record_indirect:
  .long desc_indirect_ref - . + 1

.subsections_via_symbols

#--- lists.py
## Print each list symbol's section, encoding and first selector.
import struct, sys
data = open(sys.argv[1], "rb").read()
ncmds = struct.unpack_from("<I", data, 16)[0]
pos, sections, symbols = 32, [], {}
for _ in range(ncmds):
    cmd, size = struct.unpack_from("<II", data, pos)
    if cmd == 0x19:
        for i in range(struct.unpack_from("<I", data, pos + 64)[0]):
            sec = pos + 72 + i * 80
            name = data[sec:sec + 16].split(b"\0")[0].decode()
            addr, sz, off = struct.unpack_from("<QQI", data, sec + 32)
            sections.append((name, addr, sz, off))
    elif cmd == 2:
        symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", data, pos + 8)
        for j in range(nsyms):
            idx, typ, sect, desc, value = struct.unpack_from("<IBBHQ", data, symoff + j * 16)
            symbols.setdefault(data[stroff + idx:].split(b"\0")[0].decode(), value)
    pos += size
def sec(va):
    return next(s for s in sections if s[1] <= va < s[1] + s[2])
def u(fmt, va):
    s = sec(va)
    return struct.unpack_from("<" + fmt, data, s[3] + va - s[1])[0]
def cstr(va):
    s = sec(va)
    o = s[3] + va - s[1]
    return data[o:data.index(b"\0", o)].decode()
for name in sorted(symbols):
    if not name.startswith("mlist_"):
        continue
    va = symbols[name]
    flags, count = u("I", va), u("I", va + 4)
    f = va + 8
    if flags & 0x80000000:
        sel, enc = cstr(u("Q", f + u("i", f))), "REL"
    else:
        sel, enc = cstr(u("Q", f)), "ABS"
    print(name, sec(va)[0], enc, f"n={count}", sel)
