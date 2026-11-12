# REQUIRES: aarch64
## Eligibility guards of metadata discovery.
# RUN: rm -rf %t; split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos13 %t/input.s -o %t/input.o
# RUN: llvm-mc -filetype=obj -triple=arm64-apple-macos13 %t/abs.s -o %t/abs.o
# RUN: %no-arg-lld -dylib -arch arm64 -platform_version macos 13 13 \
# RUN:   -no_fixup_chains -undefined dynamic_lookup --icf=all \
# RUN:   --objc-method-list-metadata-discovery %t/input.o %t/abs.o -o %t/out.dylib
# RUN: %python %t/lists.py %t/out.dylib | FileCheck %s

## An IMP that is an absolute symbol is not code in this image: a relative
## offset to it would move with the image.
# CHECK-DAG: mlist_abs_imp __objc_const ABS
## objc4 decodes a zero relative IMP as the entry's own address, so a list
## with null IMPs is converted only if every field naming it is a protocol's,
## whatever order the owners are visited in.
# CHECK-DAG: mlist_shared_null __objc_const ABS
# CHECK-DAG: mlist_proto_null __objc_methlist REL n=1 gamma __DATA,__objc_selrefs
## dyld4 uses its prebuilt ObjC data only if every relative method name points
## into the one __objc_selrefs section it records. An input selref outside
## __DATA,__objc_selrefs is not reused; a __DATA one is.
# CHECK-DAG: mlist_dataconst_sel __objc_methlist REL n=1 epsilon __DATA,__objc_selrefs
# CHECK-DAG: mlist_data_sel __objc_methlist REL n=1 alpha __DATA,__objc_selrefs
# CHECK-DAG: selref __DATA_CONST,__objc_selrefs epsilon

#--- abs.s
.globl _abs_imp
_abs_imp = 0x4000

#--- input.s
.text
.globl _imp_a
.p2align 2
_imp_a:
  ret

.section __TEXT,__objc_methname,cstring_literals
Lsel_a:
  .asciz "alpha"
Lsel_c:
  .asciz "gamma"
Lsel_e:
  .asciz "epsilon"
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
.macro ro list
  .long 0, 8, 8, 0
  .quad 0, Lname, \list, 0, 0, 0, 0
.endm

.section __DATA,__objc_const
.p2align 3
mlist_abs_imp:
  mlist Lsel_a, _abs_imp
mlist_shared_null:
  mlist Lsel_c, 0
mlist_proto_null:
  mlist Lsel_c, 0
mlist_dataconst_sel:
  mlist Lsel_e, _imp_a
mlist_data_sel:
  mlist Lsel_a, _imp_a
ro_abs:
  ro mlist_abs_imp
ro_shared:
  ro mlist_shared_null
ro_dataconst:
  ro mlist_dataconst_sel
ro_data:
  ro mlist_data_sel

## protocol_t: isa, name, protocols, 4 method lists, properties, size, flags.
.section __DATA,__data
.p2align 3
proto_shared:
  .quad 0, Lname, 0, mlist_shared_null, 0, 0, 0, 0
  .long 72, 0
proto_null:
  .quad 0, Lname, 0, mlist_proto_null, 0, 0, 0, 0
  .long 72, 0

.section __DATA,__objc_data
.p2align 3
class_abs:
  .quad 0, 0, 0, 0, ro_abs
class_shared:
  .quad 0, 0, 0, 0, ro_shared
class_dataconst:
  .quad 0, 0, 0, 0, ro_dataconst
class_data:
  .quad 0, 0, 0, 0, ro_data

.section __DATA_CONST,__objc_selrefs,literal_pointers,no_dead_strip
.p2align 3
selref:
  .quad Lsel_e
.section __DATA,__objc_selrefs,literal_pointers,no_dead_strip
.p2align 3
selref_a:
  .quad Lsel_a

## The protocols are visited first: the worklist pops the last root first.
.section __DATA,__objc_classlist,regular,no_dead_strip
.p2align 3
  .quad class_abs, class_shared, class_dataconst, class_data
.section __DATA,__objc_protolist,regular,no_dead_strip
.p2align 3
  .quad proto_shared, proto_null

.subsections_via_symbols

#--- lists.py
## Print each list's section, encoding, first selector and the section of the
## selector reference that a relative list uses.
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
            seg = data[sec + 16:sec + 32].split(b"\0")[0].decode()
            addr, sz, off = struct.unpack_from("<QQI", data, sec + 32)
            sections.append((name, addr, sz, off, seg))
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
    va = symbols[name]
    if name == "selref":
        s = sec(va)
        print(name, s[4] + "," + s[0], cstr(u("Q", va)))
        continue
    if not name.startswith("mlist_"):
        continue
    flags, count = u("I", va), u("I", va + 4)
    f = va + 8
    if flags & 0x80000000:
        ref = f + u("i", f)
        s = sec(ref)
        print(name, sec(va)[0], "REL", f"n={count}", cstr(u("Q", ref)), s[4] + "," + s[0])
    else:
        print(name, sec(va)[0], "ABS", f"n={count}", cstr(u("Q", f)))
