* RUN: llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o - | \
* RUN:   od -Ax -tx1 -v | FileCheck --ignore-case %s
* REQUIRES: systemz-registered-target

* CSECT, EXTRN, WXTRN, ENTRY and END. HLASM names are case-insensitive and the
* spelling of the first occurrence is preserved.

* ESD record layout (80 bytes, 5 lines of od output, offsets are 0-based):
*  03 00 00 tt: prefix byte, record type (ESD), version, symbol type
*     tt = 00 SD, 01 ED, 02 LD, 04 ER
*  Offset 4 is the ESDID, offset 8 the parent ESDID.
*  Offset 40 is the name space, offset 41 the symbol flags (20 = renameable).
*  The behavioral attributes start at offset 60: [0] is the AMODE (04 = 64),
*  [5] low nibble is the binding scope (04 = import/export), [4] low nibble is
*  the binding strength (01 = weak), [6] is the linkage (20 = XPLINK).
*  The name length is at offset 70, followed by the EBCDIC name.

* The SD for MySect (ESDID 3).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 03 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 06 d4 a8 e2 85 83 a3 00 00

* The SD for Other (ESDID 5), a second control section.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 05 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 05 d6 a3 88 85 99 00 00 00

* The SD for NotExp (ESDID 7), a third control section.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 07 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 06 d5 96 a3 c5 a7 97 00 00

* The LD for MySect (ESDID 9), owned by the ED of MySect (ESDID 4). ENTRY
* exports it (binding scope 04).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 09 00 00 00 04 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 06 d4 a8 e2 85 83 a3 00 00

* The ER for ExtSym1 (ESDID 10), strong binding.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 0a 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 07 c5 a7 a3 e2 a8 94 f1 00

* The ER for ExtSym2 (ESDID 11), strong binding. It is the second operand of
* the same EXTRN statement.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 0b 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 07 c5 a7 a3 e2 a8 94 f2 00

* The ER for WeakSym (ESDID 12), weak binding.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 0c 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 01 04 20 00 00 00 00 07 e6 85 81 92 e2 a8 94 00

* The LD for Other (ESDID 13), owned by the ED of Other (ESDID 6). It is the
* second entry point of the ENTRY statement (binding scope 04).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 0d 00 00 00 06 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 05 d6 a3 88 85 99 00 00 00

* The LD for NotExp (ESDID 14), owned by the ED of NotExp (ESDID 8). It is only
* named in the END statement, whose operands are ignored for GOFF, so it is not
* exported: binding scope 01 (section).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 0e 00 00 00 08 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 01 20 00 00 00 00 06 d5 96 a3 c5 a7 97 00 00

* Remarks after the operands (or after an operation without operands) are
* ignored: they must not become part of a symbol name, produce extra symbols or
* cause an error. The name field of EXTRN/WXTRN/ENTRY may hold an optional
* sequence symbol, which does not define a label.
* The operands of END are ignored for GOFF; only ENTRY exports a symbol.
MySect   CSECT    This is a remark
         EXTRN ExtSym1,ExtSym2   This is a remark
.SEQ     WXTRN WeakSym   This is a remark
Other    CSECT
.SEQ2    ENTRY MySect,Other      This is a remark
NotExp   CSECT
         END   NotExp+4,ASM      This is a remark
