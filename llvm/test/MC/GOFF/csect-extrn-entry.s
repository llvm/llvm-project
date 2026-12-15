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

* The LD for MySect (ESDID 5), owned by the ED (ESDID 4). ENTRY/END export it.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 05 00 00 00 04 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 06 d4 a8 e2 85 83 a3 00 00

* The ER for ExtSym (ESDID 6), strong binding.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 06 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 06 c5 a7 a3 e2 a8 94 00 00

* The ER for WeakSym (ESDID 7), weak binding.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 07 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 01 04 20 00 00 00 00 07 e6 85 81 92 e2 a8 94 00

MySect   CSECT
         EXTRN ExtSym
         WXTRN WeakSym
         ENTRY MySect
         END   MySect
