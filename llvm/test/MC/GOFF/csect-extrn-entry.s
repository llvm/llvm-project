* RUN: llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o - | \
* RUN:   od -Ax -tx1 -v | FileCheck --ignore-case %s
* REQUIRES: systemz-registered-target

* CSECT, EXTRN, WXTRN, ENTRY and END. HLASM names are case-insensitive and the
* spelling of the first occurrence is preserved.
*
* The operands of EXTRN and WXTRN are symbols or PART(symbol[,symbol...]), mixed
* in any order and number. A plain symbol is an external reference (ER) in the
* root SD. A PART symbol is an external data reference: it is associated with
* the ED (C_WSA64) of the main ADA, so it is written as a PR in that ED.
* The ESDIDs below include the ED C_WSA64 (5) and the ADA PR #S (6), which are
* created because of the PART operands.

* ESD record layout (80 bytes, 5 lines of od output, offsets are 0-based):
*  03 00 00 tt: prefix byte, record type (ESD), version, symbol type
*     tt = 00 SD, 01 ED, 02 LD, 03 PR, 04 ER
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

* The SD for Other (ESDID 7), a second control section.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 07 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 05 d6 a3 88 85 99 00 00 00

* The SD for NotExp (ESDID 9), a third control section.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 00 00 00 00 09 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 06 d5 96 a3 c5 a7 97 00 00

* The LD for MySect (ESDID 11), owned by the ED of MySect (ESDID 4). ENTRY
* exports it (binding scope 04).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 0b 00 00 00 04 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 06 d4 a8 e2 85 83 a3 00 00

* The ER for ExtSym1 (ESDID 12), strong binding, in the root SD (ESDID 1).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 0c 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 07 c5 a7 a3 e2 a8 94 f1 00

* The ER for ExtSym2 (ESDID 13), strong binding. It is the second operand of
* the same EXTRN statement.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 0d 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 07 c5 a7 a3 e2 a8 94 f2 00

* The PR for DataSym1 (ESDID 14), the first symbol of PART(DataSym1,DataSym2).
* An external data reference is a PR (record type 03) in the ED of the main
* ADA (ESDID 5), not an ER in the root SD.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 03 00 00 00 0e 00 00 00 05 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 03 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 01
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 24 00 00 00 00 08 c4 81 a3 81 e2 a8 94 f1

* The PR for DataSym2 (ESDID 15), the second symbol of the same PART operand.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 03 00 00 00 0f 00 00 00 05 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 03 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 01
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 24 00 00 00 00 08 c4 81 a3 81 e2 a8 94 f2

* The ER for ExtSym3 (ESDID 16): a plain operand after a PART operand.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 10 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 07 c5 a7 a3 e2 a8 94 f3 00

* The ER for WeakSym (ESDID 17), weak binding.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 04 00 00 00 11 00 00 00 01 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 01 04 20 00 00 00 00 07 e6 85 81 92 e2 a8 94 00

* The PR for WeakData (ESDID 18) in the ED of the main ADA, weak binding. WXTRN
* accepts PART operands as well.
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 03 00 00 00 12 00 00 00 05 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 03 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 01
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 01 04 24 00 00 00 00 08 e6 85 81 92 c4 81 a3 81

* The LD for Other (ESDID 19), owned by the ED of Other (ESDID 8). It is the
* second entry point of the ENTRY statement (binding scope 04).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 13 00 00 00 08 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 01 20 00 00 00 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 00 00 00 00 00 00 00 00 00 00 00 04 00 00 00
* CHECK-NEXT: {{([[:xdigit:]]{6})}} 00 04 20 00 00 00 00 05 d6 a3 88 85 99 00 00 00

* The LD for NotExp (ESDID 20), owned by the ED of NotExp (ESDID 10). It is only
* named in the END statement, whose operands are ignored for GOFF, so it is not
* exported: binding scope 01 (section).
* CHECK:      {{([[:xdigit:]]{6})}} 03 00 00 02 00 00 00 14 00 00 00 0a 00 00 00 00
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
         EXTRN ExtSym1,ExtSym2,PART(DataSym1,DataSym2),ExtSym3   This is a remark
.SEQ     WXTRN WeakSym,PART(WeakData)   This is a remark
Other    CSECT
.SEQ2    ENTRY MySect,Other      This is a remark
NotExp   CSECT
         END   NotExp+4,ASM      This is a remark
