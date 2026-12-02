* RUN: llvm-mc <%s --triple s390x-ibm-zos --filetype=obj -o - | \
* RUN:   od -An -tx1 -v | tr -d ' \n' > %t.hex
* RUN: FileCheck --ignore-case --check-prefix=TXT %s < %t.hex
* REQUIRES: systemz-registered-target
*
* DC CE (EBCDIC-1047) and DC CA (ASCII) character constants.
*
* CE'AB'     -> C1 C2
* CEL4'AB'   -> C1 C2 40 40  (padded right with EBCDIC blanks)
* CEL1'AB'   -> C1           (truncated on the right)
* CA'AB'     -> 41 42
* CAL4'AB'   -> 41 42 20 20  (padded right with ASCII blanks)
* 2CE'A'     -> C1 C1        (duplication factor)
* CE'A''B'   -> C1 7D C2     (doubled quote is a single quote)

CHARTEST CSECT
C_CODE64 CATTR ALIGN(3),FILL(0),READONLY,RMODE(64)
         DC CE'AB'
         DC CEL4'AB'
         DC CEL1'AB'
         DC CA'AB'
         DC CAL4'AB'
         DC 2CE'A'
         DC CE'A''B',CA'C'
* TXT: 031000000000000400000000000000000000000000000013c1c2c1c24040c1414241422020c1c1c17dc243
         END
