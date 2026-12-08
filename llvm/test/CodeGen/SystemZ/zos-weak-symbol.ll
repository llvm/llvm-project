; RUN: llc -mtriple s390x-zos -filetype=obj < %s | obj2yaml | \
;          FileCheck --check-prefix=YAML %s
; RUN: llc -mtriple s390x-zos < %s | FileCheck --check-prefix=ASM %s

@vtable = weak_odr constant { [13 x ptr] } zeroinitializer

; YAML:        - SymbolType:      ESD_ST_PartReference
; YAML:          ESDID:           7
; YAML-NEXT:     ParentESDID:     6
; YAML-NEXT:     Length:          104
; YAML-NEXT:     NameSpace:       ESD_NS_Parts
; YAML-NEXT:     Amode:           ESD_AMODE_64
; YAML-NEXT:     Executable:      ESD_EXE_DATA
; YAML-NEXT:     BindingScope:    ESD_BSC_ImportExport
; YAML-NEXT:     LinkageType:     ESD_LT_XPLink
; YAML-NEXT:     Alignment:       ESD_ALIGN_Doubleword
; YAML-NEXT:     Name:            vtable

; ASM:      vtable CSECT
; ASM-NEXT: C_WSA64 CATTR ALIGN(3),FILL(0),DEFLOAD,NOTEXECUTABLE,RMODE(64),PART(vtab
; ASM-NEXT:                ble)
; ASM-NEXT: vtable XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(EXPORT)
; ASM-NEXT:           DS 0B
; ASM-NEXT:           DC 104XL1'00'
