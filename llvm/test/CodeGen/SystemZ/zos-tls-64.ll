; Test 64-bit z/OS thread-local storage: the access sequence that calls
; __tls_get_addr, and the TLS storage and descriptor emitted for each
; thread_local variable.
;
; RUN: llc < %s -mtriple=s390x-ibm-zos | FileCheck %s

declare nonnull ptr @llvm.threadlocal.address.p0(ptr nonnull)

@x = hidden thread_local global i32 1, align 4
@y = external thread_local global i32, align 4

define signext i32 @getX() {
; CHECK-LABEL: getX DS 0H
; Get table entry for tlsgetaddr:
; CHECK:         llgt 1,1208
; CHECK-NEXT:    lg 1,88(1)
; CHECK-NEXT:    lg 1,8(1)
; CHECK-NEXT:    llgf 2,1096(1)
; Pass the address of the descriptor of x, then call __tls_get_addr.
; CHECK-NEXT:    lgr 8,5
; CHECK-NEXT:    lg 1,0(5)
; CHECK-NEXT:    lg 9,136(2)
; CHECK-NEXT:    lg 10,128(2)
; CHECK-NEXT:    lgr 6,9
; CHECK-NEXT:    lgr 5,10
; CHECK-NEXT:    basr 7,6
; CHECK-NEXT:    bcr 0,0
; Same for y:
; CHECK-NEXT:    lg 1,8(8)
; CHECK-NEXT:    lgr 8,3
; CHECK-NEXT:    lgr 6,9
; CHECK-NEXT:    lgr 5,10
; CHECK-NEXT:    basr 7,6
; CHECK-NEXT:    bcr 0,0
; CHECK-NEXT:    l 0,0(3)
; CHECK-NEXT:    a 0,0(8)
; CHECK-NEXT:    lgfr 3,0
entry:
  %0 = tail call align 4 ptr @llvm.threadlocal.address.p0(ptr align 4 @x)
  %1 = load i32, ptr %0, align 4
  %2 = tail call align 4 ptr @llvm.threadlocal.address.p0(ptr align 4 @y)
  %3 = load i32, ptr %2, align 4
  %add = add nsw i32 %3, %1
  ret i32 %add
}

; The initial value of x is in the TLS storage x@tls@, and has a sort key of 150.
; CHECK:      x@tls@ CSECT
; CHECK-NEXT: C_WSA64 CATTR ALIGN(2),FILL(0),DEFLOAD,NOTEXECUTABLE,RMODE(64),PRIORITY
; CHECK-NEXT: (150),PART(x@tls@)
; CHECK-NEXT: x@tls@ XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(SECTION)
; CHECK-NEXT: * 0x1
; CHECK-NEXT: DC XL4'00000001'

; The descriptor x holds the module id and the offset of x@tls@ from the
; start of the TLS area.
; CHECK:      x CSECT
; CHECK-NEXT: C_WSA64 CATTR ALIGN(2),FILL(0),DEFLOAD,NOTEXECUTABLE,RMODE(64),PART(x)
; CHECK-NEXT: x XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(LIBRARY)
; CHECK-NEXT: DC AD(@@TLS@MOD@ID)
; CHECK-NEXT: DC AD(x@tls@-@@TLS@BEGIN)

; The ADA holds the addresses of the descriptors.
; CHECK:      * Offset 0 pointer to data symbol x
; CHECK-NEXT: DC AD(x)
; CHECK-NEXT: * Offset 8 pointer to data symbol y
; CHECK-NEXT: DC AD(y)

; External symbols the test refers to (only y here).
; CHECK:      C_WSA64 CATTR PART(@@TLS@MOD@ID)
; CHECK-NEXT: @@TLS@MOD@ID XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(EXPORT)
; CHECK-NEXT: C_WSA64 CATTR PRIORITY(101),PART(@@TLS@BEGIN)
; CHECK-NEXT: @@TLS@BEGIN XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(EXPORT)
; CHECK-NEXT: C_WSA64 CATTR PART(y)
; CHECK-NEXT: y XATTR LINKAGE(XPLINK),REFERENCE(DATA),SCOPE(EXPORT)
