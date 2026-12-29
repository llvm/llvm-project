// Explicit definitions of id, Class, and SEL, e.g., the ones in objc/objc.h,
// are reported like the implicit ones. Typedefs of them are not.

typedef struct objc_class *Class;
typedef struct objc_object {
  Class isa;
} *id;
typedef struct objc_selector *SEL;

typedef id MyID;
typedef Class MyClass;
typedef SEL MySEL;

void f(id a, Class b, SEL c, const id d, const Class e, const SEL g, MyID h,
       MyClass i, MySEL j);

// RUN: c-index-test -test-print-type %s | FileCheck %s
// id, Class, and SEL have typekind ObjCId, ObjCClass, and ObjCSel.
// CHECK: ParmDecl=a:{{.*}} [type=id] [typekind=ObjCId] [canonicaltype=id] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=b:{{.*}} [type=Class] [typekind=ObjCClass] [canonicaltype=Class] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=c:{{.*}} [type=SEL] [typekind=ObjCSel] [canonicaltype=SEL *] [canonicaltypekind=Pointer]
// CHECK: ParmDecl=d:{{.*}} [type=const id] [typekind=ObjCId] const [canonicaltype=const id] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=e:{{.*}} [type=const Class] [typekind=ObjCClass] const [canonicaltype=const Class] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=g:{{.*}} [type=const SEL] [typekind=ObjCSel] const [canonicaltype=SEL *const] [canonicaltypekind=Pointer]
// CHECK: ParmDecl=h:{{.*}} [type=MyID] [typekind=Typedef] [canonicaltype=id] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=i:{{.*}} [type=MyClass] [typekind=Typedef] [canonicaltype=Class] [canonicaltypekind=ObjCObjectPointer]
// CHECK: ParmDecl=j:{{.*}} [type=MySEL] [typekind=Typedef] [canonicaltype=SEL *] [canonicaltypekind=Pointer]
