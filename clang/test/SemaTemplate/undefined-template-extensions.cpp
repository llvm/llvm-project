// RUN: %clang_cc1 -triple x86_64-linux-gnu -fenable-matrix -fsyntax-only -verify=x64 -std=c++14 %s
// RUN: %clang_cc1 -triple i686-windows-msvc -fsyntax-only -verify=win32 -std=c++14 -DWIN32 %s
// RUN: %clang_cc1 -triple x86_64-apple-darwin -x objective-c++ -fsyntax-only -verify=objc -std=c++14 -DOBJC %s

// No declaration is suggested when the type is not printed in a form that the
// parser accepts as a template argument. These types depend on the target or
// on a language option; undefined-template.cpp has the others.
template <class T> struct X {
  static int value; // x64-note 2{{forward declaration of template entity is here}}
                    // win32-note@-1 2{{forward declaration of template entity is here}}
                    // objc-note@-2 {{forward declaration of template entity is here}}
};

#if defined(OBJC)
int selector_type() {
  return X<SEL>::value; // objc-warning{{instantiation of variable 'X<SEL *>::value' required here, but no definition is available}}
                        // objc-note@-1{{add an explicit instantiation declaration to suppress this warning if 'X<SEL *>::value' is explicitly instantiated in another translation unit}}
}
#elif !defined(WIN32)
int va_list_type() {
  return X<__builtin_va_list>::value; // x64-warning{{instantiation of variable 'X<__va_list_tag[1]>::value' required here, but no definition is available}}
                                      // x64-note@-1{{add an explicit instantiation declaration to suppress this warning if 'X<__va_list_tag[1]>::value' is explicitly instantiated in another translation unit}}
}

typedef float Matrix __attribute__((matrix_type(2, 2)));
int matrix_type() {
  return X<Matrix>::value; // x64-warning{{instantiation of variable 'X<float __attribute__((matrix_type(2, 2)))>::value' required here, but no definition is available}}
                           // x64-note@-1{{add an explicit instantiation declaration to suppress this warning if 'X<float __attribute__((matrix_type(2, 2)))>::value' is explicitly instantiated in another translation unit}}
}
#else
struct C {};

// The C calling convention is not the default for a member function here, and
// it is not printed.
typedef void (__cdecl C::*CDeclMember)();
int cdecl_member_pointer() {
  return X<CDeclMember>::value; // win32-warning{{instantiation of variable 'X<void (C::*)()>::value' required here, but no definition is available}}
                                // win32-note@-1{{add an explicit instantiation declaration to suppress this warning if 'X<void (C::*)()>::value' is explicitly instantiated in another translation unit}}
}

// The C calling convention is the default for a variadic member function.
int variadic_member_pointer() {
  return X<void (C::*)(int, ...)>::value; // win32-warning{{instantiation of variable 'X<void (C::*)(int, ...)>::value' required here, but no definition is available}}
                                          // win32-note@-1{{add an explicit instantiation declaration ('extern template int X<void (C::*)(int, ...)>::value;') to suppress this warning if 'X<void (C::*)(int, ...)>::value' is explicitly instantiated in another translation unit}}
}
#endif
