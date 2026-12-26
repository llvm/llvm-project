// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -fsyntax-only -verify %s

struct MyStruct {
  void operator=(MyStruct R) {} // expected-error {{overloading 'operator=' is not allowed}}
  void operator=(float R) {} // expected-error {{overloading 'operator=' is not allowed}}
  void operator+=(int R) {} // expected-error {{overloading 'operator+=' is not allowed}}
  void operator-=(int R) {} // expected-error {{overloading 'operator-=' is not allowed}}
  void operator*=(int R) {} // expected-error {{overloading 'operator*=' is not allowed}}
  void operator/=(int R) {} // expected-error {{overloading 'operator/=' is not allowed}}
  void operator%=(int R) {} // expected-error {{overloading 'operator%=' is not allowed}}
  void operator<<=(int R) {} // expected-error {{overloading 'operator<<=' is not allowed}}
  void operator>>=(int R) {} // expected-error {{overloading 'operator>>=' is not allowed}}
  void operator&=(int R) {} // expected-error {{overloading 'operator&=' is not allowed}}
  void operator^=(int R) {} // expected-error {{overloading 'operator^=' is not allowed}}
  void operator|=(int R) {} // expected-error {{overloading 'operator|=' is not allowed}}
  void operator++() {} // expected-error {{overloading 'operator++' is not allowed}}
  void operator++(int) {} // expected-error {{overloading 'operator++' is not allowed}}
  void operator--() {} // expected-error {{overloading 'operator--' is not allowed}}
  void operator--(int) {} // expected-error {{overloading 'operator--' is not allowed}}
  void operator<<(int R) {} // expected-error {{overloading 'operator<<' is not allowed}}
  void operator>>(int R) {} // expected-error {{overloading 'operator>>' is not allowed}}
};

class MyClass {
  void operator=(MyClass R) {} // expected-error {{overloading 'operator=' is not allowed}}
};

template<typename T>
struct MyTemplateStruct {
  void operator=(T R) {} // expected-error {{overloading 'operator=' is not allowed}}
  void operator+=(T R) {} // expected-error {{overloading 'operator+=' is not allowed}}
};

float operator=(int I) { return (float)I; } // expected-error {{overloading 'operator=' is not allowed}}
void operator+=(MyStruct L, int R) {} // expected-error {{overloading 'operator+=' is not allowed}}
void operator-=(MyStruct L, int R) {} // expected-error {{overloading 'operator-=' is not allowed}}
void operator*=(MyStruct L, int R) {} // expected-error {{overloading 'operator*=' is not allowed}}
void operator/=(MyStruct L, int R) {} // expected-error {{overloading 'operator/=' is not allowed}}
void operator%=(MyStruct L, int R) {} // expected-error {{overloading 'operator%=' is not allowed}}
void operator<<=(MyStruct L, int R) {} // expected-error {{overloading 'operator<<=' is not allowed}}
void operator>>=(MyStruct L, int R) {} // expected-error {{overloading 'operator>>=' is not allowed}}
void operator&=(MyStruct L, int R) {} // expected-error {{overloading 'operator&=' is not allowed}}
void operator^=(MyStruct L, int R) {} // expected-error {{overloading 'operator^=' is not allowed}}
void operator|=(MyStruct L, int R) {} // expected-error {{overloading 'operator|=' is not allowed}}
int operator+(MyStruct L, int R) { return R; } // expected-error {{overloading non-member 'operator+' is not allowed}}
int operator-(int L, int R) { return L - R; } // expected-error {{overloading non-member 'operator-' is not allowed}}
int operator[](MyStruct L, int R) { return R; } // expected-error {{overloading non-member 'operator[]' is not allowed}}
int operator()(MyStruct L, int R) { return R; } // expected-error {{overloading non-member 'operator()' is not allowed}}

struct MyStruct2 {
  static int operator+(MyStruct2 L, int R) { return R; } // expected-error {{overloaded 'operator+' cannot be a static member function}}
  static int operator[](int R) { return R; } // expected-error {{overloaded 'operator[]' cannot be a static member function}}
  static int operator()(int R) { return R; } // expected-error {{overloaded 'operator()' cannot be a static member function}}
};
