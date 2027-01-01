// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -fsyntax-only -verify %s

// expected-no-diagnostics

struct MyStruct {
  int Value;

  int operator+() { return Value; }
  int operator-() { return -Value; }
  int operator~() { return ~Value; }
  bool operator!() { return !Value; }
  int operator*() { return Value; }
  int operator&() { return Value; }

  int operator+(int R) { return Value + R; }
  int operator-(int R) { return Value - R; }
  int operator*(int R) { return Value * R; }
  int operator/(int R) { return Value / R; }
  int operator%(int R) { return Value % R; }
  int operator&(int R) { return Value & R; }
  int operator|(int R) { return Value | R; }
  int operator^(int R) { return Value ^ R; }
  bool operator==(int R) { return Value == R; }
  bool operator!=(int R) { return Value != R; }
  bool operator<(int R) { return Value < R; }
  bool operator<=(int R) { return Value <= R; }
  bool operator>(int R) { return Value > R; }
  bool operator>=(int R) { return Value >= R; }
  bool operator&&(bool R) { return Value && R; }
  bool operator||(bool R) { return Value || R; }
  int operator,(int R) { return R; }
  int operator[](int R) { return Value + R; }
  int operator()(int R) { return Value + R; }
};

class MyClass {
  int Value;
  int operator+(int R) { return Value + R; }
};

int test(MyStruct S, int R, bool B, MyClass C) {
  int Result = (S + R) + (S - R) + (S * R) + (S / R) + (S % R);
  Result += (S & R) + (S | R) + (S ^ R);
  Result += (S == R) + (S != R) + (S < R) + (S <= R) + (S > R) + (S >= R);
  Result += (S && B) + (S || B) + (S, R) + S[R] + S(R);
  Result += C + R;
  return Result;
}
