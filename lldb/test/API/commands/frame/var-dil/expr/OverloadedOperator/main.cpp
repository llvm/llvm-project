// An enum with free operators: C++ calls them, so DIL must not apply its own.
#include "color.h"

enum Weekday { Mon, Tue, Wed, Thu, Fri, Sat, Sun };
Weekday operator+(Weekday l, Weekday r) {
  return Weekday((int(l) + int(r)) % 7);
}
// One function for each unary operator that DIL checks.
Weekday operator-(Weekday d) { return Weekday((7 - int(d)) % 7); }
Weekday operator+(Weekday d) { return d; }
Weekday operator~(Weekday d) { return Weekday(6 - int(d)); }
bool operator!(Weekday d) { return d == Sun; }
// A compound assignment whose left operand is not a class.
int &operator+=(int &l, Weekday r) { return l += 10 * int(r); }
// Logical operators. C++ calls them with both operands, without a short
// circuit.
bool operator&&(Weekday l, Weekday r) { return false; }
bool operator&&(bool l, Weekday r) { return true; }

// A scoped enum with one overloaded comparison operator.
enum class Rank { Low = 1, High = 2 };
bool operator<(Rank l, Rank r) { return int(l) > int(r); }

// The enum that color.h shares with C, with an operator+ that only C++ sees.
Color operator+(Color l, Color r) { return Color((int(l) + int(r)) % 3); }
Color g_k1 = Magenta, g_k2 = Yellow;

extern int use_inlined_candidates();

int main() {
  Weekday w0 = Mon, w1 = Sat, w2 = Thu;
  Weekday &wref = w1;
  Rank r1 = Rank::Low, r2 = Rank::High;
  Color k1 = Magenta, k2 = Yellow;
  int i = 1, j = 1;
  Weekday wsum = w1 + w2;
  Weekday wunary = -w1 + +w1 + ~w1;
  bool wnot = !w1;
  bool rlt = r1 < r2;
  bool wand = (w1 && w2) || (false && w0);
  i += w2;
  Color ksum = k1 + k2;
  int sum = int(wsum) + int(wunary) + wnot + rlt + wand + i + j + int(ksum) +
            int(wref) + use_inlined_candidates();
  return sum + c_frame(k1, k2); // Set a breakpoint here
}
