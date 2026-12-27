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
// DIL has no built-in `+` for a scoped enum.
Rank operator+(Rank l, Rank r) { return Rank(int(l) | int(r)); }

// A class with member operators, and a class with a non-member operator.
struct Meter {
  int v;
  Meter operator+(int r) const { return {v + r}; }
  Meter operator-() const { return {-v}; }
};
struct Inch {
  int v;
};
Inch operator-(Inch l, const Inch &r) { return {l.v - r.v}; }
// A class that the built-in `&&` rejects, and an operator&& that takes it.
struct Flag {};
bool operator&&(bool l, Flag r) { return l; }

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
  Rank rsum = r1 + r2;
  Meter m{1};
  Meter msum = m + 1, mneg = -m;
  Inch in1{3}, in2{1};
  Inch idiff = in1 - in2;
  Flag f;
  bool fand = true && f;
  int sum = int(wsum) + int(wunary) + wnot + rlt + wand + i + j + int(ksum) +
            int(wref) + use_inlined_candidates() + int(rsum) + msum.v + mneg.v +
            idiff.v + fand;
  return sum + c_frame(k1, k2); // Set a breakpoint here
}
