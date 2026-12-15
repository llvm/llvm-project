#pragma once

#include <vector>

struct CxxPair {
  int first;
  int second;
  CxxPair(int a, int b) : first(a), second(b) {}
  int sum() const { return first + second; }
};

inline std::vector<int> makeVector() { return {1, 2, 3}; }
