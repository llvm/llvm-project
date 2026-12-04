#ifndef CLASSES_H
#define CLASSES_H

class ClassWithMethods {
public:
  ClassWithMethods(int start) : m_value(start) {}
  int get() const { return m_value; }
  int add(int amount);
  static int s_static_member;

private:
  int m_value;
};

struct PointeeStruct {
  int q;
  int twice() const { return q * 2; }
};

struct StructWithPointer {
  PointeeStruct *inner;
};

#endif
