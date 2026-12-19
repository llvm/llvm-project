// The type_info classes the compiler refers to when it emits the RTTI of a
// class. They normally come from the C++ runtime library, which this module is
// linked without.
extern "C" {
void *_ZTVN10__cxxabiv117__class_type_infoE[4];
void *_ZTVN10__cxxabiv120__si_class_type_infoE[4];
void *_ZTVN10__cxxabiv121__vmi_class_type_infoE[4];
}

struct Shape {
  virtual int area() const { return 0; }
  int id = 1;
};

struct Circle : Shape {
  int area() const override { return 3; }
  int radius = 2;
};

namespace shapes {
struct Square : Shape {
  int area() const override { return 4; }
  int side = 2;
};
} // namespace shapes

struct First {
  virtual int first() const { return 1; }
  int a = 1;
};

struct Second {
  virtual int second() const { return 2; }
  int b = 2;
};

// The Second part of a Multi is not at the start of the object, so a Second
// pointer to it has to be adjusted to find the whole.
struct Multi : First, Second {
  int first() const override { return 10; }
  int second() const override { return 20; }
  int c = 3;
};

// The definitions make the compiler describe all of the classes above.
Circle g_circle;
shapes::Square g_square;
Multi g_multi;
Second *g_second = &g_multi;

int main() { return g_circle.area() + g_square.area() + g_second->second(); }
