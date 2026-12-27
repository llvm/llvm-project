// An enum that C and C++ code share. C++ gives it an operator+; C cannot.
enum Color { Cyan, Magenta, Yellow };

#ifdef __cplusplus
extern "C" {
#endif
// Defined by the C++ code, so they have the C++ code's type.
extern enum Color g_k1, g_k2;
int c_frame(enum Color a, enum Color b);
#ifdef __cplusplus
}
#endif
