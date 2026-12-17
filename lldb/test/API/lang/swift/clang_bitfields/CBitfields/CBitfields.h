typedef struct {
  unsigned int flags : 8;
  unsigned int count : 24;
  int value;
} WithBitfields;

typedef struct {
  int neg : 4;
  unsigned int top : 3;
  _Bool no : 1;
  _Bool yes : 1;
} MoreBitfields;

typedef struct {
  unsigned char bits : 3;
  char c;
  int value;
} WithPadding;

typedef union {
  struct {
    unsigned int a : 1;
    unsigned int b : 1;
  } bits;
  unsigned char raw;
} WithUnion;
