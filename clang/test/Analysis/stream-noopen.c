// RUN: %clang_analyze_cc1 -verify %s \
// RUN:   -analyzer-checker=core \
// RUN:   -analyzer-checker=unix.Stream \
// RUN:   -analyzer-checker=debug.ExprInspection

#include "Inputs/system-header-simulator.h"

void clang_analyzer_eval(int);

const char *WBuf = "123456789";
char RBuf[10];

void test_freopen(FILE *F) {
  FILE *F1= freopen("xxx", "w", F);
  if (F1) {
    clang_analyzer_eval(feof(F1)); // expected-warning {{FALSE}}
    fclose(F);
  } else {
    fgetc(F); // expected-warning{{Stream might be invalid}}
  }
}

void test_fread(FILE *F) {
  size_t Ret = fread(RBuf, 1, 10, F);
  if (Ret == 10) {
    clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
  } else {
    clang_analyzer_eval(feof(F)); // expected-warning {{TRUE}} expected-warning {{FALSE}}
  }
}

void test_fwrite(FILE *F) {
  fwrite(WBuf, 1, 10, F);
  clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
}

void test_fgetc(FILE *F) {
  int Ret = fgetc(F);
  if (Ret != EOF) {
    clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
  } else {
    clang_analyzer_eval(feof(F)); // expected-warning {{TRUE}} expected-warning {{FALSE}}
  }
}

void test_fputc(FILE *F) {
  fputc('a', F);
  clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
}

void test_fgets(char *Buf, int N, FILE *F) {
  char *Ret = fgets(Buf, N, F);
  if (Ret) {
    clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
  } else {
    clang_analyzer_eval(feof(F)); // expected-warning {{TRUE}} expected-warning {{FALSE}}
  }
}

void test_fputs(char *Buf, FILE *F) {
  int Ret = fputs(Buf, F);
  clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
}

void test_ungetc(FILE *F) {
  ungetc('X', F);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void test_fclose(FILE *F) {
  fclose(F);
  fgetc(F); // expected-warning {{Use of a stream that might be already closed}}
}

void test_fseek(FILE *F) {
  fseek(F, SEEK_SET, 1);
  clang_analyzer_eval(feof(F)); // expected-warning {{FALSE}}
}

void check_fgetpos(FILE *F) {
  fpos_t Pos;
  fgetpos(F, &Pos);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void check_fsetpos(FILE *F) {
  fpos_t Pos;
  fgetpos(F, &Pos);
  fsetpos(F, &Pos);
  clang_analyzer_eval(ferror(F)); // expected-warning {{FALSE}}
}

void check_ftell(FILE *F) {
  ftell(F);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void test_rewind(FILE *F) {
  rewind(F);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void test_fflush(FILE *F) {
  fflush(F);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void test_feof(FILE *F) {
  feof(F);
  clang_analyzer_eval(feof(F)); // expected-warning {{UNKNOWN}}
}

void test_ferror(FILE *F) {
  ferror(F);
  clang_analyzer_eval(ferror(F)); // expected-warning {{UNKNOWN}}
}

void test_clearerr(FILE *F) {
  clearerr(F);
  clang_analyzer_eval(ferror(F)); // expected-warning {{FALSE}}
}

void test_fileno(FILE *F) {
  int A = fileno(F);
  clang_analyzer_eval(ferror(F)); // expected-warning {{UNKNOWN}}
}
