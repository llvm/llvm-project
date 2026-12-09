#include <stdint.h>
#include <stdio.h>

// The GDB JIT interface.
typedef enum {
  JIT_NOACTION = 0,
  JIT_REGISTER_FN,
  JIT_UNREGISTER_FN
} jit_actions_t;
struct jit_code_entry {
  struct jit_code_entry *next_entry;
  struct jit_code_entry *prev_entry;
  const char *symfile_addr;
  uint64_t symfile_size;
};
struct jit_descriptor {
  uint32_t version;
  uint32_t action_flag;
  struct jit_code_entry *relevant_entry;
  struct jit_code_entry *first_entry;
};
void __attribute__((noinline)) __jit_debug_register_code(void) {
  __asm__ volatile("" ::: "memory");
}
struct jit_descriptor __jit_debug_descriptor = {1, JIT_NOACTION, 0, 0};

// The object is read into a static buffer, so that its address, which names
// the module that the debugger makes for it, is the same each time the program
// runs without ASLR.
static char jit_image[16384] __attribute__((aligned(4096)));
static struct jit_code_entry jit_entry;

void __attribute__((noinline)) registered(void) {
  __asm__ volatile("" ::: "memory"); // break here
}

int main(int argc, char **argv) {
  if (argc < 2)
    return 1;
  FILE *file = fopen(argv[1], "rb");
  if (!file)
    return 1;
  size_t size = fread(jit_image, 1, sizeof(jit_image), file);
  fclose(file);
  jit_entry.symfile_addr = jit_image;
  jit_entry.symfile_size = size;
  __jit_debug_descriptor.relevant_entry = &jit_entry;
  __jit_debug_descriptor.first_entry = &jit_entry;
  __jit_debug_descriptor.action_flag = JIT_REGISTER_FN;
  __jit_debug_register_code();
  registered();
  return 0;
}
