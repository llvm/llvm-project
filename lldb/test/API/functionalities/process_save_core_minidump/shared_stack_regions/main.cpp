#include <pthread.h>
#include <sys/mman.h>

constexpr int num_threads = 2;
constexpr size_t stack_size = 64 * 1024;
pthread_barrier_t barrier;

void *wait_for_main(void *) {
  pthread_barrier_wait(&barrier);
  return nullptr;
}

int main() {
  pthread_barrier_init(&barrier, nullptr, num_threads + 1);

  // Carve every thread's stack out of a single mapping. glibc adds no guard
  // pages to user-provided stacks, so all the threads' stack pointers are in
  // the same memory region.
  char *stacks = static_cast<char *>(mmap(nullptr, num_threads * stack_size,
                                          PROT_READ | PROT_WRITE,
                                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));

  pthread_t threads[num_threads];
  for (int i = 0; i < num_threads; ++i) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstack(&attr, stacks + i * stack_size, stack_size);
    pthread_create(&threads[i], &attr, wait_for_main, nullptr);
    pthread_attr_destroy(&attr);
  }

  pthread_barrier_wait(&barrier); // break before join

  for (pthread_t &t : threads)
    pthread_join(t, nullptr);
  munmap(stacks, num_threads * stack_size);
  return 0;
}
