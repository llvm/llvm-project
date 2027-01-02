#include <fcntl.h>
#include <pthread.h>
#include <string.h>
#include <unistd.h>

static pthread_t g_main_thread;
static const char *g_ready_path;

// Make the calling thread wait in vfork. The parent of a vfork waits in the
// kernel until the child exits or execs, and SIGSTOP does not end that wait,
// so the thread cannot stop. The child creates the ready file to tell the test
// that it is running, and then runs until the parent is gone.
static void hold(void) {
  pid_t parent = getpid();
  if (vfork() == 0) {
    close(open(g_ready_path, O_CREAT | O_WRONLY, 0600));
    while (getppid() == parent)
      usleep(1000);
    _exit(0);
  }
}

static void *hold_alone(void *arg) {
  // Wait for the main thread to exit, so that this thread is the only one
  // left.
  pthread_join(g_main_thread, NULL);
  hold();
  return NULL;
}

static void *wait_for_signals(void *arg) {
  for (;;)
    pause();
  return NULL;
}

int main(int argc, char **argv) {
  g_ready_path = argv[1];
  pthread_t thread;
  if (argc > 2 && strcmp(argv[2], "hold-main") == 0) {
    // Start another thread, which SIGSTOP can stop, and hold the main thread.
    pthread_create(&thread, NULL, wait_for_signals, NULL);
    hold();
    return 0;
  }
  g_main_thread = pthread_self();
  pthread_create(&thread, NULL, hold_alone, NULL);
  pthread_exit(NULL);
}
