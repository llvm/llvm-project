#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

static pthread_t g_main_thread;
static const char *g_ready_path;

static void *hold(void *arg) {
  // Leave this thread the only one in the process.
  pthread_join(g_main_thread, NULL);

  // The parent of a vfork waits in the kernel until the child exits or execs,
  // and SIGSTOP does not end that wait, so this thread cannot stop. The child
  // tells the test that it runs, and then runs until the parent is gone.
  pid_t parent = getpid();
  if (vfork() == 0) {
    close(open(g_ready_path, O_CREAT | O_WRONLY, 0600));
    while (getppid() == parent)
      usleep(1000);
    _exit(0);
  }
  return NULL;
}

int main(int argc, char **argv) {
  g_ready_path = argv[1];
  g_main_thread = pthread_self();
  pthread_t thread;
  pthread_create(&thread, NULL, hold, NULL);
  pthread_exit(NULL);
}
