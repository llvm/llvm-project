#include "attach.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

volatile int release_child_flag = 0;

int main(int argc, char const *argv[])
{
  if (argc < 2) {
    fprintf(stderr, "Need pid filename.\n");
    return 2;
  }

    pid_t child = fork();
    if (child == -1)
    {
        perror("fork");
        return 1;
    }

    if (child > 0)
    { // parent
        // And wait for the child to finish it's work.
        int status = 0;
        pid_t wpid = wait(&status);
        if (wpid == -1)
        {
            perror("wait");
            return 5;
        }
        if (wpid != child)
        {
            fprintf(stderr, "wait() waited for wrong child\n");
            return 6;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
        {
            fprintf(stderr, "child did not exit correctly\n");
            return 7;
        }
    }
    else
    { // child
        lldb_enable_attach();

        // Let the test suite know the child's pid after enabling attach.
        size_t tmp_len = strlen(argv[1]) + sizeof(".tmp");
        char *tmp_path = (char *)malloc(tmp_len);
        if (tmp_path == NULL) {
          perror("malloc");
          return 8;
        }
        snprintf(tmp_path, tmp_len, "%s.tmp", argv[1]);

        FILE *pid_file = fopen(tmp_path, "w");
        if (pid_file == NULL) {
          perror("fopen");
          free(tmp_path);
          return 3;
        }

        fprintf(pid_file, "%d\n", getpid());
        if (fclose(pid_file) == EOF) {
          perror("fclose");
          free(tmp_path);
          return 4;
        }

        if (rename(tmp_path, argv[1]) == -1) {
          perror("rename");
          free(tmp_path);
          return 9;
        }
        free(tmp_path);

        while (! release_child_flag) // Wait for debugger to attach
            sleep(1);

        printf("Child's previous process group is: %d\n", getpgid(0));
        setpgid(0, 0); // Set breakpoint here
        printf("Child's process group set to: %d\n", getpgid(0));
    }

    return 0;
}
