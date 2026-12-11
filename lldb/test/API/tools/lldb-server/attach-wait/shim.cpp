#include "attach.h"
#include <cstdio>

#ifdef _WIN32
#include <windows.h>

#include <string>

int main() {
  HANDLE job = CreateJobObjectW(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if (!job ||
      !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits,
                               sizeof(limits)) ||
      !AssignProcessToJobObject(job, GetCurrentProcess())) {
    fprintf(stderr, "failed to set up the job: error %lu\n", GetLastError());
    return 1;
  }

  const wchar_t *args = GetCommandLineW();
  bool quoted = false;
  for (; *args && (quoted || (*args != L' ' && *args != L'\t')); ++args)
    if (*args == L'"')
      quoted = !quoted;
  while (*args == L' ' || *args == L'\t')
    ++args;
  std::wstring command_line = args;

  STARTUPINFOW startup_info = {};
  startup_info.cb = sizeof(startup_info);
  PROCESS_INFORMATION process_info = {};
  if (!CreateProcessW(nullptr, &command_line[0], nullptr, nullptr, TRUE, 0,
                      nullptr, nullptr, &startup_info, &process_info)) {
    fprintf(stderr, "CreateProcess failed: error %lu\n", GetLastError());
    return 1;
  }
  WaitForSingleObject(process_info.hProcess, INFINITE);
  DWORD exit_code = 1;
  GetExitCodeProcess(process_info.hProcess, &exit_code);
  return exit_code;
}
#else
#include <unistd.h>

int main(int argc, char *argv[]) {
  lldb_enable_attach();
  execvp(argv[1], argv+1);
  perror("execlp");
  return 1;
}
#endif
