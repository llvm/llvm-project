#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

int main(int argc, char *argv[])
{
  if (argc >= 2) {
    std::string temp_path = std::string(argv[1]) + ".tmp";
    {
      std::ofstream temp_file(temp_path);
      temp_file << getpid();
    }
    std::rename(temp_path.c_str(), argv[1]);
  }
  // Wait to be attached.
  std::this_thread::sleep_for(std::chrono::minutes(1));
  return 0;
}
