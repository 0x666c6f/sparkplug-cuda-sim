// GB10 evidence probe for the suld.b/sust.b cache-operator spellings (EMU-SURF-CACHE-OP-GB10-EVIDENCE-01).
// capture.cu is what gen.py writes. "probe bundle" first runs each .trap form of one b32 register at the place after
// the row in a child process of its own (the fault ends that context), then every form on 16-byte texels.
#include <sys/wait.h>
#include <unistd.h>
#define main capture_main
#include "capture.cu"
#undef main
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2 || std::strcmp(argv[1], "bundle")) return 2;
  std::vector<int> traps;
  for (int f = 0; f < int(sizeof kForms / sizeof kForms[0]); f++)
    if (kForms[f].mode == 0 && kForms[f].n == 1 && kForms[f].bits == 32) traps.push_back(f);
  for (int f : traps) {
    std::fflush(stdout);
    const pid_t child = fork();
    if (child == 0) {
      char number[16];
      std::snprintf(number, sizeof number, "%d", f);
      char* args[] = {argv[0], (char*)"trap", number, nullptr};
      std::exit(capture_main(3, args));
    }
    int status = 0;
    waitpid(child, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status)) std::printf("trap child %d status %d\n", f, status);
  }
  std::fflush(stdout);
  char* args[] = {argv[0], (char*)"16", nullptr};
  return capture_main(2, args);
}
