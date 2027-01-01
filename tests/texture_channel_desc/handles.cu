// handles.cu: what cudaGetChannelDesc answers for handles that are not arrays of the runtime, or no longer, each case in a process of its
// own (a case that crashes the process shows as its signal): an array freed with cudaFreeArray (first, or after others were made), a
// mipmapped array, a level of a mipmapped array and one after the mipmapped array is freed, memory of cudaMalloc, of the host and of
// cudaMallocHost, a texture object and an array of the driver, live and destroyed. A line has the case, the error, the desc (0x5a first)
// and the last error, or the signal.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static void ask(const char* what, const void* handle) {
  cudaChannelFormatDesc d;
  memset(&d, 0x5a, sizeof d);
  const int e = (int)cudaGetChannelDesc(&d, (cudaArray_const_t)handle);
  printf("%s %d %d,%d,%d,%d,%d last %d\n", what, e, d.x, d.y, d.z, d.w, (int)d.f, (int)cudaGetLastError());
}
static const cudaChannelFormatDesc f4 = cudaCreateChannelDesc<float4>(), h2 = cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat);
static void run(int c) {
  cudaFree(0);
  cudaArray_t a = nullptr, b = nullptr;
  switch (c) {
    case 0: cudaMallocArray(&a, &f4, 8, 8); ask("live_array", a); break;
    case 1: cudaMallocArray(&a, &f4, 8, 8); cudaFreeArray(a); ask("freed_first_array", a); break;
    case 2: {
      cudaArray_t keep[8];
      for (auto& k : keep) cudaMallocArray(&k, &h2, 16, 4);
      cudaMallocArray(&a, &f4, 8, 8);
      cudaFreeArray(a);
      ask("freed_array_among_others", a);
      break;
    }
    case 3: cudaMallocArray(&a, &f4, 8, 8); cudaFreeArray(a); cudaMallocArray(&b, &h2, 8, 8); ask("freed_handle_after_new", a); break;
    case 4: {
      cudaMipmappedArray_t m = nullptr;
      cudaMallocMipmappedArray(&m, &h2, make_cudaExtent(16, 16, 0), 3, 0);
      ask("mipmapped_handle", m);
      break;
    }
    case 5: {
      cudaMipmappedArray_t m = nullptr;
      cudaMallocMipmappedArray(&m, &h2, make_cudaExtent(16, 16, 0), 3, 0);
      cudaGetMipmappedArrayLevel(&a, m, 1);
      ask("mipmap_level1", a);
      break;
    }
    case 6: {
      cudaMipmappedArray_t m = nullptr;
      cudaMallocMipmappedArray(&m, &h2, make_cudaExtent(16, 16, 0), 3, 0);
      cudaGetMipmappedArrayLevel(&a, m, 1);
      cudaFreeMipmappedArray(m);
      ask("level_after_mipmap_freed", a);
      break;
    }
    case 7: { void* p = nullptr; cudaMalloc(&p, 4096); ask("device_memory", p); break; }
    case 8: { void* p = nullptr; cudaMallocHost(&p, 4096); ask("pinned_host_memory", p); break; }
    case 9: { static char host[4096]; ask("host_memory", host); break; }
    case 10: {
      cudaMallocArray(&b, &h2, 8, 8);
      cudaResourceDesc r;
      memset(&r, 0, sizeof r);
      r.resType = cudaResourceTypeArray, r.res.array.array = b;
      cudaTextureDesc t;
      memset(&t, 0, sizeof t);
      cudaTextureObject_t o = 0;
      cudaCreateTextureObject(&o, &r, &t, nullptr);
      ask("texture_object_value", (const void*)o);
      break;
    }
    case 11: {
      CUarray da = nullptr;
      CUDA_ARRAY_DESCRIPTOR dd = {8, 4, CU_AD_FORMAT_UNSIGNED_INT16, 2};
      cuArrayCreate(&da, &dd);
      ask("driver_array", da);
      break;
    }
    case 12: {
      CUarray da = nullptr;
      CUDA_ARRAY_DESCRIPTOR dd = {8, 4, CU_AD_FORMAT_UNSIGNED_INT16, 2};
      cuArrayCreate(&da, &dd);
      cuArrayDestroy(da);
      ask("driver_array_destroyed", da);
      break;
    }
    default: ask("small_integer_1", (const void*)1); break;
  }
}
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  for (int c = 0; c < 14; c++) {
    const pid_t child = fork();
    if (child == 0) {
      cuInit(0);
      run(c);
      _exit(0);
    }
    int status = 0;
    waitpid(child, &status, 0);
    if (WIFSIGNALED(status)) printf("case%d signal %d\n", c, WTERMSIG(status));
    else if (WEXITSTATUS(status)) printf("case%d exit %d\n", c, WEXITSTATUS(status));
  }
  printf("done\n");
  return 0;
}
