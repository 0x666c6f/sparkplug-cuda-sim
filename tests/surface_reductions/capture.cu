// SPDX-License-Identifier: Apache-2.0
// GB10 capture behind emu::surface::reduce: every sured.b form that ptxas 13.5 takes for sm_121a, as inline PTX.
// Generated. nvcc -std=c++17 -arch=sm_121a capture.cu. Without arguments it prints every probe that does not trap;
// "capture FORM PROBE" runs one probe alone, for those that trap (the process then ends with error 700).
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "probes.inc"

__global__ void k0(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.u32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k1(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.u32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k2(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.u32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k3(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.u32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k4(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.u32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k5(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.u32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k6(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.u32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k7(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.u32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k8(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.u32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k9(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.s32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k10(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.s32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k11(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.1d.s32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k12(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.s32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k13(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.s32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k14(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.2d.s32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k15(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.s32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k16(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.s32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k17(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.add.3d.s32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k18(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.1d.u64.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k19(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.1d.u64.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k20(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.1d.u64.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k21(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.2d.u64.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k22(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.2d.u64.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k23(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.2d.u64.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k24(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.3d.u64.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k25(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.3d.u64.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k26(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.add.3d.u64.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k27(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.u32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k28(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.u32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k29(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.u32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k30(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.u32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k31(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.u32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k32(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.u32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k33(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.u32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k34(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.u32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k35(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.u32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k36(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.s32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k37(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.s32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k38(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.1d.s32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k39(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.s32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k40(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.s32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k41(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.2d.s32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k42(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.s32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k43(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.s32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k44(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.min.3d.s32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k45(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.u64.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k46(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.u64.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k47(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.u64.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k48(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.u64.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k49(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.u64.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k50(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.u64.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k51(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.u64.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k52(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.u64.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k53(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.u64.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k54(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.s64.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k55(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.s64.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k56(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.1d.s64.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k57(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.s64.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k58(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.s64.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k59(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.2d.s64.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k60(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.s64.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k61(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.s64.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k62(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.min.3d.s64.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k63(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.u32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k64(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.u32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k65(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.u32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k66(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.u32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k67(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.u32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k68(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.u32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k69(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.u32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k70(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.u32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k71(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.u32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k72(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.s32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k73(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.s32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k74(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.1d.s32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k75(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.s32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k76(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.s32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k77(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.2d.s32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k78(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.s32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k79(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.s32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k80(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.max.3d.s32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k81(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.u64.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k82(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.u64.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k83(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.u64.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k84(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.u64.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k85(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.u64.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k86(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.u64.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k87(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.u64.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k88(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.u64.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k89(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.u64.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k90(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.s64.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k91(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.s64.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k92(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.1d.s64.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "l"(value) : "memory");
}
__global__ void k93(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.s64.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k94(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.s64.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k95(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.2d.s64.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "l"(value) : "memory");
}
__global__ void k96(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.s64.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k97(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.s64.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k98(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned long long value = (unsigned long long)v;
  asm volatile("sured.b.max.3d.s64.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "l"(value) : "memory");
}
__global__ void k99(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.1d.b32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k100(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.1d.b32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k101(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.1d.b32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k102(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.2d.b32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k103(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.2d.b32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k104(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.2d.b32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k105(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.3d.b32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k106(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.3d.b32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k107(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.and.3d.b32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k108(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.1d.b32.trap [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k109(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.1d.b32.clamp [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k110(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.1d.b32.zero [%0, {%1}], %2;" : : "l"(s), "r"(x), "r"(value) : "memory");
}
__global__ void k111(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.2d.b32.trap [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k112(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.2d.b32.clamp [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k113(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.2d.b32.zero [%0, {%1, %2}], %3;" : : "l"(s), "r"(x), "r"(y), "r"(value) : "memory");
}
__global__ void k114(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.3d.b32.trap [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k115(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.3d.b32.clamp [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
__global__ void k116(cudaSurfaceObject_t s, int x, int y, int z, unsigned long long v) {
  unsigned value = (unsigned)v;
  asm volatile("sured.b.or.3d.b32.zero [%0, {%1, %2, %3, %4}], %5;" : : "l"(s), "r"(x), "r"(y), "r"(z), "r"(0), "r"(value) : "memory");
}
typedef void (*Kernel)(cudaSurfaceObject_t, int, int, int, unsigned long long);
static const Kernel kKernels[] = {k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17, k18, k19, k20, k21, k22, k23, k24, k25, k26, k27, k28, k29, k30, k31, k32, k33, k34, k35, k36, k37, k38, k39, k40, k41, k42, k43, k44, k45, k46, k47, k48, k49, k50, k51, k52, k53, k54, k55, k56, k57, k58, k59, k60, k61, k62, k63, k64, k65, k66, k67, k68, k69, k70, k71, k72, k73, k74, k75, k76, k77, k78, k79, k80, k81, k82, k83, k84, k85, k86, k87, k88, k89, k90, k91, k92, k93, k94, k95, k96, k97, k98, k99, k100, k101, k102, k103, k104, k105, k106, k107, k108, k109, k110, k111, k112, k113, k114, k115, k116};

static void check(cudaError_t e, int line) {
  if (e != cudaSuccess) { std::printf(" cuda_err=%d line=%d\n", int(e), line); std::exit(e == cudaErrorIllegalAddress ? 70 : 1); }
}
#define CHECK(x) check((x), __LINE__)

static void one(int f, int p) {
  const Form& form = kForms[f];
  Probe list[6];
  probes(form.geometry, list);
  const Probe& probe = list[p];
  const int bytes = form.bits / 8, n = cells(form.geometry);
  const int h = form.geometry >= 2 ? kHeight : 1, d = form.geometry >= 3 ? kDepth : 1;
  cudaChannelFormatDesc desc = cudaCreateChannelDesc(32, bytes == 8 ? 32 : 0, 0, 0, cudaChannelFormatKindUnsigned);
  cudaArray_t a = nullptr;
  CHECK(cudaMalloc3DArray(&a, &desc, make_cudaExtent(kWidth, form.geometry >= 2 ? h : 0, form.geometry >= 3 ? d : 0), cudaArraySurfaceLoadStore));
  unsigned long long host[16];
  unsigned char raw[16 * 8];
  for (int i = 0; i < n; ++i) host[i] = seed(form.bits, i), std::memcpy(raw + i * bytes, &host[i], bytes);
  cudaMemcpy3DParms in{};
  in.srcPtr = make_cudaPitchedPtr(raw, kWidth * bytes, kWidth, h);
  in.dstArray = a;
  in.extent = make_cudaExtent(kWidth, h, d);
  in.kind = cudaMemcpyHostToDevice;
  CHECK(cudaMemcpy3D(&in));
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeArray;
  r.res.array.array = a;
  cudaSurfaceObject_t s = 0;
  CHECK(cudaCreateSurfaceObject(&s, &r));
  std::printf("form=%s probe=%s", form.name, probe.name);
  std::fflush(stdout);
  kKernels[f]<<<1, 1>>>(s, probe.x * bytes, probe.y, probe.z, probe.operand);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  cudaMemcpy3DParms out{};
  out.srcArray = a;
  out.dstPtr = make_cudaPitchedPtr(raw, kWidth * bytes, kWidth, h);
  out.extent = make_cudaExtent(kWidth, h, d);
  out.kind = cudaMemcpyDeviceToHost;
  CHECK(cudaMemcpy3D(&out));
  std::printf(" cuda_err=0 array=");
  for (int i = 0; i < n; ++i) {
    unsigned long long v = 0;
    std::memcpy(&v, raw + i * bytes, bytes);
    std::printf(bytes == 8 ? "%s%016llx" : "%s%08llx", i ? "," : "", v);
  }
  std::printf("\n");
  CHECK(cudaDestroySurfaceObject(s));
  CHECK(cudaFreeArray(a));
}

int main(int argc, char** argv) {
  const int forms = int(sizeof kForms / sizeof kForms[0]);
  if (argc == 3) { one(std::atoi(argv[1]), std::atoi(argv[2])); return 0; }
  if (argc != 1) return 2;
  for (int f = 0; f < forms; ++f) {
    Probe list[6];
    const int n = probes(kForms[f].geometry, list);
    for (int p = 0; p < n; ++p)
      if (kForms[f].mode != cudaBoundaryModeTrap || p < 2) one(f, p);
      else std::printf("trap form=%d probe=%d\n", f, p);  // the run script runs these alone
  }
  return 0;
}
