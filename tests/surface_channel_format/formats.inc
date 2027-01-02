// The formats asked, shared by capture.cu and consumer/consumer.cpp: 18 bit layouts by the 4 kinds CUDA's
// texture_types.h of the emulator has (signed, unsigned, float, none).
struct Bits { int x, y, z, w; };
static const Bits kBits[] = {
    {8, 0, 0, 0},   {8, 8, 0, 0},   {8, 8, 8, 0},    {8, 8, 8, 8},    {16, 0, 0, 0},  {16, 16, 0, 0},
    {16, 16, 16, 0}, {16, 16, 16, 16}, {32, 0, 0, 0}, {32, 32, 0, 0},  {32, 32, 32, 0}, {32, 32, 32, 32},
    {64, 0, 0, 0},  {8, 16, 0, 0},  {0, 0, 0, 0},    {0, 8, 0, 0},    {24, 0, 0, 0},  {32, 0, 32, 0},
};
static const cudaChannelFormatKind kKinds[] = {cudaChannelFormatKindSigned, cudaChannelFormatKindUnsigned,
                                               cudaChannelFormatKindFloat, cudaChannelFormatKindNone};
