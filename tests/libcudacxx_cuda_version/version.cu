// SPDX-License-Identifier: Apache-2.0
// <cuda/version> alone, in a kernel and on the host: CCCL_VERSION and its major, minor and patch numbers, how many of the 82 feature
// macros __cccl_lib_* that <cuda/std/version> can define are defined, and a hash of all their values (tests/libcudacxx_version has each).
// The same source for nvcc and for the emulator.
// version IN OUT: IN has 256 numbers of 8 bytes; OUT gets 2 x 6 words of 8 bytes for each: those of the kernel, then those of the host.
#include <cuda/version>
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#ifdef FAULT_STD_VER  // a C++20 build would define those of C++20 too
#define __cccl_lib_atomic_ref 202603L
#endif
__host__ __device__ inline void words(uint64_t x, uint64_t* o) {
  constexpr int defined = 0
#ifdef __cccl_lib_addressof_constexpr
  + 1
#endif
#ifdef __cccl_lib_apply
  + 1
#endif
#ifdef __cccl_lib_array_constexpr
  + 1
#endif
#ifdef __cccl_lib_as_const
  + 1
#endif
#ifdef __cccl_lib_atomic_flag_test
  + 1
#endif
#ifdef __cccl_lib_atomic_float
  + 1
#endif
#ifdef __cccl_lib_atomic_is_always_lock_free
  + 1
#endif
#ifdef __cccl_lib_atomic_lock_free_type_aliases
  + 1
#endif
#ifdef __cccl_lib_atomic_ref
  + 1
#endif
#ifdef __cccl_lib_atomic_value_initialization
  + 1
#endif
#ifdef __cccl_lib_atomic_wait
  + 1
#endif
#ifdef __cccl_lib_barrier
  + 1
#endif
#ifdef __cccl_lib_bind_front
  + 1
#endif
#ifdef __cccl_lib_bit_cast
  + 1
#endif
#ifdef __cccl_lib_bitops
  + 1
#endif
#ifdef __cccl_lib_bool_constant
  + 1
#endif
#ifdef __cccl_lib_bounded_array_traits
  + 1
#endif
#ifdef __cccl_lib_byte
  + 1
#endif
#ifdef __cccl_lib_byteswap
  + 1
#endif
#ifdef __cccl_lib_char8_t
  + 1
#endif
#ifdef __cccl_lib_chrono
  + 1
#endif
#ifdef __cccl_lib_chrono_udls
  + 1
#endif
#ifdef __cccl_lib_clamp
  + 1
#endif
#ifdef __cccl_lib_complex_udls
  + 1
#endif
#ifdef __cccl_lib_concepts
  + 1
#endif
#ifdef __cccl_lib_constexpr_complex
  + 1
#endif
#ifdef __cccl_lib_constexpr_functional
  + 1
#endif
#ifdef __cccl_lib_destroying_delete
  + 1
#endif
#ifdef __cccl_lib_endian
  + 1
#endif
#ifdef __cccl_lib_exchange_function
  + 1
#endif
#ifdef __cccl_lib_expected
  + 1
#endif
#ifdef __cccl_lib_forward_like
  + 1
#endif
#ifdef __cccl_lib_gcd_lcm
  + 1
#endif
#ifdef __cccl_lib_has_unique_object_representations
  + 1
#endif
#ifdef __cccl_lib_hypot
  + 1
#endif
#ifdef __cccl_lib_integer_comparison_functions
  + 1
#endif
#ifdef __cccl_lib_integer_sequence
  + 1
#endif
#ifdef __cccl_lib_integral_constant_callable
  + 1
#endif
#ifdef __cccl_lib_invoke
  + 1
#endif
#ifdef __cccl_lib_invoke_r
  + 1
#endif
#ifdef __cccl_lib_is_aggregate
  + 1
#endif
#ifdef __cccl_lib_is_constant_evaluated
  + 1
#endif
#ifdef __cccl_lib_is_final
  + 1
#endif
#ifdef __cccl_lib_is_invocable
  + 1
#endif
#ifdef __cccl_lib_is_layout_compatible
  + 1
#endif
#ifdef __cccl_lib_is_nothrow_convertible
  + 1
#endif
#ifdef __cccl_lib_is_null_pointer
  + 1
#endif
#ifdef __cccl_lib_is_pointer_interconvertible
  + 1
#endif
#ifdef __cccl_lib_is_scoped_enum
  + 1
#endif
#ifdef __cccl_lib_is_swappable
  + 1
#endif
#ifdef __cccl_lib_is_virtual_base_of
  + 1
#endif
#ifdef __cccl_lib_launder
  + 1
#endif
#ifdef __cccl_lib_logical_traits
  + 1
#endif
#ifdef __cccl_lib_make_from_tuple
  + 1
#endif
#ifdef __cccl_lib_make_reverse_iterator
  + 1
#endif
#ifdef __cccl_lib_math_constants
  + 1
#endif
#ifdef __cccl_lib_mdspan
  + 1
#endif
#ifdef __cccl_lib_not_fn
  + 1
#endif
#ifdef __cccl_lib_null_iterators
  + 1
#endif
#ifdef __cccl_lib_optional
  + 1
#endif
#ifdef __cccl_lib_reference_from_temporary
  + 1
#endif
#ifdef __cccl_lib_result_of_sfinae
  + 1
#endif
#ifdef __cccl_lib_robust_nonmodifying_seq_ops
  + 1
#endif
#ifdef __cccl_lib_saturation_arithmetic
  + 1
#endif
#ifdef __cccl_lib_shift
  + 1
#endif
#ifdef __cccl_lib_source_location
  + 1
#endif
#ifdef __cccl_lib_span
  + 1
#endif
#ifdef __cccl_lib_string_view
  + 1
#endif
#ifdef __cccl_lib_submdspan
  + 1
#endif
#ifdef __cccl_lib_to_address
  + 1
#endif
#ifdef __cccl_lib_to_array
  + 1
#endif
#ifdef __cccl_lib_to_underlying
  + 1
#endif
#ifdef __cccl_lib_transformation_trait_aliases
  + 1
#endif
#ifdef __cccl_lib_transparent_operators
  + 1
#endif
#ifdef __cccl_lib_tuple_element_t
  + 1
#endif
#ifdef __cccl_lib_tuples_by_type
  + 1
#endif
#ifdef __cccl_lib_type_identity
  + 1
#endif
#ifdef __cccl_lib_type_trait_variable_templates
  + 1
#endif
#ifdef __cccl_lib_unreachable
  + 1
#endif
#ifdef __cccl_lib_unwrap_ref
  + 1
#endif
#ifdef __cccl_lib_variant
  + 1
#endif
#ifdef __cccl_lib_void_t
  + 1
#endif
  ;
  uint64_t h = 14695981039346656037u;
#ifdef __cccl_lib_addressof_constexpr
  h = h * 1000003u + uint64_t(__cccl_lib_addressof_constexpr);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_apply
  h = h * 1000003u + uint64_t(__cccl_lib_apply);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_array_constexpr
  h = h * 1000003u + uint64_t(__cccl_lib_array_constexpr);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_as_const
  h = h * 1000003u + uint64_t(__cccl_lib_as_const);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_flag_test
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_flag_test);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_float
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_float);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_is_always_lock_free
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_is_always_lock_free);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_lock_free_type_aliases
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_lock_free_type_aliases);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_ref
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_ref);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_value_initialization
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_value_initialization);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_atomic_wait
  h = h * 1000003u + uint64_t(__cccl_lib_atomic_wait);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_barrier
  h = h * 1000003u + uint64_t(__cccl_lib_barrier);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_bind_front
  h = h * 1000003u + uint64_t(__cccl_lib_bind_front);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_bit_cast
  h = h * 1000003u + uint64_t(__cccl_lib_bit_cast);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_bitops
  h = h * 1000003u + uint64_t(__cccl_lib_bitops);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_bool_constant
  h = h * 1000003u + uint64_t(__cccl_lib_bool_constant);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_bounded_array_traits
  h = h * 1000003u + uint64_t(__cccl_lib_bounded_array_traits);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_byte
  h = h * 1000003u + uint64_t(__cccl_lib_byte);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_byteswap
  h = h * 1000003u + uint64_t(__cccl_lib_byteswap);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_char8_t
  h = h * 1000003u + uint64_t(__cccl_lib_char8_t);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_chrono
  h = h * 1000003u + uint64_t(__cccl_lib_chrono);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_chrono_udls
  h = h * 1000003u + uint64_t(__cccl_lib_chrono_udls);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_clamp
  h = h * 1000003u + uint64_t(__cccl_lib_clamp);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_complex_udls
  h = h * 1000003u + uint64_t(__cccl_lib_complex_udls);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_concepts
  h = h * 1000003u + uint64_t(__cccl_lib_concepts);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_constexpr_complex
  h = h * 1000003u + uint64_t(__cccl_lib_constexpr_complex);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_constexpr_functional
  h = h * 1000003u + uint64_t(__cccl_lib_constexpr_functional);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_destroying_delete
  h = h * 1000003u + uint64_t(__cccl_lib_destroying_delete);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_endian
  h = h * 1000003u + uint64_t(__cccl_lib_endian);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_exchange_function
  h = h * 1000003u + uint64_t(__cccl_lib_exchange_function);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_expected
  h = h * 1000003u + uint64_t(__cccl_lib_expected);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_forward_like
  h = h * 1000003u + uint64_t(__cccl_lib_forward_like);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_gcd_lcm
  h = h * 1000003u + uint64_t(__cccl_lib_gcd_lcm);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_has_unique_object_representations
  h = h * 1000003u + uint64_t(__cccl_lib_has_unique_object_representations);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_hypot
  h = h * 1000003u + uint64_t(__cccl_lib_hypot);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_integer_comparison_functions
  h = h * 1000003u + uint64_t(__cccl_lib_integer_comparison_functions);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_integer_sequence
  h = h * 1000003u + uint64_t(__cccl_lib_integer_sequence);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_integral_constant_callable
  h = h * 1000003u + uint64_t(__cccl_lib_integral_constant_callable);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_invoke
  h = h * 1000003u + uint64_t(__cccl_lib_invoke);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_invoke_r
  h = h * 1000003u + uint64_t(__cccl_lib_invoke_r);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_aggregate
  h = h * 1000003u + uint64_t(__cccl_lib_is_aggregate);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_constant_evaluated
  h = h * 1000003u + uint64_t(__cccl_lib_is_constant_evaluated);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_final
  h = h * 1000003u + uint64_t(__cccl_lib_is_final);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_invocable
  h = h * 1000003u + uint64_t(__cccl_lib_is_invocable);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_layout_compatible
  h = h * 1000003u + uint64_t(__cccl_lib_is_layout_compatible);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_nothrow_convertible
  h = h * 1000003u + uint64_t(__cccl_lib_is_nothrow_convertible);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_null_pointer
  h = h * 1000003u + uint64_t(__cccl_lib_is_null_pointer);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_pointer_interconvertible
  h = h * 1000003u + uint64_t(__cccl_lib_is_pointer_interconvertible);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_scoped_enum
  h = h * 1000003u + uint64_t(__cccl_lib_is_scoped_enum);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_swappable
  h = h * 1000003u + uint64_t(__cccl_lib_is_swappable);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_is_virtual_base_of
  h = h * 1000003u + uint64_t(__cccl_lib_is_virtual_base_of);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_launder
  h = h * 1000003u + uint64_t(__cccl_lib_launder);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_logical_traits
  h = h * 1000003u + uint64_t(__cccl_lib_logical_traits);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_make_from_tuple
  h = h * 1000003u + uint64_t(__cccl_lib_make_from_tuple);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_make_reverse_iterator
  h = h * 1000003u + uint64_t(__cccl_lib_make_reverse_iterator);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_math_constants
  h = h * 1000003u + uint64_t(__cccl_lib_math_constants);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_mdspan
  h = h * 1000003u + uint64_t(__cccl_lib_mdspan);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_not_fn
  h = h * 1000003u + uint64_t(__cccl_lib_not_fn);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_null_iterators
  h = h * 1000003u + uint64_t(__cccl_lib_null_iterators);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_optional
  h = h * 1000003u + uint64_t(__cccl_lib_optional);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_reference_from_temporary
  h = h * 1000003u + uint64_t(__cccl_lib_reference_from_temporary);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_result_of_sfinae
  h = h * 1000003u + uint64_t(__cccl_lib_result_of_sfinae);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_robust_nonmodifying_seq_ops
  h = h * 1000003u + uint64_t(__cccl_lib_robust_nonmodifying_seq_ops);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_saturation_arithmetic
  h = h * 1000003u + uint64_t(__cccl_lib_saturation_arithmetic);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_shift
  h = h * 1000003u + uint64_t(__cccl_lib_shift);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_source_location
  h = h * 1000003u + uint64_t(__cccl_lib_source_location);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_span
  h = h * 1000003u + uint64_t(__cccl_lib_span);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_string_view
  h = h * 1000003u + uint64_t(__cccl_lib_string_view);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_submdspan
  h = h * 1000003u + uint64_t(__cccl_lib_submdspan);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_to_address
  h = h * 1000003u + uint64_t(__cccl_lib_to_address);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_to_array
  h = h * 1000003u + uint64_t(__cccl_lib_to_array);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_to_underlying
  h = h * 1000003u + uint64_t(__cccl_lib_to_underlying);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_transformation_trait_aliases
  h = h * 1000003u + uint64_t(__cccl_lib_transformation_trait_aliases);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_transparent_operators
  h = h * 1000003u + uint64_t(__cccl_lib_transparent_operators);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_tuple_element_t
  h = h * 1000003u + uint64_t(__cccl_lib_tuple_element_t);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_tuples_by_type
  h = h * 1000003u + uint64_t(__cccl_lib_tuples_by_type);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_type_identity
  h = h * 1000003u + uint64_t(__cccl_lib_type_identity);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_type_trait_variable_templates
  h = h * 1000003u + uint64_t(__cccl_lib_type_trait_variable_templates);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_unreachable
  h = h * 1000003u + uint64_t(__cccl_lib_unreachable);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_unwrap_ref
  h = h * 1000003u + uint64_t(__cccl_lib_unwrap_ref);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_variant
  h = h * 1000003u + uint64_t(__cccl_lib_variant);
#else
  h = h * 1000003u;
#endif
#ifdef __cccl_lib_void_t
  h = h * 1000003u + uint64_t(__cccl_lib_void_t);
#else
  h = h * 1000003u;
#endif
  o[0] = CCCL_VERSION; o[1] = CCCL_MAJOR_VERSION; o[2] = CCCL_MINOR_VERSION; o[3] = CCCL_PATCH_VERSION; o[4] = uint64_t(defined); o[5] = h ^ x;
}
struct Kernel { __device__ void operator()(const uint64_t* in, uint64_t* out) const { const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x; words(in[r], out + 12 * r); } };
constexpr uint32_t kRows = 256;
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t *in, *out; FILE *from = std::fopen(argv[1], "rb"), *to = std::fopen(argv[2], "wb"); std::vector<uint64_t> x(kRows), h(kRows * 12);
  if (!from || !to || std::fread(x.data(), 8, kRows, from) != kRows || cudaMalloc(&in, kRows * 8) || cudaMalloc(&out, kRows * 96) || cudaMemcpy(in, x.data(), kRows * 8, cudaMemcpyHostToDevice) || cudaMemset(out, 0xC3, kRows * 96)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<kRows>(), cuda::grid_dims(1)), Kernel{}, (const uint64_t*)in, out); stream.sync();
  if (cudaMemcpy(h.data(), out, kRows * 96, cudaMemcpyDeviceToHost)) return 1;
  for (uint32_t r = 0; r < kRows; ++r) words(x[r], h.data() + 12 * r + 6);
  if (std::fwrite(h.data(), 8, kRows * 12, to) != kRows * 12) return 1;
  return std::fclose(to);
}
