# suq.width, suq.height and suq.depth through tools/inline_ptx.py, against GB10 gate job 2502.
fixture_tests(NAMES ptx_surface_suq_width ptx_surface_suq_height ptx_surface_suq_depth)
foreach(part width height depth)
  add_test(NAME ptx_surface_suq_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_surface_query/check.py" suq_${part}
    "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(ptx_surface_suq_${part} PROPERTIES TIMEOUT 420)
endforeach()
