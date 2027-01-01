# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_reduce_store_pointer "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_link_libraries(cg_reduce_store_pointer PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_reduce_store_pointer_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_reduce_store_pointer>" "${CMAKE_CURRENT_LIST_DIR}/gb10.bin")
set_tests_properties(cg_reduce_store_pointer_gb10 PROPERTIES TIMEOUT 90)
# The same replay from a relocated install of the package; it also makes the installed header store from rank 1, which must be refused.
if(PROJECT_NAME STREQUAL "cuda_emulator")
  add_test(NAME cg_reduce_store_pointer_installed COMMAND python3 -IB
    "${CMAKE_CURRENT_LIST_DIR}/check.py" --installed "${CMAKE_CURRENT_LIST_DIR}/gb10.bin"
    "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${CMAKE_CXX_COMPILER}" "$<CONFIG>")
  set_tests_properties(cg_reduce_store_pointer_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
endif()
