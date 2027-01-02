# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_memcpy_async_16b_single_tile LANGUAGES CXX)
find_package(cuda_emulator 0.2 CONFIG REQUIRED)
enable_testing()
include(replay.cmake)
