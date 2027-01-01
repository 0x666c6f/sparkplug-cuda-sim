cmake_minimum_required(VERSION 3.18)
project(texture_channel_desc_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(channel_desc_replay ../replay.cpp)
target_compile_features(channel_desc_replay PRIVATE cxx_std_17)
target_link_libraries(channel_desc_replay PRIVATE cuda_emulator::cuda_emulator)
