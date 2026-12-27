cmake_minimum_required(VERSION 3.18)
project(tgoe_phase2a LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# sm_80+ requirement
set(CMAKE_CUDA_ARCHITECTURES 80)

add_executable(tgoe_phase2a src/main.cu)
target_include_directories(tgoe_phase2a PRIVATE include)
target_compile_options(tgoe_phase2a PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)
enable_testing()
add_test(NAME tgoe_phase2a COMMAND tgoe_phase2a)