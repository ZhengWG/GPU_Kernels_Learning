cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 90)
endif()
project(gpu_kernels_learning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_executable(vector_add kernels/basics/vector_add/vector_add.cu)
target_compile_definitions(vector_add PRIVATE GKL_STANDALONE)
target_include_directories(vector_add PRIVATE "${PROJECT_SOURCE_DIR}")
target_compile_options(vector_add PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>)
