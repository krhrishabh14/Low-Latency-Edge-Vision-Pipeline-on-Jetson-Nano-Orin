cmake_minimum_required(VERSION 3.16)
project(EdgeVisionPipeline LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(edge_vision_pipeline src/inference_pipeline.cpp)
target_compile_options(edge_vision_pipeline PRIVATE -O3 -Wall -Wextra)
