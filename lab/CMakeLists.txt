# abl-lab: built against a llama.cpp tree (for Mistral 5 Nano: llamAmpere, which has the nemochonk architecture,
# run-time projection control vectors and llama_set_eval_callback).
#
#   cmake -S lab -B build -DLLAMA_SRC=/path/to/llama.cpp [-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ...]
#   cmake --build build --target abl-lab
cmake_minimum_required(VERSION 3.14)
project(abl-lab C CXX)

set(LLAMA_SRC "" CACHE PATH "llama.cpp source tree")
if (NOT LLAMA_SRC OR NOT EXISTS "${LLAMA_SRC}/CMakeLists.txt")
    message(FATAL_ERROR "set -DLLAMA_SRC=/path/to/llama.cpp")
endif()

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_SRC} llama EXCLUDE_FROM_ALL)

add_executable(abl-lab abl-lab.cpp)
target_compile_features(abl-lab PRIVATE cxx_std_17)
target_include_directories(abl-lab PRIVATE ${LLAMA_SRC}/vendor)
if (TARGET llama-common)
    target_link_libraries(abl-lab PRIVATE llama-common llama)
else()
    target_link_libraries(abl-lab PRIVATE common llama)
endif()
