cmake_minimum_required(VERSION 3.24)
if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()
project(seidan_vision LANGUAGES C CXX)

# Standalone CPU-only static build of seidan-vision.exe (MIT).
# Kept separate from root CMakeLists.txt so its pinned llama.cpp (mtmd/glm5v)
# does not collide with the engine's pinned ggml targets.
if(CMAKE_HOST_WIN32 AND CMAKE_GENERATOR MATCHES "^Ninja")
    set(ENV{VSLANG} 1033)
endif()

option(SEIDAN_VISION_PORTABLE "Build portable AVX2 CPU binary with static MSVC runtime" ON)
if(SEIDAN_VISION_PORTABLE AND MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SEIDAN_VISION_LLAMA_DIR "" CACHE PATH "Optional local llama.cpp checkout containing GLM5V mtmd support")
set(SEIDAN_VISION_LLAMA_REV "5c739a3cd770d333da3c3c21fd1e96f2881a6a66" CACHE STRING "Pinned llama.cpp revision for GLM5V vision")
set(SEIDAN_VISION_LLAMA_SHA256 "af2604753d81e6c34967ff85702df7650fd414067052c5bf653d69dab630822d" CACHE STRING "Expected SHA-256 of pinned llama.cpp archive")

if(SEIDAN_VISION_LLAMA_DIR AND EXISTS "${SEIDAN_VISION_LLAMA_DIR}/tools/mtmd/clip.cpp")
    set(_llama_src "${SEIDAN_VISION_LLAMA_DIR}")
else()
    include(FetchContent)
    FetchContent_Declare(
        seidan_vision_llama
        URL https://github.com/ggml-org/llama.cpp/archive/${SEIDAN_VISION_LLAMA_REV}.tar.gz
        URL_HASH SHA256=${SEIDAN_VISION_LLAMA_SHA256}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_GetProperties(seidan_vision_llama)
    if(NOT seidan_vision_llama_POPULATED)
        FetchContent_Populate(seidan_vision_llama)
    endif()
    set(_llama_src "${seidan_vision_llama_SOURCE_DIR}")
endif()

# Apply 1-line GLM5V dynamic image-token budget patch idempotently.
set(CLIP_CPP "${_llama_src}/tools/mtmd/clip.cpp")
include("${CMAKE_CURRENT_SOURCE_DIR}/patch_glm5v_clip.cmake")

# Static, CPU-only, zero external runtime DLLs (no CUDA, no OpenMP/vcomp140.dll, no curl/openssl).
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
foreach(flag LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_TOOLS
             LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_CURL LLAMA_OPENSSL LLAMA_SUBPROCESS)
    set(${flag} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
foreach(flag GGML_VULKAN GGML_HIP GGML_SYCL GGML_OPENCL GGML_METAL GGML_RPC GGML_BLAS)
    set(${flag} OFF CACHE BOOL "" FORCE)
endforeach()
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
if(SEIDAN_VISION_PORTABLE)
    set(GGML_AVX2 ON CACHE BOOL "" FORCE)
    set(GGML_FMA ON CACHE BOOL "" FORCE)
    set(GGML_F16C ON CACHE BOOL "" FORCE)
    set(GGML_BMI2 ON CACHE BOOL "" FORCE)
    set(GGML_AVX512 OFF CACHE BOOL "" FORCE)
    set(GGML_AVX512_VBMI OFF CACHE BOOL "" FORCE)
    set(GGML_AVX512_VNNI OFF CACHE BOOL "" FORCE)
    set(GGML_AVX512_BF16 OFF CACHE BOOL "" FORCE)
endif()

add_subdirectory("${_llama_src}" "${CMAKE_BINARY_DIR}/llama" EXCLUDE_FROM_ALL)

foreach(header include/llama.h ggml/include/gguf.h tools/mtmd/mtmd.h
               tools/mtmd/mtmd-helper.h vendor/nlohmann/json.hpp vendor/stb/stb_image.h)
    if(NOT EXISTS "${_llama_src}/${header}")
        message(FATAL_ERROR "Missing vision dependency header: ${_llama_src}/${header}")
    endif()
endforeach()

add_executable(seidan-vision "${CMAKE_CURRENT_SOURCE_DIR}/glm_vision.cpp")
target_include_directories(seidan-vision SYSTEM PRIVATE
    "${_llama_src}/include"
    "${_llama_src}/ggml/include"
    "${_llama_src}/tools/mtmd"
    "${_llama_src}/vendor"
    "${_llama_src}/vendor/stb")
target_link_libraries(seidan-vision PRIVATE mtmd llama ggml ggml-base)
if(MSVC)
    target_compile_options(seidan-vision PRIVATE /W4 /utf-8 /permissive-)
    target_compile_definitions(seidan-vision PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(seidan-vision PRIVATE -Wall -Wextra)
endif()
