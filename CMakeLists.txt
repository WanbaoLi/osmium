cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.
project("osmium" C CXX)
include(CheckIncludeFileCXX)

### osmium version
set(OSMIUM_VERSION_MAJOR 1)
set(OSMIUM_VERSION_MINOR 0)
set(OSMIUM_VERSION_PATCH 0)
set(OSMIUM_VERSION_BASE "${OSMIUM_VERSION_MAJOR}.${OSMIUM_VERSION_MINOR}.${OSMIUM_VERSION_PATCH}")

# whether this is a development/nightly build
# set this to OFF when making a release from a release tag (vX.Y.Z)
# ref: https://github.com/ggml-org/ggml/discussions/1579
option(OSMIUM_BUILD_IS_DEV "llama: dev build" ON)

if (OSMIUM_BUILD_IS_DEV)
    set(OSMIUM_VERSION "${OSMIUM_VERSION_BASE}-dev")
else()
    # TODO: check that the current commit is tagged correctly according to the version specified above
    set(OSMIUM_VERSION "${OSMIUM_VERSION_BASE}")
endif()

message(STATUS "osmium version: ${OSMIUM_VERSION}")

#set(CMAKE_WARN_DEPRECATED YES)
set(CMAKE_WARN_UNUSED_CLI YES)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

message("CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")

# Add path to modules
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(OSMIUM_STANDALONE ON)

    include(git-vars)
else()
    set(OSMIUM_STANDALONE OFF)
endif()

option(OSMIUM_USE_SYSTEM_GGML "Use system libggml" OFF)

option(OSMIUM_WASM_MEM64 "llama: use 64-bit memory in WASM builds" ON)

if (EMSCRIPTEN)
    set(BUILD_SHARED_LIBS_DEFAULT OFF)

    # Use 64-bit memory to support backend_get_memory queries
    # TODO: analyze performance impact, see https://spidermonkey.dev/blog/2025/01/15/is-memory64-actually-worth-using
    if (OSMIUM_WASM_MEM64)
      add_compile_options("-sMEMORY64=1")
      add_link_options("-sMEMORY64=1")
    endif()
    add_link_options("-sALLOW_MEMORY_GROWTH=1")

    option(OSMIUM_WASM_SINGLE_FILE "llama: embed WASM inside the generated llama.js" OFF)
    option(OSMIUM_BUILD_HTML "llama: build HTML file" ON)
    if (OSMIUM_BUILD_HTML)
        set(CMAKE_EXECUTABLE_SUFFIX ".html")
    endif()
else()
    if (MINGW)
        set(BUILD_SHARED_LIBS_DEFAULT OFF)
    else()
        set(BUILD_SHARED_LIBS_DEFAULT ON)
    endif()
endif()

option(BUILD_SHARED_LIBS "build shared libraries" ${BUILD_SHARED_LIBS_DEFAULT})

if (WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

if (MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:/bigobj>")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/bigobj>")
endif()

if (OSMIUM_STANDALONE)
    # enable parallel builds for msbuild
    list(APPEND CMAKE_VS_GLOBALS UseMultiToolTask=true)
    list(APPEND CMAKE_VS_GLOBALS EnforceProcessCountAcrossBuilds=true)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(OSMIUM_TOOLS_INSTALL_DEFAULT OFF)
else()
    set(OSMIUM_TOOLS_INSTALL_DEFAULT ${OSMIUM_STANDALONE})
endif()

# subprocess spawning isn't a supported/sandbox-friendly operation on mobile OSes or in WASM
if (CMAKE_SYSTEM_NAME STREQUAL "iOS" OR CMAKE_SYSTEM_NAME STREQUAL "Android" OR ANDROID
        OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten" OR EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "WASI")
    set(OSMIUM_SUBPROCESS_DEFAULT OFF)
else()
    set(OSMIUM_SUBPROCESS_DEFAULT ON)
endif()

#
# option list
#

# debug
option(OSMIUM_ALL_WARNINGS           "llama: enable all compiler warnings"                   ON)
option(OSMIUM_ALL_WARNINGS_3RD_PARTY "llama: enable all compiler warnings in 3rd party libs" OFF)

# build
option(OSMIUM_FATAL_WARNINGS "llama: enable -Werror flag" OFF)

# sanitizers
option(OSMIUM_SANITIZE_THREAD    "llama: enable thread sanitizer"    OFF)
option(OSMIUM_SANITIZE_ADDRESS   "llama: enable address sanitizer"   OFF)
option(OSMIUM_SANITIZE_UNDEFINED "llama: enable undefined sanitizer" OFF)

# utils
option(OSMIUM_BUILD_COMMON "llama: build common utils library" ${OSMIUM_STANDALONE})

# extra artifacts
option(OSMIUM_BUILD_TESTS     "llama: build tests"                                                                ${OSMIUM_STANDALONE})
option(OSMIUM_BUILD_TOOLS     "llama: build tools"                                                                ${OSMIUM_STANDALONE})
option(OSMIUM_BUILD_EXAMPLES  "llama: build examples"                                                             ${OSMIUM_STANDALONE})
option(OSMIUM_BUILD_SERVER    "llama: build server example"                                                       ${OSMIUM_STANDALONE})
option(OSMIUM_BUILD_APP       "llama: build the unified binary"                                                   ${OSMIUM_STANDALONE})
option(OSMIUM_BUILD_UI        "llama: build Llama Chat, the embedded chat app, for server"                         OFF)
option(OSMIUM_USE_PREBUILT_UI "llama: use prebuilt UI from HF Bucket when available" ON)
option(OSMIUM_CONNECT         "llama: include the osmium-connect tool (downloads a prebuilt binary)"               OFF)

option(OSMIUM_TOOLS_INSTALL "llama: install tools" ${OSMIUM_TOOLS_INSTALL_DEFAULT})
option(OSMIUM_TESTS_INSTALL "llama: install tests" ON)

# 3rd party libs
option(OSMIUM_OPENSSL    "llama: use openssl to support HTTPS" ON)
option(OSMIUM_SUBPROCESS "osmium-common: use subprocess, required by server tools and server router mode" ${OSMIUM_SUBPROCESS_DEFAULT})
option(OSMIUM_LLGUIDANCE "osmium-common: include LLGuidance library for structured output in common utils" OFF)


# Required for relocatable CMake package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-info.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/common.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/win-app.cmake)

if (NOT DEFINED OSMIUM_BUILD_NUMBER)
    set(OSMIUM_BUILD_NUMBER        ${BUILD_NUMBER})
endif()
if (NOT DEFINED OSMIUM_BUILD_COMMIT)
    set(OSMIUM_BUILD_COMMIT        ${BUILD_COMMIT})
endif()

# override ggml options
set(GGML_ALL_WARNINGS   ${OSMIUM_ALL_WARNINGS})
set(GGML_FATAL_WARNINGS ${OSMIUM_FATAL_WARNINGS})

# change the default for these ggml options
if (NOT DEFINED GGML_LLAMAFILE)
    set(GGML_LLAMAFILE_DEFAULT ON)
endif()

if (NOT DEFINED GGML_CUDA_GRAPHS)
    set(GGML_CUDA_GRAPHS_DEFAULT ON)
endif()

# transition helpers
function (osmium_option_depr TYPE OLD)
    if (${OLD})
        set(NEW "${ARGV2}")
        if(NEW)
            message(${TYPE} "${OLD} is deprecated, use ${NEW} instead")
            set(${NEW} ON PARENT_SCOPE)
        else()
            message(${TYPE} "${OLD} is deprecated and will be ignored")
        endif()
    endif()
endfunction()

osmium_option_depr(FATAL_ERROR OSMIUM_CUBLAS              GGML_CUDA)
osmium_option_depr(WARNING     OSMIUM_CUDA                GGML_CUDA)
osmium_option_depr(WARNING     OSMIUM_METAL               GGML_METAL)
osmium_option_depr(WARNING     OSMIUM_METAL_EMBED_LIBRARY GGML_METAL_EMBED_LIBRARY)
osmium_option_depr(WARNING     OSMIUM_NATIVE              GGML_NATIVE)
osmium_option_depr(WARNING     OSMIUM_RPC                 GGML_RPC)
osmium_option_depr(WARNING     OSMIUM_SYCL                GGML_SYCL)
osmium_option_depr(WARNING     OSMIUM_SYCL_F16            GGML_SYCL_F16)
osmium_option_depr(WARNING     OSMIUM_CANN                GGML_CANN)
osmium_option_depr(WARNING     OSMIUM_CURL)

include("cmake/license.cmake")
license_add_file("osmium" "LICENSE")

#
# compile options
#

# clang stores the modification time of the precompiled header sources inside the
# header and rejects it when they differ, so the timestamp is left out of it
add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:C,Clang,IntelLLVM>:SHELL:-Xclang -fno-pch-timestamp>"
    "$<$<COMPILE_LANG_AND_ID:CXX,Clang,IntelLLVM>:SHELL:-Xclang -fno-pch-timestamp>")

#
# 3rd-party
#

if (OSMIUM_USE_SYSTEM_GGML)
    message(STATUS "Using system-provided libggml, skipping ggml build")
    find_package(ggml REQUIRED)
    add_library(ggml ALIAS ggml::ggml)
endif()

if (NOT TARGET ggml AND NOT OSMIUM_USE_SYSTEM_GGML)
    set(GGML_BUILD_NUMBER ${OSMIUM_BUILD_NUMBER})
    set(GGML_BUILD_COMMIT ${OSMIUM_BUILD_COMMIT})
    add_subdirectory(ggml)
    # ... otherwise assume ggml is added by a parent CMakeLists.txt
endif()

#
# build the library
#

add_subdirectory(src)

#
# utils, programs, examples and tests
#

add_subdirectory(vendor)

if (OSMIUM_BUILD_COMMON)
    add_subdirectory(common)
endif()

if (OSMIUM_BUILD_COMMON AND OSMIUM_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

# Standalone libmtmd build without pulling in the rest of the tools/ tree.
# Useful when packaging just the mtmd library for language bindings (e.g. an
# Apple XCFramework, or a WASM build). When the full tools build is enabled,
# mtmd is already built by the tools/ subdirectory above; this hook only fires
# when OSMIUM_BUILD_TOOLS is OFF to avoid double-adding the target.
option(OSMIUM_BUILD_MTMD "llama: build tools/mtmd library standalone" OFF)
if (OSMIUM_BUILD_MTMD AND NOT (OSMIUM_BUILD_COMMON AND OSMIUM_BUILD_TOOLS))
    add_subdirectory(tools/mtmd)
endif()

osmium_apply_app_manifests()

#
# install
#

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(OSMIUM_INCLUDE_INSTALL_DIR ${CMAKE_INSTALL_INCLUDEDIR} CACHE PATH "Location of header  files")
set(OSMIUM_LIB_INSTALL_DIR     ${CMAKE_INSTALL_LIBDIR}     CACHE PATH "Location of library files")
set(OSMIUM_BIN_INSTALL_DIR     ${CMAKE_INSTALL_BINDIR}     CACHE PATH "Location of binary  files")

set(OSMIUM_PUBLIC_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/osmium.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/osmium-cpp.h)

set_target_properties(osmium
    PROPERTIES
        PUBLIC_HEADER "${OSMIUM_PUBLIC_HEADERS}")

install(TARGETS osmium LIBRARY PUBLIC_HEADER)

if (OSMIUM_BUILD_COMMON)
    install(TARGETS osmium-common LIBRARY)
endif()

configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/osmium-config.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/osmium-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/osmium
    PATH_VARS OSMIUM_INCLUDE_INSTALL_DIR
              OSMIUM_LIB_INSTALL_DIR
              OSMIUM_BIN_INSTALL_DIR )

write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/osmium-config-version.cmake
        VERSION ${OSMIUM_VERSION}
    COMPATIBILITY SameMajorVersion)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/osmium-config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/osmium-config-version.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/osmium)

configure_file(cmake/osmium.pc.in
        "${CMAKE_CURRENT_BINARY_DIR}/osmium.pc"
        @ONLY)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/osmium.pc"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
