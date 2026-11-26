set(TARGET osmium-ui)

set(OSMIUM_UI_HF_BUCKET "ggml-org/llama-ui" CACHE STRING "Hugging Face bucket name for prebuilt UI assets")
set(OSMIUM_UI_GZIP      ON                  CACHE BOOL   "Apply gzip compress to assets to save bandwidth")

# Backward compat: forward old var to new one
if(DEFINED OSMIUM_BUILD_WEBUI)
    set(OSMIUM_BUILD_UI ${OSMIUM_BUILD_WEBUI})
    message(DEPRECATION "OSMIUM_BUILD_WEBUI is deprecated, use OSMIUM_BUILD_UI instead")
endif()
if(DEFINED OSMIUM_USE_PREBUILT_WEBUI)
    set(OSMIUM_USE_PREBUILT_UI ${OSMIUM_USE_PREBUILT_WEBUI})
    message(DEPRECATION "OSMIUM_USE_PREBUILT_WEBUI is deprecated, use OSMIUM_USE_PREBUILT_UI instead")
endif()
if(DEFINED OSMIUM_WEBUI_HF_BUCKET)
    set(OSMIUM_UI_HF_BUCKET ${OSMIUM_WEBUI_HF_BUCKET})
    message(DEPRECATION "OSMIUM_WEBUI_HF_BUCKET is deprecated, use OSMIUM_UI_HF_BUCKET instead")
endif()

# Resolve HF asset version: explicit env var > derived from build number > unset
if(DEFINED ENV{HF_WEBUI_VERSION})
    set(HF_UI_VERSION "$ENV{HF_WEBUI_VERSION}")
    message(DEPRECATION "HF_WEBUI_VERSION env var is deprecated, use HF_UI_VERSION instead")
elseif(DEFINED ENV{HF_UI_VERSION})
    set(HF_UI_VERSION "$ENV{HF_UI_VERSION}")
elseif(DEFINED OSMIUM_BUILD_NUMBER)
    set(HF_UI_VERSION "b${OSMIUM_BUILD_NUMBER}")
else()
    set(HF_UI_VERSION "")
endif()

if(NOT "${HF_UI_VERSION}" STREQUAL "" AND NOT HF_UI_VERSION MATCHES "^[A-Za-z0-9._-]+$")
    message(FATAL_ERROR "UI: invalid HF_UI_VERSION='${HF_UI_VERSION}' - must match ^[A-Za-z0-9._-]+$")
endif()

set(UI_CPP "${CMAKE_CURRENT_BINARY_DIR}/ui.cpp")
set(UI_H   "${CMAKE_CURRENT_BINARY_DIR}/ui.h")

# Provision assets and generate ui.cpp/ui.h natively in CMake at build time.
# The generated sources are compiled by the regular target toolchain; no
# build-time host executable is needed (works in any cross-compile setup).
# The script uses copy_if_different semantics, so the library below only
# recompiles when the generated contents actually change.
add_custom_target(osmium-ui-assets ALL
    BYPRODUCTS ${UI_CPP} ${UI_H}
    COMMAND ${CMAKE_COMMAND}
        "-DUI_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DUI_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        "-DOSMIUM_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
        "-DOSMIUM_BUILD_NUMBER=${OSMIUM_BUILD_NUMBER}"
        "-DHF_BUCKET=${OSMIUM_UI_HF_BUCKET}"
        "-DHF_VERSION=${HF_UI_VERSION}"
        "-DHF_ENABLED=${OSMIUM_USE_PREBUILT_UI}"
        "-DBUILD_UI=${OSMIUM_BUILD_UI}"
        "-DOSMIUM_UI_GZIP=${OSMIUM_UI_GZIP}"
        -P "${PROJECT_SOURCE_DIR}/scripts/ui-assets.cmake"
    COMMENT "Provisioning UI assets"
    VERBATIM
)

set_source_files_properties(${UI_CPP} ${UI_H} PROPERTIES GENERATED TRUE)

add_library(${TARGET} STATIC ${UI_CPP} ${UI_H})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
add_dependencies(${TARGET} osmium-ui-assets)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PUBLIC
    ${CMAKE_CURRENT_BINARY_DIR}
)
