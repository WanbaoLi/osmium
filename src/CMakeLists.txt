osmium_add_compile_flags()

#
# libraries
#

# llama

file(GLOB OSMIUM_MODELS_SOURCES "models/*.cpp")

set(OSMIUM_CORE_SOURCES
    osmium.cpp
    osmium-adapter.cpp
    osmium-arch.cpp
    osmium-batch.cpp
    osmium-chat.cpp
    osmium-context.cpp
    osmium-cparams.cpp
    osmium-grammar.cpp
    osmium-graph.cpp
    osmium-hparams.cpp
    osmium-impl.cpp
    osmium-io.cpp
    osmium-kv-cache.cpp
    osmium-kv-cache-iswa.cpp
    osmium-kv-cache-dsa.cpp
    osmium-kv-cache-dsa-iswa.cpp
    osmium-kv-cache-msa.cpp
    osmium-kv-cache-dsv4.cpp
    osmium-memory.cpp
    osmium-moe-cache.cpp
    osmium-memory-hybrid.cpp
    osmium-memory-hybrid-iswa.cpp
    osmium-memory-hybrid-idx.cpp
    osmium-memory-recurrent.cpp
    osmium-mmap.cpp
    osmium-model-loader.cpp
    osmium-model-saver.cpp
    osmium-model.cpp
    osmium-quant.cpp
    osmium-sampler.cpp
    osmium-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(osmium
            ../include/osmium.h
            ${OSMIUM_CORE_SOURCES}
            unicode.h
            ${OSMIUM_MODELS_SOURCES}
            )

set_target_properties(osmium PROPERTIES
    VERSION ${OSMIUM_VERSION_BASE}
    SOVERSION ${OSMIUM_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${OSMIUM_CORE_SOURCES} ../include/osmium.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(osmium-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/osmium-version.h @ONLY)

target_include_directories(osmium PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(osmium PUBLIC ../include)
target_compile_features   (osmium PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(osmium PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(osmium PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(osmium PRIVATE OSMIUM_BUILD)
    target_compile_definitions(osmium PUBLIC  OSMIUM_SHARED)
endif()
