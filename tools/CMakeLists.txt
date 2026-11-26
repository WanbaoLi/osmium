# dependencies

find_package(Threads REQUIRED)

# flags

osmium_add_compile_flags()

# tools (RTX 5060 inference + multimodal/ViT)

add_subdirectory(osmium-bench)
add_subdirectory(quantize)
if (OSMIUM_BUILD_SERVER)
    # the chat app lives in ui/apps/chat, outside tools/
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
    add_subdirectory(cli)
    add_subdirectory(server)
endif()
add_subdirectory(mtmd)
