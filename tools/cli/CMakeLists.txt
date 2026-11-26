# osmium-cli-impl: CLI logic, reusable by app

set(TARGET osmium-cli-impl)

add_library(${TARGET} cli.cpp
                      cli-client.cpp
                      cli-context.cpp)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ../server)
target_link_libraries(${TARGET} PUBLIC osmium-server-impl osmium-common ${CMAKE_THREAD_LIBS_INIT})

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# osmium-cli executable

set(TARGET osmium-cli)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE osmium-cli-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
