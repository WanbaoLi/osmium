# osmium-bench-impl: benchmark logic, reusable by app

set(TARGET osmium-bench-impl)

add_library(${TARGET} osmium-bench.cpp)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC osmium-common osmium ${CMAKE_THREAD_LIBS_INIT})

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# osmium-bench executable

set(TARGET osmium-bench)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE osmium-bench-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
