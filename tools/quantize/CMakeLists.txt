# osmium-quantize-impl: quantize logic, reusable by app

set(TARGET osmium-quantize-impl)

add_library(${TARGET} quantize.cpp)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC osmium-common osmium ${CMAKE_THREAD_LIBS_INIT})

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# osmium-quantize executable

set(TARGET osmium-quantize)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE osmium-quantize-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(OSMIUM_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
