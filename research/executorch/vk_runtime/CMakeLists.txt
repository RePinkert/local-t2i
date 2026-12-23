cmake_minimum_required(VERSION 3.19)
project(at2i_vk_probe_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ExecuTorch REQUIRED CONFIG)
find_package(Threads REQUIRED)

if(NOT EXECUTORCH_ROOT)
  message(FATAL_ERROR "EXECUTORCH_ROOT is required")
endif()

add_executable(vk_probe_runner vk_probe_runner.cpp)

target_include_directories(
  vk_probe_runner
  PRIVATE
    ${EXECUTORCH_ROOT}/third-party/json/single_include
    ${EXECUTORCH_ROOT}/..
)

target_link_libraries(
  vk_probe_runner
  PRIVATE
    executorch
    executorch_core
    extension_module_static
    extension_tensor
    extension_data_loader
    extension_flat_tensor
    extension_named_data_map
    vulkan_backend
    portable_ops_lib
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(vk_probe_runner PRIVATE -fexceptions -Wno-deprecated-declarations)
target_link_options(vk_probe_runner PRIVATE -Wl,--gc-sections)
set_target_properties(
  vk_probe_runner
  PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH TRUE
)

add_executable(vk_e2e_serve vk_e2e_serve.cpp)

target_include_directories(
  vk_e2e_serve
  PRIVATE
    ${EXECUTORCH_ROOT}/third-party/json/single_include
    ${EXECUTORCH_ROOT}/..
)

target_link_libraries(
  vk_e2e_serve
  PRIVATE
    executorch
    executorch_core
    extension_module_static
    extension_tensor
    extension_data_loader
    extension_flat_tensor
    extension_named_data_map
    vulkan_backend
    portable_ops_lib
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

target_compile_options(vk_e2e_serve PRIVATE -fexceptions -Wno-deprecated-declarations)
target_link_options(vk_e2e_serve PRIVATE -Wl,--gc-sections)
set_target_properties(
  vk_e2e_serve
  PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH TRUE
)
