cmake_minimum_required(VERSION 3.16)
project(ParallelAnkleProject LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Eigen3 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(GEOMETRY_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/AnkleGeometry.hpp)
add_custom_command(OUTPUT ${GEOMETRY_HEADER}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_geometry_header.py
          ${CMAKE_CURRENT_SOURCE_DIR}/config/ankle_geometry.json ${GEOMETRY_HEADER}
  DEPENDS config/ankle_geometry.json scripts/generate_geometry_header.py VERBATIM)
add_library(ankle_core STATIC src/CustomParallelAnkle.cpp ${GEOMETRY_HEADER})
set_target_properties(ankle_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ankle_core PUBLIC include PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(ankle_core PUBLIC Eigen3::Eigen)
add_executable(ankle_test src/test_ankle.cpp)
target_link_libraries(ankle_test PRIVATE ankle_core)
add_library(ankle SHARED src/ankle_c_api.cpp)
target_link_libraries(ankle PRIVATE ankle_core)
