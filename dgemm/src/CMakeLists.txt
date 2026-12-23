cmake_minimum_required(VERSION 3.20)
project(BinSim VERSION 1.13 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(Threads REQUIRED)

set(BINSIM_DEPS "" CACHE PATH "Dependency prefix containing include/ and lib/")
if(NOT BINSIM_DEPS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/usr/include/lapacke.h")
  set(BINSIM_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/../.deps/usr")
endif()

if(BINSIM_DEPS)
  set(linalg_includes "${BINSIM_DEPS}/include" "${BINSIM_DEPS}/include/${CMAKE_LIBRARY_ARCHITECTURE}")
  set(linalg_libdirs "${BINSIM_DEPS}/lib/${CMAKE_LIBRARY_ARCHITECTURE}" "${BINSIM_DEPS}/lib")
endif()

find_path(BINSIM_CBLAS_INCLUDE_DIR NAMES cblas.h
  HINTS ${linalg_includes} PATH_SUFFIXES openblas openblas-pthread openblas-openmp REQUIRED)
find_path(BINSIM_LAPACKE_INCLUDE_DIR NAMES lapacke.h HINTS ${linalg_includes} REQUIRED)
find_library(BINSIM_OPENBLAS_LIBRARY NAMES openblas HINTS ${linalg_libdirs} REQUIRED)
find_library(BINSIM_LAPACKE_LIBRARY NAMES lapacke HINTS ${linalg_libdirs})
if(NOT BINSIM_LAPACKE_LIBRARY)
  include(CheckLibraryExists)
  check_library_exists("${BINSIM_OPENBLAS_LIBRARY}" LAPACKE_dgesvd "" BINSIM_OPENBLAS_HAS_LAPACKE)
  if(NOT BINSIM_OPENBLAS_HAS_LAPACKE)
    message(FATAL_ERROR "LAPACKE is required. Set BINSIM_DEPS to the dependency prefix.")
  endif()
endif()

add_library(binsim_support INTERFACE)
target_include_directories(binsim_support INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(binsim_support SYSTEM INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../src/third_party"
  "${BINSIM_CBLAS_INCLUDE_DIR}"
  "${BINSIM_LAPACKE_INCLUDE_DIR}")
target_compile_options(binsim_support INTERFACE
  -mbmi2 -mpopcnt -mavx2 -mfma -mavx512f -mavx512dq -mavx512vl)
target_link_libraries(binsim_support INTERFACE OpenMP::OpenMP_CXX OpenSSL::Crypto Threads::Threads)
if(BINSIM_LAPACKE_LIBRARY)
  target_link_libraries(binsim_support INTERFACE "${BINSIM_LAPACKE_LIBRARY}")
endif()
target_link_libraries(binsim_support INTERFACE "${BINSIM_OPENBLAS_LIBRARY}")

if(BINSIM_DEPS)
  # Libraries from a local prefix can depend on other libraries in the same directory.
  foreach(dir IN LISTS linalg_libdirs)
    if(IS_DIRECTORY "${dir}")
      target_link_options(binsim_support INTERFACE "LINKER:-rpath-link,${dir}")
    endif()
  endforeach()
  target_link_options(binsim_support INTERFACE "LINKER:--disable-new-dtags")
endif()

add_executable(binsim_ham2 bshu/svd2/ham.cpp)
target_link_libraries(binsim_ham2 PRIVATE binsim_support)

# The FCI applications expand diagonal factors into solver-owned storage.
add_library(binsim_svd2_diagonal STATIC common/svd2/diagonal.cpp)
target_link_libraries(binsim_svd2_diagonal PUBLIC binsim_support)

add_library(binsim_cpu_dgemm STATIC
  dgemm/operator/operator.cpp
  dgemm/operator/profiled.cpp
  dgemm/dispatch/dispatch.cpp
  dgemm/precompute/builder_lanes.cpp
  dgemm/precompute/builder_mixed.cpp
  dgemm/precompute/builder_pure.cpp
  dgemm/precompute/builder_routes.cpp
  dgemm/precompute/memory.cpp)
target_link_libraries(binsim_cpu_dgemm PUBLIC binsim_support)
include(cmake/dgemm-profile.cmake)

add_library(binsim_cpu_hv INTERFACE)
target_link_libraries(binsim_cpu_hv INTERFACE binsim_cpu_dgemm)

add_library(binsim_benchmark_cpu OBJECT benchmark/main.cpp)
target_link_libraries(binsim_benchmark_cpu PUBLIC binsim_cpu_hv)
foreach(command IN ITEMS binsim_hvec_benchmark binsim_windowed_hv)
  add_executable(${command})
  target_link_libraries(${command} PRIVATE binsim_benchmark_cpu)
endforeach()

add_library(binsim_ci_vectors STATIC bshu/vector_io.cpp)
target_link_libraries(binsim_ci_vectors PUBLIC binsim_support)
foreach(solver IN ITEMS lobpcg davidson)
  add_executable(binsim_${solver}_fci ${solver}/main.cpp)
  target_link_libraries(binsim_${solver}_fci PRIVATE binsim_ci_vectors binsim_svd2_diagonal binsim_cpu_hv)
endforeach()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  add_executable(count_structure ../jctc/tests/pyscf/count_structure.cpp)
  target_link_libraries(count_structure PRIVATE binsim_support)
  add_executable(binsim_test_vector ../tests/random_vector.cpp)
  target_link_libraries(binsim_test_vector PRIVATE binsim_support)

  add_executable(binsim_jctc_product ../jctc/hv/product.cpp)
  target_link_libraries(binsim_jctc_product PRIVATE binsim_cpu_dgemm)

  include(CTest)
  if(BUILD_TESTING)
    add_executable(dgemm_unified ../tests/dgemm_unified.cpp)
    target_link_libraries(dgemm_unified PRIVATE binsim_cpu_dgemm)
    add_test(NAME dgemm_unified COMMAND dgemm_unified)
    add_executable(fci_regression ../tests/fci.cpp)
    target_link_libraries(fci_regression PRIVATE binsim_cpu_hv binsim_svd2_diagonal)
    add_test(NAME fci_regression COMMAND fci_regression "${CMAKE_CURRENT_BINARY_DIR}/fci-test.ham")
    set_tests_properties(dgemm_unified fci_regression PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PLACES=cores;OMP_PROC_BIND=close;OMP_DYNAMIC=FALSE;OPENBLAS_NUM_THREADS=1")
  endif()
endif()
