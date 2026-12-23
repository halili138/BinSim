cmake_minimum_required(VERSION 3.22)
project(pyscf LANGUAGES C)

set(BLA_SIZEOF_INTEGER 4)
find_package(BLAS REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)

add_library(pyscf_fci SHARED
    lib/mcscf/fci_contract.c
    lib/mcscf/fci_string.c
    lib/np_helper/np_helper.c
    lib/np_helper/pack_tril.c)
target_compile_features(pyscf_fci PRIVATE c_std_99)
target_include_directories(pyscf_fci PRIVATE lib)
target_link_libraries(pyscf_fci PRIVATE BLAS::BLAS OpenMP::OpenMP_C)

option(PYSCF_ENABLE_BINSIM "Build the optional CASSCF Hv adapter" OFF)
option(PYSCF_ENABLE_AVX512 "Target AVX-512F for CASSCF vector kernels" ${PYSCF_ENABLE_BINSIM})
add_library(pyscf_davidson SHARED
    lib/mcscf/davidson.c
    lib/mcscf/rdm.c
    lib/mcscf/packed_density.c
    lib/mcscf/orbital_ao2mo.c
    lib/mcscf/orbital_response.c
    lib/mcscf/orbital_jk.c
    lib/mcscf/response.c
    lib/mcscf/spin.c)
target_compile_features(pyscf_davidson PRIVATE c_std_99)
target_link_libraries(pyscf_davidson PRIVATE OpenMP::OpenMP_C)
if(PYSCF_ENABLE_AVX512)
    target_compile_options(pyscf_davidson PRIVATE -mavx512f -mfma)
endif()

if(PYSCF_ENABLE_BINSIM)
    enable_language(CXX)
    get_filename_component(binsim_src "../../src" ABSOLUTE)
    add_subdirectory("${binsim_src}" binsim EXCLUDE_FROM_ALL)

    # Keep the transition indices available for integral updates. The
    # stand-alone Hv executable can release them after preparation.
    get_target_property(hv_sources binsim_cpu_dgemm SOURCES)
    list(FILTER hv_sources EXCLUDE REGEX "^dgemm/operator/")
    list(TRANSFORM hv_sources PREPEND "${binsim_src}/")
    add_library(binsim_casscf SHARED lib/mcscf/binsim_casscf.cpp ${hv_sources})
    add_dependencies(binsim_casscf pyscf_davidson)
    target_compile_features(binsim_casscf PRIVATE cxx_std_20)
    set_target_properties(binsim_casscf PROPERTIES CXX_EXTENSIONS OFF)
    target_include_directories(binsim_casscf PRIVATE
        "$<TARGET_PROPERTY:binsim_cpu_dgemm,INTERFACE_INCLUDE_DIRECTORIES>")
    target_compile_definitions(binsim_casscf PRIVATE BINSIM_CASSCF=1
        "$<TARGET_PROPERTY:binsim_cpu_dgemm,INTERFACE_COMPILE_DEFINITIONS>")
    target_link_libraries(binsim_casscf PRIVATE binsim_support)
endif()
