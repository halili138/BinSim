cmake_minimum_required(VERSION 3.22)
project(pyscf_opt LANGUAGES C)

option(PYSCF_OPT_PROFILE "Record per-phase timings for symmetric contractions" OFF)

set(BLA_SIZEOF_INTEGER 4)
find_package(BLAS REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)

add_library(pyscf_opt_fci SHARED
    lib/mcscf/fci_contract.c
    lib/mcscf/fci_string.c
    lib/np_helper/np_helper.c
    lib/np_helper/pack_tril.c)
target_compile_features(pyscf_opt_fci PRIVATE c_std_99)
target_include_directories(pyscf_opt_fci PRIVATE lib)
target_link_libraries(pyscf_opt_fci PRIVATE BLAS::BLAS OpenMP::OpenMP_C)
if(PYSCF_OPT_PROFILE)
    target_compile_definitions(pyscf_opt_fci PRIVATE PYSCF_OPT_PROFILE)
endif()
