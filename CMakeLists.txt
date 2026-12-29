cmake_minimum_required(VERSION 3.24)
project(msspec_next VERSION 0.0.5 LANGUAGES Fortran C)

option(MSSPEC_DEBUG_CHECKS "Enable strict Fortran runtime bounds and FPE trap checks" OFF)
option(MSSPEC_OPENMP "Enable OpenMP parallelization when available" ON)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
if(MSSPEC_OPENMP)
    find_package(OpenMP COMPONENTS Fortran)
endif()

if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    set(MSSPEC_STRICT_F2008_FLAGS
        -std=f2008
        -Wall
        -Wextra
        -Werror
        -fimplicit-none
        -ffp-contract=off
        -fno-fast-math
    )
    if(MSSPEC_DEBUG_CHECKS)
        list(APPEND MSSPEC_STRICT_F2008_FLAGS
            -g
            -O0
            -fcheck=all
            -ffpe-trap=invalid,zero,overflow
            -fbacktrace
        )
    else()
        list(APPEND MSSPEC_STRICT_F2008_FLAGS -O2)
    endif()
endif()

set(MSSPEC_COMMON_SRCS
    fortran/common/spec_kinds.f90
    fortran/common/spec_constants.f90
    fortran/common/spec_error.f90
    fortran/common/spec_math.f90
)

set(MSSPEC_SPEC_SRCS
    fortran/spec/spec_types.f90
    fortran/spec/spec_propagator.f90
    fortran/spec/spec_tau_mi.f90
    fortran/spec/spec_tau_sm.f90
    fortran/spec/spec_tau_se_re.f90
    fortran/spec/spec_tau_ce.f90
    fortran/spec/spec_eig.f90
    fortran/spec/spec_ped.f90
    fortran/phagen/phagen_scatter_f90.f90
)

set(MSSPEC_CAPI_SRCS
    fortran/c_api/spec_math_capi.f90
    fortran/c_api/spec_ped_capi.f90
)

add_library(msspec_spec SHARED ${MSSPEC_COMMON_SRCS} ${MSSPEC_SPEC_SRCS} ${MSSPEC_CAPI_SRCS})
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(msspec_spec PRIVATE ${MSSPEC_STRICT_F2008_FLAGS})
endif()
set_target_properties(msspec_spec PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    OUTPUT_NAME msspec_spec
    Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod
)

if(APPLE)
    set_target_properties(msspec_spec PROPERTIES INSTALL_RPATH "@loader_path")
else()
    set_target_properties(msspec_spec PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()

target_link_libraries(msspec_spec PRIVATE ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
if(MSSPEC_OPENMP AND OpenMP_Fortran_FOUND)
    target_link_libraries(msspec_spec PRIVATE OpenMP::OpenMP_Fortran)
endif()

install(TARGETS msspec_spec
    LIBRARY DESTINATION msspec/_libs
    RUNTIME DESTINATION msspec/_libs
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/include/msspec_capi.h
    DESTINATION msspec/_libs
)

# Standalone isolated phagen executable (fixed 2.2_dp + B7 zero-guard + system OpenBLAS)
add_executable(msspec-phagen
    fortran/phagen/phagen_main.f
    fortran/phagen/phagen_core.f
)
target_include_directories(msspec-phagen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/fortran/phagen)
set_target_properties(msspec-phagen PROPERTIES
    Fortran_FORMAT FIXED
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/bin
)
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(msspec-phagen PRIVATE
        -std=legacy
        -fallow-argument-mismatch
        -w
        -O2
        -mcmodel=medium
        -ffp-contract=off
        -fno-fast-math
    )
    target_link_options(msspec-phagen PRIVATE -mcmodel=medium)
endif()
target_link_libraries(msspec-phagen PRIVATE ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
install(TARGETS msspec-phagen
    RUNTIME DESTINATION msspec/_libs
)
