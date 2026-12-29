cmake_minimum_required(VERSION 3.24)
project(msspec_next VERSION 0.0.3 LANGUAGES Fortran C)

option(MSSPEC_DEBUG_CHECKS "Enable strict Fortran runtime bounds and FPE trap checks" OFF)
option(MSSPEC_OPENMP "Enable OpenMP parallelization when available" ON)

find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
if(MSSPEC_OPENMP)
    find_package(OpenMP COMPONENTS Fortran)
endif()

if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:Fortran>:-std=f2008>
        $<$<COMPILE_LANGUAGE:Fortran>:-Wall>
        $<$<COMPILE_LANGUAGE:Fortran>:-Wextra>
        $<$<COMPILE_LANGUAGE:Fortran>:-Werror>
        $<$<COMPILE_LANGUAGE:Fortran>:-fimplicit-none>
        $<$<COMPILE_LANGUAGE:Fortran>:-ffp-contract=off>
        $<$<COMPILE_LANGUAGE:Fortran>:-fno-fast-math>
    )
    if(MSSPEC_DEBUG_CHECKS)
        add_compile_options(
            $<$<COMPILE_LANGUAGE:Fortran>:-g>
            $<$<COMPILE_LANGUAGE:Fortran>:-O0>
            $<$<COMPILE_LANGUAGE:Fortran>:-fcheck=all>
            $<$<COMPILE_LANGUAGE:Fortran>:-ffpe-trap=invalid,zero,overflow>
            $<$<COMPILE_LANGUAGE:Fortran>:-fbacktrace>
        )
    else()
        add_compile_options(
            $<$<COMPILE_LANGUAGE:Fortran>:-O2>
        )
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
)

set(MSSPEC_CAPI_SRCS
    fortran/c_api/spec_math_capi.f90
    fortran/c_api/spec_ped_capi.f90
)

add_library(msspec_spec SHARED ${MSSPEC_COMMON_SRCS} ${MSSPEC_SPEC_SRCS} ${MSSPEC_CAPI_SRCS})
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
