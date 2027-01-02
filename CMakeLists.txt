cmake_minimum_required(VERSION 3.24)
project(msspec_next VERSION 0.0.46 LANGUAGES Fortran C)

option(MSSPEC_DEBUG_CHECKS "Enable strict Fortran runtime bounds, sNaN init, and FPE traps" OFF)
option(MSSPEC_SANITIZERS "Enable ASan + UBSan runtime sanitizers" OFF)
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
    if(CMAKE_Fortran_COMPILER_VERSION VERSION_LESS 15.0)
        list(APPEND MSSPEC_STRICT_F2008_FLAGS -Wno-maybe-uninitialized)
    endif()
    if(MSSPEC_DEBUG_CHECKS)
        list(APPEND MSSPEC_STRICT_F2008_FLAGS
            -g
            -O0
            -fcheck=all
            -finit-real=snan
            -finit-integer=-999999999
            -ffpe-trap=invalid,zero,overflow
            -fbacktrace
        )
    else()
        list(APPEND MSSPEC_STRICT_F2008_FLAGS -O2)
    endif()
    if(MSSPEC_SANITIZERS)
        list(APPEND MSSPEC_STRICT_F2008_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
    endif()
endif()

# Layer 0: Core math, kinds, constants, error codes, spin-angular algebra
set(MSSPEC_CORE_SRCS
    fortran/core/spec_kinds.f90
    fortran/core/spec_constants.f90
    fortran/core/spec_error.f90
    fortran/core/spec_math.f90
    fortran/core/spec_spin_angular.f90
    fortran/core/spec_geometry.f90
)

# Layer 1: Basis & operator descriptors
set(MSSPEC_BASIS_SRCS
    fortran/basis/spec_types.f90
    fortran/basis/spec_basis.f90
)

# Layer 2a: Atomic & muffin-tin potentials
set(MSSPEC_POTENTIAL_SRCS
    fortran/potential/phagen_occ_data.f90
    fortran/potential/phagen_atomic_types.f90
    fortran/potential/phagen_atomic_integrals.f90
    fortran/potential/phagen_atomic_dirac.f90
    fortran/potential/phagen_atomic_soldir.f90
    fortran/potential/phagen_atomic_scf.f90
    fortran/potential/phagen_atomic.f90
    fortran/potential/phagen_muffin_tin_helpers.f90
    fortran/potential/phagen_muffin_tin.f90
    fortran/potential/phagen_xc.f90
)

# Layer 2b: Single-site radial scattering & transition integrals
set(MSSPEC_SINGLE_SITE_SRCS
    fortran/single_site/phagen_scatter_scalar.f90
    fortran/single_site/phagen_scatter_dirac_nm.f90
    fortran/single_site/phagen_scatter_dirac_mag.f90
    fortran/single_site/phagen_scatter_dirac_irreg.f90
    fortran/single_site/phagen_scatter_dirac.f90
    fortran/single_site/phagen_driver_scalar.f90
    fortran/single_site/phagen_driver_dirac.f90
    fortran/single_site/phagen_driver_ext.f90
    fortran/single_site/phagen_driver.f90
)

# Layer 3: Free-electron & factored propagators
set(MSSPEC_PROPAGATOR_SRCS
    fortran/propagator/spec_propagator.f90
    fortran/propagator/spec_propagator_dirac.f90
    fortran/propagator/spec_rehr_albers.f90
    fortran/propagator/spec_rehr_albers_dirac.f90
)

# Layer 4: Basis-agnostic multiple-scattering solvers
set(MSSPEC_SOLVER_SRCS
    fortran/solvers/spec_tau_mi.f90
    fortran/solvers/spec_tau_sm.f90
    fortran/solvers/spec_tau_se_re.f90
    fortran/solvers/spec_tau_ce.f90
    fortran/solvers/spec_block_gmres_precond.f90
    fortran/solvers/spec_block_gmres_ortho.f90
    fortran/solvers/spec_block_gmres_scalar.f90
    fortran/solvers/spec_block_gmres.f90
    fortran/solvers/spec_eig.f90
)

# Layer 5: Light-matter & source excitation vertices
set(MSSPEC_COUPLING_SRCS
    fortran/coupling/spec_dipole_scalar.f90
    fortran/coupling/spec_quadrupole_scalar.f90
    fortran/coupling/spec_dipole_dirac.f90
    fortran/coupling/spec_quadrupole_dirac.f90
)

# Layer 6: Spectroscopy observable drivers
set(MSSPEC_SPECTRO_SRCS
    fortran/spectroscopies/spec_ped.f90
    fortran/spectroscopies/spec_ped_dirac.f90
    fortran/spectroscopies/spec_xas.f90
    fortran/spectroscopies/spec_xas_dirac.f90
    fortran/spectroscopies/spec_leed.f90
    fortran/spectroscopies/spec_aed.f90
)

# Layer 7: C ABI
set(MSSPEC_CAPI_SRCS
    fortran/c_api/spec_last_error.c
    fortran/c_api/spec_capi_types.f90
    fortran/c_api/spec_math_capi.f90
    fortran/c_api/spec_spectro_capi.f90
    fortran/c_api/spec_phagen_capi.f90
)

add_library(msspec_spec SHARED
    ${MSSPEC_CORE_SRCS}
    ${MSSPEC_BASIS_SRCS}
    ${MSSPEC_POTENTIAL_SRCS}
    ${MSSPEC_SINGLE_SITE_SRCS}
    ${MSSPEC_PROPAGATOR_SRCS}
    ${MSSPEC_SOLVER_SRCS}
    ${MSSPEC_COUPLING_SRCS}
    ${MSSPEC_SPECTRO_SRCS}
    ${MSSPEC_CAPI_SRCS}
)
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    set(MSSPEC_STRICT_C11_FLAGS -std=c11 -Wall -Wextra -Werror)
    if(MSSPEC_DEBUG_CHECKS)
        list(APPEND MSSPEC_STRICT_C11_FLAGS -g -O0)
    else()
        list(APPEND MSSPEC_STRICT_C11_FLAGS -O2)
    endif()
    if(MSSPEC_SANITIZERS)
        list(APPEND MSSPEC_STRICT_C11_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
    endif()
    target_compile_options(msspec_spec PRIVATE
        $<$<COMPILE_LANGUAGE:Fortran>:${MSSPEC_STRICT_F2008_FLAGS}>
        $<$<COMPILE_LANGUAGE:C>:${MSSPEC_STRICT_C11_FLAGS}>
    )
    if(MSSPEC_SANITIZERS)
        target_link_options(msspec_spec PRIVATE -fsanitize=address,undefined)
    endif()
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
