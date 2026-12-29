#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t msspec_abi_version(void);

int32_t msspec_ylm_all(
    int32_t lmax,
    double theta,
    double phi,
    double _Complex *ylm_out
);

int32_t msspec_sph_hankel1(
    int32_t lmax,
    double z_re,
    double z_im,
    double _Complex *h_out
);

int32_t msspec_wigner_d(
    int32_t l,
    double beta,
    double *dmat_out
);

double msspec_wigner_3j(
    int32_t l1,
    int32_t l2,
    int32_t l3,
    int32_t m1,
    int32_t m2,
    int32_t m3
);

double msspec_gaunt(
    int32_t l1,
    int32_t m1,
    int32_t l2,
    int32_t m2,
    int32_t l3,
    int32_t m3
);

int32_t msspec_snell_refract(
    double theta_ext,
    double e_kin,
    double v_int,
    double *theta_int_out
);

#ifdef __cplusplus
}
#endif
