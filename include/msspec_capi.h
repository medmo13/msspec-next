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

int32_t msspec_ped_scan(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    const double *uj2,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_flat,
    int32_t li,
    int32_t lf1,
    int32_t lf2,
    int32_t istep_lf,
    int32_t ipol,
    int32_t imod,
    int32_t imfp,
    int32_t algorithm,
    int32_t n_scat,
    int32_t i_ren,
    int32_t n_ren,
    double ren_omega_re,
    double ren_omega_im,
    int32_t ce_ngr,
    int32_t ra_cutoff,
    int32_t legacy_compat,
    int32_t idwsph,
    int32_t iatts,
    double e_kin,
    double e_photon,
    double v_int,
    double xmfp0,
    double th_lum_deg,
    double ph_lum_deg,
    double th0_deg,
    double ph0_deg,
    int32_t scan_is_theta,
    double rad_minus_re,
    double rad_minus_im,
    double rad_plus_re,
    double rad_plus_im,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out
);

int32_t msspec_eig_spectral_radius(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    const double _Complex *tl_flat,
    int32_t legacy_compat,
    int32_t max_iter,
    double tol,
    double *rho_out,
    int32_t *n_iter_out
);

int32_t msspec_radial_phase_shifts(
    int32_t nr,
    const double *r_mesh,
    const double *v_pot_ry,
    double e_kin_ry,
    int32_t lmax,
    double *delta_out,
    double _Complex *tl_out
);

int32_t msspec_phagen_compute(
    int32_t n_atoms,
    int32_t n_types,
    const double *coords_ang,
    const int32_t *z_atoms,
    const int32_t *groupn_1based,
    const int32_t *rep_idx_1based,
    int32_t lmaxt,
    int32_t ihole,
    int32_t l0i,
    int32_t charelx_ex,
    int32_t i_exc_pot,
    int32_t i_relc,
    int32_t lmax_mode,
    double e_kin_ry,
    double gamma_ry,
    const double *ionicity_by_z,
    double ovlpfac,
    int32_t *lmax_type_out,
    double *k_re_out,
    double *k_im_out,
    double _Complex *tl_out,
    double _Complex *rad_out,
    double *vcon_re_out,
    double *vcon_im_out,
    double *eftr_out
);

int32_t msspec_xas_point(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    const double *uj2,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_flat,
    int32_t li,
    int32_t lf1,
    int32_t lf2,
    int32_t istep_lf,
    int32_t imfp,
    int32_t algorithm,
    int32_t n_scat,
    int32_t i_ren,
    int32_t n_ren,
    double ren_omega_re,
    double ren_omega_im,
    int32_t ce_ngr,
    int32_t ra_cutoff,
    int32_t legacy_compat,
    double e_kin,
    double e_photon,
    double v_int,
    double xmfp0,
    double rad_minus_re,
    double rad_minus_im,
    double rad_plus_re,
    double rad_plus_im,
    int32_t pol_mode,
    const double _Complex *pol_vec,
    double *sigma_out,
    double *sigma0_out
);

int32_t msspec_leed_scan(
    int32_t n_atoms,
    const double *coords,
    const int32_t *atom_type,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_flat,
    double th_in_deg,
    double ph_in_deg,
    int32_t algorithm,
    int32_t n_scat,
    int32_t imfp,
    int32_t iatts,
    double e_kin,
    double v_int,
    double xmfp0,
    int32_t legacy_compat,
    int32_t n_pts,
    const double *th_out_deg,
    const double *ph_out_deg,
    double *amp_re_out,
    double *amp_im_out,
    double *intensity_out
);

int32_t msspec_aed_scan(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    const double *uj2,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_flat,
    int32_t l_emit,
    double amp_emit_re,
    double amp_emit_im,
    int32_t imfp,
    int32_t algorithm,
    int32_t n_scat,
    int32_t i_ren,
    int32_t n_ren,
    double ren_omega_re,
    double ren_omega_im,
    int32_t ce_ngr,
    int32_t ra_cutoff,
    int32_t legacy_compat,
    int32_t idwsph,
    int32_t iatts,
    double e_kin,
    double v_int,
    double xmfp0,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out
);

int32_t msspec_cg_matrix(
    int32_t lmax,
    double *cmat_out
);

int32_t msspec_dirac_phase_shifts(
    int32_t nr,
    const double *r_mesh,
    const double *v_pot_ry,
    double e_kin_ry,
    int32_t lmax,
    int32_t z_nuc,
    int32_t use_nr_limit,
    double *delta_out,
    double _Complex *tl_out
);

int32_t msspec_phagen_compute_dirac(
    int32_t n_atoms,
    int32_t n_types,
    const double *coords_ang,
    const int32_t *z_atoms,
    const int32_t *groupn_1based,
    const int32_t *rep_idx_1based,
    int32_t lmaxt,
    int32_t ihole,
    int32_t l0i,
    int32_t charelx_ex,
    int32_t i_exc_pot,
    int32_t lmax_mode,
    int32_t use_nr_limit,
    double e_kin_ry,
    double gamma_ry,
    const double *ionicity_by_z,
    double ovlpfac,
    int32_t *lmax_type_out,
    double *k_re_out,
    double *k_im_out,
    double _Complex *tl_kappa_out,
    double *rad_minus_re,
    double *rad_minus_im,
    double *rad_plus_re,
    double *rad_plus_im,
    double *vcon_re_out,
    double *vcon_im_out,
    double *eftr_out
);

int32_t msspec_ped_dirac_scan(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    const double *uj2,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_kappa_flat,
    int32_t li,
    int32_t lf1,
    int32_t lf2,
    int32_t istep_lf,
    int32_t kappa_i_sel,
    int32_t ipol,
    int32_t imod,
    int32_t imfp,
    int32_t algorithm,
    int32_t n_scat,
    int32_t i_ren,
    int32_t n_ren,
    double ren_omega_re,
    double ren_omega_im,
    int32_t gmres_restart,
    double gmres_tol,
    int32_t legacy_compat,
    int32_t idwsph,
    int32_t iatts,
    double e_kin,
    double e_photon,
    double v_int,
    double xmfp0,
    double th_lum_deg,
    double ph_lum_deg,
    double th0_deg,
    double ph0_deg,
    int32_t scan_is_theta,
    double rad_minus_re,
    double rad_minus_im,
    double rad_plus_re,
    double rad_plus_im,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out,
    double *spin_up_out,
    double *spin_dn_out,
    double *spin_pol_out
);

int32_t msspec_xas_dirac_point(
    int32_t n_atoms,
    int32_t absorber_idx,
    const double *coords,
    const int32_t *atom_type,
    const double *uj2,
    double z_surf,
    int32_t n_types,
    int32_t lmax_global,
    const int32_t *lmax_type,
    double k_re,
    double k_im,
    int32_t ipotc,
    const double _Complex *tl_kappa_flat,
    int32_t li,
    int32_t lf1,
    int32_t lf2,
    int32_t istep_lf,
    int32_t kappa_i_sel,
    int32_t imfp,
    int32_t algorithm,
    int32_t n_scat,
    int32_t i_ren,
    int32_t n_ren,
    double ren_omega_re,
    double ren_omega_im,
    int32_t gmres_restart,
    double gmres_tol,
    int32_t legacy_compat,
    double e_kin,
    double e_photon,
    double v_int,
    double xmfp0,
    double rad_minus_re,
    double rad_minus_im,
    double rad_plus_re,
    double rad_plus_im,
    int32_t pol_mode,
    const double _Complex *pol_vec,
    double *sigma_out,
    double *sigma0_out
);

#ifdef __cplusplus
}
#endif
