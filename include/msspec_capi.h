#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t n_atoms;
    int32_t absorber_idx;
    double z_surf;
    const double *coords;
    const int32_t *atom_type;
    const double *uj2;
    const double *cos_fwd;
    const double *cos_bwd;
    const int32_t *ra_cutoff_atom;
} msspec_cluster_desc_t;

typedef struct {
    int32_t n_types;
    int32_t lmax_global;
    int32_t ipotc;
    int32_t is_magnetic;
    double k_re;
    double k_im;
    const int32_t *lmax_type;
    const double _Complex *tl_flat;
} msspec_tmatrix_desc_t;

typedef struct {
    int32_t algorithm;
    int32_t n_scat;
    int32_t i_ren;
    int32_t n_ren;
    int32_t ce_ngr;
    int32_t ra_cutoff;
    int32_t gmres_restart;
    int32_t imfp;
    int32_t legacy_compat;
    int32_t idwsph;
    int32_t iatts;
    int32_t pad_;
    double ren_omega_re;
    double ren_omega_im;
    double gmres_tol;
    double xmfp0;
    double ra_cutoff_damping;
} msspec_solver_desc_t;

typedef struct {
    int32_t li;
    int32_t lf1;
    int32_t lf2;
    int32_t istep_lf;
    int32_t kappa_i_sel;
    int32_t ipol;
    int32_t imod;
    int32_t scan_is_theta;
    double e_kin;
    double e_photon;
    double v_int;
    double th_lum_deg;
    double ph_lum_deg;
    double th0_deg;
    double ph0_deg;
    double rad_minus_re;
    double rad_minus_im;
    double rad_plus_re;
    double rad_plus_im;
    double irreg_minus_re;
    double irreg_minus_im;
    double irreg_plus_re;
    double irreg_plus_im;
    int32_t irreg_mag_nch;
    int32_t pad_irreg_;
    const double _Complex *irreg_mag;
} msspec_ped_desc_t;

typedef struct {
    int32_t n_atoms;
    int32_t n_types;
    int32_t lmaxt;
    int32_t ihole;
    int32_t l0i;
    int32_t charelx_ex;
    int32_t i_exc_pot;
    int32_t i_relc;
    int32_t lmax_mode;
    int32_t use_nr_limit;
    int32_t b_xc_mode;
    int32_t pad_;
    double e_kin_ry;
    double gamma_ry;
    double ovlpfac;
    double hydrogen_radius_ang;
    const double *coords_ang;
    const int32_t *z_atoms;
    const int32_t *groupn_1based;
    const int32_t *rep_idx_1based;
    const double *ionicity_by_z;
    const double *b_xc_type_ry;
    const double *theta_m_rad;
    const double *phi_m_rad;
    const double *mt_radius_ang;
    const double *mt_radius_scale;
} msspec_phagen_desc_t;

typedef struct {
    int32_t n_types;
    int32_t nr_max;
    int32_t lmaxt;
    int32_t ihole;
    int32_t l0i;
    int32_t use_nr_limit;
    double e_ry;
    double vcon_re_ry;
    double vcon_im_ry;
    const int32_t *z_types;
    const int32_t *nr_type;
    const double *r_mt_bohr;
    const double *r_mesh_bohr;
    const double *v_avg_ry;
    const double *b_xc_ry;
    const double *theta_m_rad;
    const double *phi_m_rad;
} msspec_ext_pot_desc_t;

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

/* Uses +phi_m_rad directly (no azimuthal negation or caller conjugation). */
int32_t msspec_dirac_magnetic_tmatrix(
    int32_t nr,
    const double *r_mesh,
    const double *v_pot_ry,
    const double *b_xc_ry,
    double e_kin_ry,
    int32_t lmax,
    int32_t z_nuc,
    int32_t use_nr_limit,
    double theta_m_rad,
    double phi_m_rad,
    double _Complex *t_mat_out
);

int32_t msspec_lsda_bxc_profile(
    int32_t nr,
    const double *r_mesh,
    const double *rho_4pir2,
    double r_mt,
    double mag_moment_mu_b,
    double *b_xc_ry_out
);

/* Struct-based spectroscopy & phagen entry points (ABI v15). */

int32_t msspec_ped_scan(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *tmat,
    const msspec_solver_desc_t *sol,
    const msspec_ped_desc_t *ped,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out
);

int32_t msspec_ped_dirac_scan(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *dtmat,
    const msspec_solver_desc_t *sol,
    const msspec_ped_desc_t *ped,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out,
    double *spin_up_out,
    double *spin_dn_out,
    double *spin_pol_out
);

int32_t msspec_xas_point(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *tmat,
    const msspec_solver_desc_t *sol,
    const msspec_ped_desc_t *ped,
    int32_t pol_mode,
    const double _Complex *pol_vec,
    double *sigma_out,
    double *sigma0_out
);

int32_t msspec_xas_dirac_point(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *dtmat,
    const msspec_solver_desc_t *sol,
    const msspec_ped_desc_t *ped,
    int32_t pol_mode,
    const double _Complex *pol_vec,
    double *sigma_out,
    double *sigma0_out
);

int32_t msspec_leed_scan(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *tmat,
    const msspec_solver_desc_t *sol,
    double th_in_deg,
    double ph_in_deg,
    double e_kin,
    double v_int,
    int32_t n_pts,
    const double *th_out_deg,
    const double *ph_out_deg,
    double *amp_re_out,
    double *amp_im_out,
    double *intensity_out
);

int32_t msspec_aed_scan(
    const msspec_cluster_desc_t *clu,
    const msspec_tmatrix_desc_t *tmat,
    const msspec_solver_desc_t *sol,
    int32_t l_emit,
    double amp_emit_re,
    double amp_emit_im,
    double e_kin,
    double v_int,
    int32_t n_pts,
    const double *theta_deg,
    const double *phi_deg,
    double *direct_out,
    double *cross_out
);

int32_t msspec_phagen_compute(
    const msspec_phagen_desc_t *desc,
    int32_t *lmax_type_out,
    double *k_re_out,
    double *k_im_out,
    double _Complex *tl_out,
    double _Complex *rad_out,
    double _Complex *irreg_out,
    double *vcon_re_out,
    double *vcon_im_out,
    double *eftr_out
);

/* When desc->b_xc_type_ry is NULL, computes non-magnetic Dirac T-matrix.
 * When non-NULL, rotates with -phi_m_rad internally (caller conjugates t_mat_mag_out
 * to match +phi_m_rad in the MsSpec convention). t_mat_mag_out may be NULL when
 * desc->b_xc_type_ry is NULL. irreg_out (length 2) may be NULL.
 */
int32_t msspec_phagen_compute_dirac(
    const msspec_phagen_desc_t *desc,
    int32_t *lmax_type_out,
    double *k_re_out,
    double *k_im_out,
    double _Complex *tl_kappa_out,
    double _Complex *t_mat_mag_out,
    double _Complex *rad_out,
    double _Complex *irreg_out,
    double _Complex *irreg_mag_out,
    double *vcon_re_out,
    double *vcon_im_out,
    double *eftr_out
);

int32_t msspec_phagen_compute_dirac_from_potential(
    const msspec_ext_pot_desc_t *desc,
    int32_t *lmax_type_out,
    double *k_re_out,
    double *k_im_out,
    double _Complex *tl_kappa_out,
    double _Complex *t_mat_mag_out,
    double _Complex *rad_out,
    double _Complex *irreg_mag_out
);

#ifdef __cplusplus
}
#endif
