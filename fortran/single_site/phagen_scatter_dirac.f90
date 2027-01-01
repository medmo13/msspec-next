module phagen_scatter_dirac
  ! Thin facade re-exporting split relativistic Dirac single-site scattering modules.
  use phagen_scatter_dirac_nm, only: C_RY, C_RY_INV2, sigma_z_matrix_element, &
                                     solve_dirac_radial_kappa, solve_dirac_irreg_kappa, &
                                     solve_dirac_phase_shifts_uniform
  use phagen_scatter_dirac_mag, only: solve_dirac_magnetic_site, rotate_dirac_tmatrix, &
                                      solve_dirac_magnetic_tmatrix_uniform
  use phagen_scatter_dirac_irreg, only: compute_dirac_mag_irreg_site
  implicit none
  private

  public :: C_RY
  public :: C_RY_INV2
  public :: sigma_z_matrix_element
  public :: solve_dirac_radial_kappa
  public :: solve_dirac_irreg_kappa
  public :: solve_dirac_phase_shifts_uniform
  public :: solve_dirac_magnetic_site
  public :: compute_dirac_mag_irreg_site
  public :: rotate_dirac_tmatrix
  public :: solve_dirac_magnetic_tmatrix_uniform

end module phagen_scatter_dirac
