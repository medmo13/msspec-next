module phagen_driver
  ! Public facade re-exporting pure Fortran 2008+ two-stage phagen drivers.
  use phagen_driver_scalar, only: mt_context_t, phagen_build_mt_context, &
                                  phagen_eval_scalar_from_ctx, phagen_compute
  use phagen_driver_dirac, only: phagen_eval_dirac_from_ctx, &
                                 phagen_eval_dirac_rad_rel_from_ctx, &
                                 phagen_compute_dirac, phagen_compute_dirac_magnetic
  use phagen_driver_ext, only: phagen_compute_dirac_from_potential
  implicit none
  private

  public :: mt_context_t
  public :: phagen_build_mt_context
  public :: phagen_eval_scalar_from_ctx
  public :: phagen_eval_dirac_from_ctx
  public :: phagen_eval_dirac_rad_rel_from_ctx
  public :: phagen_compute
  public :: phagen_compute_dirac
  public :: phagen_compute_dirac_magnetic
  public :: phagen_compute_dirac_from_potential
end module phagen_driver
