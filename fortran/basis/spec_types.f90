module spec_types
  use spec_kinds, only: wp, i32
  implicit none
  private

  public :: cluster_t
  public :: tmatrix_t
  public :: ped_request_t
  public :: mfp_value

  type :: cluster_t
    integer(i32) :: n_atoms = 0_i32
    integer(i32) :: absorber_idx = 1_i32        ! 1-based index of emitter atom
    real(wp), allocatable :: coords(:, :)       ! (3, n_atoms) in Angstrom
    integer(i32), allocatable :: atom_type(:)   ! (n_atoms) 1-based type index
    real(wp), allocatable :: uj2(:)             ! (n_atoms) MSD <u^2> in Angstrom^2
    real(wp), allocatable :: cos_fwd(:)         ! optional (n_atoms) cos(forward_angle)
    real(wp), allocatable :: cos_bwd(:)         ! optional (n_atoms) cos(backward_angle)
    integer(i32), allocatable :: ra_cutoff_atom(:) ! optional (n_atoms) per-atom RA cutoff
    real(wp) :: z_surf = 0.0_wp                 ! surface z-coordinate (Angstrom)
  end type cluster_t

  type :: tmatrix_t
    integer(i32) :: n_types = 0_i32
    integer(i32) :: lmax_global = 0_i32
    complex(wp) :: k_wave = (0.0_wp, 0.0_wp)    ! complex wavenumber (Angstrom^-1), Im(k) >= 0
    integer(i32), allocatable :: lmax_type(:)   ! (n_types)
    complex(wp), allocatable :: tl(:, :)        ! (0:lmax_global, n_types)
    integer(i32) :: ipotc = 1_i32               ! 1 = complex potential (Im(k) included), 0 = real
  end type tmatrix_t

  type :: ped_request_t
    integer(i32) :: li = 0_i32
    integer(i32) :: lf1 = 0_i32
    integer(i32) :: lf2 = 0_i32
    integer(i32) :: istep_lf = 2_i32
    integer(i32) :: ipol = 0_i32                ! 0 = unpolarized (NEPS=2), 1 = p-lin, -1 = s-lin
    integer(i32) :: imod = 1_i32                ! 1 = rotate sample, 0 = rotate detector
    integer(i32) :: imfp = 2_i32                ! -1=off, 0=fixed, 2=Seah-Dench
    integer(i32) :: algorithm = 0_i32           ! 0=MI, 1=SM, 2=SE, 3=RE, 4=CE, 5=GMRES
    integer(i32) :: n_scat = 3_i32              ! scattering order for SM/SE/RE
    integer(i32) :: i_ren = 0_i32               ! renormalization mode (0..5)
    integer(i32) :: n_ren = 1_i32               ! renormalization order
    complex(wp) :: ren_omega = (1.0_wp, 0.0_wp) ! renormalization parameter omega
    integer(i32) :: ce_ngr = 2_i32              ! group size for CE
    integer(i32) :: ra_cutoff = 0_i32           ! 0 = exact Gaunt, >=1 = matrix-free Rehr-Albers order
    real(wp) :: ra_cutoff_damping = 0.0_wp      ! exponential damping on RA (|mu|+|nu|) order
    integer(i32) :: gmres_restart = 30_i32      ! restart length m for iterative GMRES(m)
    real(wp) :: gmres_tol = 1.0e-10_wp          ! relative residual tolerance for GMRES(m)
    integer(i32) :: legacy_compat = 0_i32       ! 1=legacy FP64 constants, 0=CODATA
    integer(i32) :: idwsph = 0_i32              ! 0=Debye-Waller factor, 1=off
    integer(i32) :: iatts = 1_i32               ! 1=surface attenuation on, 0=off
    real(wp) :: e_kin = 0.0_wp                  ! external kinetic energy (eV)
    real(wp) :: e_photon = 0.0_wp               ! photon energy (eV)
    real(wp) :: v_int = 0.0_wp                  ! inner potential (eV)
    real(wp) :: xmfp0 = 15.0_wp                 ! fixed MFP (Angstrom) when imfp == 0
    real(wp) :: th_lum_deg = -55.0_wp           ! light polar angle when detector along +z
    real(wp) :: ph_lum_deg = 0.0_wp             ! light azimuthal angle when detector along +z
    real(wp) :: th0_deg = 0.0_wp                ! initial detector polar angle (for IMOD=1)
    real(wp) :: ph0_deg = 0.0_wp                ! initial detector azimuthal angle (for IMOD=1)
    integer(i32) :: scan_is_theta = 1_i32       ! 1=theta scan (IPH_1=1), 0=phi scan
    complex(wp) :: rad_minus = (0.0_wp, 0.0_wp)   ! R(li -> li - 1)
    complex(wp) :: rad_plus = (0.0_wp, 0.0_wp)    ! R(li -> li + 1)
    complex(wp) :: irreg_minus = (0.0_wp, 0.0_wp) ! Single-site G integral (li -> li - 1)
    complex(wp) :: irreg_plus = (0.0_wp, 0.0_wp)  ! Single-site G integral (li -> li + 1)
    complex(wp), allocatable :: irreg_mag(:, :)   ! Optional (nch_f, nch_f) magnetic Dirac irreg
    complex(wp), allocatable :: rad_rel(:)        ! Optional (4) kappa_f-resolved Dirac (P,Q) rad
    integer(i32) :: flags = 0_i32                 ! bit0=E2, bit1=E2-only, bit2=flip k_ph
  end type ped_request_t

contains

  pure function mfp_value(imfp, e_kin, v_int, xmfp0) result(xmfp)
    integer(i32), intent(in) :: imfp
    real(wp), intent(in) :: e_kin, v_int, xmfp0
    real(wp) :: xmfp, e_eff

    e_eff = e_kin + abs(v_int)
    if (imfp == -1_i32) then
      xmfp = 1.0e30_wp
    else if (imfp == 0_i32) then
      xmfp = xmfp0
    else if (imfp == 1_i32) then
      ! Seah & Dench (1979) monolayer formula (xmfp0 = monolayer thickness in Angstrom)
      xmfp = max(xmfp0, 2.5_wp) * (538.0_wp / (e_eff * e_eff) + &
                                   0.41_wp * sqrt(max(xmfp0, 2.5_wp) * 0.1_wp * e_eff))
    else
      ! Seah & Dench universal curve (Angstrom)
      xmfp = 1430.0_wp / (e_eff * e_eff) + 0.54_wp * sqrt(e_eff)
    end if
  end function mfp_value

end module spec_types
