module spec_geometry
  ! Shared beam-rotation, vector-geometry, and effective-wavenumber helpers
  ! used across all spectroscopy observable drivers.
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I
  use spec_types, only: mfp_value
  implicit none
  private

  public :: cross3
  public :: init_inc_beam
  public :: rotate_inc_beam
  public :: compute_k_eff

contains

  pure function cross3(a, b) result(c)
    real(wp), intent(in) :: a(3), b(3)
    real(wp) :: c(3)
    c(1) = a(2) * b(3) - a(3) * b(2)
    c(2) = a(3) * b(1) - a(1) * b(3)
    c(3) = a(1) * b(2) - a(2) * b(1)
  end function cross3

  pure subroutine init_inc_beam(th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, imod, deg2rad_use, &
                              lum0, dirlum0)
    real(wp), intent(in) :: th_lum_deg, ph_lum_deg, th0_deg, ph0_deg, deg2rad_use
    integer(i32), intent(in) :: imod
    real(wp), intent(out) :: lum0(3), dirlum0(3)

    real(wp) :: rth_in, rph_in, rth0, rph0
    real(wp) :: bz(3), ct, st, cp, sp, r_l(3, 3)

    rth_in = th_lum_deg * deg2rad_use
    rph_in = ph_lum_deg * deg2rad_use
    bz(1) = sin(rth_in) * cos(rph_in)
    bz(2) = sin(rth_in) * sin(rph_in)
    bz(3) = cos(rth_in)

    dirlum0 = bz
    if (imod == 0_i32) then
      lum0 = bz
    else
      rth0 = th0_deg * deg2rad_use
      rph0 = ph0_deg * deg2rad_use
      ct = cos(rth0)
      st = sin(rth0)
      cp = cos(rph0)
      sp = sin(rph0)
      r_l(1, 1) = ct * cp * cp + sp * sp
      r_l(1, 2) = ct * sp * cp - sp * cp
      r_l(1, 3) = st * cp
      r_l(2, 1) = ct * sp * cp - sp * cp
      r_l(2, 2) = ct * sp * sp + cp * cp
      r_l(2, 3) = st * sp
      r_l(3, 1) = -st * cp
      r_l(3, 2) = -st * sp
      r_l(3, 3) = ct
      lum0 = matmul(r_l, bz)
    end if
  end subroutine init_inc_beam

  pure subroutine rotate_inc_beam(rtheta, rphi, rth0, rph0, scan_is_theta, lum0, dirlum)
    real(wp), intent(in) :: rtheta, rphi, rth0, rph0, lum0(3)
    integer(i32), intent(in) :: scan_is_theta
    real(wp), intent(out) :: dirlum(3)

    real(wp) :: axis(3), eps(3), rangle, prs, ca, sa

    if (scan_is_theta /= 0_i32) then
      axis(1) = -sin(rph0)
      axis(2) = cos(rph0)
      axis(3) = 0.0_wp
      rangle = rtheta - rth0
    else
      axis(1) = 0.0_wp
      axis(2) = 0.0_wp
      axis(3) = 1.0_wp
      rangle = rphi - rph0
    end if
    eps = cross3(axis, lum0)
    prs = dot_product(axis, lum0)
    ca = cos(rangle)
    sa = sin(rangle)
    dirlum = lum0 * ca + prs * (1.0_wp - ca) * axis + sa * eps
  end subroutine rotate_inc_beam

  pure subroutine compute_k_eff(k_wave, ipotc, imfp, e_kin, v_int, xmfp0, &
                                k_eff, xmfp, gamma_att)
    complex(wp), intent(in) :: k_wave
    integer(i32), intent(in) :: ipotc, imfp
    real(wp), intent(in) :: e_kin, v_int, xmfp0
    complex(wp), intent(out) :: k_eff
    real(wp), intent(out) :: xmfp, gamma_att

    xmfp = mfp_value(imfp, e_kin, v_int, xmfp0)
    gamma_att = 0.5_wp / xmfp
    k_eff = k_wave
    if (ipotc == 0_i32) then
      k_eff = k_eff + C_I * gamma_att
    end if
  end subroutine compute_k_eff

end module spec_geometry
