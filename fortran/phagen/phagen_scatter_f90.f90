module phagen_scatter_f90
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  implicit none
  private

  public :: solve_radial_phase_shifts

contains

  pure subroutine sph_jy(lmax, x, jl, yl, djl, dyl)
    ! Computes real spherical Bessel j_l(x), Neumann y_l(x), and their derivatives
    ! for real x > 0. Uses Miller downward recurrence for j_l (accurate for all l <= lmax)
    ! and upward recurrence for y_l.
    integer(i32), intent(in) :: lmax
    real(wp), intent(in) :: x
    real(wp), intent(out) :: jl(0:lmax), yl(0:lmax), djl(0:lmax), dyl(0:lmax)

    integer(i32) :: l, l_start
    real(wp) :: f_prev, f_curr, f_next, j0_exact, norm, sx, cx

    sx = sin(x)
    cx = cos(x)

    ! Upward recurrence for y_l (stable for y_l)
    yl(0) = -cx / x
    if (lmax >= 1_i32) then
      yl(1) = -cx / (x * x) - sx / x
    end if
    do l = 2_i32, lmax
      yl(l) = real(2_i32 * l - 1_i32, wp) / x * yl(l - 1_i32) - yl(l - 2_i32)
    end do

    ! Downward Miller recurrence for j_l (stable for j_l)
    j0_exact = sx / x
    l_start = max(lmax + 25_i32, int(x, i32) + 30_i32)
    f_next = 0.0_wp
    f_curr = 1.0e-30_wp
    jl = 0.0_wp
    do l = l_start - 1_i32, 0_i32, -1_i32
      f_prev = real(2_i32 * l + 3_i32, wp) / x * f_curr - f_next
      if (l <= lmax) jl(l) = f_prev
      ! Rescale to prevent overflow
      if (abs(f_prev) > 1.0e100_wp) then
        f_prev = f_prev * 1.0e-100_wp
        f_curr = f_curr * 1.0e-100_wp
        jl = jl * 1.0e-100_wp
      end if
      f_next = f_curr
      f_curr = f_prev
    end do
    norm = j0_exact / jl(0)
    jl = jl * norm

    ! Derivatives: d/dx f_l(x) = (l/x) f_l(x) - f_{l+1}(x) (or exact l=0 and recurrence)
    if (lmax == 0_i32) then
      djl(0) = cx / x - sx / (x * x)
      dyl(0) = sx / x + cx / (x * x)
    else
      djl(0) = -jl(1)
      dyl(0) = -yl(1)
      do l = 1_i32, lmax
        djl(l) = jl(l - 1_i32) - real(l + 1_i32, wp) / x * jl(l)
        dyl(l) = yl(l - 1_i32) - real(l + 1_i32, wp) / x * yl(l)
      end do
    end if
  end subroutine sph_jy

  subroutine solve_radial_phase_shifts(r_mesh, v_pot_ry, e_kin_ry, lmax, delta_l, tl_out, ierr)
    ! Pure F2008+ continuum radial Schrodinger solver (Rydberg atomic units):
    !   u_l''(r) + [k^2 - V(r) - l(l+1)/r^2] u_l(r) = 0,   k = sqrt(e_kin_ry)
    ! Uses 4th-order Numerov integration on uniform radial mesh r_mesh(1:nr) and
    ! logarithmic-derivative matching at R_MT = r_mesh(nr) to spherical j_l, y_l.
    ! Returns delta_l(0:lmax) (radians) and t_l(0:lmax) = -exp(i*delta_l)*sin(delta_l)/k
    ! (or dimensionless -exp(i*delta)*sin(delta) / k satisfying optical theorem).
    real(wp), intent(in) :: r_mesh(:), v_pot_ry(:), e_kin_ry
    integer(i32), intent(in) :: lmax
    real(wp), intent(out) :: delta_l(0:lmax)
    complex(wp), intent(out) :: tl_out(0:lmax)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nr, i, l, alloc_stat
    real(wp) :: k, k2, h, h2_12, r_mt, x_mt, g_l, num, den, d_rmt
    real(wp), allocatable :: f_arr(:), u(:), jl(:), yl(:), djl(:), dyl(:)

    nr = size(r_mesh)
    if (nr < 5_i32 .or. size(v_pot_ry) /= nr .or. e_kin_ry <= 0.0_wp .or. lmax < 0_i32) then
      delta_l = 0.0_wp
      tl_out = (0.0_wp, 0.0_wp)
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    allocate(f_arr(nr), u(nr), jl(0:lmax), yl(0:lmax), djl(0:lmax), dyl(0:lmax), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    k2 = e_kin_ry
    k = sqrt(k2)
    h = r_mesh(2) - r_mesh(1)
    if (h <= 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    h2_12 = (h * h) / 12.0_wp

    r_mt = r_mesh(nr)
    x_mt = k * r_mt
    call sph_jy(lmax, x_mt, jl, yl, djl, dyl)

    do l = 0_i32, lmax
      do i = 1_i32, nr
        f_arr(i) = k2 - v_pot_ry(i) - real(l * (l + 1_i32), wp) / (r_mesh(i) * r_mesh(i))
      end do

      ! Regular start near origin: exact free-wave u_l(r) ~ sin(k*r) for l=0, r^(l+1) for l>=1
      if (l == 0_i32) then
        u(1) = sin(k * r_mesh(1))
        u(2) = sin(k * r_mesh(2))
      else
        u(1) = r_mesh(1)**(l + 1_i32)
        u(2) = r_mesh(2)**(l + 1_i32)
      end if
      do i = 2_i32, nr - 1_i32
        u(i + 1_i32) = (2.0_wp * (1.0_wp - 5.0_wp * h2_12 * f_arr(i)) * u(i) - &
                        (1.0_wp + h2_12 * f_arr(i - 1_i32)) * u(i - 1_i32)) / &
                       (1.0_wp + h2_12 * f_arr(i + 1_i32))
        if (abs(u(i + 1_i32)) > 1.0e100_wp) then
          u(1:i + 1_i32) = u(1:i + 1_i32) * 1.0e-100_wp
        end if
      end do

      ! 4th-order one-sided backward derivative of u at r_mt, minus 1/r_mt for R_l = u/r
      d_rmt = (25.0_wp * u(nr) - 48.0_wp * u(nr - 1_i32) + 36.0_wp * u(nr - 2_i32) - &
               16.0_wp * u(nr - 3_i32) + 3.0_wp * u(nr - 4_i32)) / (12.0_wp * h)
      g_l = d_rmt / u(nr) - 1.0_wp / r_mt

      ! tan(delta_l) = (k * j'_l - g_l * j_l) / (k * y'_l - g_l * y_l)
      num = k * djl(l) - g_l * jl(l)
      den = k * dyl(l) - g_l * yl(l)
      delta_l(l) = atan2(num, den)
      ! Keep phase shift in (-pi/2, pi/2] so V=0 gives delta_l = 0 (modulo pi invariant)
      if (delta_l(l) > 0.5_wp * acos(-1.0_wp)) delta_l(l) = delta_l(l) - acos(-1.0_wp)
      if (delta_l(l) < -0.5_wp * acos(-1.0_wp)) delta_l(l) = delta_l(l) + acos(-1.0_wp)
      tl_out(l) = -(sin(delta_l(l)) / k) * exp(C_I * delta_l(l))
    end do

    ierr = MSSPEC_OK
  end subroutine solve_radial_phase_shifts

end module phagen_scatter_f90
