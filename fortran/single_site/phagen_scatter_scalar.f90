module phagen_scatter_f90
  use spec_kinds, only: wp, i32
  use spec_constants, only: C_I
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC
  implicit none
  private

  real(wp), parameter :: PI_PH = 3.141592653589793_wp
  real(wp), parameter :: FSC = 7.29735e-3_wp
  real(wp), parameter :: FSCS4 = 1.331283e-5_wp

  public :: solve_radial_phase_shifts
  public :: csbf_f90
  public :: cshf2_f90
  public :: interp_c7
  public :: defint0_c
  public :: integrcm_c
  public :: pgenll1m_f90

contains

  pure subroutine sph_jy(lmax, x, jl, yl, djl, dyl)
    ! Computes real spherical Bessel j_l(x), Neumann y_l(x), and their derivatives
    ! for real x > 0. Uses Miller downward recurrence for j_l (accurate for all l <= lmax)
    ! and upward recurrence for y_l.
    integer(i32), intent(in) :: lmax
    real(wp), intent(in) :: x
    real(wp), intent(out) :: jl(0:lmax), yl(0:lmax), djl(0:lmax), dyl(0:lmax)

    integer(i32) :: l, l_start
    real(wp) :: f_prev, f_curr, f_next, j0_exact, j1_exact, norm, sx, cx

    sx = sin(x)
    cx = cos(x)

    yl(0) = -cx / x
    if (lmax >= 1_i32) then
      yl(1) = -cx / (x * x) - sx / x
    end if
    do l = 2_i32, lmax
      yl(l) = real(2_i32 * l - 1_i32, wp) / x * yl(l - 1_i32) - yl(l - 2_i32)
    end do

    j0_exact = sx / x
    if (lmax == 0_i32) then
      jl(0) = j0_exact
      djl(0) = cx / x - sx / (x * x)
      dyl(0) = sx / x + cx / (x * x)
      return
    end if

    j1_exact = sx / (x * x) - cx / x
    l_start = max(lmax + 25_i32, int(x, i32) + 30_i32)
    f_next = 0.0_wp
    f_curr = 1.0e-30_wp
    jl = 0.0_wp
    do l = l_start - 1_i32, 0_i32, -1_i32
      f_prev = real(2_i32 * l + 3_i32, wp) / x * f_curr - f_next
      if (l <= lmax) jl(l) = f_prev
      if (abs(f_prev) > 1.0e100_wp) then
        f_prev = f_prev * 1.0e-100_wp
        f_curr = f_curr * 1.0e-100_wp
        jl = jl * 1.0e-100_wp
      end if
      f_next = f_curr
      f_curr = f_prev
    end do
    if (abs(j0_exact) >= abs(j1_exact) .and. abs(jl(0)) > 0.0_wp) then
      norm = j0_exact / jl(0)
    else
      norm = j1_exact / jl(1)
    end if
    jl = jl * norm

    djl(0) = -jl(1)
    dyl(0) = -yl(1)
    do l = 1_i32, lmax
      djl(l) = jl(l - 1_i32) - real(l + 1_i32, wp) / x * jl(l)
      dyl(l) = yl(l - 1_i32) - real(l + 1_i32, wp) / x * yl(l)
    end do
  end subroutine sph_jy

  subroutine solve_radial_phase_shifts(r_mesh, v_pot_ry, e_kin_ry, lmax, delta_l, tl_out, ierr)
    ! Pure F2008+ continuum radial Schrodinger solver (Rydberg atomic units).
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

      d_rmt = (25.0_wp * u(nr) - 48.0_wp * u(nr - 1_i32) + 36.0_wp * u(nr - 2_i32) - &
               16.0_wp * u(nr - 3_i32) + 3.0_wp * u(nr - 4_i32)) / (12.0_wp * h)
      g_l = d_rmt / u(nr) - 1.0_wp / r_mt

      num = k * djl(l) - g_l * jl(l)
      den = k * dyl(l) - g_l * yl(l)
      delta_l(l) = atan2(num, den)
      if (delta_l(l) > 0.5_wp * PI_PH) delta_l(l) = delta_l(l) - PI_PH
      if (delta_l(l) < -0.5_wp * PI_PH) delta_l(l) = delta_l(l) + PI_PH
      tl_out(l) = -(sin(delta_l(l)) / k) * exp(C_I * delta_l(l))
    end do

    ierr = MSSPEC_OK
  end subroutine solve_radial_phase_shifts

  pure subroutine csbf_f90(x, y, max_n, sbf, dsbf, ierr)
    ! Complex spherical Bessel functions j_0..j_{max_n-1}(x) and d/dr = y * j_l'(x).
    complex(wp), intent(in) :: x, y
    integer(i32), intent(in) :: max_n
    complex(wp), intent(out) :: sbf(max_n), dsbf(max_n)
    integer(i32), intent(out) :: ierr

    integer(i32) :: j, k, i, jmin, kmax, mmx
    real(wp) :: xf1
    complex(wp) :: sbf1, sbf2, sbfk, rat, dsbf1, j0_ex, j1_ex, z, a, b, sbfj

    sbf = (0.0_wp, 0.0_wp)
    dsbf = (0.0_wp, 0.0_wp)
    if (max_n < 1_i32 .or. max_n > 2000_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    ierr = MSSPEC_OK
    dsbf1 = (0.0_wp, 0.0_wp)

    if (abs(x) >= 0.5_wp) then
      j0_ex = sin(x) / x
      j1_ex = sin(x) / (x * x) - cos(x) / x
      if (max_n == 1_i32) then
        sbf(1) = j0_ex
        dsbf1 = -j1_ex
      else
        sbf2 = (0.0_wp, 0.0_wp)
        if (abs(x) < 2.0_wp) then
          sbf1 = 1.0e-38_wp * (0.5_wp, 0.5_wp)
        else
          sbf1 = 1.0e-25_wp * (0.5_wp, 0.5_wp)
        end if
        jmin = 10_i32 + int(abs(x), i32)
        kmax = max_n + jmin - 1_i32
        k = max_n
        xf1 = real(2_i32 * kmax + 1_i32, wp)
        do j = 1_i32, kmax
          sbfk = xf1 * sbf1 / x - sbf2
          sbf2 = sbf1
          sbf1 = sbfk
          xf1 = xf1 - 2.0_wp
          if (j >= jmin) then
            sbf(k) = sbfk
            k = k - 1_i32
          end if
        end do
        if (abs(j0_ex) >= abs(j1_ex) .and. abs(sbf(1)) > 0.0_wp) then
          rat = j0_ex / sbf(1)
        else if (abs(sbf(2)) > 0.0_wp) then
          rat = j1_ex / sbf(2)
        else
          rat = (0.0_wp, 0.0_wp)
        end if
        sbf = rat * sbf
        dsbf1 = -sbf(2)
      end if
    else
      z = -0.5_wp * x * x
      a = (1.0_wp, 0.0_wp)
      mmx = max_n
      if (max_n == 1_i32 .and. abs(y) > 0.0_wp) mmx = 2_i32
      do j = 1_i32, mmx
        sbfj = a
        b = a
        do i = 1_i32, 40_i32
          b = b * z / real(i * (2_i32 * (j + i) - 1_i32), wp)
          sbfj = sbfj + b
          if (abs(b) <= 1.0e-15_wp * abs(sbfj)) exit
        end do
        if (j == 2_i32) dsbf1 = -sbfj
        if (j <= max_n) sbf(j) = sbfj
        a = a * x / cmplx(real(2_i32 * j + 1_i32, wp), 0.0_wp, kind=wp)
      end do
    end if

    if (abs(y) <= 0.0_wp) return
    dsbf(1) = y * dsbf1
    do i = 2_i32, max_n
      dsbf(i) = y * (sbf(i - 1_i32) - cmplx(real(i, wp), 0.0_wp, kind=wp) * sbf(i) / x)
    end do
  end subroutine csbf_f90

  pure subroutine cshf2_f90(x, y, max_n, shf, dshf, ierr)
    ! Returns i * h_l^-(x) = y_l(x) + i * j_l(x) and its r-derivative matching cshf2.
    complex(wp), intent(in) :: x, y
    integer(i32), intent(in) :: max_n
    complex(wp), intent(out) :: shf(max_n), dshf(max_n)
    integer(i32), intent(out) :: ierr

    integer(i32) :: j, k, i, jmin, kmax, mmx
    real(wp) :: xf1
    complex(wp) :: sbf1, sbf2, sbfk, rat, j0_ex, j1_ex, z, a, b, sbfj, shf1_next

    shf = (0.0_wp, 0.0_wp)
    dshf = (0.0_wp, 0.0_wp)
    if (max_n < 1_i32 .or. max_n > 2000_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    ierr = MSSPEC_OK
    j1_ex = (0.0_wp, 0.0_wp)

    if (abs(x) >= 0.5_wp) then
      j0_ex = sin(x) / x
      j1_ex = sin(x) / (x * x) - cos(x) / x
      if (max_n == 1_i32) then
        shf(1) = j0_ex
      else
        sbf2 = (0.0_wp, 0.0_wp)
        if (abs(x) < 2.0_wp) then
          sbf1 = 1.0e-38_wp * (0.5_wp, 0.5_wp)
        else
          sbf1 = 1.0e-25_wp * (0.5_wp, 0.5_wp)
        end if
        jmin = 10_i32 + int(abs(x), i32)
        kmax = max_n + jmin - 1_i32
        k = max_n
        xf1 = real(2_i32 * kmax + 1_i32, wp)
        do j = 1_i32, kmax
          sbfk = xf1 * sbf1 / x - sbf2
          sbf2 = sbf1
          sbf1 = sbfk
          xf1 = xf1 - 2.0_wp
          if (j >= jmin) then
            shf(k) = sbfk
            k = k - 1_i32
          end if
        end do
        if (abs(j0_ex) >= abs(j1_ex) .and. abs(shf(1)) > 0.0_wp) then
          rat = j0_ex / shf(1)
        else if (abs(shf(2)) > 0.0_wp) then
          rat = j1_ex / shf(2)
        else
          rat = (0.0_wp, 0.0_wp)
        end if
        shf = rat * shf
      end if
    else
      z = -0.5_wp * x * x
      a = (1.0_wp, 0.0_wp)
      mmx = max_n
      if (max_n == 1_i32 .and. abs(y) > 0.0_wp) mmx = 2_i32
      do j = 1_i32, mmx
        sbfj = a
        b = a
        do i = 1_i32, 40_i32
          b = b * z / real(i * (2_i32 * (j + i) - 1_i32), wp)
          sbfj = sbfj + b
          if (abs(b) <= 1.0e-15_wp * abs(sbfj)) exit
        end do
        if (j == 2_i32) j1_ex = sbfj
        if (j <= max_n) shf(j) = sbfj
        a = a * x / cmplx(real(2_i32 * j + 1_i32, wp), 0.0_wp, kind=wp)
      end do
    end if

    sbf2 = -cos(x) / x
    sbf1 = (sbf2 - sin(x)) / x
    dshf(1) = sbf2
    if (max_n >= 2_i32) then
      dshf(2) = sbf1
      xf1 = 3.0_wp
      do i = 3_i32, max_n
        sbfk = xf1 * sbf1 / x - sbf2
        dshf(i) = sbfk
        sbf2 = sbf1
        sbf1 = sbfk
        xf1 = xf1 + 2.0_wp
      end do
    end if
    shf = C_I * shf + dshf

    if (abs(y) <= 0.0_wp) return
    if (max_n >= 2_i32) then
      dshf(1) = -y * shf(2)
      do i = 2_i32, max_n
        dshf(i) = y * (shf(i - 1_i32) - cmplx(real(i, wp), 0.0_wp, kind=wp) * shf(i) / x)
      end do
    else
      shf1_next = C_I * j1_ex + sbf1
      dshf(1) = -y * shf1_next
    end if
  end subroutine cshf2_f90

  pure subroutine interp_c7(r, p, n, rs, ps, dps, deriv)
    integer(i32), intent(in) :: n
    real(wp), intent(in) :: r(n), rs
    complex(wp), intent(in) :: p(n)
    logical, intent(in) :: deriv
    complex(wp), intent(out) :: ps, dps

    integer(i32) :: j, i, k
    real(wp) :: term, denom, dterm, dterm1

    ps = (0.0_wp, 0.0_wp)
    dps = (0.0_wp, 0.0_wp)
    do j = 1_i32, n
      term = 1.0_wp
      denom = 1.0_wp
      dterm = 0.0_wp
      do i = 1_i32, n
        if (i == j) cycle
        denom = denom * (r(j) - r(i))
        term = term * (rs - r(i))
        if (deriv) then
          dterm1 = 1.0_wp
          do k = 1_i32, n
            if (k == j .or. k == i) cycle
            dterm1 = dterm1 * (rs - r(k))
          end do
          dterm = dterm + dterm1
        end if
      end do
      if (deriv) dps = dps + dterm * p(j) / denom
      ps = ps + term * p(j) / denom
    end do
  end subroutine interp_c7

  pure subroutine defint0_c(f, dx, kmax, a_out, id)
    integer(i32), intent(in) :: kmax, id
    complex(wp), intent(in) :: f(kmax)
    real(wp), intent(in) :: dx
    complex(wp), intent(out) :: a_out

    complex(wp) :: f0
    integer(i32) :: k0, k

    if (id == 1_i32) then
      f0 = (0.0_wp, 0.0_wp)
    else
      f0 = 5.0_wp * f(1) - 10.0_wp * f(2) + 10.0_wp * f(3) - 5.0_wp * f(4) + f(5)
    end if
    k0 = 0_i32
    a_out = dx * (251.0_wp * f0 + 646.0_wp * f(1) - 264.0_wp * f(2) + &
                  106.0_wp * f(3) - 19.0_wp * f(4)) / 720.0_wp
    a_out = a_out + dx * (-19.0_wp * f0 + 346.0_wp * f(1) + 456.0_wp * f(2) - &
                          74.0_wp * f(3) + 11.0_wp * f(4)) / 720.0_wp
    a_out = a_out + dx * (11.0_wp * f0 - 74.0_wp * f(1) + 456.0_wp * f(2) + &
                          346.0_wp * f(3) - 19.0_wp * f(4)) / 720.0_wp
    do k = k0 + 4_i32, kmax
      a_out = a_out + dx * (9.0_wp * f(k) + 19.0_wp * f(k - 1_i32) - &
                            5.0_wp * f(k - 2_i32) + f(k - 3_i32)) / 24.0_wp
    end do
  end subroutine defint0_c

  pure subroutine integrcm_c(f, dx, kmax, a_out, id)
    integer(i32), intent(in) :: kmax, id
    complex(wp), intent(in) :: f(kmax)
    real(wp), intent(in) :: dx
    complex(wp), intent(out) :: a_out(kmax)

    complex(wp) :: f0
    integer(i32) :: k0, k

    if (id == 1_i32) then
      k0 = 0_i32
      f0 = (0.0_wp, 0.0_wp)
    else
      k0 = 1_i32
      a_out(1) = (0.0_wp, 0.0_wp)
      f0 = f(1)
    end if
    a_out(k0 + 1_i32) = dx * (251.0_wp * f0 + 646.0_wp * f(k0 + 1_i32) - &
                              264.0_wp * f(k0 + 2_i32) + 106.0_wp * f(k0 + 3_i32) - &
                              19.0_wp * f(k0 + 4_i32)) / 720.0_wp
    a_out(k0 + 2_i32) = a_out(k0 + 1_i32) + dx * (-19.0_wp * f0 + 346.0_wp * f(k0 + 1_i32) + &
                              456.0_wp * f(k0 + 2_i32) - 74.0_wp * f(k0 + 3_i32) + &
                              11.0_wp * f(k0 + 4_i32)) / 720.0_wp
    a_out(k0 + 3_i32) = a_out(k0 + 2_i32) + dx * (11.0_wp * f0 - 74.0_wp * f(k0 + 1_i32) + &
                              456.0_wp * f(k0 + 2_i32) + 346.0_wp * f(k0 + 3_i32) - &
                              19.0_wp * f(k0 + 4_i32)) / 720.0_wp
    do k = k0 + 4_i32, kmax
      a_out(k) = a_out(k - 1_i32) + dx * (9.0_wp * f(k) + 19.0_wp * f(k - 1_i32) - &
                 5.0_wp * f(k - 2_i32) + f(k - 3_i32)) / 24.0_wp
    end do
    if (mod(id, 2_i32) == 0_i32) then
      do k = 1_i32, kmax
        a_out(k) = a_out(kmax) - a_out(k)
      end do
    end if
  end subroutine integrcm_c

  pure subroutine pgenll1m_f90(l, en_ry, h, rx, v_ll, b_ll, kmax, kplx, rs, xe, alpha, beta, &
                               y0, y1, sbf_l, dsbf_l, shf_l, dshf_l, p_out, ramf_out, stmat_out)
    ! Linear-log Numerov solver matching phagen's pgenll1m (supports both NR and SR).
    integer(i32), intent(in) :: l, kmax, kplx
    real(wp), intent(in) :: en_ry, h, rx(kmax), rs, alpha, beta
    complex(wp), intent(in) :: v_ll(kmax), b_ll(kmax), xe, y0, y1
    complex(wp), intent(in) :: sbf_l, dsbf_l, shf_l, dshf_l
    complex(wp), intent(out) :: p_out(kmax), ramf_out, stmat_out

    complex(wp) :: am(0:kmax), bm(0:kmax), um(0:kmax), vm(0:kmax)
    complex(wp) :: ps, dps, x_ld, ramff
    real(wp) :: a_ll, hsq12, rxi, arb2
    integer(i32) :: i, kplx3

    a_ll = real((l + 1_i32) * l, wp)
    hsq12 = h * h / 12.0_wp
    vm(1) = (0.0_wp, 0.0_wp)
    um(1) = (1.0_wp, 0.0_wp)
    am(0) = (0.0_wp, 0.0_wp)
    bm(0) = (0.0_wp, 0.0_wp)

    do i = 1_i32, kmax
      rxi = rx(i)
      arb2 = (alpha * rxi + beta)**2
      am(i) = 1.0_wp + (1.0_wp / arb2) * (rxi * rxi * (en_ry - v_ll(i)) - a_ll - &
              beta * (alpha * rxi + 0.25_wp * beta) / arb2) * hsq12
      bm(i) = 2.0_wp * (6.0_wp - 5.0_wp * am(i))
    end do

    do i = 2_i32, kmax - 1_i32
      vm(i) = am(i + 1_i32) / (bm(i) - am(i - 1_i32) * vm(i - 1_i32))
    end do
    do i = 2_i32, kmax
      um(i) = um(i - 1_i32) * am(i - 1_i32) / (bm(i) - am(i - 1_i32) * vm(i - 1_i32))
    end do

    p_out(1) = y0 * sqrt(alpha + beta / rx(1))
    p_out(2) = y1 * sqrt(alpha + beta / rx(2))
    do i = 2_i32, kmax - 1_i32
      p_out(i + 1_i32) = (p_out(i) - um(i) * p_out(1)) / vm(i)
    end do
    do i = 1_i32, kmax
      p_out(i) = p_out(i) * sqrt(rx(i) / (alpha * rx(i) + beta)) * &
                 (0.5_wp * FSC) / sqrt(b_ll(i)) / rx(i)
    end do

    kplx3 = kplx - 3_i32
    call interp_c7(rx(kplx3:kplx3 + 6_i32), p_out(kplx3:kplx3 + 6_i32), 7_i32, rs, ps, dps, .true.)
    x_ld = dps / ps
    ramff = sbf_l * x_ld - dsbf_l
    stmat_out = ramff / (shf_l * x_ld - dshf_l)
    ramf_out = ramff * ps * rs * rs * xe
  end subroutine pgenll1m_f90

end module phagen_scatter_f90
