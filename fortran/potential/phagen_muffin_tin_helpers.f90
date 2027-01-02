module phagen_muffin_tin_helpers
  ! Interpolation, neighbor-shell, and linear-log radial mesh helpers for Mattheiss MT.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, PI4 => FOUR_PI, ANTOAU_PHAGEN => PHAGEN_BOHR_ANG
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  implicit none
  private

  real(wp), parameter, public :: THIRD = 1.0_wp / 3.0_wp
  real(wp), parameter, public :: HS_SCALE = 0.88534138_wp
  integer(i32), parameter, public :: HS_MESH = 441_i32
  integer(i32), parameter, public :: HS_RD = 440_i32

  public :: bset_4
  public :: minterp_hs
  public :: mintegr_hs
  public :: alpha0_hs
  public :: dinterp_real
  public :: grpnei
  public :: linlogmesh

contains


  pure subroutine bset_4(pintrp, b)
    real(wp), intent(in) :: pintrp
    real(wp), intent(out) :: b(4)
    real(wp) :: pm
    pm = pintrp * (pintrp * pintrp - 1.0_wp) * (pintrp - 2.0_wp)
    b(1) = -pm / (6.0_wp * (pintrp + 1.0_wp))
    b(2) = pm / (2.0_wp * pintrp)
    b(3) = -pm / (2.0_wp * (pintrp - 1.0_wp))
    b(4) = pm / (6.0_wp * (pintrp - 2.0_wp))
  end subroutine bset_4

  pure subroutine minterp_hs(b_val, x1, d_out, r_arr)
    real(wp), intent(in) :: b_val, x1(HS_MESH), r_arr(HS_MESH)
    real(wp), intent(out) :: d_out

    integer(i32) :: i, l, lplace, n, iscale
    real(wp) :: b1(4), c(4), h, pintrp

    if (b_val < r_arr(2)) then
      d_out = 0.0_wp
      return
    else if (abs(b_val - r_arr(2)) <= 0.0_wp) then
      d_out = x1(2)
      return
    end if
    if (b_val > r_arr(440)) then
      d_out = x1(441)
      return
    else if (abs(b_val - r_arr(440)) <= 0.0_wp) then
      d_out = x1(440)
      return
    end if

    lplace = 2_i32
    do i = 1_i32, HS_MESH
      l = HS_MESH + 1_i32 - i
      if (r_arr(l) < b_val) then
        lplace = l
        exit
      else if (abs(r_arr(l) - b_val) <= 0.0_wp) then
        d_out = x1(l)
        return
      end if
    end do

    do n = 1_i32, 11_i32
      iscale = 41_i32 + 40_i32 * (n - 1_i32) - lplace
      if (iscale == 0_i32) then
        b1 = [x1(lplace - 2_i32), x1(lplace), x1(lplace + 1_i32), x1(lplace + 2_i32)]
        h = r_arr(lplace + 1_i32) - r_arr(lplace)
        pintrp = (b_val - r_arr(lplace)) / h
        call bset_4(pintrp, c)
        d_out = sum(c * b1)
        return
      else if (iscale == 1_i32) then
        b1 = [x1(lplace - 3_i32), x1(lplace - 1_i32), x1(lplace + 1_i32), x1(lplace + 2_i32)]
        h = r_arr(lplace + 2_i32) - r_arr(lplace + 1_i32)
        pintrp = (b_val - r_arr(lplace - 1_i32)) / h
        call bset_4(pintrp, c)
        d_out = sum(c * b1)
        return
      end if
    end do

    b1 = [x1(lplace - 1_i32), x1(lplace), x1(lplace + 1_i32), x1(lplace + 2_i32)]
    h = r_arr(lplace + 1_i32) - r_arr(lplace)
    pintrp = (b_val - r_arr(lplace)) / h
    call bset_4(pintrp, c)
    d_out = sum(c * b1)
  end subroutine minterp_hs

  pure subroutine mintegr_hs(x, y, r_arr, m2)
    real(wp), intent(in) :: x(HS_MESH), r_arr(HS_MESH)
    real(wp), intent(out) :: y(HS_MESH)
    integer(i32), intent(in) :: m2

    integer(i32) :: j, k, i
    real(wp) :: h

    h = r_arr(2)
    y = 0.0_wp
    y(2) = h * (5.0_wp * x(1) + 8.0_wp * x(2) - x(3)) / 12.0_wp
    i = 1_i32
    do j = 1_i32, 11_i32
      do k = 1_i32, 40_i32
        i = 40_i32 * (j - 1_i32) + k
        if (i > m2) return
        if (i < 440_i32) then
          y(i + 2_i32) = y(i) + h * (x(i) + 4.0_wp * x(i + 1_i32) + x(i + 2_i32)) / 3.0_wp
        end if
      end do
      h = h + h
      if (i /= 440_i32 .and. i + 3_i32 <= HS_MESH) then
        y(i + 2_i32) = y(i + 1_i32) + &
                       h * (5.0_wp * x(i + 1_i32) + 8.0_wp * x(i + 2_i32) - x(i + 3_i32)) / 12.0_wp
      end if
    end do
  end subroutine mintegr_hs

  pure subroutine alpha0_hs(ap, zint, alpha_out, r_m1, r_m2, imax)
    real(wp), intent(in) :: ap, zint(HS_MESH), r_m1(HS_MESH), r_m2(HS_MESH)
    real(wp), intent(out) :: alpha_out(HS_MESH)
    integer(i32), intent(in) :: imax

    integer(i32) :: i
    real(wp) :: xval1, xval2

    alpha_out = 0.0_wp
    do i = 2_i32, imax
      call minterp_hs(ap + r_m1(i), zint, xval1, r_m2)
      call minterp_hs(abs(ap - r_m1(i)), zint, xval2, r_m2)
      alpha_out(i) = (xval1 - xval2) / (2.0_wp * ap)
    end do
  end subroutine alpha0_hs

  pure subroutine dinterp_real(r, p, n, rs, ps, dps, deriv)
    integer(i32), intent(in) :: n
    real(wp), intent(in) :: r(n), p(n), rs
    logical, intent(in) :: deriv
    real(wp), intent(out) :: ps, dps

    integer(i32) :: j, i, k
    real(wp) :: term, denom, dterm, dterm1

    ps = 0.0_wp
    dps = 0.0_wp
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
  end subroutine dinterp_real

  subroutine grpnei(itype, xc, yc, zc, groupn, nat, ngbr, neighb, numnei, dist_out)
    integer(i32), intent(in) :: itype, nat, groupn(nat)
    real(wp), intent(in) :: xc(nat), yc(nat), zc(nat)
    integer(i32), intent(out) :: ngbr, neighb(nat), numnei(nat)
    real(wp), intent(out) :: dist_out(nat)

    real(wp), parameter :: epsilo = 1.0e-5_wp
    real(wp) :: x0, y0, z0, d, dismin, dtmp
    integer(i32) :: i, i2, j, idismi, n1tmp, n2tmp
    logical :: is_new

    neighb = 0_i32
    numnei = 0_i32
    dist_out = 0.0_wp
    if (itype == 0_i32) then
      x0 = 0.0_wp; y0 = 0.0_wp; z0 = 0.0_wp
    else
      x0 = xc(itype); y0 = yc(itype); z0 = zc(itype)
    end if

    ngbr = 0_i32
    do i = 1_i32, nat
      if (i == itype) cycle
      d = sqrt((xc(i) - x0)**2 + (yc(i) - y0)**2 + (zc(i) - z0)**2)
      is_new = .true.
      do i2 = 1_i32, ngbr
        if (abs(dist_out(i2) - d) < epsilo .and. groupn(neighb(i2)) == groupn(i)) then
          is_new = .false.
          numnei(i2) = numnei(i2) + 1_i32
        end if
      end do
      if (is_new) then
        ngbr = ngbr + 1_i32
        numnei(ngbr) = 1_i32
        neighb(ngbr) = i
        dist_out(ngbr) = d
      end if
    end do

    ! Sort ascending by distance (matches phagen_scf.f grpnei ordering for legacy parity)
    do i = 1_i32, ngbr
      dismin = huge(1.0_wp)
      idismi = i
      do j = i, ngbr
        if (dist_out(j) < dismin) then
          dismin = dist_out(j)
          idismi = j
        end if
      end do
      if (idismi /= i) then
        n1tmp = neighb(i); neighb(i) = neighb(idismi); neighb(idismi) = n1tmp
        n2tmp = numnei(i); numnei(i) = numnei(idismi); numnei(idismi) = n2tmp
        dtmp = dist_out(i); dist_out(i) = dist_out(idismi); dist_out(idismi) = dtmp
      end if
    end do
  end subroutine grpnei

  subroutine linlogmesh(drho, rho, r_real, kmax, kplace, rho_1, r_sub, alpha, beta, ierr)
    real(wp), intent(in) :: rho_1, r_sub, alpha, beta
    integer(i32), intent(in) :: kmax, kplace
    real(wp), intent(out) :: drho, rho(kmax), r_real(kmax)
    integer(i32), intent(out) :: ierr

    integer(i32) :: i, k, it
    real(wp) :: rhon, rn, eps_n

    ierr = MSSPEC_OK
    rho(kplace) = alpha * r_sub + beta * log(r_sub)
    rho(1) = rho_1
    drho = (rho(kplace) - rho(1)) / real(kmax - 4_i32, wp)
    rho(kmax) = rho(kplace) + 3.0_wp * drho
    do i = 2_i32, kmax
      rho(i) = rho(i - 1_i32) + drho
    end do

    rhon = rho(kplace)
    r_real(kplace) = r_sub
    rn = (rhon - beta * log(r_sub)) / alpha
    do i = kplace - 1_i32, 1_i32, -1_i32
      k = 0_i32
      do it = 1_i32, 200_i32
        if (abs(rn) <= tiny(1.0_wp)) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
        eps_n = (alpha * rn + beta * log(rn) - rho(i)) / (alpha * rn + beta)
        rn = rn * (1.0_wp - eps_n)
        if (rn < 0.0_wp) then
          rn = r_real(i + 1_i32) * 0.1_wp**k
          k = k + 1_i32
        end if
        if (abs(eps_n) <= 1.0e-6_wp) exit
      end do
      r_real(i) = rn
    end do

    rn = (rhon - beta * log(r_sub)) / alpha
    do i = kmax - 2_i32, kmax
      k = 0_i32
      do it = 1_i32, 200_i32
        if (abs(rn) <= tiny(1.0_wp)) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
        eps_n = (alpha * rn + beta * log(rn) - rho(i)) / (alpha * rn + beta)
        rn = rn * (1.0_wp - eps_n)
        if (rn < 0.0_wp) then
          rn = r_real(i - 1_i32) * 10.0_wp**k
          k = k + 1_i32
        end if
        if (abs(eps_n) <= 1.0e-6_wp) exit
      end do
      r_real(i) = rn
    end do
  end subroutine linlogmesh


end module phagen_muffin_tin_helpers
