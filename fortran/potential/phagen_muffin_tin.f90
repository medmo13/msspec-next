module phagen_muffin_tin
  ! Pure Fortran 2008+ port of Mattheiss superposition (rhoat, moldat, grpnei,
  ! molpot, alpha0, inpot) and linear-log mesh (llmesh, linlogmesh).
  ! Zero COMMON, zero EQUIVALENCE, zero STOP, zero file I/O, 100% ALLOCATABLE.
  use spec_kinds, only: wp, i32
  use spec_constants, only: PI, PI4 => FOUR_PI, ANTOAU_PHAGEN => PHAGEN_BOHR_ANG
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_ALLOC, MSSPEC_ERR_NUMERIC
  use phagen_atomic, only: phagen_atom_density
  implicit none
  private

  real(wp), parameter :: THIRD = 1.0_wp / 3.0_wp
  real(wp), parameter :: HS_SCALE = 0.88534138_wp
  integer(i32), parameter, public :: HS_MESH = 441_i32
  integer(i32), parameter, public :: HS_RD = 440_i32

  ! Schwarz alpha parameters (Phys. Rev. B 5, 2466 (1972)) matching moldat
  real(wp), parameter :: ALPHAP(100) = [ &
    0.978_wp, 0.773_wp, 0.781_wp, 0.768_wp, 0.765_wp, 0.759_wp, 0.752_wp, 0.744_wp, &
    0.737_wp, 0.731_wp, 0.731_wp, 0.729_wp, 0.728_wp, 0.727_wp, 0.726_wp, 0.725_wp, &
    0.723_wp, 0.722_wp, 0.721_wp, 0.720_wp, 0.718_wp, 0.717_wp, 0.716_wp, 0.714_wp, &
    0.713_wp, 0.712_wp, 0.710_wp, 0.709_wp, 0.707_wp, 0.707_wp, 0.707_wp, 0.707_wp, &
    0.707_wp, 0.706_wp, 0.706_wp, 0.706_wp, 0.706_wp, 0.705_wp, 0.705_wp, 0.704_wp, &
    0.704_wp, 0.704_wp, 0.704_wp, 0.704_wp, 0.704_wp, 0.704_wp, 0.704_wp, 0.704_wp, &
    0.704_wp, 0.704_wp, 0.703_wp, 0.703_wp, 0.703_wp, 0.703_wp, 0.703_wp, 0.703_wp, &
    0.703_wp, 0.703_wp, 0.703_wp, 0.703_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, &
    0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, &
    0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, &
    0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, &
    0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, &
    0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp, 0.702_wp &
  ]

  type, public :: muffin_tin_t
    integer(i32) :: n_atoms = 0_i32
    integer(i32) :: n_types = 0_i32
    integer(i32) :: absorber = 1_i32
    real(wp) :: rs_os = 0.0_wp
    real(wp) :: rhoint = 0.0_wp
    real(wp) :: vcoulint = 0.0_wp
    real(wp) :: vcons_real = 0.0_wp
    real(wp) :: eftr = 0.0_wp
    real(wp) :: ll_alpha = 0.5_wp
    real(wp) :: ll_beta = 1.0_wp
    integer(i32) :: rdx_max = 0_i32

    integer(i32), allocatable :: nz_type(:)
    real(wp), allocatable :: rs_type(:)
    real(wp), allocatable :: h_hs(:)
    integer(i32), allocatable :: kplace(:)
    integer(i32), allocatable :: kmax(:)
    real(wp), allocatable :: r_hs(:, :)
    real(wp), allocatable :: v_coul(:, :)
    real(wp), allocatable :: rho_tot(:, :)

    integer(i32), allocatable :: kmx(:)
    integer(i32), allocatable :: kplx(:)
    real(wp), allocatable :: hx_ll(:)
    real(wp), allocatable :: rx_ll(:, :)
  end type muffin_tin_t

  public :: build_muffin_tin
  public :: dinterp_real
  public :: ANTOAU_PHAGEN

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

  subroutine build_muffin_tin(nat, n_types, coords_bohr, z_atoms, groupn_1based, &
                              rep_idx_1based, ihole, charelx_ex, irho, i_exc_pot, &
                              ionicity_by_z, ovlpfac, mt, ierr, hydrogen_radius_ang, &
                              mt_radius_ang_type, mt_radius_scale_type)
    ! Builds atomic densities, Mattheiss superposed potential/density, Norman MT radii,
    ! interstitial V_0/rho_0/E_F, and linear-log radial mesh matching phagen vgen + inpot + llmesh.
    ! Atoms are ordered by equivalence class: representative rep_idx_1based(t) for t=1..n_types.
    integer(i32), intent(in) :: nat, n_types, z_atoms(nat), groupn_1based(nat)
    integer(i32), intent(in) :: rep_idx_1based(n_types), ihole, irho, i_exc_pot
    real(wp), intent(in) :: coords_bohr(3, nat), ionicity_by_z(0:100), ovlpfac
    logical, intent(in) :: charelx_ex
    type(muffin_tin_t), intent(out) :: mt
    integer(i32), intent(out) :: ierr
    real(wp), intent(in), optional :: hydrogen_radius_ang
    real(wp), intent(in), optional :: mt_radius_ang_type(n_types), mt_radius_scale_type(n_types)

    integer(i32) :: ndat_tot, m, n, i, j, k, ng, mn, mval, imax, nzat, npa, alloc_stat
    integer(i32) :: kmin, kmax_n, kpl, kpl0, kmax_l, n_kmx, k_interp
    integer(i32) :: npac(0:100)
    real(wp) :: chs, deltax, x_hs(HS_MESH), r_tmp(HS_MESH), tz, ovlf, chperc
    real(wp) :: exafco, fac2, chpci, volume, vcon_sum, rocon_sum, fmkf, dummy
    real(wp) :: an_max, rk_mx, dpas, x0_ll, rho_1, xmax_ll, z_at
    real(wp) :: xc(nat), yc(nat), zc(nat), exfact_m(n_types + 1_i32), rsc(n_types + 1_i32)
    real(wp) :: rs_all(n_types + 1_i32), vint_all(n_types + 1_i32), chg_all(n_types + 1_i32)
    real(wp), allocatable :: ro(:, :), r_grid(:, :), rv(:, :)
    real(wp), allocatable :: v_mol(:, :), rototl_mol(:, :), beta_mol(:, :), gamma_mol(:, :)
    real(wp), allocatable :: alpha_arr(:), snlo(:), xi(:), xj(:), q_arr(:), zpalph(:), rot(:)
    integer(i32), allocatable :: ngbr_arr(:), neighb_tmp(:), numnei_tmp(:)
    integer(i32), allocatable :: natan(:, :), na_cnt(:, :), nat1_lbl(:, :), nimax(:)
    real(wp), allocatable :: dist_tmp(:), an_dist(:, :), rho_ll(:), r_ll_tmp(:)

    ierr = MSSPEC_OK
    if (nat <= 0_i32 .or. n_types <= 0_i32 .or. n_types > nat) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    if (ovlpfac < 0.0_wp) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    do i = 1_i32, nat
      if (z_atoms(i) < 0_i32 .or. z_atoms(i) > 100_i32 .or. &
          groupn_1based(i) < 1_i32 .or. groupn_1based(i) > n_types) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
    end do
    do i = 1_i32, n_types
      if (rep_idx_1based(i) < 1_i32 .or. rep_idx_1based(i) > nat) then
        ierr = MSSPEC_ERR_INVALID_ARG
        return
      end if
    end do
    ovlf = ovlpfac
    chperc = 0.005_wp
    ndat_tot = n_types + 1_i32 ! index 1 = outer sphere, 2..n_types+1 = prototypical atoms

    allocate(ro(HS_MESH, ndat_tot), r_grid(HS_MESH, ndat_tot), rv(HS_MESH, ndat_tot), &
             v_mol(HS_MESH, ndat_tot), rototl_mol(HS_MESH, ndat_tot), &
             beta_mol(HS_MESH, ndat_tot), gamma_mol(HS_MESH, ndat_tot), &
             alpha_arr(HS_MESH), snlo(HS_MESH), xi(HS_MESH), xj(HS_MESH), &
             q_arr(HS_MESH), zpalph(HS_MESH), rot(HS_MESH), &
             ngbr_arr(ndat_tot), neighb_tmp(nat), numnei_tmp(nat), dist_tmp(nat), &
             natan(nat, ndat_tot), na_cnt(nat, ndat_tot), nat1_lbl(nat, ndat_tot), &
             an_dist(nat, ndat_tot), nimax(ndat_tot), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if

    ro = 0.0_wp
    r_grid = 0.0_wp
    rv = 0.0_wp
    v_mol = 0.0_wp
    rototl_mol = 0.0_wp
    beta_mol = 0.0_wp
    gamma_mol = 0.0_wp
    ngbr_arr = 0_i32
    natan = 0_i32
    na_cnt = 0_i32
    nat1_lbl = 0_i32
    an_dist = 0.0_wp

    do i = 1_i32, nat
      xc(i) = coords_bohr(1, i)
      yc(i) = coords_bohr(2, i)
      zc(i) = coords_bohr(3, i)
    end do

    ! Herman-Skillman 441-point base x mesh (11 blocks x 40 steps, doubling)
    i = 1_i32
    x_hs(1) = 0.0_wp
    deltax = 0.0025_wp
    do j = 1_i32, 11_i32
      do k = 1_i32, 40_i32
        i = i + 1_i32
        x_hs(i) = x_hs(i - 1_i32) + deltax
      end do
      deltax = deltax + deltax
    end do

    ! 1) Atomic charge densities (rhoat)
    npac = 0_i32
    do m = 2_i32, ndat_tot
      nzat = z_atoms(rep_idx_1based(m - 1_i32))
      if (nzat == 0_i32) cycle
      chs = HS_SCALE / (real(nzat, wp)**THIRD)
      r_tmp(1) = 0.0_wp
      do i = 2_i32, HS_MESH
        r_tmp(i) = chs * x_hs(i)
      end do
      if (npac(nzat) == 0_i32) then
        k = 0_i32
        if (m == 2_i32 .and. charelx_ex) k = ihole
        call phagen_atom_density(nzat, k, r_tmp(1:440), ro(1:440, m), ionicity_by_z(nzat), ierr)
        if (ierr /= MSSPEC_OK) return
        if (m /= 2_i32) npac(nzat) = m
      else
        ro(:, m) = ro(:, npac(nzat))
      end if
    end do

    ! Exchange alpha parameters (moldat)
    exafco = 0.0_wp
    npa = 0_i32
    do i = 1_i32, nat
      nzat = z_atoms(i)
      if (nzat /= 0_i32) then
        npa = npa + 1_i32
        if (i_exc_pot /= 4_i32 .and. i_exc_pot /= 5_i32) then
          exafco = exafco + ALPHAP(nzat)
        end if
      end if
    end do
    if (npa > 0_i32) exafco = exafco / real(npa, wp)
    exfact_m(1) = exafco
    do m = 2_i32, ndat_tot
      nzat = z_atoms(rep_idx_1based(m - 1_i32))
      if (nzat == 0_i32 .or. i_exc_pot == 4_i32 .or. i_exc_pot == 5_i32) then
        exfact_m(m) = merge(0.0_wp, exafco, i_exc_pot == 4_i32 .or. i_exc_pot == 5_i32)
      else
        exfact_m(m) = ALPHAP(nzat)
      end if
    end do

    ! Neighbor groups for outer sphere (m=1) and each prototypical atom (m=2..ndat_tot)
    call grpnei(0_i32, xc, yc, zc, groupn_1based, nat, ngbr_arr(1), neighb_tmp, numnei_tmp, dist_tmp)
    do i = 1_i32, ngbr_arr(1)
      natan(i, 1) = groupn_1based(neighb_tmp(i)) + 1_i32
      na_cnt(i, 1) = numnei_tmp(i)
      nat1_lbl(i, 1) = neighb_tmp(i)
      an_dist(i, 1) = dist_tmp(i)
    end do
    an_max = 0.0_wp
    if (ngbr_arr(1) > 0_i32) an_max = maxval(an_dist(1:ngbr_arr(1), 1))

    do m = 2_i32, ndat_tot
      k = rep_idx_1based(m - 1_i32)
      call grpnei(k, xc, yc, zc, groupn_1based, nat, ngbr_arr(m), neighb_tmp, numnei_tmp, dist_tmp)
      do i = 1_i32, ngbr_arr(m)
        natan(i, m) = groupn_1based(neighb_tmp(i)) + 1_i32
        na_cnt(i, m) = numnei_tmp(i)
        nat1_lbl(i, m) = neighb_tmp(i)
        an_dist(i, m) = dist_tmp(i)
      end do
    end do

    ! Radial grids and isolated atomic Coulomb potentials RV = r * V_coul (molpot)
    r_grid(1, 1) = 0.0_wp
    chs = HS_SCALE * 0.0025_wp
    i = 1_i32
    do j = 1_i32, 11_i32
      do k = 1_i32, 40_i32
        i = i + 1_i32
        r_grid(i, 1) = r_grid(i - 1_i32, 1) + chs
      end do
      chs = 2.0_wp * chs
    end do
    rv(:, 1) = 0.0_wp

    do m = 2_i32, ndat_tot
      nzat = z_atoms(rep_idx_1based(m - 1_i32))
      if (nzat == 0_i32) then
        chs = HS_SCALE * 0.0025_wp
      else
        chs = HS_SCALE * 0.0025_wp / (real(nzat, wp)**THIRD)
      end if
      r_grid(1, m) = 0.0_wp
      i = 1_i32
      do j = 1_i32, 11_i32
        do k = 1_i32, 40_i32
          i = i + 1_i32
          r_grid(i, m) = r_grid(i - 1_i32, m) + chs
        end do
        chs = 2.0_wp * chs
      end do
      rot = ro(:, m)
      call mintegr_hs(rot, xi, r_grid(:, m), HS_MESH)
      q_arr(1) = 0.0_wp
      do i = 2_i32, HS_MESH
        q_arr(i) = rot(i) / r_grid(i, m)
      end do
      call mintegr_hs(q_arr, xj, r_grid(:, m), HS_MESH)
      tz = 2.0_wp * real(nzat, wp)
      do i = 1_i32, HS_MESH
        rv(i, m) = -tz + 2.0_wp * (xi(i) + r_grid(i, m) * (xj(HS_MESH) - xj(i)))
      end do
    end do

    ! 2) Mattheiss superposition for outer sphere (m=1) and each prototypical atom (m=2..ndat_tot)
    rsc = 0.0_wp
    nimax = HS_MESH
    do m = 1_i32, ndat_tot
      if (m > 1_i32 .and. ngbr_arr(m) > 0_i32) then
        do j = 1_i32, HS_MESH
          if (r_grid(j, m) >= an_dist(1, m)) then
            nimax(m) = j
            exit
          end if
        end do
      end if
      imax = nimax(m)
      zpalph = 0.0_wp
      beta_mol(:, m) = 0.0_wp
      rototl_mol(:, m) = 0.0_wp
      gamma_mol(:, m) = 0.0_wp

      do i = 1_i32, ngbr_arr(m)
        mval = natan(i, m)
        if (mval == 1_i32) cycle
        if (an_dist(i, m) <= 1.0e-5_wp) then
          do j = 2_i32, imax
            call minterp_hs(r_grid(j, m), rv(:, mval), dummy, r_grid(:, mval))
            zpalph(j) = zpalph(j) + real(na_cnt(i, m), wp) * dummy
            beta_mol(j, m) = beta_mol(j, m) - &
                             0.5_wp * dummy * real(na_cnt(i, m), wp) * r_grid(j, m)**2
            call minterp_hs(r_grid(j, m), ro(:, mval), dummy, r_grid(:, mval))
            rototl_mol(j, m) = rototl_mol(j, m) + real(na_cnt(i, m), wp) * dummy / r_grid(j, m)
            gamma_mol(j, m) = gamma_mol(j, m) - &
                              0.5_wp * dummy * real(na_cnt(i, m), wp) * r_grid(j, m)
          end do
          call mintegr_hs(ro(:, mval), snlo, r_grid(:, mval), HS_MESH)
          do j = 1_i32, HS_MESH
            call minterp_hs(r_grid(j, m), snlo, dummy, r_grid(:, mval))
            gamma_mol(j, m) = gamma_mol(j, m) + real(na_cnt(i, m), wp) * dummy
            xj(j) = r_grid(j, mval) * rv(j, mval)
          end do
          call mintegr_hs(xj, snlo, r_grid(:, mval), HS_MESH)
          do j = 1_i32, HS_MESH
            call minterp_hs(r_grid(j, m), snlo, dummy, r_grid(:, mval))
            beta_mol(j, m) = beta_mol(j, m) + real(na_cnt(i, m), wp) * dummy
          end do
        else
          call mintegr_hs(rv(:, mval), snlo, r_grid(:, mval), HS_MESH)
          call alpha0_hs(an_dist(i, m), snlo, alpha_arr, r_grid(:, m), r_grid(:, mval), imax)
          do j = 2_i32, imax
            zpalph(j) = zpalph(j) + real(na_cnt(i, m), wp) * alpha_arr(j)
          end do
          q_arr(1) = 0.0_wp
          do j = 2_i32, HS_MESH
            q_arr(j) = ro(j, mval) / r_grid(j, mval)
          end do
          call mintegr_hs(q_arr, snlo, r_grid(:, mval), HS_MESH)
          call alpha0_hs(an_dist(i, m), snlo, alpha_arr, r_grid(:, m), r_grid(:, mval), imax)
          do j = 2_i32, imax
            rototl_mol(j, m) = rototl_mol(j, m) + real(na_cnt(i, m), wp) * alpha_arr(j)
          end do

          if (m == 1_i32) then
            xj(1) = 0.0_wp
            do j = 2_i32, HS_MESH
              xj(j) = -ro(j, mval) * (r_grid(j, mval) - an_dist(i, m))**2 / r_grid(j, mval)
            end do
            call mintegr_hs(xj, snlo, r_grid(:, mval), HS_MESH)
            call alpha0_hs(an_dist(i, m), snlo, q_arr, r_grid(:, 1), r_grid(:, mval), HS_MESH)
            call mintegr_hs(ro(:, mval), xj, r_grid(:, mval), HS_MESH)
            do j = 1_i32, HS_MESH
              call minterp_hs(r_grid(j, 1) - an_dist(i, m), xj, dummy, r_grid(:, mval))
              gamma_mol(j, 1) = gamma_mol(j, 1) + real(na_cnt(i, m), wp) * (dummy + 0.5_wp * q_arr(j))
            end do

            xi(1) = 0.0_wp
            xj(1) = -rv(1, mval) * an_dist(i, m)**2
            do j = 2_i32, HS_MESH
              xi(j) = rv(j, mval) * r_grid(j, mval)
              xj(j) = -rv(j, mval) * (r_grid(j, mval) - an_dist(i, m))**2
            end do
            call mintegr_hs(xi, q_arr, r_grid(:, mval), HS_MESH)
            call mintegr_hs(xj, snlo, r_grid(:, mval), HS_MESH)
            call alpha0_hs(an_dist(i, m), snlo, alpha_arr, r_grid(:, 1), r_grid(:, mval), HS_MESH)
            do j = 1_i32, HS_MESH
              call minterp_hs(r_grid(j, 1) - an_dist(i, m), q_arr, dummy, r_grid(:, mval))
              beta_mol(j, 1) = beta_mol(j, 1) + &
                               real(na_cnt(i, m), wp) * (dummy + 0.5_wp * alpha_arr(j))
            end do
          end if
        end if
      end do

      if (m == 1_i32) then
        do j = 1_i32, imax
          beta_mol(j, 1) = (beta_mol(j, 1) + 0.5_wp * zpalph(j) * r_grid(j, 1)**2) * PI4
          rototl_mol(j, 1) = rototl_mol(j, 1) * r_grid(j, 1)
          gamma_mol(j, 1) = gamma_mol(j, 1) + 0.5_wp * rototl_mol(j, 1) * r_grid(j, 1)
        end do
      else
        do j = 1_i32, imax
          zpalph(j) = zpalph(j) + rv(j, m)
          q_arr(j) = PI4 * r_grid(j, m) * zpalph(j)
          rototl_mol(j, m) = rototl_mol(j, m) * r_grid(j, m) + ro(j, m)
        end do
        call mintegr_hs(rototl_mol(:, m), gamma_mol(:, m), r_grid(:, m), imax)
        call mintegr_hs(q_arr, beta_mol(:, m), r_grid(:, m), imax)
      end if

      fac2 = 6.0_wp * exfact_m(m) * (3.0_wp / (32.0_wp * PI * PI))**THIRD
      v_mol(1, m) = 0.0_wp
      do j = 2_i32, imax
        v_mol(j, m) = (zpalph(j) - fac2 * (r_grid(j, m) * abs(rototl_mol(j, m)))**THIRD) / &
                      r_grid(j, m)
      end do

      ! Norman charge radius RSC(m)
      rsc(m) = 0.0_wp
      if (ngbr_arr(m) > 0_i32) rsc(m) = 0.5_wp * an_dist(1, m)
      if (m > 1_i32) then
        nzat = z_atoms(rep_idx_1based(max(m - 1_i32, 1_i32)))
        if (nzat /= 0_i32) then
          do i = 1_i32, imax
            chpci = (real(nzat, wp) - gamma_mol(i, m)) / real(nzat, wp)
            if (chpci <= chperc) then
              rsc(m) = r_grid(i, m)
              exit
            end if
          end do
        end if
      end if
      nimax(m) = imax - 1_i32
    end do

    ! Norman muffin-tin radii RS(m) (molpot stdcrm)
    rs_all = 0.0_wp
    do m = 2_i32, ndat_tot
      nzat = z_atoms(rep_idx_1based(m - 1_i32))
      if (ngbr_arr(m) <= 0_i32) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
      if (nzat == 1_i32 .and. present(hydrogen_radius_ang)) then
        if (hydrogen_radius_ang > 0.0_wp) then
          rs_all(m) = min(hydrogen_radius_ang / ANTOAU_PHAGEN, 0.95_wp * an_dist(1, m))
        else
          mn = natan(1, m)
          ng = 1_i32
          do i = 1_i32, ngbr_arr(m)
            if (natan(i, m) > 1_i32 .and. z_atoms(rep_idx_1based(natan(i, m) - 1_i32)) /= 0_i32) then
              mn = natan(i, m)
              ng = i
              exit
            end if
          end do
          if (rsc(m) <= 0.0_wp .or. (1.0_wp + rsc(mn) / rsc(m)) <= 0.0_wp) then
            ierr = MSSPEC_ERR_NUMERIC
            return
          end if
          rs_all(m) = an_dist(ng, m) * (1.0_wp + ovlf) / (1.0_wp + rsc(mn) / rsc(m))
        end if
      else if (nzat /= 0_i32) then
        mn = natan(1, m)
        ng = 1_i32
        do i = 1_i32, ngbr_arr(m)
          if (natan(i, m) > 1_i32 .and. z_atoms(rep_idx_1based(natan(i, m) - 1_i32)) /= 0_i32) then
            mn = natan(i, m)
            ng = i
            exit
          end if
        end do
        if (rsc(m) <= 0.0_wp .or. (1.0_wp + rsc(mn) / rsc(m)) <= 0.0_wp) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
        rs_all(m) = an_dist(ng, m) * (1.0_wp + ovlf) / (1.0_wp + rsc(mn) / rsc(m))
      else
        mn = natan(1, m)
        if (mn <= 1_i32 .or. z_atoms(rep_idx_1based(mn - 1_i32)) == 0_i32) then
          rs_all(m) = 0.5_wp * an_dist(1, m) * (1.0_wp + ovlf)
        else
          rs_all(m) = (an_dist(1, m) - rs_all(mn)) * (1.0_wp + ovlf)
        end if
      end if
      if (present(mt_radius_ang_type)) then
        if (mt_radius_ang_type(m - 1_i32) > 0.0_wp) then
          rs_all(m) = min(mt_radius_ang_type(m - 1_i32) / ANTOAU_PHAGEN, 0.95_wp * an_dist(1, m))
        end if
      end if
      if (present(mt_radius_scale_type)) then
        if (mt_radius_scale_type(m - 1_i32) > 0.0_wp) then
          rs_all(m) = min(rs_all(m) * mt_radius_scale_type(m - 1_i32), 0.95_wp * an_dist(1, m))
        end if
      end if
    end do
    ! Keep legacy phagen_scf.f (molpot) outer-sphere definition for exact
    ! multi-species / inequivalent-site E2 parity (MgO, Cu3Au-L12, Bi, Co, Mo).
    rs_all(1) = an_max + rs_all(ndat_tot)

    ! 3) Pack onto reduced MT arrays + compute interstitial potential/density (inpot)
    mt%n_atoms = nat
    mt%n_types = n_types
    mt%absorber = 1_i32
    mt%rs_os = rs_all(1)
    allocate(mt%nz_type(n_types), mt%rs_type(n_types), mt%h_hs(n_types), &
             mt%kplace(n_types), mt%kmax(n_types), &
             mt%r_hs(HS_RD, n_types), mt%v_coul(HS_RD, n_types), mt%rho_tot(HS_RD, n_types), &
             mt%kmx(n_types), mt%kplx(n_types), mt%hx_ll(n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    mt%r_hs = 0.0_wp
    mt%v_coul = 0.0_wp
    mt%rho_tot = 0.0_wp

    vint_all = 0.0_wp
    chg_all = 0.0_wp
    do m = 1_i32, ndat_tot
      kmax_l = nimax(m)
      kmax_n = kmax_l
      kmin = 1_i32
      do while (kmax_n - kmin > 1_i32)
        kpl = (kmax_n + kmin) / 2_i32
        if (r_grid(kpl + 1_i32, m) < rs_all(m)) then
          kmin = kpl
        else if (r_grid(kpl + 1_i32, m) > rs_all(m)) then
          kmax_n = kpl
        else
          kmin = kpl
          exit
        end if
      end do
      kpl0 = kmin
      k_interp = kpl0
      if (r_grid(k_interp + 2_i32, m) + r_grid(k_interp + 1_i32, m) - 2.0_wp * rs_all(m) < 0.0_wp) &
        k_interp = kpl0 + 1_i32
      k_interp = max(4_i32, min(k_interp, kmax_l - 3_i32))
      call dinterp_real(r_grid(k_interp - 2_i32:k_interp + 4_i32, m), &
                        beta_mol(k_interp - 2_i32:k_interp + 4_i32, m), 7_i32, &
                        rs_all(m), vint_all(m), dummy, .false.)
      call dinterp_real(r_grid(k_interp - 2_i32:k_interp + 4_i32, m), &
                        gamma_mol(k_interp - 2_i32:k_interp + 4_i32, m), 7_i32, &
                        rs_all(m), chg_all(m), dummy, .false.)

      if (m > 1_i32) then
        n = m - 1_i32
        mt%nz_type(n) = z_atoms(rep_idx_1based(n))
        mt%rs_type(n) = rs_all(m)
        kpl = kpl0
        if (r_grid(kpl + 2_i32, m) + r_grid(kpl + 1_i32, m) - 2.0_wp * rs_all(m) < 0.0_wp) &
          kpl = kpl + 1_i32
        kmax_n = kpl + 3_i32
        j = mod(kmax_n, 40_i32)
        if (j > 0_i32 .and. j < 5_i32) kmax_n = kmax_n - j
        mt%kmax(n) = kpl + 3_i32
        do k = 1_i32, kmax_n
          mt%r_hs(k, n) = r_grid(k + 1_i32, m)
          mt%v_coul(k, n) = v_mol(k + 1_i32, m)
          mt%rho_tot(k, n) = rototl_mol(k + 1_i32, m)
        end do
        if (kmax_n /= mt%kmax(n)) then
          j = mt%kmax(n) + 1_i32
          do k = kmax_n + 1_i32, j
            i = (kmax_n + 1_i32 + k - 1_i32) / 2_i32
            if (mod(k - kmax_n, 2_i32) == 1_i32) then
              mt%r_hs(k, n) = 0.5_wp * (r_grid(i + 1_i32, m) + r_grid(i + 2_i32, m))
              call dinterp_real(r_grid(i - 2_i32:i + 4_i32, m), &
                                v_mol(i - 2_i32:i + 4_i32, m), 7_i32, &
                                mt%r_hs(k, n), mt%v_coul(k, n), dummy, .false.)
              call dinterp_real(r_grid(i - 2_i32:i + 4_i32, m), &
                                rototl_mol(i - 2_i32:i + 4_i32, m), 7_i32, &
                                mt%r_hs(k, n), mt%rho_tot(k, n), dummy, .false.)
            else
              mt%r_hs(k, n) = r_grid(i + 1_i32, m)
              mt%v_coul(k, n) = v_mol(i + 1_i32, m)
              mt%rho_tot(k, n) = rototl_mol(i + 1_i32, m)
            end if
          end do
          if (abs(mt%r_hs(kpl, n) - rs_all(m)) > abs(mt%r_hs(kpl + 1_i32, n) - rs_all(m))) then
            kpl = kpl + 1_i32
            mt%kmax(n) = mt%kmax(n) + 1_i32
          end if
        end if
        mt%kplace(n) = kpl
        mt%h_hs(n) = mt%r_hs(2, n) - mt%r_hs(1, n)
      end if
    end do

    ! Interstitial volume, potential, charge density, and Fermi energy
    volume = rs_all(1)**3
    vcon_sum = vint_all(1)
    rocon_sum = chg_all(1)
    do i = 1_i32, nat
      m = groupn_1based(i) + 1_i32
      volume = volume - rs_all(m)**3
      vcon_sum = vcon_sum - vint_all(m)
      rocon_sum = rocon_sum - chg_all(m)
    end do
    volume = (4.0_wp / 3.0_wp) * PI * volume
    if (volume <= 0.0_wp) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    mt%vcoulint = vcon_sum / volume
    mt%rhoint = rocon_sum / volume
    if (mt%rhoint <= 0.0_wp) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if
    mt%vcons_real = mt%vcoulint - 6.0_wp * exafco * (3.0_wp * mt%rhoint / (8.0_wp * PI))**THIRD
    if (irho == 0_i32) then
      mt%eftr = 0.5_wp * mt%vcons_real
    else
      fmkf = (3.0_wp * PI * PI * mt%rhoint)**THIRD
      mt%eftr = mt%vcons_real + fmkf * (fmkf - 2.16_wp / PI)
    end if

    ! 4) Linear-log radial mesh (llmesh)
    mt%ll_alpha = 0.5_wp
    mt%ll_beta = 1.0_wp
    mt%rdx_max = 0_i32
    do n = 1_i32, n_types
      z_at = real(mt%nz_type(n), wp)
      if (mt%nz_type(n) == 0_i32) then
        x0_ll = 9.0_wp
      else
        x0_ll = 9.0_wp + log(z_at)
      end if
      rk_mx = mt%r_hs(mt%kmax(n), n)
      if (mt%rs_type(n) <= 0.0_wp .or. rk_mx <= 0.0_wp) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
      dpas = min(0.1_wp / rk_mx, 0.02_wp)
      xmax_ll = mt%ll_alpha * mt%rs_type(n) + mt%ll_beta * log(mt%rs_type(n))
      n_kmx = nint((xmax_ll + x0_ll + dpas) / dpas, i32)
      mt%kmx(n) = n_kmx
      mt%kplx(n) = n_kmx - 3_i32
      mt%rdx_max = max(mt%rdx_max, n_kmx)
    end do

    allocate(mt%rx_ll(mt%rdx_max, n_types), stat=alloc_stat)
    if (alloc_stat /= 0) then
      ierr = MSSPEC_ERR_ALLOC
      return
    end if
    mt%rx_ll = 0.0_wp

    do n = 1_i32, n_types
      z_at = real(mt%nz_type(n), wp)
      x0_ll = merge(9.0_wp, 9.0_wp + log(z_at), mt%nz_type(n) == 0_i32)
      rho_1 = -mt%ll_beta * x0_ll
      allocate(rho_ll(mt%kmx(n)), r_ll_tmp(mt%kmx(n)), stat=alloc_stat)
      if (alloc_stat /= 0) then
        ierr = MSSPEC_ERR_ALLOC
        return
      end if
      call linlogmesh(mt%hx_ll(n), rho_ll, r_ll_tmp, mt%kmx(n), mt%kplx(n), &
                      rho_1, mt%rs_type(n), mt%ll_alpha, mt%ll_beta, ierr)
      if (ierr /= MSSPEC_OK) return
      mt%rx_ll(1:mt%kmx(n), n) = r_ll_tmp(1:mt%kmx(n))
      deallocate(rho_ll, r_ll_tmp)
    end do
  end subroutine build_muffin_tin

end module phagen_muffin_tin
