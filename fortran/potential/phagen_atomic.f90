module phagen_atomic
  ! Public entry points for Desclaux/FEFF single-configuration Dirac-Fock atomic solver.
  ! Split across phagen_atomic_{types,integrals,dirac,soldir,scf}.f90 (< 650 lines each).
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  use phagen_occ_data, only: N_ORB_TABLE, ORB_KAPPA, ORB_N
  use phagen_atomic_types, only: ATOM_MP, ATOM_MS, atomic_solver_t
  use phagen_atomic_scf, only: run_scfdat
  implicit none
  private

  public :: ATOM_MP
  public :: ATOM_MS
  public :: phagen_atom_density
  public :: phagen_atom_core_wf
  public :: phagen_calc_edge
  public :: phagen_nearest
  public :: phagen_interp_quad

contains

  pure subroutine phagen_nearest(xx, n, x, i1, i2, i3, jlo_in)
    integer(i32), intent(in) :: n, jlo_in
    real(wp), intent(in) :: xx(n), x
    integer(i32), intent(out) :: i1, i2, i3

    logical :: ascnd
    integer(i32) :: jlo, jhi, inc, jm

    ascnd = xx(n) > xx(1)
    if (x <= xx(1)) then
      i1 = 1_i32; i2 = 2_i32; i3 = 3_i32
      return
    end if
    if (x >= xx(n)) then
      i1 = n - 2_i32; i2 = n - 1_i32; i3 = n
      return
    end if

    jlo = jlo_in
    if (jlo <= 0_i32 .or. jlo > n) then
      jlo = 0_i32
      jhi = n + 1_i32
    else
      inc = 1_i32
      if ((x >= xx(jlo)) .eqv. ascnd) then
        do
          jhi = jlo + inc
          if (jhi > n) then
            jhi = n + 1_i32
            exit
          else if ((x >= xx(jhi)) .eqv. ascnd) then
            jlo = jhi
            inc = inc + inc
          else
            exit
          end if
        end do
      else
        jhi = jlo
        do
          jlo = jhi - inc
          if (jlo < 1_i32) then
            jlo = 0_i32
            exit
          else if ((x < xx(jlo)) .eqv. ascnd) then
            jhi = jlo
            inc = inc + inc
          else
            exit
          end if
        end do
      end if
    end if

    do while (jhi - jlo > 1_i32)
      jm = (jhi + jlo) / 2_i32
      if ((x > xx(jm)) .eqv. ascnd) then
        jlo = jm
      else
        jhi = jm
      end if
    end do

    if (jlo + 1_i32 == n) then
      i1 = jlo - 1_i32; i2 = jlo; i3 = jlo + 1_i32
    else
      i1 = jlo; i2 = jlo + 1_i32; i3 = jlo + 2_i32
    end if
  end subroutine phagen_nearest

  pure subroutine phagen_interp_quad(x1, y1, x2, y2, x3, y3, x4, y4, dy4, d2y4)
    real(wp), intent(in) :: x1, y1, x2, y2, x3, y3, x4
    real(wp), intent(out) :: y4, dy4, d2y4
    real(wp) :: top, bot, a, b, c

    top = (y2 - y1) * (x3 * x3 - x2 * x2) - (y3 - y2) * (x2 * x2 - x1 * x1)
    bot = (x2 - x1) * (x3 * x3 - x2 * x2) - (x3 - x2) * (x2 * x2 - x1 * x1)
    b = top / bot
    a = ((y2 - y1) - b * (x2 - x1)) / (x2 * x2 - x1 * x1)
    c = y3 - a * x3 * x3 - b * x3
    y4 = a * x4 * x4 + b * x4 + c
    dy4 = 2.0_wp * a * x4 + b
    d2y4 = 2.0_wp * a
  end subroutine phagen_interp_quad

  subroutine phagen_atom_density(iz, ihole, r_hs, rho_hs, xion, ierr)
    ! Match atom_sub(iz, ihole, r_hs, rho0_hs, 0, 0, xion):
    ! returns 4*pi*r^2*rho(r) interpolated onto r_hs(1:440).
    integer(i32), intent(in) :: iz, ihole
    real(wp), intent(in) :: r_hs(440), xion
    real(wp), intent(out) :: rho_hs(440)
    integer(i32), intent(out) :: ierr

    type(atomic_solver_t) :: solver
    real(wp) :: vcoul(ATOM_MP), rho0(ATOM_MP), enp(ATOM_MS), r_log(ATOM_MP)
    real(wp) :: eatom, ddex, dex, dm1, dm2
    real(wp), parameter :: small = 1.0e-11_wp, r_max = 44.447_wp
    integer(i32) :: i, i1, i2, i3

    rho_hs = 0.0_wp
    call run_scfdat(solver, iz, ihole, xion, vcoul, rho0, enp, eatom, .false., ierr)
    if (ierr /= MSSPEC_OK) return

    dex = exp(0.05_wp)
    ddex = exp(-8.8_wp)
    do i = 1_i32, ATOM_MP
      r_log(i) = ddex
      ddex = ddex * dex
    end do

    do i = 1_i32, 440_i32
      if (r_hs(i) > r_max) cycle
      call phagen_nearest(r_log, ATOM_MP, r_hs(i), i1, i2, i3, 1_i32)
      if (abs(rho0(i3)) < small) cycle
      call phagen_interp_quad(r_log(i1), rho0(i1), r_log(i2), rho0(i2), &
                              r_log(i3), rho0(i3), r_hs(i), rho_hs(i), dm1, dm2)
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_atom_density

  subroutine phagen_atom_core_wf(iz, ihole, i_radial, xion, r_grid, n_grid, cwf, energy_au, ierr, &
                                 cwf_small)
    ! Match get_intrp_core(iz, ihole, i_radial, xion, cwfx, rx, kmxn, es).
    ! Optional cwf_small returns the Desclaux small component Q_c(r) on r_grid.
    integer(i32), intent(in) :: iz, ihole, i_radial, n_grid
    real(wp), intent(in) :: xion, r_grid(n_grid)
    real(wp), intent(out) :: cwf(n_grid), energy_au
    integer(i32), intent(out) :: ierr
    real(wp), intent(out), optional :: cwf_small(n_grid)

    type(atomic_solver_t) :: solver
    real(wp) :: vcoul(ATOM_MP), rho0(ATOM_MP), enp(ATOM_MS)
    real(wp) :: p_ext(0:ATOM_MP), q_ext(0:ATOM_MP), r_ext(0:ATOM_MP)
    real(wp) :: eatom, ddex, dex, dm1, dm2
    real(wp), parameter :: r_max = 44.447_wp
    integer(i32) :: i, j, j_orb, i1, i2, i3

    cwf = 0.0_wp
    if (present(cwf_small)) cwf_small = 0.0_wp
    energy_au = 0.0_wp
    if (i_radial < 1_i32 .or. i_radial > N_ORB_TABLE) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    call run_scfdat(solver, iz, ihole, xion, vcoul, rho0, enp, eatom, .false., ierr)
    if (ierr /= MSSPEC_OK) return

    j_orb = 0_i32
    do j = 1_i32, solver%norb
      if (solver%nq(j) == ORB_N(i_radial) .and. solver%kap(j) == ORB_KAPPA(i_radial)) then
        j_orb = j
        exit
      end if
    end do
    if (j_orb == 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    energy_au = enp(j_orb)
    dex = exp(0.05_wp)
    ddex = exp(-8.8_wp)
    p_ext(0) = 0.0_wp
    q_ext(0) = 0.0_wp
    r_ext(0) = 0.0_wp
    do i = 1_i32, ATOM_MP
      r_ext(i) = ddex
      p_ext(i) = solver%cg(i, j_orb)
      q_ext(i) = solver%cp(i, j_orb)
      ddex = ddex * dex
    end do

    do i = 1_i32, n_grid
      if (r_grid(i) > r_max) exit
      call phagen_nearest(r_ext, ATOM_MP + 1_i32, r_grid(i), i1, i2, i3, 1_i32)
      i1 = i1 - 1_i32
      i2 = i2 - 1_i32
      i3 = i3 - 1_i32
      call phagen_interp_quad(r_ext(i1), p_ext(i1), r_ext(i2), p_ext(i2), &
                              r_ext(i3), p_ext(i3), r_grid(i), cwf(i), dm1, dm2)
      if (present(cwf_small)) then
        call phagen_interp_quad(r_ext(i1), q_ext(i1), r_ext(i2), q_ext(i2), &
                                r_ext(i3), q_ext(i3), r_grid(i), cwf_small(i), dm1, dm2)
      end if
    end do
    ierr = MSSPEC_OK
  end subroutine phagen_atom_core_wf

  subroutine phagen_calc_edge(iz, ihole, cip_ry, ierr)
    integer(i32), intent(in) :: iz, ihole
    real(wp), intent(out) :: cip_ry
    integer(i32), intent(out) :: ierr

    type(atomic_solver_t) :: solver
    real(wp) :: vcoul(ATOM_MP), rho0(ATOM_MP), enp(ATOM_MS), etot1, etot2

    cip_ry = 0.0_wp
    call run_scfdat(solver, iz, 0_i32, 0.0_wp, vcoul, rho0, enp, etot1, .true., ierr)
    if (ierr /= MSSPEC_OK) return
    call run_scfdat(solver, iz, ihole, 1.0_wp, vcoul, rho0, enp, etot2, .true., ierr)
    if (ierr /= MSSPEC_OK) return
    cip_ry = abs(etot2 - etot1) * 2.0_wp
    ierr = MSSPEC_OK
  end subroutine phagen_calc_edge

end module phagen_atomic
