module phagen_atomic_types
  ! Desclaux/FEFF atomic solver state type and angular-momentum/3j helpers.
  use spec_kinds, only: wp, i32
  implicit none
  private

  integer(i32), parameter, public :: ATOM_MP = 251_i32
  integer(i32), parameter, public :: ATOM_MS = 30_i32
  integer(i32), parameter :: ATOM_NDOR = 10_i32
  integer(i32), parameter :: ATOM_IDEPS = 435_i32
  real(wp), parameter :: C_LIGHT = 137.0373_wp

  type :: atomic_solver_t
    ! Wavefunctions and origin series
    real(wp) :: cg(ATOM_MP, ATOM_MS) = 0.0_wp
    real(wp) :: cp(ATOM_MP, ATOM_MS) = 0.0_wp
    real(wp) :: bg(ATOM_NDOR, ATOM_MS) = 0.0_wp
    real(wp) :: bp(ATOM_NDOR, ATOM_MS) = 0.0_wp
    real(wp) :: fl(ATOM_MS) = 0.0_wp
    integer(i32) :: ibgp = ATOM_NDOR

    ! Shared working arrays (replacing /comdir/)
    real(wp) :: cl = C_LIGHT
    real(wp) :: dz = 0.0_wp
    real(wp) :: gg(ATOM_MP) = 0.0_wp
    real(wp) :: ag(ATOM_NDOR) = 0.0_wp
    real(wp) :: gp(ATOM_MP) = 0.0_wp
    real(wp) :: ap(ATOM_NDOR) = 0.0_wp
    real(wp) :: dv(ATOM_MP) = 0.0_wp
    real(wp) :: av(ATOM_NDOR) = 0.0_wp
    real(wp) :: eg(ATOM_MP) = 0.0_wp
    real(wp) :: ceg(ATOM_NDOR) = 0.0_wp
    real(wp) :: ep(ATOM_MP) = 0.0_wp
    real(wp) :: cep(ATOM_NDOR) = 0.0_wp

    ! SCF parameters and orbital metadata
    real(wp) :: testy = 1.0e-5_wp
    real(wp) :: rap(2) = [1.0e2_wp, 1.0e1_wp]
    real(wp) :: teste = 5.0e-6_wp
    integer(i32) :: nz = 0_i32
    integer(i32) :: norb = 0_i32
    integer(i32) :: norbsc = 0_i32
    real(wp) :: afgk(ATOM_MS, ATOM_MS, 0:3) = 0.0_wp
    integer(i32) :: nem = 0_i32
    integer(i32) :: numerr = 0_i32

    real(wp) :: xnel(ATOM_MS) = 0.0_wp
    real(wp) :: en(ATOM_MS) = 0.0_wp
    real(wp) :: scc(ATOM_MS) = 0.0_wp
    real(wp) :: scw(ATOM_MS) = 0.0_wp
    real(wp) :: sce(ATOM_MS) = 0.0_wp
    integer(i32) :: nq(ATOM_MS) = 0_i32
    integer(i32) :: kap(ATOM_MS) = 0_i32
    integer(i32) :: nmax(ATOM_MS) = 0_i32

    real(wp) :: eps(ATOM_IDEPS) = 0.0_wp
    integer(i32) :: nre(ATOM_MS) = 0_i32
    integer(i32) :: ipl = 0_i32

    real(wp) :: dvn(ATOM_MP) = 0.0_wp
    real(wp) :: anoy(ATOM_NDOR) = 0.0_wp
    integer(i32) :: nuc = 11_i32

    real(wp) :: hx = 0.05_wp
    real(wp) :: dr(ATOM_MP) = 0.0_wp
    real(wp) :: test1 = 0.0_wp
    real(wp) :: test2 = 0.0_wp
    integer(i32) :: ndor = ATOM_NDOR
    integer(i32) :: np = ATOM_MP
    integer(i32) :: nes = 50_i32
    integer(i32) :: method = 0_i32
    integer(i32) :: idim = ATOM_MP

    ! Dirac integrator state (replacing /subdir/)
    real(wp) :: ell = 0.0_wp
    real(wp) :: fk = 0.0_wp
    real(wp) :: ccl = 0.0_wp
    integer(i32) :: imm = 0_i32
    integer(i32) :: nd = 0_i32
    integer(i32) :: node = 0_i32
    integer(i32) :: mat = 0_i32

    ! Breit coefficients (replacing /tabre/)
    real(wp) :: cmag(3) = 0.0_wp
    real(wp) :: cret(3) = 0.0_wp

    ! Factorial log cache (replacing SAVE in cwig3j)
    real(wp) :: al_fac(32) = 0.0_wp
  end type atomic_solver_t

  public :: ATOM_NDOR
  public :: ATOM_IDEPS
  public :: C_LIGHT
  public :: atomic_solver_t
  public :: init_log_fac
  public :: akeato
  public :: bkeato
  public :: aprdev
  public :: cofcon
  public :: cwig3j
  public :: dentfa
  public :: fdmocc

contains

  pure subroutine init_log_fac(al_fac)
    real(wp), intent(out) :: al_fac(32)
    integer(i32) :: i
    al_fac(1) = 0.0_wp
    do i = 1_i32, 31_i32
      al_fac(i + 1_i32) = al_fac(i) + log(real(i, wp))
    end do
  end subroutine init_log_fac

  pure function akeato(self, i, j, k) result(res)
    type(atomic_solver_t), intent(in) :: self
    integer(i32), intent(in) :: i, j, k
    real(wp) :: res
    if (i <= j) then
      res = self%afgk(i, j, k / 2_i32)
    else
      res = self%afgk(j, i, k / 2_i32)
    end if
  end function akeato

  pure function bkeato(self, i, j, k) result(res)
    type(atomic_solver_t), intent(in) :: self
    integer(i32), intent(in) :: i, j, k
    real(wp) :: res
    res = 0.0_wp
    if (i < j) then
      res = self%afgk(j, i, k / 2_i32)
    else if (i > j) then
      res = self%afgk(i, j, k / 2_i32)
    end if
  end function bkeato

  pure function aprdev(a, b, l) result(res)
    real(wp), intent(in) :: a(ATOM_NDOR), b(ATOM_NDOR)
    integer(i32), intent(in) :: l
    real(wp) :: res
    integer(i32) :: m
    res = 0.0_wp
    do m = 1_i32, l
      res = res + a(m) * b(l + 1_i32 - m)
    end do
  end function aprdev

  pure subroutine cofcon(a, b, p, q)
    real(wp), intent(out) :: a
    real(wp), intent(inout) :: b, q
    real(wp), intent(in) :: p
    real(wp) :: pq
    pq = p * q
    if (pq < 0.0_wp) then
      if (b >= 0.2_wp) b = b - 0.1_wp
    else if (pq > 0.0_wp) then
      if (b <= 0.8_wp) b = b + 0.1_wp
    end if
    a = 1.0_wp - b
    q = p
  end subroutine cofcon

  function cwig3j(self, j1, j2, j3, m1, m2, ient) result(res)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: j1, j2, j3, m1, m2, ient
    real(wp) :: res

    integer(i32), parameter :: idim = 31_i32
    integer(i32) :: m3, ii, m(12), i, j, max0, min0, isig
    real(wp) :: c, b

    res = 0.0_wp
    m3 = -m1 - m2
    if ((ient - 1_i32) * (ient - 2_i32) /= 0_i32) then
      self%numerr = 30101_i32
      return
    end if
    ii = ient + ient
    if ((abs(m1) + abs(m2)) == 0_i32 .and. mod(j1 + j2 + j3, ii) /= 0_i32) return

    m(1) = j1 + j2 - j3
    m(2) = j2 + j3 - j1
    m(3) = j3 + j1 - j2
    m(4) = j1 + m1
    m(5) = j1 - m1
    m(6) = j2 + m2
    m(7) = j2 - m2
    m(8) = j3 + m3
    m(9) = j3 - m3
    m(10) = j1 + j2 + j3 + ient
    m(11) = j2 - j3 - m1
    m(12) = j1 - j3 + m2

    do i = 1_i32, 12_i32
      if (i <= 10_i32 .and. m(i) < 0_i32) return
      if (mod(m(i), ient) /= 0_i32) then
        self%numerr = 30102_i32
        return
      end if
      m(i) = m(i) / ient
      if (m(i) > idim) then
        self%numerr = 30103_i32
        return
      end if
    end do

    max0 = max(m(11), m(12), 0_i32) + 1_i32
    min0 = min(m(1), m(5), m(6)) + 1_i32
    isig = 1_i32
    if (mod(max0 - 1_i32, 2_i32) /= 0_i32) isig = -isig
    c = -self%al_fac(m(10) + 1_i32)
    do i = 1_i32, 9_i32
      c = c + self%al_fac(m(i) + 1_i32)
    end do
    c = 0.5_wp * c
    do i = max0, min0
      j = 2_i32 - i
      b = self%al_fac(i) + self%al_fac(j + m(1)) + self%al_fac(j + m(5)) + &
          self%al_fac(j + m(6)) + self%al_fac(i - m(11)) + self%al_fac(i - m(12))
      res = res + real(isig, wp) * exp(c - b)
      isig = -isig
    end do
    if (mod(j1 - j2 - m3, ii) /= 0_i32) res = -res
  end function cwig3j

  pure function dentfa(r_val, dz_val, ch_val) result(res)
    real(wp), intent(in) :: r_val, dz_val, ch_val
    real(wp) :: res, w, t
    res = 0.0_wp
    if ((dz_val + ch_val) < 1.0e-4_wp) return
    w = r_val * (dz_val + ch_val)**(1.0_wp / 3.0_wp)
    w = sqrt(w / 0.8853_wp)
    t = w * (0.60112_wp * w + 1.81061_wp) + 1.0_wp
    w = w * (w * (w * (w * (0.04793_wp * w + 0.21465_wp) + 0.77112_wp) + 1.39515_wp) + &
             1.81061_wp) + 1.0_wp
    res = (dz_val + ch_val) * (1.0_wp - (t / w)**2) / r_val
  end function dentfa

  function fdmocc(self, i, j) result(res)
    type(atomic_solver_t), intent(in) :: self
    integer(i32), intent(in) :: i, j
    real(wp) :: res, a
    if (j == i) then
      a = real(2_i32 * abs(self%kap(i)), wp)
      res = self%xnel(i) * (self%xnel(j) - 1.0_wp) * a / (a - 1.0_wp)
    else
      res = self%xnel(i) * self%xnel(j)
    end if
  end function fdmocc


end module phagen_atomic_types
