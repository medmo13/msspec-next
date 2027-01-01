module phagen_atomic
  ! Pure Fortran 2008+ re-entrant port of Desclaux/FEFF single-configuration
  ! Dirac-Fock atomic solver (scfdat, atom_sub, get_intrp_core, calc_edge).
  ! Zero COMMON, zero EQUIVALENCE, zero SAVE, zero STOP, zero file I/O.
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_NUMERIC
  use phagen_occ_data, only: N_ORB_TABLE, Z_MAX_TABLE, ORB_KAPPA, ORB_N, OCC_TABLE, VAL_TABLE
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

  public :: phagen_atom_density
  public :: phagen_atom_core_wf
  public :: phagen_calc_edge
  public :: phagen_nearest
  public :: phagen_interp_quad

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

  subroutine bkmrdf(self, i, j, k)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: i, j, k
    integer(i32) :: ji, jj, kam, l, m, n, l1
    real(wp) :: a, c, d, cm, cz, cp, am, az, ap

    self%cmag = 0.0_wp
    self%cret = 0.0_wp
    ji = 2_i32 * abs(self%kap(i)) - 1_i32
    jj = 2_i32 * abs(self%kap(j)) - 1_i32
    kam = self%kap(j) - self%kap(i)
    l = k - 1_i32
    do m = 1_i32, 3_i32
      if (l >= 0_i32) then
        a = cwig3j(self, ji, jj, l + l, -1_i32, 1_i32, 2_i32)**2
        if (abs(a) > 0.0_wp) then
          c = real(l + l + 1_i32, wp)
          if (m == 2_i32) then
            d = real(k * (k + 1_i32), wp)
            cm = real((self%kap(i) + self%kap(j))**2, wp)
            cz = cm
            cp = cm
            if (abs(d) > 0.0_wp) then
              a = a / d
              self%cmag(1) = self%cmag(1) + cm * a
              self%cmag(2) = self%cmag(2) + cz * (a + a)
              self%cmag(3) = self%cmag(3) + cp * a
            end if
          else
            if (m == 1_i32) then
              cm = real((kam + k)**2, wp)
              cz = real(kam * kam - k * k, wp)
              cp = real((k - kam)**2, wp)
              n = k
            else
              cm = real((kam - l)**2, wp)
              cz = real(kam * kam - l * l, wp)
              cp = real((kam + l)**2, wp)
              n = l
              c = -c
            end if
            l1 = l + 1_i32
            am = real((kam - l) * (kam + l1), wp) / c
            az = real(kam * kam + l * l1, wp) / c
            ap = real((l + kam) * (kam - l1), wp) / c
            d = real(n * (k + k + 1_i32), wp)
            c = abs(c) * d
            if (abs(c) > 0.0_wp) c = real(n, wp) / c
            self%cret(1) = self%cret(1) + a * (am - c * cm)
            self%cret(2) = self%cret(2) + (a + a) * (az - c * cz)
            self%cret(3) = self%cret(3) + a * (ap - c * cp)
            if (abs(d) > 0.0_wp) then
              a = a / d
              self%cmag(1) = self%cmag(1) + cm * a
              self%cmag(2) = self%cmag(2) + cz * (a + a)
              self%cmag(3) = self%cmag(3) + cp * a
            end if
          end if
        end if
      end if
      l = l + 1_i32
    end do
  end subroutine bkmrdf

  subroutine yzkteg(f, af, g, ag_out, dr, ap_io, h, k, nd, np_io, idim)
    real(wp), intent(inout) :: f(ATOM_MP), af(ATOM_NDOR), ap_io
    real(wp), intent(out) :: g(ATOM_MP), ag_out(ATOM_NDOR)
    real(wp), intent(in) :: dr(ATOM_MP), h
    integer(i32), intent(in) :: k, nd, idim
    integer(i32), intent(inout) :: np_io

    integer(i32) :: i, np1
    real(wp) :: b, c, eh, e, ee

    np_io = min(np_io, idim - 2_i32)
    b = ap_io
    ap_io = 0.0_wp
    g(1) = 0.0_wp
    g(2) = 0.0_wp
    do i = 1_i32, nd
      b = b + 1.0_wp
      ag_out(i) = af(i) / (b + real(k, wp))
      if (abs(af(i)) > 0.0_wp) then
        c = dr(1)**b
        g(1) = g(1) + ag_out(i) * c
        g(2) = g(2) + ag_out(i) * (dr(2)**b)
        af(i) = real(k + k + 1_i32, wp) * ag_out(i) / (b - real(k + 1_i32, wp))
        ap_io = ap_io + af(i) * c
      end if
    end do
    do i = 1_i32, np_io
      f(i) = f(i) * dr(i)
    end do
    np1 = np_io + 1_i32
    f(np1) = 0.0_wp
    f(np1 + 1_i32) = 0.0_wp

    eh = exp(h)
    e = eh**(-k)
    b = h / 24.0_wp
    c = 13.0_wp * b
    ee = e * e * b
    b = b / e
    do i = 3_i32, np1
      g(i) = g(i - 1_i32) * e + (c * (f(i) + f(i - 1_i32) * e) - &
             (f(i - 2_i32) * ee + f(i + 1_i32) * b))
    end do

    f(np_io) = g(np_io)
    do i = np1, idim
      f(i) = f(i - 1_i32) * e
    end do
    i = k + k + 1_i32
    b = real(i, wp) * b * eh
    ee = real(i, wp) * ee / (eh * eh)
    e = e / eh
    c = real(i, wp) * c
    do i = np_io - 1_i32, 2_i32, -1_i32
      f(i) = f(i + 1_i32) * e + (c * (g(i) + g(i + 1_i32) * e) - &
             (g(i + 2_i32) * ee + g(i - 1_i32) * b))
    end do
    ee = e * e
    c = 8.0_wp * c / 13.0_wp
    f(1) = f(3) * ee + c * (g(3) * ee + 4.0_wp * e * g(2) + g(1))
    ap_io = (ap_io + f(1)) / (dr(1)**(k + 1_i32))
  end subroutine yzkteg

  subroutine yzkrdf(self, i, j, k)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: i, j, k
    integer(i32) :: l, id
    real(wp) :: bgi(ATOM_NDOR), bgj(ATOM_NDOR), bpi(ATOM_NDOR), bpj(ATOM_NDOR)
    real(wp) :: chg(ATOM_NDOR)

    if (i <= 0_i32) then
      self%ap(1) = real(k + 2_i32, wp)
      id = j
    else
      do l = 1_i32, self%ibgp
        bgi(l) = self%bg(l, i)
        bgj(l) = self%bg(l, j)
        bpi(l) = self%bp(l, i)
        bpj(l) = self%bp(l, j)
      end do
      id = min(self%nmax(i), self%nmax(j))
      self%ap(1) = self%fl(i) + self%fl(j)
      if (self%nem == 0_i32) then
        do l = 1_i32, id
          self%gg(l) = self%cg(l, i) * self%cg(l, j) + self%cp(l, i) * self%cp(l, j)
        end do
        do l = 1_i32, self%ndor
          self%ag(l) = aprdev(bgi, bgj, l) + aprdev(bpi, bpj, l)
        end do
      else
        do l = 1_i32, id
          self%gg(l) = self%cg(l, i) * self%cp(l, j)
        end do
        do l = 1_i32, self%ndor
          self%ag(l) = aprdev(bgi, bpj, l)
        end do
      end if
    end if
    call yzkteg(self%gg, self%ag, self%gp, chg, self%dr, self%ap(1), self%hx, k, &
                self%ndor, id, self%idim)
  end subroutine yzkrdf

  function dsordf(self, i, j, n, jnd, a) result(res)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: i, j, n, jnd
    real(wp), intent(in) :: a
    real(wp) :: res

    integer(i32) :: max0, l, io
    real(wp) :: b, hg(ATOM_MP), chg(ATOM_NDOR)
    real(wp) :: bgi(ATOM_NDOR), bgj(ATOM_NDOR), bpi(ATOM_NDOR), bpj(ATOM_NDOR)

    chg = 0.0_wp
    hg = 0.0_wp
    if (jnd <= 3_i32) then
      max0 = min(self%nmax(i), self%nmax(j))
      do l = 1_i32, self%ibgp
        bgi(l) = self%bg(l, i)
        bgj(l) = self%bg(l, j)
        bpi(l) = self%bp(l, i)
        bpj(l) = self%bp(l, j)
      end do
      if (abs(jnd) == 1_i32) then
        do l = 1_i32, max0
          hg(l) = self%cg(l, i) * self%cg(l, j) + self%cp(l, i) * self%cp(l, j)
        end do
        do l = 1_i32, self%ndor
          chg(l) = aprdev(bgi, bgj, l) + aprdev(bpi, bpj, l)
        end do
        b = self%fl(i) + self%fl(j)
        if (jnd < 0_i32) then
          do l = 1_i32, max0
            hg(l) = hg(l) * self%gg(l)
          end do
          self%ap(1:self%ndor) = chg(1:self%ndor)
          b = b + a
          do l = 1_i32, self%ndor
            chg(l) = aprdev(self%ap, self%ag, l)
          end do
        end if
      else if (abs(jnd) == 2_i32) then
        do l = 1_i32, max0
          hg(l) = self%cg(l, i) * self%cp(l, j)
        end do
        do l = 1_i32, self%ndor
          chg(l) = aprdev(bgi, bpj, l)
        end do
        b = self%fl(i) + self%fl(j)
        if (jnd < 0_i32) then
          do l = 1_i32, max0
            hg(l) = hg(l) * self%gg(l)
          end do
          self%ap(1:self%ndor) = chg(1:self%ndor)
          b = b + a
          do l = 1_i32, self%ndor
            chg(l) = aprdev(self%ap, self%ag, l)
          end do
        end if
      else
        do l = 1_i32, max0
          hg(l) = self%gg(l) * self%cg(l, i) + self%gp(l) * self%cp(l, j)
        end do
        b = a + self%fl(i)
        do l = 1_i32, self%ndor
          chg(l) = aprdev(bgi, self%ag, l) + aprdev(bpj, self%ap, l)
        end do
      end if
    else
      max0 = j
      b = a
      if (jnd == 4_i32) then
        do l = 1_i32, max0
          hg(l) = self%gg(l) * self%gg(l) + self%gp(l) * self%gp(l)
        end do
        b = b + b
        do l = 1_i32, self%ndor
          chg(l) = aprdev(self%ag, self%ag, l) + aprdev(self%ap, self%ap, l)
        end do
      end if
    end if

    res = 0.0_wp
    io = n + 1_i32
    do l = 1_i32, max0
      hg(l) = hg(l) * (self%dr(l)**io)
    end do
    do l = 2_i32, max0, 2_i32
      if (l + 1_i32 <= ATOM_MP) then
        res = res + hg(l) + hg(l) + hg(l + 1_i32)
      else
        res = res + hg(l) + hg(l)
      end if
    end do
    res = self%hx * (res + res + hg(1) - hg(max0)) / 3.0_wp

    b = b + real(n, wp)
    do l = 1_i32, self%ndor
      b = b + 1.0_wp
      res = res + chg(l) * (self%dr(1)**b) / b
    end do
  end function dsordf

  function fdrirk(self, i, j, l, m, k) result(res)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: i, j, l, m, k
    real(wp) :: res
    integer(i32) :: nn, n
    real(wp) :: a, hg(ATOM_NDOR)

    res = 0.0_wp
    a = 0.0_wp
    if (i > 0_i32 .and. j > 0_i32) then
      call yzkrdf(self, i, j, k)
      nn = abs(self%kap(i)) + abs(self%kap(j))
      nn = max(nn - k, 1_i32)
      a = real(k + 1_i32, wp)
      hg = 0.0_wp
      do n = 1_i32, self%ndor
        if (nn <= self%ndor) hg(nn) = -self%ag(n)
        nn = nn + 1_i32
      end do
      self%ag(1:self%ndor) = hg(1:self%ndor)
      self%ag(1) = self%ag(1) + self%ap(1)
    end if
    if (l <= 0_i32 .or. m <= 0_i32) return
    n = -1_i32
    if (self%nem /= 0_i32) n = -2_i32
    res = dsordf(self, l, m, -1_i32, n, a)
  end function fdrirk

  subroutine getorb(self, iz, ihole, xion, norb_out, norbco_out, iholep, den, nqn, nk, xnel, xnval)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: iz, ihole
    real(wp), intent(in) :: xion
    integer(i32), intent(out) :: norb_out, norbco_out, iholep
    real(wp), intent(out) :: den(ATOM_MS), xnel(ATOM_MS), xnval(ATOM_MS)
    integer(i32), intent(out) :: nqn(ATOM_MS), nk(ATOM_MS)

    integer(i32) :: ion, idx, idx1, ilast, iscr, iion, i
    real(wp) :: delion

    norb_out = 0_i32
    norbco_out = 0_i32
    iholep = ihole
    den = 0.0_wp
    nqn = 0_i32
    nk = 0_i32
    xnel = 0.0_wp
    xnval = 0.0_wp

    if (iz < 1_i32 .or. iz >= Z_MAX_TABLE) then
      self%numerr = 20001_i32
      return
    end if

    ion = nint(xion, i32)
    delion = xion - real(ion, wp)
    idx = iz - ion
    if (idx < 1_i32 .or. idx >= Z_MAX_TABLE) then
      self%numerr = 20002_i32
      return
    end if

    ilast = 0_i32
    iscr = 0_i32
    iion = 0_i32
    do i = N_ORB_TABLE, 1_i32, -1_i32
      if (iion == 0_i32 .and. real(OCC_TABLE(i, idx), wp) > delion) iion = i
      if (ilast == 0_i32 .and. OCC_TABLE(i, idx) > 0_i32) ilast = i
    end do

    if (ihole > 0_i32) then
      if (OCC_TABLE(ihole, idx) < 1_i32 .or. &
          (ihole == ilast .and. real(OCC_TABLE(ihole, idx), wp) - delion < 1.0_wp)) then
        self%numerr = 20003_i32
        return
      end if
    end if

    idx1 = idx + 1_i32
    do i = 1_i32, N_ORB_TABLE
      if (iscr == 0_i32 .and. real(OCC_TABLE(i, idx1) - OCC_TABLE(i, idx), wp) > 0.5_wp) iscr = i
    end do

    if (delion < 0.0_wp) then
      iion = iscr
      if (ihole /= 0_i32 .and. &
          real(OCC_TABLE(iscr, idx) + 1_i32, wp) - delion > real(2_i32 * abs(ORB_KAPPA(iscr)), wp)) then
        iion = ilast
        if (ilast == iscr .or. &
            real(OCC_TABLE(ilast, idx), wp) - delion > real(2_i32 * abs(ORB_KAPPA(ilast)), wp)) then
          iion = ilast + 1_i32
        end if
      end if
    end if

    do i = 1_i32, N_ORB_TABLE
      if (OCC_TABLE(i, idx) > 0_i32 .or. (i == iscr .and. ihole > 0_i32) .or. &
          (i == iion .and. real(OCC_TABLE(i, idx), wp) - delion > 0.0_wp)) then
        if (i /= ihole .or. OCC_TABLE(i, idx) >= 1_i32) then
          norb_out = norb_out + 1_i32
          nqn(norb_out) = ORB_N(i)
          nk(norb_out) = ORB_KAPPA(i)
          xnel(norb_out) = real(OCC_TABLE(i, idx), wp)
          if (i == ihole) then
            xnel(norb_out) = xnel(norb_out) - 1.0_wp
            iholep = norb_out
          end if
          if (i == iscr .and. ihole > 0_i32) xnel(norb_out) = xnel(norb_out) + 1.0_wp
          xnval(norb_out) = real(VAL_TABLE(i, idx), wp)
          if (i == ihole .and. xnval(norb_out) >= 1.0_wp) &
            xnval(norb_out) = xnval(norb_out) - 1.0_wp
          if (i == iscr .and. ihole > 0_i32) xnval(norb_out) = xnval(norb_out) + 1.0_wp
          if (i == iion) then
            xnel(norb_out) = xnel(norb_out) - delion
            xnval(norb_out) = xnval(norb_out) - delion
          end if
          den(norb_out) = 0.0_wp
        end if
      end if
    end do
    norbco_out = norb_out

    do i = 1_i32, norb_out
      if (xnel(i) < 0.0_wp .or. xnel(i) > real(2_i32 * abs(nk(i)), wp) .or. &
          xnval(i) < 0.0_wp .or. xnval(i) > real(2_i32 * abs(nk(i)), wp)) then
        self%numerr = 20004_i32
        return
      end if
    end do
  end subroutine getorb

  subroutine inmuat(self, ihole, xionin)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: ihole
    real(wp), intent(in) :: xionin

    integer(i32) :: iholep, i, j, llq, l_deg
    real(wp) :: xnval(ATOM_MS), xk

    self%ndor = ATOM_NDOR
    call getorb(self, self%nz, ihole, xionin, self%norb, self%norbsc, iholep, &
                self%en, self%nq, self%kap, self%xnel, xnval)
    if (self%numerr /= 0_i32) return

    xk = sum(self%xnel(1:self%norb))
    if (abs(real(self%nz, wp) - xionin - xk) > 0.001_wp) then
      self%numerr = 20005_i32
      return
    end if
    self%norbsc = self%norb
    self%eps = 0.0_wp
    self%idim = ATOM_MP
    self%ipl = 0_i32

    do i = 1_i32, self%norb
      self%nre(i) = -1_i32
      llq = abs(self%kap(i))
      l_deg = llq + llq
      if (self%kap(i) < 0_i32) llq = llq - 1_i32
      if (llq < 0_i32 .or. llq >= self%nq(i) .or. llq > 3_i32) then
        self%numerr = 20006_i32
        return
      end if
      self%nmax(i) = self%idim
      self%scc(i) = 0.3_wp
      if (self%xnel(i) < real(l_deg, wp)) self%nre(i) = 1_i32
      do j = 1_i32, i - 1_i32
        if (self%kap(j) == self%kap(i)) then
          if (self%nre(j) > 0_i32 .or. self%nre(i) > 0_i32) self%ipl = self%ipl + 1_i32
        end if
      end do
    end do
  end subroutine inmuat

  subroutine muatco(self)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32) :: i, j, li, lj, kmax, kmin, m, k
    real(wp) :: a, b

    self%afgk = 0.0_wp
    do i = 1_i32, self%norb
      li = abs(self%kap(i)) * 2_i32 - 1_i32
      do j = 1_i32, i
        lj = abs(self%kap(j)) * 2_i32 - 1_i32
        kmax = (li + lj) / 2_i32
        kmin = abs(li - lj) / 2_i32
        if (self%kap(i) * self%kap(j) < 0_i32) kmin = kmin + 1_i32
        m = merge(1_i32, 0_i32, j == i)
        self%afgk(j, i, 0) = self%afgk(j, i, 0) + self%xnel(i) * (self%xnel(j) - real(m, wp))
        b = self%afgk(j, i, 0)
        if (j == i) then
          a = real(li, wp)
          b = -b * (a + 1.0_wp) / a
          kmin = kmin + 2_i32
        end if
        do k = kmin, kmax, 2_i32
          self%afgk(i, j, k / 2_i32) = b * (cwig3j(self, li, k * 2_i32, lj, 1_i32, 0_i32, 2_i32)**2)
          if (self%numerr /= 0_i32) return
        end do
      end do
    end do
  end subroutine muatco

  subroutine nucdev(self, a_mass_in, epai, dr1_io)
    type(atomic_solver_t), intent(inout) :: self
    real(wp), intent(in) :: a_mass_in, epai
    real(wp), intent(inout) :: dr1_io

    real(wp) :: a, b, c, e_fac, at(ATOM_MP)
    integer(i32) :: i, j, k, l, m, n, n1, nf

    a = a_mass_in
    if (a <= 0.1_wp) then
      self%nuc = 1_i32
    else
      a = self%dz * (a**(1.0_wp / 3.0_wp)) * 2.2677e-5_wp
      b = a / exp(self%hx * real(self%nuc - 1_i32, wp))
      if (b <= dr1_io) then
        dr1_io = b
      else
        b = log(a / dr1_io) / self%hx
        self%nuc = 3_i32 + 2_i32 * int(b / 2.0_wp, i32)
        if (self%nuc >= self%idim) then
          self%numerr = 21001_i32
          return
        end if
        dr1_io = a * exp(-real(self%nuc - 1_i32, wp) * self%hx)
      end if
    end if

    self%dr(1) = dr1_io / self%dz
    do l = 2_i32, self%idim
      self%dr(l) = self%dr(1) * exp(self%hx * real(l - 1_i32, wp))
    end do

    if (self%ndor < 5_i32) then
      self%numerr = 21002_i32
      return
    end if

    self%anoy = 0.0_wp
    if (epai <= 0.0_wp) then
      do i = 1_i32, self%idim
        self%dvn(i) = -self%dz / self%dr(i)
      end do
      if (self%nuc <= 1_i32) then
        self%anoy(1) = -self%dz
      else
        self%anoy(2) = -3.0_wp * self%dz / (self%dr(self%nuc) + self%dr(self%nuc))
        self%anoy(4) = -self%anoy(2) / (3.0_wp * self%dr(self%nuc) * self%dr(self%nuc))
        do i = 1_i32, self%nuc - 1_i32
          self%dvn(i) = self%anoy(2) + self%anoy(4) * self%dr(i) * self%dr(i)
        end do
      end if
    else
      b = 1.0_wp / (1.0_wp + exp(-self%dr(self%nuc) / epai))
      self%anoy(4) = b
      self%anoy(5) = epai * b * (b - 1.0_wp)
      if (self%ndor > 5_i32) then
        at(1) = 1.0_wp
        at(2) = 1.0_wp
        nf = 1_i32
        do i = 6_i32, self%ndor
          n = i - 4_i32
          nf = n * nf
          self%dvn(1) = real(n, wp) * at(1)
          n1 = n + 1_i32
          self%dvn(n1) = 1.0_wp
          do j = 2_i32, n
            self%dvn(j) = real(n - j + 2_i32, wp) * at(j - 1_i32) + &
                          real(n - j + 1_i32, wp) * at(j)
          end do
          do j = 1_i32, n1
            m = n + 1_i32 - j
            l = merge(-1_i32, 1_i32, mod(j, 2_i32) == 0_i32)
            self%anoy(i) = self%anoy(i) + real(l, wp) * self%dvn(j) * (b**m)
            at(j) = self%dvn(j)
          end do
          self%anoy(i) = b * self%anoy(i) * (epai**n) / real(nf, wp)
        end do
      end if
      l = 1_i32
      do i = 1_i32, self%idim
        b = 1.0_wp + exp((self%dr(i) - self%dr(self%nuc)) / epai)
        if ((b * self%anoy(4)) > 1.0e15_wp) exit
        self%dvn(i) = self%dr(i)**3 / b
        l = i
      end do
      if (l >= self%idim - 1_i32) l = self%idim - 2_i32
      k = l + 1_i32
      self%dvn(k:self%idim) = 0.0_wp
      at(1) = 0.0_wp
      at(2) = 0.0_wp
      k = 2_i32
      do i = 4_i32, self%ndor
        k = k + 1_i32
        do j = 1_i32, 2_i32
          at(j) = at(j) + self%anoy(i) * (self%dr(j)**k) / real(k, wp)
        end do
        self%anoy(i) = self%anoy(i) / real(k * (k - 1_i32), wp)
        self%anoy(2) = self%anoy(2) + self%anoy(i) * (self%dr(1)**k)
      end do
      a = self%hx / 24.0_wp
      b = 13.0_wp * a
      k = l + 1_i32
      do i = 3_i32, k
        at(i) = at(i - 1_i32) + b * (self%dvn(i - 1_i32) + self%dvn(i)) - &
                a * (self%dvn(i - 2_i32) + self%dvn(i + 1_i32))
      end do
      self%dvn(l) = at(l)
      self%dvn(k:self%idim) = self%dvn(l)
      e_fac = exp(self%hx)
      c = 1.0_wp / (e_fac * e_fac)
      do i = l - 1_i32, 2_i32, -1_i32
        self%dvn(i) = self%dvn(i + 1_i32) / e_fac + &
                      b * (at(i + 1_i32) / e_fac + at(i)) - &
                      a * (at(i + 2_i32) * c + at(i - 1_i32) * e_fac)
      end do
      self%dvn(1) = self%dvn(3) * c + self%hx * (at(1) + 4.0_wp * at(2) / e_fac + at(3) * c) / 3.0_wp
      self%anoy(2) = (self%anoy(2) + self%dvn(1)) / self%dr(1)
      a = -self%dz / self%dvn(l)
      self%anoy(4:self%ndor) = -a * self%anoy(4:self%ndor)
      self%anoy(2) = a * self%anoy(2)
      self%dvn(1:self%idim) = a * self%dvn(1:self%idim) / self%dr(1:self%idim)
    end if
  end subroutine nucdev

  subroutine intdir(self, gg, gp, ag, ap, ggmat, gpmat, en_val, fl_val, agi, api, ainf, max0)
    type(atomic_solver_t), intent(inout) :: self
    real(wp), intent(inout) :: gg(ATOM_MP), gp(ATOM_MP), ag(ATOM_NDOR), ap(ATOM_NDOR)
    real(wp), intent(out) :: ggmat, gpmat
    real(wp), intent(in) :: en_val, fl_val, agi, api, ainf
    integer(i32), intent(inout) :: max0

    real(wp), parameter :: cop(5) = [251.0_wp, -1274.0_wp, 2616.0_wp, -2774.0_wp, 1901.0_wp]
    real(wp), parameter :: coc_raw(5) = [-19.0_wp, 106.0_wp, -264.0_wp, 646.0_wp, 251.0_wp]
    real(wp), parameter :: cmix = 473.0_wp / 502.0_wp
    real(wp), parameter :: hxd = 720.0_wp
    integer(i32), parameter :: npi = 5_i32

    real(wp) :: coc(5), cmc, c, a, b, ec, ep_v, eg_v, f, g, cmcc, dg_pc(5), dp_pc(5), ainf_loc
    integer(i32) :: i, j, k, dir_step
    logical :: do_inward_init

    ggmat = 0.0_wp
    gpmat = 0.0_wp
    a = 1.0_wp - cmix
    cmc = cmix * coc_raw(5)
    coc(1) = cmix * cop(1)
    f = coc_raw(1)
    do j = 2_i32, npi
      g = coc_raw(j)
      coc(j) = cmix * f + a * cop(j)
      f = g
    end do

    c = self%hx / hxd
    ec = en_val / self%cl
    ag(1) = agi
    ap(1) = api
    ainf_loc = ainf

    if (self%imm < 0_i32) then
      ! Inward integration only
      do_inward_init = .true.
    else
      if (self%imm == 0_i32) then
        self%mat = npi
        j = 1_i32
        do
          self%mat = self%mat + 2_i32
          if (self%mat >= self%np) then
            if (ec > -0.0003_wp) then
              self%mat = self%np - 12_i32
              exit
            end if
            self%numerr = 56011_i32
            return
          end if
          f = (self%dv(self%mat) + self%ell / (self%dr(self%mat)**2) - ec) * real(j, wp)
          if (f <= 0.0_wp) then
            j = -j
            if (j >= 0_i32) exit
          end if
        end do
        if (self%mat >= self%np - npi) self%mat = self%np - 12_i32
      end if

      ! Outward integration start series
      do j = 2_i32, self%ndor
        k = j - 1_i32
        a = fl_val + self%fk + real(k, wp)
        b = fl_val - self%fk + real(k, wp)
        ep_v = a * b + self%av(1) * self%av(1)
        f = (ec + self%ccl) * ap(k) + ap(j)
        g = ec * ag(k) + ag(j)
        do i = 1_i32, k
          f = f - self%av(i + 1_i32) * ap(j - i)
          g = g - self%av(i + 1_i32) * ag(j - i)
        end do
        ag(j) = (b * f + self%av(1) * g) / ep_v
        ap(j) = (self%av(1) * f - a * g) / ep_v
      end do

      do i = 1_i32, npi
        gg(i) = 0.0_wp
        gp(i) = 0.0_wp
        dg_pc(i) = 0.0_wp
        dp_pc(i) = 0.0_wp
        do j = 1_i32, self%ndor
          a = fl_val + real(j - 1_i32, wp)
          b = self%dr(i)**a
          a = a * b * c
          gg(i) = gg(i) + b * ag(j)
          gp(i) = gp(i) + b * ap(j)
          dg_pc(i) = dg_pc(i) + a * ag(j)
          dp_pc(i) = dp_pc(i) + a * ap(j)
        end do
      end do

      i = npi
      dir_step = 1_i32
      ggmat = gg(self%mat)
      gpmat = gp(self%mat)
      cmcc = cmc * c
      do while (i /= self%mat)
        a = gg(i) + dg_pc(1) * cop(1)
        b = gp(i) + dp_pc(1) * cop(1)
        i = i + dir_step
        ep_v = gp(i)
        eg_v = gg(i)
        gg(i) = a - dg_pc(1) * coc(1)
        gp(i) = b - dp_pc(1) * coc(1)
        do j = 2_i32, npi
          a = a + dg_pc(j) * cop(j)
          b = b + dp_pc(j) * cop(j)
          gg(i) = gg(i) + dg_pc(j) * coc(j)
          gp(i) = gp(i) + dp_pc(j) * coc(j)
          dg_pc(j - 1_i32) = dg_pc(j)
          dp_pc(j - 1_i32) = dp_pc(j)
        end do
        f = (ec - self%dv(i)) * self%dr(i)
        g = f + self%ccl * self%dr(i)
        gg(i) = gg(i) + cmcc * (g * b - self%fk * a + ep_v)
        gp(i) = gp(i) + cmcc * (self%fk * b - f * a - eg_v)
        dg_pc(npi) = c * (g * gp(i) - self%fk * gg(i) + ep_v)
        dp_pc(npi) = c * (self%fk * gp(i) - f * gg(i) - eg_v)
      end do

      a = ggmat
      ggmat = gg(self%mat)
      gg(self%mat) = a
      a = gpmat
      gpmat = gp(self%mat)
      gp(self%mat) = a
      do_inward_init = .true.
    end if

    if (do_inward_init) then
      if (self%imm >= 0_i32) then
        if (self%imm == 0_i32) then
          a = self%test1 * abs(ggmat)
          if (ainf_loc > a) ainf_loc = a
          max0 = self%np + 2_i32
          a = 700.0_wp / self%cl
          do
            max0 = max0 - 2_i32
            if ((max0 + 1_i32) <= (self%mat + npi)) then
              self%numerr = 138021_i32
              return
            end if
            if (((self%dv(max0) - ec) * self%dr(max0) * self%dr(max0)) <= a) exit
          end do
        end if
      end if

      ! Ensure a * dr(max0) is safe for exp
      do
        a = -sqrt(-ec * (self%ccl + ec))
        if ((a * self%dr(max0)) >= -170.0_wp) exit
        a = 700.0_wp / self%cl
        do
          max0 = max0 - 2_i32
          if ((max0 + 1_i32) <= (self%mat + npi)) then
            self%numerr = 138021_i32
            return
          end if
          if (((self%dv(max0) - ec) * self%dr(max0) * self%dr(max0)) <= a) exit
        end do
      end do

      c = -c
      b = a / (self%ccl + ec)
      f = ainf_loc / exp(a * self%dr(max0))
      if (abs(f) <= 0.0_wp) f = 1.0_wp
      do i = 1_i32, npi
        j = max0 + 1_i32 - i
        gg(j) = f * exp(a * self%dr(j))
        gp(j) = b * gg(j)
        dg_pc(i) = a * self%dr(j) * gg(j) * c
        dp_pc(i) = b * dg_pc(i)
      end do

      i = max0 - npi + 1_i32
      dir_step = -1_i32
      cmcc = cmc * c
      do while (i /= self%mat)
        a = gg(i) + dg_pc(1) * cop(1)
        b = gp(i) + dp_pc(1) * cop(1)
        i = i + dir_step
        ep_v = gp(i)
        eg_v = gg(i)
        gg(i) = a - dg_pc(1) * coc(1)
        gp(i) = b - dp_pc(1) * coc(1)
        do j = 2_i32, npi
          a = a + dg_pc(j) * cop(j)
          b = b + dp_pc(j) * cop(j)
          gg(i) = gg(i) + dg_pc(j) * coc(j)
          gp(i) = gp(i) + dp_pc(j) * coc(j)
          dg_pc(j - 1_i32) = dg_pc(j)
          dp_pc(j - 1_i32) = dp_pc(j)
        end do
        f = (ec - self%dv(i)) * self%dr(i)
        g = f + self%ccl * self%dr(i)
        gg(i) = gg(i) + cmcc * (g * b - self%fk * a + ep_v)
        gp(i) = gp(i) + cmcc * (self%fk * b - f * a - eg_v)
        dg_pc(npi) = c * (g * gp(i) - self%fk * gg(i) + ep_v)
        dp_pc(npi) = c * (self%fk * gp(i) - f * gg(i) - eg_v)
      end do
    end if
  end subroutine intdir

  pure subroutine norm_dir(b, hp, dr, gg, gp, ag, ap, method, hx, ndor, gpmat, fl_val, max0, mat)
    real(wp), intent(out) :: b
    real(wp), intent(inout) :: hp(ATOM_MP)
    real(wp), intent(in) :: dr(ATOM_MP), gg(ATOM_MP), gp(ATOM_MP)
    real(wp), intent(in) :: ag(ATOM_NDOR), ap(ATOM_NDOR), hx, gpmat, fl_val
    integer(i32), intent(in) :: method, ndor, max0, mat

    integer(i32) :: i, j
    real(wp) :: g

    b = 0.0_wp
    do i = 1_i32, max0
      hp(i) = dr(i) * (gg(i) * gg(i) + gp(i) * gp(i))
    end do
    if (method == 1_i32) then
      hp(mat) = hp(mat) + dr(mat) * (gpmat * gpmat - gp(mat) * gp(mat)) * 0.5_wp
    end if
    do i = 2_i32, max0, 2_i32
      if (i + 1_i32 <= ATOM_MP) then
        b = b + hp(i) + hp(i) + hp(i + 1_i32)
      else
        b = b + hp(i) + hp(i)
      end if
    end do
    b = hx * (b + b + hp(1) - hp(max0)) / 3.0_wp
    do i = 1_i32, ndor
      g = fl_val + fl_val + real(i, wp)
      g = (dr(1)**g) / g
      do j = 1_i32, i
        b = b + ag(j) * g * ag(i + 1_i32 - j) + ap(j) * g * ap(i + 1_i32 - j)
      end do
    end do
  end subroutine norm_dir

  subroutine soldir(self, en_val, fl_val, agi, api_io, ainf_in, nq_val, kap_val, max0, ifail)
    type(atomic_solver_t), intent(inout) :: self
    real(wp), intent(inout) :: en_val, api_io
    real(wp), intent(in) :: fl_val, agi, ainf_in
    integer(i32), intent(in) :: nq_val, kap_val
    integer(i32), intent(inout) :: max0
    integer(i32), intent(out) :: ifail

    real(wp) :: hg(ATOM_MP), hp(ATOM_MP), bg(ATOM_MP), bp(ATOM_MP)
    real(wp) :: agh(ATOM_NDOR), aph(ATOM_NDOR), bgh(ATOM_NDOR), bph(ATOM_NDOR)
    real(wp) :: enav, ainf, emin, edep, test, einf, esup, a, b, c, f, g, ah
    real(wp) :: ggmat, gpmat, hgmat, hpmat, bgmat, bpmat
    integer(i32) :: iex, ies, jes, modmat, i, j
    logical :: restart_method, restart_ies, restart_jes, redo_107, force_263

    ifail = 0_i32
    enav = 1.0_wp
    ainf = abs(ainf_in)
    self%ccl = self%cl + self%cl
    iex = self%method
    if (self%method <= 0_i32) self%method = 1_i32
    self%fk = real(kap_val, wp)
    if (self%av(1) < 0.0_wp .and. kap_val > 0_i32) &
      api_io = -agi * (self%fk + fl_val) / self%av(1)
    if (self%av(1) < 0.0_wp .and. kap_val < 0_i32) &
      api_io = -agi * self%av(1) / (self%fk - fl_val)
    self%ell = self%fk * (self%fk + 1.0_wp) / self%ccl
    self%node = nq_val - abs(kap_val)
    if (kap_val < 0_i32) self%node = self%node + 1_i32

    emin = 0.0_wp
    do i = 1_i32, self%np
      a = (self%ell / (self%dr(i) * self%dr(i)) + self%dv(i)) * self%cl
      if (a < emin) emin = a
    end do
    if (emin >= 0.0_wp) then
      self%numerr = 75011_i32
      return
    end if
    if (en_val < emin) en_val = emin * 0.9_wp
    edep = en_val
    j = 1_i32
    ah = 0.0_wp
    b = 0.0_wp
    c = 0.0_wp
    f = 0.0_wp

    method_loop: do
      restart_method = .false.
      self%numerr = 0_i32
      test = merge(self%test2, self%test1, self%method > 1_i32)
      einf = 1.0_wp
      esup = emin
      en_val = edep
      ies = 0_i32
      self%nd = 0_i32

      ies_loop: do
        restart_ies = .false.
        jes = 0_i32

        jes_loop: do
          restart_jes = .false.
          modmat = 0_i32
          self%imm = 0_i32
          if (abs((enav - en_val) / en_val) < 0.1_wp) self%imm = 1_i32
          enav = en_val

          do
            redo_107 = .false.
            force_263 = .false.
            self%gg(1:self%idim) = self%eg(1:self%idim)
            self%gp(1:self%idim) = self%ep(1:self%idim)
            self%ag(2:self%ndor) = self%ceg(1:self%ndor - 1_i32)
            self%ap(2:self%ndor) = self%cep(1:self%ndor - 1_i32)
            call intdir(self, self%gg, self%gp, self%ag, self%ap, ggmat, gpmat, &
                        en_val, fl_val, agi, api_io, ainf, max0)
            if (self%numerr /= 0_i32) then
              if (iex == 0_i32 .or. self%method == 2_i32) return
              self%method = self%method + 1_i32
              restart_method = .true.
              exit
            end if

            if (iex == 0_i32) then
              a = ggmat / self%gg(self%mat)
              self%gg(self%mat:max0) = a * self%gg(self%mat:max0)
              self%gp(self%mat:max0) = a * self%gp(self%mat:max0)
              j = self%mat
            else
              hg(1:self%idim) = 0.0_wp
              hp(1:self%idim) = 0.0_wp
              agh(1:self%ndor) = 0.0_wp
              aph(1:self%ndor) = 0.0_wp
              self%imm = merge(-1_i32, 1_i32, self%method == 1_i32)
              call intdir(self, hg, hp, agh, aph, hgmat, hpmat, &
                          en_val, fl_val, agi, api_io, ainf, max0)
              a = self%gg(self%mat) - ggmat
              if (self%method < 2_i32) then
                b = -a / hg(self%mat)
              else
                b = self%gp(self%mat) - gpmat
                ah = hpmat * hg(self%mat) - hgmat * hp(self%mat)
                if (abs(ah) <= 0.0_wp) then
                  force_263 = .true.
                  exit
                end if
                c = (b * hg(self%mat) - a * hp(self%mat)) / ah
                b = (b * hgmat - a * hpmat) / ah
                self%ag(1:self%ndor) = self%ag(1:self%ndor) + c * agh(1:self%ndor)
                self%ap(1:self%ndor) = self%ap(1:self%ndor) + c * aph(1:self%ndor)
                j = self%mat - 1_i32
                self%gg(1:j) = self%gg(1:j) + c * hg(1:j)
                self%gp(1:j) = self%gp(1:j) + c * hp(1:j)
              end if
              self%gg(self%mat:max0) = self%gg(self%mat:max0) + b * hg(self%mat:max0)
              self%gp(self%mat:max0) = self%gp(self%mat:max0) + b * hp(self%mat:max0)

              if (self%method >= 2_i32) then
                bgh(1) = 0.0_wp
                bph(1) = 0.0_wp
                bgh(2:self%ndor) = self%ag(1:self%ndor - 1_i32) / self%cl
                bph(2:self%ndor) = self%ap(1:self%ndor - 1_i32) / self%cl
                bg(1:max0) = self%gg(1:max0) * self%dr(1:max0) / self%cl
                bp(1:max0) = self%gp(1:max0) * self%dr(1:max0) / self%cl
                call intdir(self, bg, bp, bgh, bph, bgmat, bpmat, &
                            en_val, fl_val, agi, api_io, ainf, max0)
                f = bg(self%mat) - bgmat
                g = bp(self%mat) - bpmat
                a = (g * hg(self%mat) - f * hp(self%mat)) / ah
                g = (g * hgmat - f * hpmat) / ah
                bg(1:j) = bg(1:j) + a * hg(1:j)
                bp(1:j) = bp(1:j) + a * hp(1:j)
                bgh(1:self%ndor) = bgh(1:self%ndor) + a * agh(1:self%ndor)
                bph(1:self%ndor) = bph(1:self%ndor) + a * aph(1:self%ndor)
                bg(self%mat:max0) = bg(self%mat:max0) + g * hg(self%mat:max0)
                bp(self%mat:max0) = bp(self%mat:max0) + g * hp(self%mat:max0)

                call norm_dir(b, hp, self%dr, self%gg, self%gp, self%ag, self%ap, &
                              self%method, self%hx, self%ndor, gpmat, fl_val, max0, self%mat)
                do i = 1_i32, max0
                  hg(i) = (self%gg(i) * bg(i) + self%gp(i) * bp(i)) * self%dr(i)
                end do
                ah = 0.0_wp
                do i = 2_i32, max0, 2_i32
                  if (i + 1_i32 <= ATOM_MP) then
                    ah = ah + hg(i) + hg(i) + hg(i + 1_i32)
                  else
                    ah = ah + hg(i) + hg(i)
                  end if
                end do
                ah = self%hx * (ah + ah + hg(1) - hg(max0)) / 3.0_wp + &
                     hg(1) / (fl_val + fl_val + 1.0_wp)
                f = (1.0_wp - b) / (ah + ah)
                c = 1.0_wp - b
                self%gg(1:max0) = self%gg(1:max0) + f * bg(1:max0)
                self%gp(1:max0) = self%gp(1:max0) + f * bp(1:max0)
                self%ag(1:self%ndor) = self%ag(1:self%ndor) + f * bgh(1:self%ndor)
                self%ap(1:self%ndor) = self%ap(1:self%ndor) + f * bph(1:self%ndor)
              end if

              a = 0.0_wp
              bgh(1) = b
              bph(1) = ah
              do i = 1_i32, max0
                g = self%gg(i) * self%gg(i)
                if (g > a) then
                  a = g
                  j = i
                end if
              end do
              if (j > self%mat .and. modmat == 0_i32) then
                modmat = 1_i32
                self%mat = j
                if (mod(self%mat, 2_i32) == 0_i32) self%mat = self%mat + 1_i32
                self%imm = 1_i32
                if (self%mat < max0 - 10_i32) then
                  redo_107 = .true.
                else
                  self%mat = max0 - 12_i32
                  j = self%mat
                  if (mod(self%mat, 2_i32) == 0_i32) self%mat = self%mat + 1_i32
                end if
              end if
            end if

            if (.not. redo_107) exit
          end do

          if (restart_method) exit ies_loop

          if (force_263) then
            en_val = en_val * 1.2_wp
            if (en_val <= emin) then
              self%numerr = 245041_i32
              if (iex == 0_i32 .or. self%method == 2_i32) return
              self%method = self%method + 1_i32
              restart_method = .true.
              exit ies_loop
            end if
            jes = jes + 1_i32
            if (jes <= self%nes) then
              restart_jes = .true.
              cycle jes_loop
            end if
            ifail = 1_i32
          else
            ! Count nodes
            self%nd = 1_i32
            j = max(j, self%mat)
            do i = 2_i32, j
              if (abs(self%gg(i - 1_i32)) > 0.0_wp) then
                if ((self%gg(i) / self%gg(i - 1_i32)) <= 0.0_wp) self%nd = self%nd + 1_i32
              end if
            end do

            if (self%nd /= self%node) then
              if (self%nd < self%node) then
                esup = en_val
                if (einf < 0.0_wp) then
                  if (abs(einf - esup) <= self%test1) then
                    self%numerr = 249051_i32
                    if (iex == 0_i32 .or. self%method == 2_i32) return
                    self%method = self%method + 1_i32
                    restart_method = .true.
                    exit ies_loop
                  end if
                  en_val = 0.5_wp * (einf + esup)
                else
                  en_val = en_val * 0.8_wp
                  if (abs(en_val) <= self%test1) then
                    self%numerr = 238031_i32
                    if (iex == 0_i32 .or. self%method == 2_i32) return
                    self%method = self%method + 1_i32
                    restart_method = .true.
                    exit ies_loop
                  end if
                end if
              else
                einf = en_val
                if (esup > emin) then
                  if (abs(einf - esup) <= self%test1) then
                    self%numerr = 249051_i32
                    if (iex == 0_i32 .or. self%method == 2_i32) return
                    self%method = self%method + 1_i32
                    restart_method = .true.
                    exit ies_loop
                  end if
                  en_val = 0.5_wp * (einf + esup)
                else
                  en_val = en_val * 1.2_wp
                  if (en_val <= emin) then
                    self%numerr = 245041_i32
                    if (iex == 0_i32 .or. self%method == 2_i32) return
                    self%method = self%method + 1_i32
                    restart_method = .true.
                    exit ies_loop
                  end if
                end if
              end if
              jes = jes + 1_i32
              if (jes <= self%nes) then
                restart_jes = .true.
                cycle jes_loop
              end if
              ifail = 1_i32
            end if
          end if

          ! Norm & energy correction (label 305)
          call norm_dir(b, hp, self%dr, self%gg, self%gp, self%ag, self%ap, &
                        self%method, self%hx, self%ndor, gpmat, fl_val, max0, self%mat)
          if (self%method == 1_i32) then
            c = gpmat - self%gp(self%mat)
            f = self%gg(self%mat) * c * self%cl / b
            if (abs(gpmat) > 0.0_wp) c = c / gpmat
          end if
          en_val = en_val + f
          g = abs(f / (en_val - f))
          do while (en_val >= 0.0_wp .or. g > 0.2_wp .or. &
                    (abs(c) > test .and. (en_val < esup .or. en_val > einf)))
            f = 0.5_wp * f
            g = 0.5_wp * g
            en_val = en_val - f
            if (g <= self%test1) then
              self%numerr = 29071_i32
              if (iex == 0_i32 .or. self%method == 2_i32) return
              self%method = self%method + 1_i32
              restart_method = .true.
              exit jes_loop
            end if
          end do

          if (abs(c) > test) then
            ies = ies + 1_i32
            if (ies <= self%nes) then
              restart_ies = .true.
              exit jes_loop
            end if
            ifail = 1_i32
          end if
          exit jes_loop
        end do jes_loop

        if (restart_method) exit ies_loop
        if (.not. restart_ies) exit ies_loop
      end do ies_loop

      if (.not. restart_method) exit method_loop
    end do method_loop

    b = sqrt(b)
    c = b
    if ((self%ag(1) * agi) < 0.0_wp .or. (self%ap(1) * api_io) < 0.0_wp) c = -c
    self%ag(1:self%ndor) = self%ag(1:self%ndor) / c
    self%ap(1:self%ndor) = self%ap(1:self%ndor) / c
    if ((self%gg(1) * agi) < 0.0_wp .or. (self%gp(1) * api_io) < 0.0_wp) b = -b
    self%gg(1:max0) = self%gg(1:max0) / b
    self%gp(1:max0) = self%gp(1:max0) / b
    if (max0 < self%np) then
      self%gg(max0 + 1_i32:self%np) = 0.0_wp
      self%gp(max0 + 1_i32:self%np) = 0.0_wp
    end if
  end subroutine soldir

  subroutine wfirdf(self, ch, amass, beta)
    type(atomic_solver_t), intent(inout) :: self
    real(wp), intent(in) :: ch, amass, beta

    integer(i32) :: i, j, ifail
    real(wp) :: dr1, a, b

    self%cl = C_LIGHT
    dr1 = self%dr(1)
    call nucdev(self, amass, beta, dr1)
    if (self%numerr /= 0_i32) return

    a = (self%dz / self%cl)**2
    if (self%nuc > 1_i32) a = 0.0_wp
    do j = 1_i32, self%norb
      b = real(self%kap(j) * self%kap(j), wp) - a
      self%fl(j) = sqrt(b)
    end do

    do i = 1_i32, self%idim
      self%dv(i) = (dentfa(self%dr(i), self%dz, ch) + self%dvn(i)) / self%cl
    end do
    self%eg(1:self%idim) = 0.0_wp
    self%ep(1:self%idim) = 0.0_wp
    self%ceg(1:self%ibgp) = 0.0_wp
    self%cep(1:self%ibgp) = 0.0_wp
    self%av(1:self%ibgp) = self%anoy(1:self%ibgp) / self%cl
    self%av(2) = self%av(2) + dentfa(self%dr(self%nuc), self%dz, ch) / self%cl
    self%test1 = self%testy / self%rap(1)
    b = self%test1

    do j = 1_i32, self%norb
      self%bg(1, j) = 1.0_wp
      i = self%nq(j) - abs(self%kap(j))
      if (self%kap(j) < 0_i32) i = i - 1_i32
      if (mod(i, 2_i32) == 0_i32) self%bg(1, j) = -self%bg(1, j)
      if (self%kap(j) >= 0_i32) then
        self%bp(1, j) = self%bg(1, j) * self%cl * (real(self%kap(j), wp) + self%fl(j)) / self%dz
      else
        self%bp(1, j) = self%bg(1, j) * self%dz / (self%cl * (real(self%kap(j), wp) - self%fl(j)))
      end if
      if (self%nuc > 1_i32) self%bg(1, j) = 0.0_wp
      self%np = self%idim
      ! Match Desclaux/FEFF wfirdf starting guess (-dz^2 as evaluated in phagen_core.f)
      self%en(j) = -self%dz * self%dz / real(self%nq(j), wp) * real(self%nq(j), wp)
      self%method = 0_i32
      call soldir(self, self%en(j), self%fl(j), self%bg(1, j), self%bp(1, j), b, &
                  self%nq(j), self%kap(j), self%nmax(j), ifail)
      if (self%numerr == 0_i32) then
        self%bg(1:self%ibgp, j) = self%ag(1:self%ibgp)
        self%bp(1:self%ibgp, j) = self%ap(1:self%ibgp)
        self%cg(1:self%np, j) = self%gg(1:self%np)
        self%cp(1:self%np, j) = self%gp(1:self%np)
      end if
    end do
    self%nem = 0_i32
  end subroutine wfirdf

  subroutine ortdat(self, ia)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: ia

    integer(i32) :: m, l, j, i, maxl, max0
    real(wp) :: a

    m = self%norb
    l = max(ia, 1_i32)
    do
      if (ia <= 0_i32) then
        m = l
        l = l + 1_i32
        if (l > self%norb) return
      end if
      self%gg(1:self%idim) = 0.0_wp
      self%gp(1:self%idim) = 0.0_wp
      maxl = self%nmax(l)
      self%gg(1:maxl) = self%cg(1:maxl, l)
      self%gp(1:maxl) = self%cp(1:maxl, l)
      self%ag(1:self%ndor) = self%bg(1:self%ndor, l)
      self%ap(1:self%ndor) = self%bp(1:self%ndor, l)
      do j = 1_i32, m
        if (j == l .or. self%kap(j) /= self%kap(l)) cycle
        max0 = self%nmax(j)
        a = dsordf(self, j, j, 0_i32, 3_i32, self%fl(l))
        self%gg(1:max0) = self%gg(1:max0) - a * self%cg(1:max0, j)
        self%gp(1:max0) = self%gp(1:max0) - a * self%cp(1:max0, j)
        self%ag(1:self%ndor) = self%ag(1:self%ndor) - a * self%bg(1:self%ndor, j)
        self%ap(1:self%ndor) = self%ap(1:self%ndor) - a * self%bp(1:self%ndor, j)
        maxl = max(maxl, max0)
      end do
      max0 = maxl
      self%nmax(l) = max0
      a = sqrt(dsordf(self, l, max0, 0_i32, 4_i32, self%fl(l)))
      do i = 1_i32, max0
        self%cg(i, l) = self%gg(i) / a
        self%cp(i, l) = self%gp(i) / a
      end do
      self%bg(1:self%ndor, l) = self%ag(1:self%ndor) / a
      self%bp(1:self%ndor, l) = self%ap(1:self%ndor) / a
      if (ia > 0_i32) return
    end do
  end subroutine ortdat

  subroutine lagdat(self, ia, iex)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: ia, iex

    integer(i32) :: i1, idep, i2, ji1, jjl, l, k, kma, i, j
    real(wp) :: a, b, c, d

    i1 = max(ia, 1_i32)
    do
      idep = merge(1_i32, i1 + 1_i32, ia > 0_i32)
      ji1 = 2_i32 * abs(self%kap(i1)) - 1_i32
      do i2 = idep, self%norbsc
        if (i2 == i1 .or. self%kap(i2) /= self%kap(i1)) cycle
        if (self%nre(i1) < 0_i32 .and. self%nre(i2) < 0_i32) cycle
        if (abs(self%xnel(i1) - self%xnel(i2)) <= 0.0_wp) cycle
        d = 0.0_wp
        do l = 1_i32, self%norbsc
          jjl = 2_i32 * abs(self%kap(l)) - 1_i32
          kma = min(ji1, jjl)
          do k = 0_i32, kma, 2_i32
            a = akeato(self, l, i1, k) / self%xnel(i1)
            b = a - akeato(self, l, i2, k) / self%xnel(i2)
            c = b
            if (abs(a) > 0.0_wp) c = c / a
            if (abs(c) >= 1.0e-7_wp) d = d + b * fdrirk(self, l, l, i1, i2, k)
          end do
          if (iex /= 0_i32) then
            kma = (ji1 + jjl) / 2_i32
            k = abs(jjl - kma)
            if (self%kap(i1) * self%kap(l) < 0_i32) k = k + 1_i32
            do while (k <= kma)
              a = bkeato(self, l, i2, k) / self%xnel(i2)
              b = a - bkeato(self, l, i1, k) / self%xnel(i1)
              c = b
              if (abs(a) > 0.0_wp) c = c / a
              if (abs(c) >= 1.0e-7_wp) d = d + b * fdrirk(self, i1, l, i2, l, k)
              k = k + 2_i32
            end do
          end if
        end do
        i = min(i1, i2)
        j = max(i1, i2)
        self%eps(i + ((j - 1_i32) * (j - 2_i32)) / 2_i32) = d / (self%xnel(i2) - self%xnel(i1))
      end do
      if (ia > 0_i32) return
      i1 = i1 + 1_i32
      if (i1 >= self%norbsc) return
    end do
  end subroutine lagdat

  subroutine potrdf(self, ia)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: ia

    real(wp) :: at(ATOM_MP), bt(ATOM_MP), bgj(ATOM_NDOR), bpj(ATOM_NDOR), a
    integer(i32) :: i, j, k, l, m, n, jia, jj, kma, max0

    self%cep(1:self%ndor) = 0.0_wp
    self%ceg(1:self%ndor) = 0.0_wp
    self%av(1:self%ndor) = self%anoy(1:self%ndor)
    at(1:self%idim) = 0.0_wp
    bt(1:self%idim) = 0.0_wp
    self%ep(1:self%idim) = 0.0_wp
    self%eg(1:self%idim) = 0.0_wp
    self%dv(1:self%idim) = 0.0_wp

    jia = 2_i32 * abs(self%kap(ia)) - 1_i32
    k = 0_i32
    do
      self%gg(1:self%idim) = 0.0_wp
      self%ag(1:self%ndor) = 0.0_wp
      max0 = 0_i32
      do j = 1_i32, self%norb
        bgj(1:ATOM_NDOR) = self%bg(1:ATOM_NDOR, j)
        bpj(1:ATOM_NDOR) = self%bp(1:ATOM_NDOR, j)
        m = 2_i32 * abs(self%kap(j)) - 1_i32
        if (k <= m) then
          a = akeato(self, ia, j, k) / self%xnel(ia)
          if (abs(a) > 0.0_wp) then
            m = self%nmax(j)
            do i = 1_i32, m
              self%gg(i) = self%gg(i) + a * (self%cg(i, j)**2 + self%cp(i, j)**2)
            end do
            n = 2_i32 * abs(self%kap(j)) - k
            l = self%ndor + 2_i32 - n
            if (l > 0_i32) then
              do i = 1_i32, l
                m = n - 2_i32 + i
                self%ag(m) = self%ag(m) + a * (aprdev(bgj, bgj, i) + aprdev(bpj, bpj, i))
              end do
            end if
          end if
        end if
        max0 = max(max0, self%nmax(j))
      end do
      call yzkrdf(self, 0_i32, max0, k)
      do i = 1_i32, self%ndor
        l = k + i + 3_i32
        if (l <= self%ndor) self%av(l) = self%av(l) - self%ag(i)
      end do
      self%dv(1:self%idim) = self%dv(1:self%idim) + self%gg(1:self%idim)
      k = k + 2_i32
      if (k <= self%ndor) self%av(k) = self%av(k) + self%ap(1)
      if (k >= jia) exit
    end do

    if (self%method /= 0_i32) then
      do j = 1_i32, self%norb
        if (j == ia) cycle
        max0 = self%nmax(j)
        jj = 2_i32 * abs(self%kap(j)) - 1_i32
        kma = (jj + jia) / 2_i32
        k = abs(jj - kma)
        if (self%kap(j) * self%kap(ia) < 0_i32) k = k + 1_i32
        do while (k <= kma)
          a = bkeato(self, j, ia, k) / self%xnel(ia)
          if (abs(a) > 0.0_wp) then
            call yzkrdf(self, j, ia, k)
            do i = 1_i32, max0
              self%eg(i) = self%eg(i) + a * self%gg(i) * self%cg(i, j)
              self%ep(i) = self%ep(i) + a * self%gg(i) * self%cp(i, j)
            end do
            n = k + 1_i32 + abs(self%kap(j)) - abs(self%kap(ia))
            if (n <= self%ndor) then
              do i = n, self%ndor
                self%ceg(i) = self%ceg(i) + self%bg(i + 1_i32 - n, j) * a * self%ap(1)
                self%cep(i) = self%cep(i) + self%bp(i + 1_i32 - n, j) * a * self%ap(1)
              end do
            end if
            l = 2_i32 * abs(self%kap(j)) + 1_i32
            if (l <= self%ndor) then
              bgj(1:ATOM_NDOR) = self%bg(1:ATOM_NDOR, j)
              bpj(1:ATOM_NDOR) = self%bp(1:ATOM_NDOR, j)
              do n = l, self%ndor
                self%ceg(n) = self%ceg(n) - a * aprdev(self%ag, bgj, n + 1_i32 - l)
                self%cep(n) = self%cep(n) - a * aprdev(self%ag, bpj, n + 1_i32 - l)
              end do
            end if
          end if
          k = k + 2_i32
        end do
      end do
    end if

    if (self%ipl /= 0_i32) then
      do j = 1_i32, self%norbsc
        if (self%kap(j) /= self%kap(ia) .or. j == ia) cycle
        if (self%nre(j) < 0_i32 .and. self%nre(ia) < 0_i32) cycle
        m = max(j, ia)
        i = min(j, ia) + ((m - 1_i32) * (m - 2_i32)) / 2_i32
        a = self%eps(i) * self%xnel(j)
        max0 = self%nmax(j)
        at(1:max0) = at(1:max0) + a * self%cg(1:max0, j)
        bt(1:max0) = bt(1:max0) + a * self%cp(1:max0, j)
        self%ceg(1:self%ndor) = self%ceg(1:self%ndor) + self%bg(1:self%ndor, j) * a
        self%cep(1:self%ndor) = self%cep(1:self%ndor) + self%bp(1:self%ndor, j) * a
      end do
    end if

    self%av(1:self%ndor) = self%av(1:self%ndor) / self%cl
    self%cep(1:self%ndor) = self%cep(1:self%ndor) / self%cl
    self%ceg(1:self%ndor) = self%ceg(1:self%ndor) / self%cl
    do i = 1_i32, self%idim
      self%dv(i) = (self%dv(i) / self%dr(i) + self%dvn(i)) / self%cl
      self%ep(i) = (self%ep(i) + bt(i) * self%dr(i)) / self%cl
      self%eg(i) = (self%eg(i) + at(i) * self%dr(i)) / self%cl
    end do
  end subroutine potrdf

  pure subroutine potslw(dv, d, dr, dpas, np_in)
    real(wp), intent(out) :: dv(ATOM_MP)
    real(wp), intent(in) :: d(ATOM_MP), dr(ATOM_MP), dpas
    integer(i32), intent(in) :: np_in

    real(wp) :: dp(ATOM_MP), das, dlo, dlo2
    integer(i32) :: i, j, k

    das = dpas / 24.0_wp
    do i = 1_i32, np_in
      dv(i) = d(i) * dr(i)
    end do
    dlo = exp(dpas)
    dlo2 = dlo * dlo
    dp(2) = dr(1) * (d(2) - d(1) * dlo2) / (12.0_wp * (dlo - 1.0_wp))
    dp(1) = dv(1) / 3.0_wp - dp(2) / dlo2
    dp(2) = dv(2) / 3.0_wp - dp(2) * dlo2
    j = np_in - 1_i32
    do i = 3_i32, j
      dp(i) = dp(i - 1_i32) + das * (13.0_wp * (dv(i) + dv(i - 1_i32)) - &
              (dv(i - 2_i32) + dv(i + 1_i32)))
    end do
    dp(np_in) = dp(j)
    dv(j) = dp(j)
    dv(np_in) = dp(j)
    do i = 3_i32, j
      k = np_in + 1_i32 - i
      dv(k) = dv(k + 1_i32) / dlo + das * (13.0_wp * (dp(k + 1_i32) / dlo + dp(k)) - &
              (dp(k + 2_i32) / dlo2 + dp(k - 1_i32) * dlo))
    end do
    dv(1) = dv(3) / dlo2 + dpas * (dp(1) + 4.0_wp * dp(2) / dlo + dp(3) / dlo2) / 3.0_wp
    do i = 1_i32, np_in
      dv(i) = dv(i) / dr(i)
    end do
  end subroutine potslw

  subroutine etotal(self, eatom)
    type(atomic_solver_t), intent(inout) :: self
    real(wp), intent(out) :: eatom

    real(wp) :: ener(4), cer(17), a, b
    integer(i32) :: i, j, l, m, k, kmi, kma, iv, ik, ji, jj, lj, ll, na, nb
    integer(i32) :: nm1, nmp1, nmm1, np1

    ener = 0.0_wp
    cer = 0.0_wp
    iv = 0_i32
    do i = 1_i32, self%norb
      l = abs(self%kap(i)) - 1_i32
      do j = 1_i32, i
        a = merge(2.0_wp, 1.0_wp, j == i)
        m = abs(self%kap(j)) - 1_i32
        kmi = 2_i32 * min(l, m)
        do k = 0_i32, kmi, 2_i32
          iv = iv + 1_i32
          cer(iv) = fdrirk(self, i, i, j, j, k)
          ener(1) = ener(1) + cer(iv) * akeato(self, i, j, k) / a
          if (iv >= 3_i32) iv = 0_i32
        end do
      end do
    end do

    iv = 0_i32
    if (self%norb > 1_i32) then
      do i = 2_i32, self%norb
        do j = 1_i32, i - 1_i32
          l = abs(self%kap(i))
          m = abs(self%kap(j))
          k = abs(l - m)
          if (self%kap(i) * self%kap(j) < 0_i32) k = k + 1_i32
          kmi = l + m - 1_i32
          do while (k <= kmi)
            iv = iv + 1_i32
            cer(iv) = fdrirk(self, i, j, i, j, k)
            ener(2) = ener(2) - cer(iv) * bkeato(self, i, j, k)
            if (iv >= 3_i32) iv = 0_i32
            k = k + 2_i32
          end do
        end do
      end do
    end if

    self%nem = 1_i32
    ik = 0_i32
    do j = 1_i32, self%norb
      jj = 2_i32 * abs(self%kap(j)) - 1_i32
      do i = 1_i32, j
        ji = 2_i32 * abs(self%kap(i)) - 1_i32
        kma = min(ji, jj)
        do k = 1_i32, kma, 2_i32
          ik = ik + 1_i32
          cer(ik) = fdrirk(self, j, j, i, i, k)
          if (i == j) then
            call bkmrdf(self, j, j, k)
            ener(3) = ener(3) + sum(self%cmag) * cer(ik) * fdmocc(self, j, j) * 0.5_wp
          end if
          if (ik >= 3_i32) ik = 0_i32
        end do
      end do
    end do

    if (self%norb > 1_i32) then
      do j = 2_i32, self%norb
        lj = abs(self%kap(j))
        na = -1_i32
        if (self%kap(j) <= 0_i32) then
          na = 1_i32
          lj = lj - 1_i32
        end if
        do l = 1_i32, j - 1_i32
          ll = abs(self%kap(l))
          nb = -1_i32
          if (self%kap(l) <= 0_i32) then
            nb = 1_i32
            ll = ll - 1_i32
          end if
          b = fdmocc(self, j, l)
          nm1 = abs(lj + na - ll)
          nmp1 = ll + lj + nb
          nmm1 = ll + lj + na
          np1 = abs(ll + nb - lj)
          k = min(nm1, np1)
          kma = max(nmp1, nmm1)
          if (mod(k + ll + lj, 2_i32) == 0_i32) k = k + 1_i32
          nb = abs(self%kap(j)) + abs(self%kap(l))
          do while (k <= kma)
            call bkmrdf(self, j, l, k)
            cer(1:3) = 0.0_wp
            if (.not. (nb <= k .and. self%kap(l) < 0_i32 .and. self%kap(j) > 0_i32)) then
              cer(1) = fdrirk(self, l, j, l, j, k)
              cer(2) = fdrirk(self, 0_i32, 0_i32, j, l, k)
            end if
            if (.not. (nb <= k .and. self%kap(l) > 0_i32 .and. self%kap(j) < 0_i32)) then
              cer(3) = fdrirk(self, j, l, j, l, k)
              if (abs(cer(2)) <= 0.0_wp) cer(2) = fdrirk(self, 0_i32, 0_i32, l, j, k)
            end if
            ener(3) = ener(3) + sum(self%cmag(1:3) * cer(1:3)) * b
            ener(4) = ener(4) + sum(self%cret(1:3) * cer(1:3)) * b
            k = k + 2_i32
          end do
        end do
      end do
    end if

    eatom = -(ener(1) + ener(2)) + ener(3) + ener(4)
    do j = 1_i32, self%norb
      eatom = eatom + self%en(j) * self%xnel(j)
    end do
  end subroutine etotal

  subroutine run_scfdat(self, iz, ihole, xion, vcoul, srho, enp, eatom, need_etot, ierr)
    type(atomic_solver_t), intent(inout) :: self
    integer(i32), intent(in) :: iz, ihole
    real(wp), intent(in) :: xion
    real(wp), intent(out) :: vcoul(ATOM_MP), srho(ATOM_MP), enp(ATOM_MS), eatom
    logical, intent(in) :: need_etot
    integer(i32), intent(out) :: ierr

    integer(i32), parameter :: niter = 30_i32
    integer(i32), parameter :: ido = 1_i32
    integer(i32) :: j, ind, nter, netir, iort, ifail, jfail, k, i
    real(wp) :: a, b, e_prev, pr, w

    call init_log_fac(self%al_fac)
    self%nz = iz
    self%dz = real(iz, wp)
    self%nuc = 11_i32
    self%nes = 50_i32
    self%testy = 1.0e-5_wp
    self%hx = 0.05_wp
    self%dr(1) = exp(-8.8_wp) * real(iz, wp)
    self%teste = 5.0e-6_wp
    self%rap = [1.0e2_wp, 1.0e1_wp]
    self%ibgp = ATOM_NDOR
    self%numerr = 0_i32
    self%cg = 0.0_wp
    self%cp = 0.0_wp
    self%bg = 0.0_wp
    self%bp = 0.0_wp
    self%fl = 0.0_wp
    vcoul = 0.0_wp
    srho = 0.0_wp
    enp = 0.0_wp
    eatom = 0.0_wp

    call inmuat(self, ihole, xion)
    if (self%numerr /= 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    a = -xion - 1.0_wp
    call wfirdf(self, a, 0.0_wp, 0.0_wp)
    if (self%numerr /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    j = 1_i32
    ind = 1_i32
    nter = 0_i32
    self%scw(1:self%norb) = 0.0_wp
    self%test1 = self%testy / self%rap(1)
    self%test2 = self%testy / self%rap(2)
    netir = niter * self%norb
    jfail = 0_i32

    call muatco(self)
    if (self%numerr /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    do
      iort = 0_i32
      nter = nter + 1_i32
      do
        self%method = 1_i32
        if (self%nre(j) > 0_i32 .and. self%ipl /= 0_i32) call lagdat(self, j, 1_i32)
        call potrdf(self, j)
        e_prev = self%en(j)
        self%np = self%idim
        ifail = 0_i32
        call soldir(self, self%en(j), self%fl(j), self%bg(1, j), self%bp(1, j), &
                    self%cg(self%nmax(j), j), self%nq(j), self%kap(j), self%nmax(j), ifail)
        if (ifail /= 0_i32 .and. jfail == 0_i32) jfail = j
        if (jfail == j .and. ifail == 0_i32) jfail = 0_i32
        if (self%numerr == 0_i32) exit
        if (iort /= 0_i32) then
          ierr = MSSPEC_ERR_NUMERIC
          return
        end if
        self%numerr = 0_i32
        call ortdat(self, j)
        iort = 1_i32
      end do

      self%sce(j) = abs((e_prev - self%en(j)) / self%en(j))
      k = self%nmax(j)
      pr = 0.0_wp
      a = 0.0_wp
      b = 0.0_wp
      do i = 1_i32, k
        w = self%cg(i, j) - self%gg(i)
        if (abs(w) > abs(pr)) then
          pr = w
          a = self%cg(i, j)
          b = self%gg(i)
        end if
        w = self%cp(i, j) - self%gp(i)
        if (abs(w) > abs(pr)) then
          pr = w
          a = self%cp(i, j)
          b = self%gp(i)
        end if
      end do

      b = self%scc(j)
      call cofcon(a, b, pr, self%scw(j))
      self%scc(j) = b
      do i = 1_i32, k
        self%gg(i) = b * self%gg(i) + a * self%cg(i, j)
        self%gp(i) = b * self%gp(i) + a * self%cp(i, j)
      end do
      do i = 1_i32, self%ndor
        self%ag(i) = b * self%ag(i) + a * self%bg(i, j)
        self%ap(i) = b * self%ap(i) + a * self%bp(i, j)
      end do

      a = sqrt(dsordf(self, j, k, 0_i32, 4_i32, self%fl(j)))
      do i = 1_i32, self%np
        self%cg(i, j) = self%gg(i) / a
        self%cp(i, j) = self%gp(i) / a
      end do
      self%bg(1:self%ndor, j) = self%ag(1:self%ndor) / a
      self%bp(1:self%ndor, j) = self%ap(1:self%ndor) / a

      if (nter < self%norbsc .or. (ind < 0_i32 .and. j < self%norbsc)) then
        j = j + 1_i32
      else
        j = j + 1_i32
        pr = 0.0_wp
        do i = 1_i32, self%norbsc
          w = abs(self%scw(i))
          if (w > pr) then
            pr = w
            j = i
          end if
        end do
        if (j > self%norbsc) j = 1_i32
        if (pr > self%testy) then
          ind = 1_i32
        else
          pr = 0.0_wp
          do i = 1_i32, self%norbsc
            w = abs(self%sce(i))
            if (w > pr) then
              pr = w
              j = i
            end if
          end do
          if (pr >= self%teste) then
            ind = 1_i32
          else if (ind < 0_i32) then
            exit
          else
            ind = -1_i32
            j = 1_i32
          end if
        end if
      end if

      if (nter > netir) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
    end do

    if (jfail /= 0_i32) then
      ierr = MSSPEC_ERR_NUMERIC
      return
    end if

    if (need_etot) call etotal(self, eatom)

    srho(1:self%idim) = 0.0_wp
    do j = 1_i32, self%norb
      do i = 1_i32, self%nmax(j)
        srho(i) = srho(i) + self%xnel(j) * (self%cg(i, j)**2 + self%cp(i, j)**2)
      end do
    end do
    call potslw(vcoul, srho, self%dr, self%hx, self%idim)
    do i = 1_i32, ATOM_MP
      vcoul(i) = vcoul(i) - real(self%nz, wp) / self%dr(i)
    end do
    enp(1:ATOM_MS) = self%en(1:ATOM_MS)
    ierr = MSSPEC_OK
    if (ido /= 1_i32) ierr = MSSPEC_ERR_INVALID_ARG
  end subroutine run_scfdat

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
