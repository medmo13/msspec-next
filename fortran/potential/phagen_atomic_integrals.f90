module phagen_atomic_integrals
  ! Atomic Slater/Coulomb radial integrals and orbital configuration setup.
  use spec_kinds, only: wp, i32
  use phagen_occ_data, only: N_ORB_TABLE, Z_MAX_TABLE, ORB_KAPPA, ORB_N, OCC_TABLE, VAL_TABLE
  use phagen_atomic_types, only: ATOM_MP, ATOM_MS, ATOM_NDOR, atomic_solver_t, &
                                 akeato, bkeato, aprdev, fdmocc, cwig3j
  implicit none
  private

  public :: bkmrdf
  public :: yzkteg
  public :: yzkrdf
  public :: dsordf
  public :: fdrirk
  public :: getorb
  public :: inmuat
  public :: muatco

contains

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


end module phagen_atomic_integrals
