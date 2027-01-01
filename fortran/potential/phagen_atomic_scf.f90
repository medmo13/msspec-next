module phagen_atomic_scf
  ! Dirac-Fock SCF loop, orthogonalization, Lagrange multipliers, and total energy.
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG, MSSPEC_ERR_NUMERIC
  use phagen_atomic_types, only: ATOM_MP, ATOM_MS, ATOM_NDOR, ATOM_IDEPS, C_LIGHT, &
                                 atomic_solver_t, init_log_fac, akeato, bkeato, aprdev, &
                                 cofcon, cwig3j, fdmocc
  use phagen_atomic_integrals, only: bkmrdf, yzkrdf, dsordf, fdrirk, getorb, inmuat, muatco
  use phagen_atomic_dirac, only: nucdev
  use phagen_atomic_soldir, only: soldir, wfirdf
  implicit none
  private

  public :: ortdat
  public :: lagdat
  public :: potrdf
  public :: potslw
  public :: etotal
  public :: run_scfdat

contains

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


end module phagen_atomic_scf
