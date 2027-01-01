module phagen_atomic_dirac
  ! Nuclear finite-size potential and Adams-Moulton Dirac radial integrator.
  use spec_kinds, only: wp, i32
  use phagen_atomic_types, only: ATOM_MP, ATOM_NDOR, atomic_solver_t
  implicit none
  private

  public :: nucdev
  public :: intdir
  public :: norm_dir

contains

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


end module phagen_atomic_dirac
