module phagen_atomic_soldir
  ! Bound-state Dirac orbital solver (soldir) and initial wavefunction builder (wfirdf).
  use spec_kinds, only: wp, i32
  use phagen_atomic_types, only: ATOM_MP, ATOM_MS, ATOM_NDOR, C_LIGHT, atomic_solver_t, dentfa
  use phagen_atomic_dirac, only: nucdev, intdir, norm_dir
  implicit none
  private

  public :: soldir
  public :: wfirdf

contains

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


end module phagen_atomic_soldir
