module spec_spin_angular
  ! Relativistic spin-angular algebra: (kappa, mu) indexing and exact closed-form
  ! Clebsch-Gordan transformation C(kappa, mu | l, m, sigma) between the scalar
  ! spin-product basis (l, m, sigma) and the Dirac spherical spinor basis (kappa, mu).
  !
  ! Ordering per orbital shell l = 0..lmax:
  !   l = 0 : kappa = -1 (j = 1/2, 2 states)
  !   l >= 1: kappa = +l (j = l - 1/2, 2l states), then kappa = -(l+1) (j = l + 1/2, 2l+2 states)
  ! Total Dirac channels for l = 0..lmax: 2 * (lmax + 1)**2.
  !
  ! Column ordering of the spin-product basis (size 2 * nlm, nlm = (lmax + 1)**2):
  !   1..nlm          : (l, m, sigma = +1/2) with ind = l*(l+1) + m + 1
  !   nlm+1..2*nlm    : (l, m, sigma = -1/2) with ind = nlm + l*(l+1) + m + 1
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_INVALID_ARG
  implicit none
  private

  public :: n_dirac_kappa
  public :: n_dirac_channels
  public :: kappa_to_l
  public :: kappa_to_two_j
  public :: kappa_to_index
  public :: index_to_kappa
  public :: dirac_channel_index
  public :: cg_spin_angular
  public :: build_cg_matrix

contains

  pure function n_dirac_kappa(lmax) result(nk)
    integer(i32), intent(in) :: lmax
    integer(i32) :: nk
    nk = 2_i32 * lmax + 1_i32
  end function n_dirac_kappa

  pure function n_dirac_channels(lmax) result(nch)
    integer(i32), intent(in) :: lmax
    integer(i32) :: nch
    nch = 2_i32 * (lmax + 1_i32) * (lmax + 1_i32)
  end function n_dirac_channels

  pure function kappa_to_l(kappa) result(l)
    integer(i32), intent(in) :: kappa
    integer(i32) :: l
    if (kappa > 0_i32) then
      l = kappa
    else if (kappa < 0_i32) then
      l = -kappa - 1_i32
    else
      l = -1_i32
    end if
  end function kappa_to_l

  pure function kappa_to_two_j(kappa) result(two_j)
    integer(i32), intent(in) :: kappa
    integer(i32) :: two_j
    two_j = 2_i32 * abs(kappa) - 1_i32
  end function kappa_to_two_j

  pure function kappa_to_index(kappa) result(idx)
    ! 1-based index into the kappa list:
    !   1: -1 (s1/2)
    !   2: +1 (p1/2), 3: -2 (p3/2)
    !   4: +2 (d3/2), 5: -3 (d5/2), ...
    integer(i32), intent(in) :: kappa
    integer(i32) :: idx, l
    if (kappa == 0_i32) then
      idx = 0_i32
      return
    end if
    l = kappa_to_l(kappa)
    if (l == 0_i32) then
      idx = 1_i32
    else if (kappa > 0_i32) then
      idx = 2_i32 * l
    else
      idx = 2_i32 * l + 1_i32
    end if
  end function kappa_to_index

  pure function index_to_kappa(idx) result(kappa)
    integer(i32), intent(in) :: idx
    integer(i32) :: kappa
    if (idx <= 0_i32) then
      kappa = 0_i32
    else if (idx == 1_i32) then
      kappa = -1_i32
    else if (mod(idx, 2_i32) == 0_i32) then
      kappa = idx / 2_i32
    else
      kappa = -(idx + 1_i32) / 2_i32
    end if
  end function index_to_kappa

  pure function dirac_channel_index(kappa, two_mu) result(ch)
    ! 1-based channel index in the packed Dirac basis (1..2*(lmax+1)^2).
    ! Shell l occupies [2*l^2 + 1 .. 2*(l+1)^2].
    integer(i32), intent(in) :: kappa, two_mu
    integer(i32) :: ch, l, two_j, offset_l, offset_k
    l = kappa_to_l(kappa)
    two_j = kappa_to_two_j(kappa)
    offset_l = 2_i32 * l * l
    if (l == 0_i32 .or. kappa > 0_i32) then
      offset_k = 0_i32
    else
      offset_k = 2_i32 * l
    end if
    ch = offset_l + offset_k + (two_mu + two_j) / 2_i32 + 1_i32
  end function dirac_channel_index

  pure function cg_spin_angular(kappa, two_mu, two_ms) result(c_val)
    ! Exact Clebsch-Gordan coefficient <l, m, 1/2, ms | j, mu> with m = mu - ms.
    ! two_mu = 2 * mu (odd integer in [-2j, +2j]), two_ms = +1 or -1.
    integer(i32), intent(in) :: kappa, two_mu, two_ms
    real(wp) :: c_val
    integer(i32) :: l, two_j, m
    real(wp) :: denom, num

    c_val = 0.0_wp
    if (kappa == 0_i32 .or. (two_ms /= 1_i32 .and. two_ms /= -1_i32)) return
    l = kappa_to_l(kappa)
    two_j = kappa_to_two_j(kappa)
    if (abs(two_mu) > two_j .or. mod(abs(two_mu), 2_i32) /= 1_i32) return
    m = (two_mu - two_ms) / 2_i32
    if (abs(m) > l) return

    denom = real(2_i32 * l + 1_i32, wp)
    if (kappa < 0_i32) then
      ! j = l + 1/2
      if (two_ms == 1_i32) then
        num = real(l + (two_mu + 1_i32) / 2_i32, wp)
      else
        num = real(l + 1_i32 - (two_mu + 1_i32) / 2_i32, wp)
      end if
      c_val = sqrt(num / denom)
    else
      ! j = l - 1/2
      if (two_ms == 1_i32) then
        num = real(l + 1_i32 - (two_mu + 1_i32) / 2_i32, wp)
        c_val = -sqrt(num / denom)
      else
        num = real(l + (two_mu + 1_i32) / 2_i32, wp)
        c_val = sqrt(num / denom)
      end if
    end if
  end function cg_spin_angular

  subroutine build_cg_matrix(lmax, cmat, ierr)
    ! Builds the real orthogonal Clebsch-Gordan matrix C of shape (2*nlm, 2*nlm)
    ! such that |kappa, mu> = sum_{l,m,sigma} C(ch, col) |l, m, sigma>.
    integer(i32), intent(in) :: lmax
    real(wp), intent(out) :: cmat(:, :)
    integer(i32), intent(out) :: ierr

    integer(i32) :: nlm, nch, nk, ik, kappa, l, two_j, two_mu, ch, two_ms, m, col

    ierr = MSSPEC_OK
    if (lmax < 0_i32) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if
    nlm = (lmax + 1_i32) * (lmax + 1_i32)
    nch = 2_i32 * nlm
    if (size(cmat, 1) /= nch .or. size(cmat, 2) /= nch) then
      ierr = MSSPEC_ERR_INVALID_ARG
      return
    end if

    cmat = 0.0_wp
    nk = n_dirac_kappa(lmax)
    do ik = 1_i32, nk
      kappa = index_to_kappa(ik)
      l = kappa_to_l(kappa)
      two_j = kappa_to_two_j(kappa)
      do two_mu = -two_j, two_j, 2_i32
        ch = dirac_channel_index(kappa, two_mu)
        do two_ms = 1_i32, -1_i32, -2_i32
          m = (two_mu - two_ms) / 2_i32
          if (abs(m) > l) cycle
          col = l * (l + 1_i32) + m + 1_i32
          if (two_ms == -1_i32) col = col + nlm
          cmat(ch, col) = cg_spin_angular(kappa, two_mu, two_ms)
        end do
      end do
    end do
  end subroutine build_cg_matrix

end module spec_spin_angular
