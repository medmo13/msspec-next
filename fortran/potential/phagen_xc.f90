module phagen_xc
  ! Pure Fortran 2008+ port of phagen exchange-correlation (vxc, rhl, imhl,
  ! cubic, ffq, f1, f2, f3, gauss) and scalar-relativistic potential (vrel).
  ! Zero COMMON, zero EQUIVALENCE, zero STOP, zero file I/O, 100% re-entrant.
  use spec_kinds, only: wp, i32
  use spec_error, only: MSSPEC_OK, MSSPEC_ERR_NUMERIC
  use phagen_atomic, only: phagen_nearest
  use phagen_muffin_tin, only: muffin_tin_t, HS_RD
  implicit none
  private

  real(wp), parameter :: PI = 3.14159265358979323846264338_wp
  real(wp), parameter :: OT = 1.0_wp / 3.0_wp
  real(wp), parameter :: ETA2 = 1.0e-6_wp
  real(wp), parameter :: FSCS4 = 1.331283e-5_wp

  type :: hedin_ctx_t
    real(wp) :: wp2 = 0.0_wp
    real(wp) :: xk = 0.0_wp
    real(wp) :: e = 0.0_wp
  end type hedin_ctx_t

  public :: compute_vxc_and_vrel

contains

  pure function f1_hl(ctx, x) result(res)
    type(hedin_ctx_t), intent(in) :: ctx
    real(wp), intent(in) :: x
    real(wp) :: res, yi, yi2, wq, t1, t2, r
    yi = 1.0_wp / x
    yi2 = yi * yi
    wq = sqrt(ctx%wp2 + OT * yi2 + (0.5_wp * yi2)**2)
    t1 = 0.5_wp * (ctx%xk + yi)**2 - ctx%e + wq
    t2 = 0.5_wp * (ctx%xk - yi)**2 - ctx%e + wq
    r = (t1 * t1 + ETA2) / (t2 * t2 + ETA2)
    res = 0.5_wp * log(r) * yi / wq
  end function f1_hl

  pure function f2_hl(ctx, x) result(res)
    type(hedin_ctx_t), intent(in) :: ctx
    real(wp), intent(in) :: x
    real(wp) :: res, x2, wq, t1, t2, t3, t4, r
    x2 = x * x
    wq = sqrt(ctx%wp2 + OT * x2 + (0.5_wp * x2)**2)
    t1 = 0.5_wp - ctx%e - wq
    t2 = 0.5_wp * (ctx%xk - x)**2 - ctx%e - wq
    t3 = t2 + 2.0_wp * wq
    t4 = 0.5_wp - ctx%e + wq
    r = (t1 * t1 + ETA2) * (t3 * t3 + ETA2) / ((t2 * t2 + ETA2) * (t4 * t4 + ETA2))
    res = 0.5_wp * log(r) / (wq * x)
  end function f2_hl

  pure function f3_hl(ctx, x) result(res)
    type(hedin_ctx_t), intent(in) :: ctx
    real(wp), intent(in) :: x
    real(wp) :: res, x2, wq, t1, t2, r
    x2 = x * x
    wq = sqrt(ctx%wp2 + OT * x2 + (0.5_wp * x2)**2)
    t1 = 0.5_wp * (ctx%xk + x)**2 - ctx%e + wq
    t2 = 0.5_wp * (ctx%xk - x)**2 - ctx%e + wq
    r = (t1 * t1 + ETA2) / (t2 * t2 + ETA2)
    res = 0.5_wp * log(r) / (wq * x)
  end function f3_hl

  pure function eval_fi(ctx, which, x) result(res)
    type(hedin_ctx_t), intent(in) :: ctx
    integer(i32), intent(in) :: which
    real(wp), intent(in) :: x
    real(wp) :: res
    select case (which)
    case (1_i32)
      res = f1_hl(ctx, x)
    case (2_i32)
      res = f2_hl(ctx, x)
    case default
      res = f3_hl(ctx, x)
    end select
  end function eval_fi

  pure function gauss_adaptive(ctx, which, a, b, eps) result(res)
    type(hedin_ctx_t), intent(in) :: ctx
    integer(i32), intent(in) :: which
    real(wp), intent(in) :: a, b, eps
    real(wp) :: res

    real(wp), parameter :: w(12) = [ &
      0.10122853629037626_wp, 0.22238103445337447_wp, &
      0.31370664587788729_wp, 0.36268378337836198_wp, &
      0.02715245941175409_wp, 0.06225352393864789_wp, &
      0.09515851168249278_wp, 0.12462897125553387_wp, &
      0.14959598881657673_wp, 0.16915651939500254_wp, &
      0.18260341504492359_wp, 0.18945061045506850_wp &
    ]
    real(wp), parameter :: x(12) = [ &
      0.96028985649753623_wp, 0.79666647741362674_wp, &
      0.52553240991632899_wp, 0.18343464249564980_wp, &
      0.98940093499164993_wp, 0.94457502307323258_wp, &
      0.86563120238783174_wp, 0.75540440835500303_wp, &
      0.61787624440264375_wp, 0.45801677765722739_wp, &
      0.28160355077925891_wp, 0.09501250983763744_wp &
    ]

    real(wp) :: const_lim, aa, bb, c1, c2, s8, s16, u
    integer(i32) :: i

    res = 0.0_wp
    if (abs(b - a) <= 0.0_wp) return
    const_lim = 0.005_wp / (b - a)
    bb = a
    do
      aa = bb
      bb = b
      do
        c1 = 0.5_wp * (bb + aa)
        c2 = 0.5_wp * (bb - aa)
        s8 = 0.0_wp
        do i = 1_i32, 4_i32
          u = c2 * x(i)
          s8 = s8 + w(i) * (eval_fi(ctx, which, c1 + u) + eval_fi(ctx, which, c1 - u))
        end do
        s8 = c2 * s8
        s16 = 0.0_wp
        do i = 5_i32, 12_i32
          u = c2 * x(i)
          s16 = s16 + w(i) * (eval_fi(ctx, which, c1 + u) + eval_fi(ctx, which, c1 - u))
        end do
        s16 = c2 * s16
        if (abs(s16 - s8) <= eps * (1.0_wp + abs(s16))) exit
        bb = c1
        if (abs((1.0_wp + abs(const_lim * c2)) - 1.0_wp) <= 0.0_wp) then
          res = 0.0_wp
          return
        end if
      end do
      res = res + s16
      if (abs(bb - b) <= 0.0_wp) exit
    end do
  end function gauss_adaptive

  pure subroutine cinterp_quad(x1, y1, x2, y2, x3, y3, x4, y4, dy4, d2y4)
    real(wp), intent(in) :: x1, x2, x3, x4
    complex(wp), intent(in) :: y1, y2, y3
    complex(wp), intent(out) :: y4, dy4, d2y4
    complex(wp) :: top, a, b, c
    real(wp) :: bot

    top = (y2 - y1) * (x3 * x3 - x2 * x2) - (y3 - y2) * (x2 * x2 - x1 * x1)
    bot = (x2 - x1) * (x3 * x3 - x2 * x2) - (x3 - x2) * (x2 * x2 - x1 * x1)
    b = top / bot
    a = ((y2 - y1) - b * (x2 - x1)) / (x2 * x2 - x1 * x1)
    c = y3 - a * x3 * x3 - b * x3
    y4 = a * x4 * x4 + b * x4 + c
    dy4 = 2.0_wp * a * x4 + b
    d2y4 = 2.0_wp * a
  end subroutine cinterp_quad

  pure function eval_hl_point(rsp, vcoul_val, eken, gamma, nedhlp, imvhl) result(v_out)
    real(wp), intent(in) :: rsp, vcoul_val, eken, gamma
    integer(i32), intent(in) :: nedhlp, imvhl
    complex(wp) :: v_out

    real(wp), parameter :: a_hl = (4.0_wp / (9.0_wp * PI))**OT
    real(wp), parameter :: eps_g = 1.0e-3_wp
    real(wp), parameter :: ts2 = 27.0_wp * 27.0_wp, t2 = 32.0_wp
    real(wp), parameter :: sqr3 = sqrt(3.0_wp)
    type(hedin_ctx_t) :: ctx
    real(wp) :: ef, xk, wp2, wp_val, xk2, xkp, xkm, xkpi
    real(wp) :: flg, edxc, vedx, vsex, vch, vre, vim
    real(wp) :: c1, phi, phit, q, del, srdel, v2, xkl, xm2, xk1, xk12, an, ad

    ef = 1.0_wp / (a_hl * rsp)**2
    if (eken < 0.0_wp) then
      xk = 1.0_wp
    else
      xk = sqrt(1.0_wp + eken / ef)
    end if
    wp2 = 4.0_wp * a_hl * rsp / (3.0_wp * PI)
    wp_val = sqrt(wp2)
    xk2 = xk * xk
    xkp = xk + 1.0_wp
    xkm = xk - 1.0_wp
    xkpi = 1.0_wp / xkp

    ctx%wp2 = wp2
    ctx%xk = xk
    ctx%e = 0.5_wp * xk2

    flg = log((xkp + ETA2) / (xkm + ETA2))
    edxc = (1.0_wp - xk2) / xk * 0.5_wp * flg
    vedx = 1.5_wp * wp2 * (1.0_wp + edxc)
    vsex = 0.0_wp
    vch = 0.0_wp
    if (nedhlp == 0_i32) then
      vsex = 0.75_wp * wp2 * wp2 / xk * gauss_adaptive(ctx, 2_i32, xkm, xkp, eps_g)
      vch = 0.75_wp * wp2 * wp2 / xk * (gauss_adaptive(ctx, 3_i32, 0.0_wp, xkp, eps_g) + &
                                        gauss_adaptive(ctx, 1_i32, 0.0_wp, xkpi, eps_g))
    end if
    vre = vcoul_val - ef * (vedx + vsex + vch)
    vim = gamma

    if (imvhl /= 0_i32) then
      if (wp2 < t2 / ts2) then
        c1 = ts2 * wp2 / 16.0_wp
        phi = acos(1.0_wp - c1)
        phit = phi * OT
        xkl = 1.0_wp + (2.0_wp / 9.0_wp) * (-1.0_wp + cos(phit) + sqr3 * sin(phit))
      else
        q = (16.0_wp - ts2 * wp2) / 54.0_wp
        del = (ts2 * wp2 - t2) * wp2 / 4.0_wp
        srdel = sqrt(del)
        v2 = -q - srdel
        xkl = 7.0_wp / 9.0_wp + OT * ((-q + srdel)**OT + sign(1.0_wp, v2) * abs(v2)**OT)
      end if

      if (xk > xkl) then
        xm2 = -2.0_wp * OT + sqrt(max(0.0_wp, 4.0_wp / 9.0_wp - 4.0_wp * wp2 + (xk2 - 1.0_wp)**2))
        c1 = 27.0_wp * xk2 * wp2 / (2.0_wp * (xk2 - OT)**3)
        phi = acos(max(-1.0_wp, min(1.0_wp, 1.0_wp - c1)))
        phit = OT * phi
        xk1 = (1.0_wp - cos(phit) + sqr3 * sin(phit)) * (xk2 - OT) / (3.0_wp * xk)
        xk12 = xk1 * xk1
        ! Match phagen_core.f formula with wp (not wp2) in numerator term 1-3*wp:
        an = xm2 * (xk12 * (1.0_wp - 3.0_wp * wp_val) + 6.0_wp * wp_val * (wp_val + xk * xk1))
        ad = xk12 * (xm2 + 3.0_wp * wp_val * (xk2 - 1.0_wp + 2.0_wp * wp_val))
        if (abs(ad) > tiny(1.0_wp) .and. an / ad > 0.0_wp) then
          vim = ef * (3.0_wp * PI / 8.0_wp * wp_val**3 / xk * log(an / ad)) + gamma
        end if
      end if
    end if
    v_out = cmplx(vre, vim, kind=wp)
  end function eval_hl_point

  subroutine compute_vxc_and_vrel(mt, e_ry, gamma_ry, irho, nedhlp, imvhl, &
                                  vcon_out, vx_ll, vxr_ll, bx_ll, ierr)
    ! Applies exchange-correlation self-energy (vxc) on HS mesh and interpolates
    ! onto the linear-log mesh with scalar-relativistic corrections (vrel).
    type(muffin_tin_t), intent(in) :: mt
    real(wp), intent(in) :: e_ry, gamma_ry
    integer(i32), intent(in) :: irho, nedhlp, imvhl
    complex(wp), intent(out) :: vcon_out
    complex(wp), intent(out) :: vx_ll(mt%rdx_max, mt%n_types)
    complex(wp), intent(out) :: vxr_ll(mt%rdx_max, mt%n_types)
    complex(wp), intent(out) :: bx_ll(mt%rdx_max, mt%n_types)
    integer(i32), intent(out) :: ierr

    integer(i32) :: n, k, i1, i2, i3, kmax_n, kmx_n
    real(wp) :: eken, rsp, rsint, rtmp(0:HS_RD)
    complex(wp) :: v_hs(HS_RD, mt%n_types), ztmp(0:HS_RD), zx, dzx, d2zx, dvx

    vx_ll = (0.0_wp, 0.0_wp)
    vxr_ll = (0.0_wp, 0.0_wp)
    bx_ll = (0.0_wp, 0.0_wp)

    if (irho == 0_i32) then
      vcon_out = cmplx(mt%vcons_real, gamma_ry, kind=wp)
      do n = 1_i32, mt%n_types
        do k = 1_i32, mt%kmax(n)
          v_hs(k, n) = cmplx(mt%v_coul(k, n), gamma_ry, kind=wp)
        end do
      end do
    else
      eken = e_ry - mt%eftr
      if (mt%rhoint <= 0.0_wp) then
        ierr = MSSPEC_ERR_NUMERIC
        return
      end if
      rsint = (3.0_wp / (4.0_wp * PI * mt%rhoint))**OT
      vcon_out = eval_hl_point(rsint, mt%vcoulint, eken, gamma_ry, nedhlp, imvhl)
      do n = 1_i32, mt%n_types
        do k = 1_i32, mt%kmax(n)
          if (mt%rho_tot(k, n) <= 0.0_wp .or. mt%r_hs(k, n) <= 0.0_wp) then
            v_hs(k, n) = cmplx(mt%v_coul(k, n), gamma_ry, kind=wp)
          else
            rsp = ((3.0_wp * mt%r_hs(k, n)**2) / mt%rho_tot(k, n))**OT
            v_hs(k, n) = eval_hl_point(rsp, mt%v_coul(k, n), eken, gamma_ry, nedhlp, imvhl)
          end if
        end do
      end do
    end if

    ! Interpolate onto linear-log mesh and apply scalar-relativistic correction (vrel)
    rtmp(0) = 0.0_wp
    do n = 1_i32, mt%n_types
      kmax_n = mt%kmax(n)
      kmx_n = mt%kmx(n)
      ztmp(0) = cmplx(2.0_wp * real(mt%nz_type(n), wp), 0.0_wp, kind=wp)
      do k = 1_i32, kmax_n
        rtmp(k) = mt%r_hs(k, n)
        ztmp(k) = -v_hs(k, n) * rtmp(k)
      end do
      do k = 1_i32, kmx_n
        call phagen_nearest(rtmp(0:kmax_n), kmax_n + 1_i32, mt%rx_ll(k, n), i1, i2, i3, 1_i32)
        i1 = i1 - 1_i32; i2 = i2 - 1_i32; i3 = i3 - 1_i32
        call cinterp_quad(rtmp(i1), ztmp(i1), rtmp(i2), ztmp(i2), rtmp(i3), ztmp(i3), &
                          mt%rx_ll(k, n), zx, dzx, d2zx)
        vx_ll(k, n) = -zx / mt%rx_ll(k, n)
        bx_ll(k, n) = FSCS4 / (1.0_wp + FSCS4 * (e_ry - vx_ll(k, n)))
        dvx = -(dzx / mt%rx_ll(k, n) - zx / (mt%rx_ll(k, n)**2))
        vxr_ll(k, n) = vx_ll(k, n) - FSCS4 * (e_ry - vx_ll(k, n))**2 + &
                       0.5_wp * bx_ll(k, n) * (-d2zx / mt%rx_ll(k, n) + &
                       1.5_wp * bx_ll(k, n) * dvx * dvx)
      end do
    end do
    ierr = MSSPEC_OK
  end subroutine compute_vxc_and_vrel

end module phagen_xc
