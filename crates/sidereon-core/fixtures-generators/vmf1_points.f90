program vmf1_points
    use iso_fortran_env, only: real64, int64
    implicit none
    real(real64), parameter :: pi = acos(-1.0_real64), vmf_pi = 3.14159265359_real64
    real(real64) :: latitude, ah, aw, mjd, elevation, zd, dry, wet
    integer :: station, season, degrees

    print '(a)', '# latitude_rad ah aw mjd elevation_rad hydrostatic wet (binary64 hex)'
    do station = 1, 2
        if (station == 1) then
            ! ZIM2, VMF1_OP coefficients at MJD 61173.
            latitude = 46.8771_real64 * (pi / 180)
            ah = 0.00121738_real64
            aw = 0.00058796_real64
        else
            ! Hobart latitude with fixed site-wise coefficients.
            latitude = -42.8056_real64 * (pi / 180)
            ah = 0.001193_real64
            aw = 0.000559_real64
        end if
        do season = 1, 3
            select case (season)
            case (1)
                if (station == 2) cycle
                mjd = 61173.0_real64
            case (2)
                mjd = 61068.25_real64  ! 2026-01-28
            case (3)
                mjd = 61249.75_real64  ! 2026-07-28
            end select
            do degrees = 5, 90, 5
                if (season /= 1 .and. degrees /= 5 .and. degrees /= 35 .and. degrees /= 80) cycle
                elevation = pi/2 - (90 - degrees) * vmf_pi / 180
                zd = pi/2 - elevation
                call vmf1(ah, aw, mjd, latitude, zd, dry, wet)
                print '(6(z16.16,1x),z16.16)', transfer([latitude, ah, aw, mjd, elevation, dry, wet], [0_int64])
            end do
        end do
    end do
end program
