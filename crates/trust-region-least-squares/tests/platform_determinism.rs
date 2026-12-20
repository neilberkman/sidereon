//! Regression checks for portable arithmetic across all fallback and
//! alternative solver paths in `trust-region-least-squares`.

use trust_region_least_squares::loss::{rho_for_loss, rho_for_loss_with, Loss, LossFunction};
use trust_region_least_squares::trf::{compute_jac_scale, HostNumerics, NalgebraThinSvd};
use trust_region_least_squares::NetlibNumerics;

#[test]
fn fallback_loss_evaluation_matches_netlib_libm_bit_for_bit() {
    // Sweep values spanning subnormals, around 1, and large magnitudes so any
    // 1-ULP difference between the host C math library (`pow`, `log1p`, `atan`)
    // and portable `libm` is exposed immediately.
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    let mut next_u64 = || {
        state = state
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(0x1405_7b7e_f767_814f);
        state
    };
    let mut z = Vec::with_capacity(2048);
    for _ in 0..2048 {
        let bits = next_u64();
        let exp = (bits % 40) as i32 - 15;
        let mantissa = 1.0 + ((bits >> 12) as f64) * f64::from_bits(0x3cb0_0000_0000_0000);
        z.push(libm::scalbn(mantissa, exp));
    }

    for loss in [Loss::Huber, Loss::SoftL1, Loss::Cauchy, Loss::Arctan] {
        let fallback = rho_for_loss(loss, &z, false);
        let portable = rho_for_loss_with(loss, &z, false, &NetlibNumerics).expect("netlib rho");
        for i in 0..z.len() {
            assert_eq!(
                fallback.rho0[i].to_bits(),
                portable.rho0[i].to_bits(),
                "{loss:?} rho0 diverged at i={i}, z={:e} ({:#018x})",
                z[i],
                z[i].to_bits()
            );
            assert_eq!(
                fallback.rho1[i].to_bits(),
                portable.rho1[i].to_bits(),
                "{loss:?} rho1 diverged at i={i}, z={:e} ({:#018x})",
                z[i],
                z[i].to_bits()
            );
            assert_eq!(
                fallback.rho2[i].to_bits(),
                portable.rho2[i].to_bits(),
                "{loss:?} rho2 diverged at i={i}, z={:e} ({:#018x})",
                z[i],
                z[i].to_bits()
            );
        }

        let lf = LossFunction::new(loss, 1.375);
        let eval_fallback = lf.evaluate(&z);
        let eval_portable = lf.evaluate_with(&z, &NetlibNumerics).expect("netlib eval");
        for i in 0..z.len() {
            assert_eq!(
                eval_fallback.rho0[i].to_bits(),
                eval_portable.rho0[i].to_bits(),
                "{loss:?} evaluate rho0 diverged at i={i}"
            );
            assert_eq!(
                eval_fallback.rho1[i].to_bits(),
                eval_portable.rho1[i].to_bits(),
                "{loss:?} evaluate rho1 diverged at i={i}"
            );
            assert_eq!(
                eval_fallback.rho2[i].to_bits(),
                eval_portable.rho2[i].to_bits(),
                "{loss:?} evaluate rho2 diverged at i={i}"
            );
        }
    }
}

#[test]
fn nalgebra_thin_svd_matches_fixed_order_portable_svd_bits() {
    // 8x8 exceeds nalgebra's SMALL_DIM=5 threshold where `DMatrix<f64>` enters
    // `matrixmultiply::dgemm` with CPU-specific microkernels instead of fixed
    // ascending-k accumulation, and triggers `hypot`/`atan2` in bidiagonal SVD.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut a = Vec::with_capacity(64);
    for _ in 0..64 {
        state = state
            .wrapping_mul(0xd134_2543_de82_ef95)
            .wrapping_add(0xa409_3822_299f_31d0);
        let u = (state >> 11) as f64 * f64::from_bits(0x3ca0_0000_0000_0000);
        a.push(u * 2.0 - 1.0);
    }

    let (u, s, vt) = NalgebraThinSvd.svd(&a, 8, 8).expect("thin svd");
    assert_eq!(u.len(), 64);
    assert_eq!(s.len(), 8);
    assert_eq!(vt.len(), 64);

    let expected_s: [u64; 8] = [
        0x4008_e220_1232_bfb2,
        0x4001_c403_cb58_9f19,
        0x3fff_14fc_6cbe_5884,
        0x3ff9_be1e_32c4_2a7a,
        0x3ff5_c48b_2938_1441,
        0x3fe7_3edb_db2b_c67b,
        0x3fde_9089_dd4d_107e,
        0x3fcb_0b00_7706_2104,
    ];
    let got_s: Vec<u64> = s.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_s, expected_s);

    let expected_u_head: [u64; 4] = [
        0x3fcc_2fcf_db0d_f445,
        0xbfca_89d7_a2fa_23c7,
        0x3fe5_3c71_8a06_1e70,
        0x3fe2_f36d_d8d9_42b0,
    ];
    let got_u_head: Vec<u64> = u[..4].iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_u_head, expected_u_head);

    let expected_vt_head: [u64; 4] = [
        0x3fd5_68d9_6ddd_c1bd,
        0xbfd6_b0a4_2aac_0c8d,
        0xbfcb_67c9_a347_75fb,
        0xbfd6_d6f3_e3b4_adab,
    ];
    let got_vt_head: Vec<u64> = vt[..4].iter().map(|v| v.to_bits()).collect();
    assert_eq!(got_vt_head, expected_vt_head);
}

#[test]
fn compute_jac_scale_signed_zero_is_target_independent() {
    let (scale, scale_inv) = compute_jac_scale(&[0.0], 1, 1, Some(&[-0.0])).expect("jac scale");
    assert_eq!(scale_inv[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(scale[0].to_bits(), f64::INFINITY.to_bits());
}
