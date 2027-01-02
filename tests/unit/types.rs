use std::f64::consts::FRAC_PI_2;

use planetes_ext::types::Vec3;

#[test]
fn normalize_and_lerp() {
    let mut v = Vec3::new(2.0, -3.0, 6.0);
    assert!(v.normalize());
    assert!((v.norm() - 1.0).abs() < 1e-15);
    assert!((v.x - 2.0 / 7.0).abs() < 1e-15);

    let mut tiny = Vec3::new(1e-60, 0.0, 0.0);
    assert!(!tiny.normalize());
    assert_eq!(tiny.x, 1e-60);

    let mid = Vec3::new(1.0, 2.0, 3.0).lerp(Vec3::new(5.0, -2.0, 7.0), 0.25);
    assert!((mid.x - 2.0).abs() < 1e-15);
    assert!((mid.y - 1.0).abs() < 1e-15);
    assert!((mid.z - 4.0).abs() < 1e-15);
}

#[test]
fn axis_rotations_and_local_frame_transform() {
    let (c, s) = (FRAC_PI_2.cos(), FRAC_PI_2.sin());

    let rx = Vec3::new(0.0, 1.0, 0.0).rotated_x(c, s);
    assert!((rx.z - 1.0).abs() < 1e-15);

    let ry = Vec3::new(0.0, 0.0, 1.0).rotated_y(c, s);
    assert!((ry.x - 1.0).abs() < 1e-15);

    let rz = Vec3::new(1.0, 0.0, 0.0).rotated_z(c, s);
    assert!((rz.y - 1.0).abs() < 1e-15);

    // Rotating +z onto an arbitrary unit axis returns that axis, and rotating an
    // arbitrary vector preserves its dot product with +z.
    let axis = Vec3::new(0.3, -0.5, 0.8).normalized().unwrap();
    let aligned = Vec3::new(0.0, 0.0, 1.0).rotated_uz(axis);
    assert!((aligned.x - axis.x).abs() < 1e-14);
    assert!((aligned.y - axis.y).abs() < 1e-14);
    assert!((aligned.z - axis.z).abs() < 1e-14);

    let local = Vec3::new(0.2, 0.6, -0.7).normalized().unwrap();
    let global = local.rotated_uz(axis);
    assert!((global.norm() - 1.0).abs() < 1e-14);
    assert!((global.dot(&axis) - local.z).abs() < 1e-14);

    // Pole fallback (sin_theta == 0) stays unit length and maps +z to ±z.
    let south = Vec3::new(0.0, 0.0, -1.0);
    let mapped = Vec3::new(0.0, 0.0, 1.0).rotated_uz(south);
    assert!((mapped.z + 1.0).abs() < 1e-15);
}
