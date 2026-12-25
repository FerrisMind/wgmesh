#![cfg(feature = "uvunwrap")]
#![forbid(unsafe_code)]

use wgmesh::{Density, Packing, UvunwrapOptions, uv_unwrap_uvunwrap};

#[test]
fn uvunwrap_feature_reexports_and_triangle() {
    let _ = std::mem::size_of::<Density>();
    let _ = Packing::Fast;
    let _defaults = Density::default();
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = [[0, 1, 2]];
    let options: UvunwrapOptions = UvunwrapOptions::default();
    let data =
        uv_unwrap_uvunwrap(&vertices, &faces, options).expect("uvunwrap feature triangle unwrap");
    assert_eq!(data.faces().len(), 1);
    assert_eq!(data.vertices().len(), data.uvs().len());
    assert!(data.vmapping().is_some());
    for vertex in data.vertices() {
        assert!(vertex.iter().all(|value| value.is_finite()));
    }
    for uv in data.uvs() {
        assert!(uv.iter().all(|value| value.is_finite()));
    }
}
