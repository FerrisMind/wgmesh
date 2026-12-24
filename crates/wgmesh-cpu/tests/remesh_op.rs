use wgmesh_core::{MeshData, RemeshOptions, WgMeshError};
use wgmesh_cpu::bvh::MeshBvh;
use wgmesh_cpu::ops::remesh;
use wgmesh_cpu::remesh_dc::{RemeshDcOptions, narrow_band_grid_scale, remesh_narrow_band_dc};

fn cube() -> MeshData {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let faces = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    MeshData::new(positions, faces).expect("cube is valid")
}

fn assert_valid_output(data: &MeshData) {
    data.validate().expect("output mesh is valid");
    assert!(data.num_vertices() > 0, "output must have vertices");
    assert!(data.num_faces() > 0, "output must have faces");
    assert_eq!(data.num_faces() % 2, 0, "two triangles per quad");
    assert!(
        data.positions()
            .iter()
            .flatten()
            .all(|value| value.is_finite()),
        "output positions must be finite"
    );
    for face in data.faces() {
        for &index in face {
            assert!(
                (index as usize) < data.num_vertices(),
                "face index outside the vertex buffer"
            );
        }
    }
}

fn direct_remesh(data: &MeshData, options: &RemeshDcOptions) -> MeshData {
    let bvh = MeshBvh::build(data.as_flat_vertices(), data.as_flat_faces()).expect("build bvh");
    let output =
        remesh_narrow_band_dc(data.as_flat_vertices(), data.as_flat_faces(), &bvh, options)
            .expect("direct remesh");
    MeshData::from_flat(&output.vertices, &output.faces).expect("valid direct output")
}

#[test]
fn cube_adapter_matches_direct_remesh_dc() {
    let data = cube();
    for resolution in [16, 32] {
        let options = RemeshOptions::default()
            .with_resolution(resolution)
            .with_band(1.0);
        let adapted = remesh(&data, &options).expect("adapter remesh");
        assert_valid_output(&adapted);
        assert_eq!(
            adapted.as_flat_faces().len() % 6,
            0,
            "official quad splitter emits 6 indices"
        );

        let direct_options =
            RemeshDcOptions::from_aabb([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], resolution, 1.0, 0.0);
        let direct = direct_remesh(&data, &direct_options);
        assert_eq!(
            adapted, direct,
            "adapter must preserve exact remesh_dc output"
        );
    }
}

#[test]
fn aabb_includes_unreferenced_vertices() {
    let base = cube();
    let (mut positions, faces) = (base.positions().to_vec(), base.faces().to_vec());
    // Unreferenced outlier far outside the cube changes the derived grid AABB.
    positions.push([5.0, -2.0, 4.0]);
    let data = MeshData::new(positions, faces).expect("mesh with outlier is valid");

    let options = RemeshOptions::default().with_resolution(16).with_band(1.0);
    let adapted = remesh(&data, &options).expect("adapter remesh");
    assert_valid_output(&adapted);

    let all_vertex_aabb = [[0.0, -2.0, 0.0], [5.0, 1.0, 4.0]];
    let all_options = RemeshDcOptions::from_aabb(all_vertex_aabb, 16, 1.0, 0.0);
    assert_eq!(adapted, direct_remesh(&data, &all_options));

    let referenced_only =
        RemeshDcOptions::from_aabb([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], 16, 1.0, 0.0);
    assert_ne!(adapted, direct_remesh(&data, &referenced_only));
}

#[test]
fn aabb_grid_matches_dc_from_aabb_and_scale() {
    let aabb = [[-1.5, 2.0, -4.0], [3.5, 5.0, 4.0]];
    let extent = 8.0f32;
    for resolution in [32, 64] {
        let options = RemeshOptions::default()
            .with_resolution(resolution)
            .with_band(1.0);
        let grid = options.resolve_grid(aabb).expect("resolve grid");
        let direct = RemeshDcOptions::from_aabb(aabb, resolution, 1.0, 0.0);
        assert_eq!(grid.center(), direct.center);
        assert_eq!(grid.scale(), direct.scale);
        assert_eq!(
            grid.scale(),
            narrow_band_grid_scale(extent, resolution, 1.0)
        );
        assert_eq!(
            grid.scale(),
            ((resolution as f32 + 3.0) / resolution as f32) * extent
        );
    }
}

#[test]
fn explicit_grid_is_used_and_matches_aabb_when_equal() {
    let data = cube();
    let aabb = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    let base = RemeshOptions::default().with_resolution(16).with_band(1.0);
    let automatic = remesh(&data, &base).expect("automatic grid");

    let derived = RemeshDcOptions::from_aabb(aabb, 16, 1.0, 0.0);
    let explicit_same = remesh(&data, &base.with_grid(derived.center, derived.scale))
        .expect("explicit matching grid");
    assert_eq!(automatic, explicit_same);

    let explicit_larger =
        remesh(&data, &base.with_grid([0.5, 0.5, 0.5], 2.0)).expect("explicit larger grid");
    assert_valid_output(&explicit_larger);
    assert_ne!(automatic, explicit_larger);
    assert!(
        explicit_larger
            .positions()
            .iter()
            .flatten()
            .all(|&value| (-0.5 - 1e-4..=1.5 + 1e-4).contains(&value)),
        "output must lie inside the explicit grid cube"
    );
}

#[test]
fn invalid_options_return_invalid_input() {
    let data = cube();
    let base = RemeshOptions::default().with_resolution(16);
    let assert_invalid = |options: &RemeshOptions, label: &str| match remesh(&data, options) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("{label}: expected InvalidInput, got {other:?}"),
    };

    assert_invalid(&base.with_resolution(1), "resolution 1");
    assert_invalid(&base.with_resolution(4097), "resolution 4097");
    assert_invalid(&base.with_resolution(33), "odd halving");
    assert_invalid(&base.with_band(-1.0), "negative band");
    assert_invalid(&base.with_band(f32::NAN), "NaN band");
    assert_invalid(&base.with_band(f32::INFINITY), "infinite band");
    assert_invalid(&base.with_project_back(-0.5), "negative project_back");
    assert_invalid(&base.with_project_back(f32::NAN), "NaN project_back");
    assert_invalid(
        &base.with_project_back(f32::INFINITY),
        "infinite project_back",
    );
    assert_invalid(&base.with_grid([0.0; 3], 0.0), "zero grid scale");
    assert_invalid(
        &base.with_grid([f32::NAN, 0.0, 0.0], 1.0),
        "NaN grid center",
    );
    assert_invalid(&base.with_grid([0.0; 3], f32::NAN), "NaN grid scale");
    assert_invalid(
        &base.with_grid([f32::MAX, 0.0, 0.0], f32::MAX),
        "non-finite grid cube",
    );
}

#[test]
fn empty_and_degenerate_inputs_are_rejected() {
    let options = RemeshOptions::default().with_resolution(16).with_band(1.0);

    let empty = MeshData::default();
    assert!(matches!(
        remesh(&empty, &options),
        Err(WgMeshError::InvalidInput(_))
    ));

    let no_faces = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        vec![],
    )
    .expect("valid mesh");
    assert!(matches!(
        remesh(&no_faces, &options),
        Err(WgMeshError::InvalidInput(_))
    ));

    let flat = MeshData::new(vec![[1.0, 2.0, 3.0]; 3], vec![[0, 1, 2]]).expect("valid mesh");
    assert!(matches!(
        remesh(&flat, &options),
        Err(WgMeshError::InvalidInput(_))
    ));
}

#[test]
fn band_zero_returns_valid_empty_mesh() {
    let data = cube();
    let options = RemeshOptions::default().with_resolution(16).with_band(0.0);
    let output = remesh(&data, &options).expect("band zero remesh");
    assert_eq!(output, MeshData::default());
    assert!(output.is_empty());
    assert_eq!(0, output.num_vertices());
    assert_eq!(0, output.num_faces());
}

#[test]
fn remesh_is_deterministic() {
    let data = cube();
    let options = RemeshOptions::default()
        .with_resolution(16)
        .with_band(1.0)
        .with_project_back(0.25);
    let first = remesh(&data, &options).expect("first remesh");
    let second = remesh(&data, &options).expect("second remesh");
    assert_valid_output(&first);
    assert_eq!(first, second);
}

#[test]
fn project_back_produces_valid_output() {
    let data = cube();
    let options = RemeshOptions::default()
        .with_resolution(16)
        .with_band(1.0)
        .with_project_back(0.5);
    let projected = remesh(&data, &options).expect("projected remesh");
    assert_valid_output(&projected);

    let direct_options =
        RemeshDcOptions::from_aabb([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], 16, 1.0, 0.5);
    assert_eq!(projected, direct_remesh(&data, &direct_options));

    let unprojected = remesh(&data, &options.with_project_back(0.0)).expect("unprojected remesh");
    assert_ne!(projected, unprojected);
}
