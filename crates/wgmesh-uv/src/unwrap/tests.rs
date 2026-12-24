use std::collections::BTreeSet;

use wgmesh_core::{
    ChartData, ChartOptions, ComputeChartsOptions, MeshData, PackOptions, UvUnwrapOptions,
    WgMeshError,
};
use wgmesh_cpu::charts::compute_charts;

use super::*;
use crate::xatlas_safe::{AtlasMeshOutput, AtlasOutput, AtlasVertex};

const TRI_POSITIONS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const TRI_FACES: [[u32; 3]; 1] = [[0, 1, 2]];

const SQUARE_POSITIONS: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
];
const SQUARE_FACES: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];

const CUBE_POSITIONS: [[f32; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
];
const CUBE_FACES: [[u32; 3]; 12] = [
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

fn charts_for(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    options: ComputeChartsOptions,
) -> ChartData {
    let mesh = MeshData::new(positions.to_vec(), faces.to_vec())
        .expect("test mesh positions and faces are valid");
    compute_charts(&mesh, &options).expect("CPU chart computation succeeds")
}

fn default_charts(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> ChartData {
    charts_for(positions, faces, ComputeChartsOptions::default())
}

fn single_chart(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> ChartData {
    let vertex_count = u32::try_from(positions.len()).expect("test mesh fits in u32");
    let face_count = u32::try_from(faces.len()).expect("test mesh fits in u32");
    let chart_ids = vec![0u32; faces.len()];
    let vertex_map: Vec<u32> = (0..vertex_count).collect();
    let mut chart_faces = Vec::with_capacity(faces.len() * 3);
    for face in faces {
        chart_faces.extend_from_slice(face);
    }
    ChartData::new(
        chart_ids,
        vertex_map,
        chart_faces,
        vec![0, vertex_count],
        vec![0, face_count],
        1,
    )
    .expect("single-chart fixture is valid")
}

fn assert_valid_output(positions: &[[f32; 3]], data: &UvUnwrapData) {
    assert_eq!(data.vertices().len(), data.uvs().len());
    for face in data.faces() {
        for &index in face {
            assert!(
                (index as usize) < data.vertices().len(),
                "face index {index} out of bounds for {} vertices",
                data.vertices().len()
            );
        }
    }
    for &uv in data.uvs() {
        assert!(
            uv.iter().all(|value| value.is_finite()),
            "uv {uv:?} is not finite"
        );
        if data.atlas_width() > 0 && data.atlas_height() > 0 {
            for value in uv {
                assert!(
                    (0.0..=1.0).contains(&value),
                    "uv component {value} outside normalized atlas range"
                );
            }
        }
    }
    for &vertex in data.vertices() {
        assert!(
            positions.contains(&vertex),
            "output vertex {vertex:?} is not a source position"
        );
    }
    if let Some(vmapping) = data.vmapping() {
        assert_eq!(vmapping.len(), data.vertices().len());
        for (output_index, &source) in vmapping.iter().enumerate() {
            assert!(
                (source as usize) < positions.len(),
                "vmapping entry {source} out of range"
            );
            assert_eq!(data.vertices()[output_index], positions[source as usize]);
        }
    }
}

fn triangle_face_positions(data: &UvUnwrapData, face: [u32; 3]) -> BTreeSet<[u32; 3]> {
    face.into_iter()
        .map(|index| data.vertices()[index as usize].map(f32::to_bits))
        .collect()
}

fn source_face_bits(positions: &[[f32; 3]], face: [u32; 3]) -> BTreeSet<[u32; 3]> {
    face.into_iter()
        .map(|index| positions[index as usize].map(f32::to_bits))
        .collect()
}

#[test]
fn single_triangle_produces_normalized_atlas_with_vmaps() {
    let charts = default_charts(&TRI_POSITIONS, &TRI_FACES);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&TRI_POSITIONS, &TRI_FACES, &charts, &options)
        .expect("single triangle unwrap succeeds");

    assert_eq!(data.faces().len(), 1);
    assert_eq!(data.chart_count(), charts.chart_count());
    assert_eq!(data.chart_count(), 1);
    assert_valid_output(&TRI_POSITIONS, &data);
    let vmapping = data.vmapping().expect("vmaps requested");
    assert_eq!(vmapping.len(), data.vertices().len());
    assert_eq!(vmapping.len(), 3);
    let mut sorted = vmapping.to_vec();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![0, 1, 2]);
    assert_eq!(data.uvs().len(), 3);
    assert!(data.atlas_width() > 0);
    assert!(data.atlas_height() > 0);
}

#[test]
fn square_with_default_charts_preserves_faces() {
    let charts = default_charts(&SQUARE_POSITIONS, &SQUARE_FACES);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&SQUARE_POSITIONS, &SQUARE_FACES, &charts, &options)
        .expect("square unwrap succeeds");

    assert_eq!(data.faces().len(), SQUARE_FACES.len());
    assert_eq!(data.chart_count(), charts.chart_count());
    assert_valid_output(&SQUARE_POSITIONS, &data);
    for (output_face, source_face) in data.faces().iter().zip(&SQUARE_FACES) {
        assert_eq!(
            triangle_face_positions(&data, *output_face),
            source_face_bits(&SQUARE_POSITIONS, *source_face)
        );
    }
    assert!(data.atlas_width() > 0);
    assert!(data.atlas_height() > 0);
}

#[test]
fn cube_face_per_chart_preserves_chart_and_face_order() {
    let charts = charts_for(
        &CUBE_POSITIONS,
        &CUBE_FACES,
        ComputeChartsOptions::default().with_global_iterations(0),
    );
    assert_eq!(charts.chart_count(), 12);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&CUBE_POSITIONS, &CUBE_FACES, &charts, &options)
        .expect("cube unwrap succeeds");

    assert_eq!(data.faces().len(), CUBE_FACES.len());
    assert_eq!(data.chart_count(), 12);
    assert_eq!(data.vertices().len(), 36);
    assert_eq!(data.uvs().len(), 36);
    assert_valid_output(&CUBE_POSITIONS, &data);
    for (face_index, (output_face, source_face)) in data.faces().iter().zip(&CUBE_FACES).enumerate()
    {
        assert_eq!(
            triangle_face_positions(&data, *output_face),
            source_face_bits(&CUBE_POSITIONS, *source_face),
            "face {face_index} does not match chart order"
        );
    }
    let vmapping = data.vmapping().expect("vmaps requested");
    for (chart, face) in CUBE_FACES.iter().enumerate() {
        let base = chart * 3;
        let mut chart_sources = vmapping[base..base + 3].to_vec();
        chart_sources.sort_unstable();
        let mut expected = face.to_vec();
        expected.sort_unstable();
        assert_eq!(chart_sources, expected);
    }
}

#[test]
fn multichart_default_cube_output_is_structurally_consistent() {
    let charts = default_charts(&CUBE_POSITIONS, &CUBE_FACES);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&CUBE_POSITIONS, &CUBE_FACES, &charts, &options)
        .expect("cube unwrap succeeds");

    assert_eq!(data.faces().len(), CUBE_FACES.len());
    assert_eq!(data.chart_count(), charts.chart_count());
    assert_valid_output(&CUBE_POSITIONS, &data);
    assert!(data.vertices().len() >= 24);
}

#[test]
fn multi_chart_offsets_duplicate_shared_source_vertices() {
    // Two triangles sharing source vertices 0 and 2, each in its own chart.
    let positions = SQUARE_POSITIONS;
    let faces = SQUARE_FACES;
    let charts = ChartData::new(
        vec![0, 1],
        vec![0, 1, 2, 0, 2, 3],
        vec![0, 1, 2, 3, 4, 5],
        vec![0, 3, 6],
        vec![0, 1, 2],
        2,
    )
    .expect("manual two-chart partition is valid");
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&positions, &faces, &charts, &options)
        .expect("two-chart unwrap succeeds");

    assert_eq!(data.faces().len(), 2);
    assert_eq!(data.chart_count(), 2);
    assert_eq!(data.vertices().len(), 6);
    assert_valid_output(&positions, &data);
    assert_eq!(
        triangle_face_positions(&data, data.faces()[0]),
        source_face_bits(&positions, faces[0])
    );
    assert_eq!(
        triangle_face_positions(&data, data.faces()[1]),
        source_face_bits(&positions, faces[1])
    );
    assert!(data.faces()[1].iter().all(|&index| (3..6).contains(&index)));
    let vmapping = data.vmapping().expect("vmaps requested");
    assert_eq!(vmapping[0..3], [0, 1, 2]);
    assert_eq!(vmapping[3..6], [0, 2, 3]);
}

#[test]
fn return_vmaps_false_yields_none_and_true_yields_exact_mapping() {
    let charts = default_charts(&SQUARE_POSITIONS, &SQUARE_FACES);
    let without = uv_unwrap_with_charts(
        &SQUARE_POSITIONS,
        &SQUARE_FACES,
        &charts,
        &UvUnwrapOptions::default(),
    )
    .expect("unwrap without vmaps succeeds");
    assert!(without.vmapping().is_none());
    assert_valid_output(&SQUARE_POSITIONS, &without);

    let with = uv_unwrap_with_charts(
        &SQUARE_POSITIONS,
        &SQUARE_FACES,
        &charts,
        &UvUnwrapOptions::default().with_return_vmaps(true),
    )
    .expect("unwrap with vmaps succeeds");
    let vmapping = with.vmapping().expect("vmaps requested");
    assert_eq!(vmapping.len(), with.vertices().len());
    assert_eq!(without.vertices(), with.vertices());
    assert_eq!(without.faces(), with.faces());
    assert_eq!(without.uvs(), with.uvs());
    for (output_index, &source) in vmapping.iter().enumerate() {
        assert_eq!(
            with.vertices()[output_index],
            SQUARE_POSITIONS[source as usize]
        );
    }
}

#[test]
fn pack_resolution_and_padding_propagate_to_atlas_dimensions() {
    let charts = default_charts(&SQUARE_POSITIONS, &SQUARE_FACES);
    let base = uv_unwrap_with_charts(
        &SQUARE_POSITIONS,
        &SQUARE_FACES,
        &charts,
        &UvUnwrapOptions::default(),
    )
    .expect("default pack succeeds");

    let resolution_options =
        UvUnwrapOptions::default().with_pack(PackOptions::default().with_resolution(64));
    let resolution = uv_unwrap_with_charts(
        &SQUARE_POSITIONS,
        &SQUARE_FACES,
        &charts,
        &resolution_options,
    )
    .expect("resolution pack succeeds");
    assert_valid_output(&SQUARE_POSITIONS, &resolution);
    // Observed xatlas packing for this square with resolution 64.
    assert_eq!(
        (resolution.atlas_width(), resolution.atlas_height()),
        (57, 57)
    );
    assert_ne!(
        (resolution.atlas_width(), resolution.atlas_height()),
        (base.atlas_width(), base.atlas_height())
    );

    let padded_options = UvUnwrapOptions::default()
        .with_pack(PackOptions::default().with_resolution(64).with_padding(8));
    let padded = uv_unwrap_with_charts(&SQUARE_POSITIONS, &SQUARE_FACES, &charts, &padded_options)
        .expect("padded pack succeeds");
    assert_valid_output(&SQUARE_POSITIONS, &padded);
    // Observed xatlas packing for the same chart with resolution 64 and padding 8.
    assert_eq!((padded.atlas_width(), padded.atlas_height()), (71, 71));
    assert_ne!(
        (padded.atlas_width(), padded.atlas_height()),
        (resolution.atlas_width(), resolution.atlas_height())
    );
    assert_ne!(
        sorted_uvs(resolution.uvs()),
        sorted_uvs(padded.uvs()),
        "padding should move normalized UVs"
    );
}

fn sorted_uvs(uvs: &[[f32; 2]]) -> Vec<[u32; 2]> {
    let mut bits: Vec<[u32; 2]> = uvs
        .iter()
        .map(|uv| [uv[0].to_bits(), uv[1].to_bits()])
        .collect();
    bits.sort_unstable();
    bits
}

#[test]
fn empty_mesh_returns_empty_output_without_xatlas() {
    let charts = ChartData::new(Vec::new(), Vec::new(), Vec::new(), vec![0], vec![0], 0)
        .expect("empty chart partition is valid");
    let positions = [[0.0_f32, 0.0, 0.0]];

    let without = uv_unwrap_with_charts(&positions, &[], &charts, &UvUnwrapOptions::default())
        .expect("empty unwrap succeeds");
    assert!(without.is_empty());
    assert!(without.faces().is_empty());
    assert!(without.uvs().is_empty());
    assert!(without.vmapping().is_none());
    assert_eq!(without.chart_count(), 0);
    assert_eq!(without.atlas_width(), 0);
    assert_eq!(without.atlas_height(), 0);

    let with = uv_unwrap_with_charts(
        &positions,
        &[],
        &charts,
        &UvUnwrapOptions::default().with_return_vmaps(true),
    )
    .expect("empty unwrap with vmaps succeeds");
    let empty_vmapping = with.vmapping().expect("empty vmaps requested");
    assert!(empty_vmapping.is_empty());
    assert_eq!(with.chart_count(), 0);
    assert_eq!((with.atlas_width(), with.atlas_height()), (0, 0));
}

#[test]
fn empty_faces_with_nonempty_chart_partition_are_rejected() {
    let charts = ChartData::new(
        Vec::new(),
        Vec::new(),
        Vec::new(),
        vec![0, 0],
        vec![0, 0],
        1,
    )
    .expect("structurally valid chart partition with no faces");
    let error = uv_unwrap_with_charts(&[], &[], &charts, &UvUnwrapOptions::default())
        .expect_err("non-empty chart partition must be rejected for empty faces");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn mismatched_chart_face_count_returns_invalid_input() {
    let charts = default_charts(&TRI_POSITIONS, &TRI_FACES);
    let faces = [[0u32, 1, 2], [0, 2, 1]];
    let error = uv_unwrap_with_charts(&TRI_POSITIONS, &faces, &charts, &UvUnwrapOptions::default())
        .expect_err("mismatched face count must fail");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn out_of_range_vertex_map_entry_returns_invalid_input() {
    let faces = TRI_FACES;
    let charts = ChartData::new(
        vec![0],
        vec![0, 1, 9],
        vec![0, 1, 2],
        vec![0, 3],
        vec![0, 1],
        1,
    )
    .expect("chart partition is structurally valid");
    let error = uv_unwrap_with_charts(&TRI_POSITIONS, &faces, &charts, &UvUnwrapOptions::default())
        .expect_err("out-of-range vertex map must fail");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn out_of_range_input_face_index_returns_invalid_input() {
    let faces = [[0u32, 1, 3]];
    let charts = single_chart(&TRI_POSITIONS, &TRI_FACES);
    let error = uv_unwrap_with_charts(&TRI_POSITIONS, &faces, &charts, &UvUnwrapOptions::default())
        .expect_err("out-of-range face index must fail");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn invalid_options_return_invalid_input_before_empty_shortcut() {
    let charts = default_charts(&TRI_POSITIONS, &TRI_FACES);
    let bad_pack =
        UvUnwrapOptions::default().with_pack(PackOptions::default().with_texels_per_unit(f32::NAN));
    let error = uv_unwrap_with_charts(&TRI_POSITIONS, &TRI_FACES, &charts, &bad_pack)
        .expect_err("NaN texels_per_unit must fail");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );

    let bad_chart =
        UvUnwrapOptions::default().with_chart(ChartOptions::default().with_max_cost(-1.0));
    let empty_charts = ChartData::new(Vec::new(), Vec::new(), Vec::new(), vec![0], vec![0], 0)
        .expect("empty chart partition is valid");
    let error = uv_unwrap_with_charts(&[], &[], &empty_charts, &bad_chart)
        .expect_err("negative chart cost must fail even for empty input");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn zero_area_chart_uses_emulated_zero_uv_geometry() {
    let positions = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    let faces = [[0u32, 1, 2]];
    let charts = single_chart(&positions, &faces);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&positions, &faces, &charts, &options)
        .expect("all-invalid chart is emulated without xatlas");

    assert_eq!(data.faces(), faces.as_slice());
    assert_eq!(data.chart_count(), 1);
    assert_eq!(data.vertices().len(), 3);
    assert_eq!(data.uvs(), [[0.0, 0.0]; 3].as_slice());
    assert_eq!(data.vmapping(), Some([0, 1, 2].as_slice()));
    assert_eq!(data.atlas_width(), 0);
    assert_eq!(data.atlas_height(), 0);
    assert_valid_output(&positions, &data);
}

#[test]
fn mixed_valid_and_invalid_faces_in_one_chart_keep_face_count() {
    let positions = [
        [0.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
    ];
    let faces = [[0u32, 1, 2], [0, 1, 3]];
    let charts = single_chart(&positions, &faces);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&positions, &faces, &charts, &options)
        .expect("mixed chart unwrap succeeds");

    assert_eq!(data.faces().len(), 2);
    assert_eq!(data.chart_count(), 1);
    assert_valid_output(&positions, &data);
    assert!(data.atlas_width() > 0);
    assert!(data.atlas_height() > 0);
}

#[test]
fn mixed_invalid_and_valid_charts_preserve_order_and_zero_uv() {
    let positions = [
        [0.0_f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
    ];
    let faces = [[0u32, 1, 2], [0, 1, 3]];
    let charts = ChartData::new(
        vec![0, 1],
        vec![0, 1, 2, 0, 1, 3],
        vec![0, 1, 2, 3, 4, 5],
        vec![0, 3, 6],
        vec![0, 1, 2],
        2,
    )
    .expect("manual mixed partition is valid");
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&positions, &faces, &charts, &options)
        .expect("mixed partition unwrap succeeds");

    assert_eq!(data.faces().len(), 2);
    assert_eq!(data.chart_count(), 2);
    assert_valid_output(&positions, &data);
    assert!(data.atlas_width() > 0);
    let vmapping = data.vmapping().expect("vmaps requested");
    let invalid_base = data.vertices().len() - 3;
    assert_eq!(&vmapping[invalid_base..], &[0, 1, 3]);
    assert_eq!(&data.uvs()[invalid_base..], [[0.0, 0.0]; 3].as_slice());
    assert!(
        data.faces()[1]
            .iter()
            .all(|&index| index >= invalid_base as u32)
    );
}

#[test]
fn all_invalid_charts_emulate_without_removing_charts() {
    let positions: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [5.0, 0.0, 0.0],
    ];
    let faces = [[0u32, 1, 2], [3, 4, 5]];
    let charts = ChartData::new(
        vec![0, 1],
        vec![0, 1, 2, 3, 4, 5],
        vec![0, 1, 2, 3, 4, 5],
        vec![0, 3, 6],
        vec![0, 1, 2],
        2,
    )
    .expect("manual invalid partition is valid");
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&positions, &faces, &charts, &options)
        .expect("all-invalid charts emulate safely");

    assert_eq!(data.faces(), faces.as_slice());
    assert_eq!(data.chart_count(), 2);
    assert_eq!(data.vmapping(), Some([0, 1, 2, 3, 4, 5].as_slice()));
    assert_eq!(data.uvs(), [[0.0, 0.0]; 6].as_slice());
    assert_eq!((data.atlas_width(), data.atlas_height()), (0, 0));
    assert_valid_output(&positions, &data);
}

#[test]
fn repeated_calls_return_identical_data() {
    let charts = default_charts(&CUBE_POSITIONS, &CUBE_FACES);
    let options = UvUnwrapOptions::default().with_return_vmaps(true);
    let first = uv_unwrap_with_charts(&CUBE_POSITIONS, &CUBE_FACES, &charts, &options)
        .expect("first cube unwrap succeeds");
    let second = uv_unwrap_with_charts(&CUBE_POSITIONS, &CUBE_FACES, &charts, &options)
        .expect("second cube unwrap succeeds");
    assert_eq!(first, second);
}

#[test]
fn chart_and_pack_options_propagate_without_panic() {
    let charts = default_charts(&SQUARE_POSITIONS, &SQUARE_FACES);
    let options = UvUnwrapOptions::default()
        .with_chart(
            ChartOptions::default()
                .with_use_input_mesh_uvs(true)
                .with_fix_winding(true)
                .with_max_iterations(0),
        )
        .with_pack(
            PackOptions::default()
                .with_max_chart_size(16)
                .with_padding(4)
                .with_resolution(32)
                .with_bilinear(false)
                .with_brute_force(true),
        )
        .with_return_vmaps(true);
    let data = uv_unwrap_with_charts(&SQUARE_POSITIONS, &SQUARE_FACES, &charts, &options)
        .expect("custom chart and pack options succeed");
    assert_eq!(data.faces().len(), SQUARE_FACES.len());
    assert_eq!(data.chart_count(), charts.chart_count());
    // Observed: max_chart_size 16 bounds the packed atlas below resolution 32.
    assert_eq!((data.atlas_width(), data.atlas_height()), (16, 16));
    assert_valid_output(&SQUARE_POSITIONS, &data);
}

fn sample_chart_mesh<'a>(vmap: &'a [u32]) -> ChartMesh<'a> {
    ChartMesh {
        positions: TRI_POSITIONS.to_vec(),
        faces: TRI_FACES.to_vec(),
        vmap,
    }
}

fn sample_atlas_output(meshes: Vec<AtlasMeshOutput>) -> AtlasOutput {
    AtlasOutput {
        meshes,
        atlas_width: 16,
        atlas_height: 16,
        atlas_count: 1,
        chart_count: 1,
    }
}

fn sample_triangle_output() -> AtlasMeshOutput {
    AtlasMeshOutput {
        vertices: (0..3)
            .map(|index| AtlasVertex {
                uv: [index as f32 * 0.25, index as f32 * 0.25],
                xref: index,
                atlas_index: 0,
                chart_index: 0,
            })
            .collect(),
        faces: vec![[0, 1, 2]],
        chart_count: 1,
    }
}

#[test]
fn assemble_output_rejects_wrong_mesh_count_and_bad_indices() {
    let vmap = [0u32, 1, 2];
    let chart = sample_chart_mesh(&vmap);

    let error = assemble_output(
        &TRI_POSITIONS,
        std::slice::from_ref(&chart),
        &sample_atlas_output(Vec::new()),
        true,
        1,
    )
    .expect_err("missing mesh output must fail");
    assert!(
        matches!(error, WgMeshError::XatlasError(_)),
        "got {error:?}"
    );

    let mut bad_xref = sample_triangle_output();
    bad_xref.vertices[0].xref = 3;
    let error = assemble_output(
        &TRI_POSITIONS,
        std::slice::from_ref(&chart),
        &sample_atlas_output(vec![bad_xref]),
        true,
        1,
    )
    .expect_err("out-of-range xref must fail");
    assert!(
        matches!(error, WgMeshError::XatlasError(_)),
        "got {error:?}"
    );

    let mut bad_face = sample_triangle_output();
    bad_face.faces[0] = [0, 1, 3];
    let error = assemble_output(
        &TRI_POSITIONS,
        std::slice::from_ref(&chart),
        &sample_atlas_output(vec![bad_face]),
        true,
        1,
    )
    .expect_err("out-of-range face index must fail");
    assert!(
        matches!(error, WgMeshError::XatlasError(_)),
        "got {error:?}"
    );
}

#[test]
fn assemble_output_surfaces_uv_unwrap_data_validation_errors() {
    let vmap = [0u32, 1, 2];
    let chart = sample_chart_mesh(&vmap);
    let positions = [[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let error = assemble_output(
        &positions,
        std::slice::from_ref(&chart),
        &sample_atlas_output(vec![sample_triangle_output()]),
        true,
        1,
    )
    .expect_err("non-finite output vertex must be rejected by UvUnwrapData::new");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );

    let mut bad_uv = sample_triangle_output();
    bad_uv.vertices[0].uv = [f32::INFINITY, 0.0];
    let error = assemble_output(
        &TRI_POSITIONS,
        std::slice::from_ref(&chart),
        &sample_atlas_output(vec![bad_uv]),
        true,
        1,
    )
    .expect_err("non-finite output uv must be rejected by UvUnwrapData::new");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn assemble_output_builds_expected_concatenated_data() {
    let vmap = [0u32, 1, 2];
    let chart = sample_chart_mesh(&vmap);
    let data = assemble_output(
        &TRI_POSITIONS,
        std::slice::from_ref(&chart),
        &sample_atlas_output(vec![sample_triangle_output()]),
        true,
        1,
    )
    .expect("valid synthetic output assembles");
    assert_eq!(data.vertices(), TRI_POSITIONS);
    assert_eq!(data.faces(), &[[0, 1, 2]]);
    assert_eq!(data.uvs(), &[[0.0, 0.0], [0.25, 0.25], [0.5, 0.5]]);
    assert_eq!(data.vmapping(), Some([0, 1, 2].as_slice()));
    assert_eq!(data.chart_count(), 1);
    assert_eq!((data.atlas_width(), data.atlas_height()), (16, 16));
}

#[test]
fn shift_face_checks_overflow_and_offsets() {
    assert_eq!(
        shift_face([0, 1, 2], 10).expect("small shift fits"),
        [10, 11, 12]
    );
    let error = shift_face([1, 0, 0], u32::MAX).expect_err("overflow must fail");
    assert!(
        matches!(error, WgMeshError::LimitExceeded(_)),
        "got {error:?}"
    );
}
