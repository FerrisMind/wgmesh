use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use wgmesh_core::{ChartOptions, PackOptions, Result, WgMeshError};

use super::*;

const TRI_POSITIONS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const TRI_FACES: [[u32; 3]; 1] = [[0, 1, 2]];

/// Deduplicated OBJ contents ready for [`AtlasInput`].
struct ObjModel {
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Option<Vec<[f32; 2]>>,
    faces: Vec<[u32; 3]>,
}

fn fixture_model(name: &str) -> ObjModel {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/xatlas/models")
        .join(name);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read fixture {name}: {error}"));
    parse_obj(&source)
}

fn parse_obj_index(token: &str, attribute_count: usize) -> Option<usize> {
    let value: i64 = token.parse().ok()?;
    if value > 0 {
        let index = usize::try_from(value - 1).ok()?;
        (index < attribute_count).then_some(index)
    } else if value < 0 {
        let index = i64::try_from(attribute_count).ok()? + value;
        if index >= 0 && (index as usize) < attribute_count {
            Some(index as usize)
        } else {
            None
        }
    } else {
        None
    }
}

fn parse_f32(token: Option<&str>, context: &str) -> f32 {
    let token = token.unwrap_or_else(|| panic!("missing value in {context}"));
    token
        .parse()
        .unwrap_or_else(|_| panic!("invalid float '{token}' in {context}"))
}

/// Minimal OBJ reader matching the tinyobj loader behavior: `v`,
/// `vt`, `vn`, and triangular `f` tokens (`v`, `v/vt`, `v//vn`, `v/vt/vn`)
/// are deduplicated by `(v, vt, vn)` in first-occurrence order; polygons are
/// fan-triangulated.
fn parse_obj(source: &str) -> ObjModel {
    let mut raw_positions: Vec<[f32; 3]> = Vec::new();
    let mut raw_normals: Vec<[f32; 3]> = Vec::new();
    let mut raw_uvs: Vec<[f32; 2]> = Vec::new();

    for line in source.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("v") => raw_positions.push([
                parse_f32(tokens.next(), "v"),
                parse_f32(tokens.next(), "v"),
                parse_f32(tokens.next(), "v"),
            ]),
            Some("vt") => raw_uvs.push([
                parse_f32(tokens.next(), "vt"),
                parse_f32(tokens.next(), "vt"),
            ]),
            Some("vn") => raw_normals.push([
                parse_f32(tokens.next(), "vn"),
                parse_f32(tokens.next(), "vn"),
                parse_f32(tokens.next(), "vn"),
            ]),
            _ => {}
        }
    }

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut any_normal = false;
    let mut any_uv = false;
    let mut dedup: BTreeMap<(u32, u32, u32), u32> = BTreeMap::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();

    for line in source.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut tokens = line.split_whitespace();
        if tokens.next() != Some("f") {
            continue;
        }
        let mut corners: Vec<u32> = Vec::new();
        for token in tokens {
            let mut parts = token.split('/');
            let v_token = parts.next().unwrap_or("");
            let vt_token = parts.next().unwrap_or("");
            let vn_token = parts.next().unwrap_or("");
            let v = parse_obj_index(v_token, raw_positions.len())
                .unwrap_or_else(|| panic!("invalid position index '{token}' in face"));
            let vt = if vt_token.is_empty() {
                u32::MAX
            } else {
                parse_obj_index(vt_token, raw_uvs.len())
                    .unwrap_or_else(|| panic!("invalid uv index '{vt_token}' in face"))
                    as u32
            };
            let vn = if vn_token.is_empty() {
                u32::MAX
            } else {
                parse_obj_index(vn_token, raw_normals.len())
                    .unwrap_or_else(|| panic!("invalid normal index '{vn_token}' in face"))
                    as u32
            };
            let key = (v as u32, vt, vn);
            let output_index = match dedup.get(&key) {
                Some(&index) => index,
                None => {
                    let index = positions.len() as u32;
                    dedup.insert(key, index);
                    positions.push(raw_positions[v]);
                    if vt == u32::MAX {
                        uvs.push([0.0, 0.0]);
                    } else {
                        any_uv = true;
                        uvs.push(raw_uvs[vt as usize]);
                    }
                    if vn == u32::MAX {
                        normals.push([0.0, 0.0, 0.0]);
                    } else {
                        any_normal = true;
                        normals.push(raw_normals[vn as usize]);
                    }
                    index
                }
            };
            corners.push(output_index);
        }
        assert!(corners.len() >= 3, "face has fewer than three corners");
        if corners.len() == 3 {
            faces.push([corners[0], corners[1], corners[2]]);
        } else {
            for corner in 1..corners.len() - 1 {
                faces.push([corners[0], corners[corner], corners[corner + 1]]);
            }
        }
    }

    ObjModel {
        positions,
        normals: any_normal.then_some(normals),
        uvs: any_uv.then_some(uvs),
        faces,
    }
}

fn run_single(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    uvs: Option<&[[f32; 2]]>,
    faces: &[[u32; 3]],
) -> Result<AtlasOutput> {
    let input = AtlasInput {
        positions,
        normals,
        uvs,
        faces,
    };
    run_atlas(&[input], &ChartOptions::default(), &PackOptions::default())
}

fn run_model_protocol(model_name: &str) -> (ObjModel, AtlasOutput) {
    let model = fixture_model(model_name);
    let input = AtlasInput {
        positions: &model.positions,
        normals: model.normals.as_deref(),
        uvs: model.uvs.as_deref(),
        faces: &model.faces,
    };
    let output = run_atlas(&[input], &ChartOptions::default(), &PackOptions::default())
        .unwrap_or_else(|error| panic!("run_atlas failed for {model_name}: {error}"));

    assert_eq!(output.meshes.len(), 1, "{model_name}: mesh count");
    let mesh = &output.meshes[0];
    assert_eq!(
        mesh.faces.len(),
        model.faces.len(),
        "{model_name}: index count preserved"
    );
    assert!(
        mesh.vertices.len() >= model.positions.len(),
        "{model_name}: output vertices {} < input vertices {}",
        mesh.vertices.len(),
        model.positions.len()
    );
    for (face_index, face) in mesh.faces.iter().enumerate() {
        for (corner, &output_index) in face.iter().enumerate() {
            let slot = face_index * 3 + corner;
            let expected = model.faces[face_index][corner];
            let actual = mesh.vertices[output_index as usize].xref;
            assert_eq!(actual, expected, "{model_name}: xref at slot {slot}");
        }
    }
    for (vertex_index, vertex) in mesh.vertices.iter().enumerate() {
        assert!(
            (vertex.xref as usize) < model.positions.len(),
            "{model_name}: xref out of range at vertex {vertex_index}"
        );
        assert!(
            vertex.uv.iter().all(|component| component.is_finite()),
            "{model_name}: non-finite uv at vertex {vertex_index}"
        );
    }
    (model, output)
}

fn assert_atlas_dimensions(model_name: &str, output: &AtlasOutput, chart_count: u32) {
    if chart_count > 0 {
        assert!(output.atlas_width > 0, "{model_name}: atlas width");
        assert!(output.atlas_height > 0, "{model_name}: atlas height");
        assert!(output.atlas_count > 0, "{model_name}: atlas count");
    } else {
        assert_eq!(output.atlas_width, 0, "{model_name}: atlas width");
        assert_eq!(output.atlas_height, 0, "{model_name}: atlas height");
        assert_eq!(output.atlas_count, 0, "{model_name}: atlas count");
    }
}

fn assert_model_protocol(model_name: &str, expected_chart_count: u32) -> (ObjModel, AtlasOutput) {
    let (model, output) = run_model_protocol(model_name);
    let mesh = &output.meshes[0];
    assert_eq!(
        output.chart_count, expected_chart_count,
        "{model_name}: global chart count"
    );
    assert_eq!(
        mesh.chart_count, expected_chart_count,
        "{model_name}: mesh chart count"
    );
    assert_atlas_dimensions(model_name, &output, expected_chart_count);
    (model, output)
}

/// Truthy `WGMESH_XATLAS_STRICT_GAZEBO` parsing matching the repository
/// `require_flag` convention: unset, `0`, and `false` disable it.
fn gazebo_strict() -> bool {
    std::env::var_os("WGMESH_XATLAS_STRICT_GAZEBO").is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

#[test]
fn cube_protocol_matches_upstream() {
    assert_model_protocol("cube.obj", 6);
}

#[test]
fn degenerate_edge_protocol_matches_upstream() {
    assert_model_protocol("degenerate_edge.obj", 1);
}

#[test]
fn double_sided_protocol_matches_upstream() {
    assert_model_protocol("double_sided.obj", 2);
}

#[test]
fn duplicate_edge_protocol_matches_upstream() {
    assert_model_protocol("duplicate_edge.obj", 2);
}

/// Gazebo chart count is toolchain-dependent: upstream `test.cpp` reports 333,
/// while the pinned Windows MSVC reference toolchain observed 332 (verified by
/// a direct C++ comparison with the same xatlas sources and positions-only vs
/// normals-only inputs both reporting 332). M5 CI tolerance decision against
/// spec §7.6's pinned-toolchain 332: print the observed count, accept the
/// documented set {332, 333} on general toolchains, fail on any other count,
/// and assert exactly 332 on the Windows MSVC reference job when
/// `WGMESH_XATLAS_STRICT_GAZEBO=1` is set. All other fixture chart counts stay
/// exact.
#[test]
fn gazebo_protocol_matches_upstream() {
    let (_, output) = run_model_protocol("gazebo.obj");
    let chart_count = output.chart_count;
    assert_eq!(
        output.meshes[0].chart_count, chart_count,
        "gazebo.obj: mesh chart count"
    );
    println!("gazebo.obj: observed chart count {chart_count}");
    if gazebo_strict() {
        assert_eq!(
            chart_count, 332,
            "gazebo.obj: strict reference chart count must be 332"
        );
    } else {
        assert!(
            matches!(chart_count, 332 | 333),
            "gazebo.obj: chart count {chart_count} outside allowed set {{332, 333}}"
        );
    }
    assert_atlas_dimensions("gazebo.obj", &output, chart_count);
}

#[test]
fn zero_length_edge_protocol_matches_upstream() {
    assert_model_protocol("zero_length_edge.obj", 1);
}

/// UB guard record: `zero_area_face.obj` has zero accepted faces, so the
/// admission invariant keeps it out of `xatlas-rs-v2::Xatlas::meshes()` and
/// the output is the emulated `InvalidMeshGeometry` geometry with zero charts.
#[test]
fn zero_area_face_protocol_uses_emulated_invalid_geometry_guard() {
    let (model, output) = assert_model_protocol("zero_area_face.obj", 0);
    let mesh = &output.meshes[0];
    let input = AtlasInput {
        positions: &model.positions,
        normals: model.normals.as_deref(),
        uvs: model.uvs.as_deref(),
        faces: &model.faces,
    };
    assert!(
        !input.faces.iter().any(|&face| face_accepted(
            input.positions,
            input.normals,
            input.uvs,
            face
        )),
        "zero_area_face fixture must have no AddMesh-accepted face"
    );
    assert_eq!(mesh.chart_count, 0);
    assert_eq!(mesh.faces.len(), 1, "exactly one face preserved");
    assert_eq!(mesh.faces[0].len(), 3);
    for corner in 0..3 {
        let output_index = mesh.faces[0][corner] as usize;
        assert_eq!(mesh.vertices[output_index].xref, model.faces[0][corner]);
    }
    for vertex in &mesh.vertices {
        assert_eq!(vertex.uv, [0.0, 0.0], "emulated invalid uv");
        assert_eq!(vertex.atlas_index, -1);
        assert_eq!(vertex.chart_index, -1);
    }
}

#[test]
fn empty_input_list_returns_empty_output_without_ffi() {
    let output = run_atlas(&[], &ChartOptions::default(), &PackOptions::default())
        .expect("empty input list");
    assert!(output.meshes.is_empty());
    assert_eq!(output.atlas_width, 0);
    assert_eq!(output.atlas_height, 0);
    assert_eq!(output.atlas_count, 0);
    assert_eq!(output.chart_count, 0);
}

#[test]
fn zero_face_mesh_is_emulated_safely() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces: [[u32; 3]; 0] = [];
    let output = run_single(&positions, None, None, &faces).expect("zero-face mesh");
    assert_eq!(output.meshes.len(), 1);
    let mesh = &output.meshes[0];
    assert!(mesh.faces.is_empty());
    assert!(mesh.vertices.is_empty());
    assert_eq!(mesh.chart_count, 0);
    assert_eq!(output.chart_count, 0);
    assert_eq!(output.atlas_width, 0);
    assert_eq!(output.atlas_height, 0);
    assert_eq!(output.atlas_count, 0);
}

/// Admission invariant: valid position array with every face rejected by the
/// predicate (repeated index, collinear zero-area triangle) never reaches
/// `compute_charts`/`pack_charts`/`meshes()` and is emulated exactly like
/// xatlas `InvalidMeshGeometry::extract`.
#[test]
fn admission_invariant_manual_all_invalid_mesh_is_emulated() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let faces = [[0_u32, 0, 1], [0, 1, 2]];
    for &face in &faces {
        assert!(!face_accepted(&positions, None, None, face));
    }
    let output = run_single(&positions, None, None, &faces).expect("all-invalid mesh");
    assert_eq!(output.chart_count, 0);
    assert_eq!(output.atlas_width, 0);
    assert_eq!(output.atlas_height, 0);
    assert_eq!(output.atlas_count, 0);
    let mesh = &output.meshes[0];
    assert_eq!(mesh.chart_count, 0);
    assert_eq!(mesh.faces, vec![[0, 0, 1], [0, 1, 2]]);
    // Unique referenced source vertices in first-occurrence order; the
    // unreferenced input vertex 3 is not emitted (xatlas extract semantics).
    let xrefs: Vec<u32> = mesh.vertices.iter().map(|vertex| vertex.xref).collect();
    assert_eq!(xrefs, vec![0, 1, 2]);
    for vertex in &mesh.vertices {
        assert_eq!(vertex.uv, [0.0, 0.0]);
        assert_eq!(vertex.atlas_index, -1);
        assert_eq!(vertex.chart_index, -1);
    }
}

#[test]
fn mixed_all_invalid_and_valid_meshes_preserve_order_and_counts() {
    let invalid_positions = [[0.0_f32, 0.0, 0.0]; 3];
    let invalid_faces = [[0_u32, 1, 2]];
    let valid_faces = [[0_u32, 1, 2]];

    let invalid_first = [
        AtlasInput {
            positions: &invalid_positions,
            normals: None,
            uvs: None,
            faces: &invalid_faces,
        },
        AtlasInput {
            positions: &TRI_POSITIONS,
            normals: None,
            uvs: None,
            faces: &valid_faces,
        },
    ];
    let output = run_atlas(
        &invalid_first,
        &ChartOptions::default(),
        &PackOptions::default(),
    )
    .expect("mixed invalid-first atlas");
    assert_eq!(output.meshes.len(), 2);
    assert_eq!(output.meshes[0].chart_count, 0);
    assert_eq!(output.meshes[0].faces.len(), 1);
    assert_eq!(output.meshes[0].faces[0], [0, 1, 2]);
    assert_eq!(output.meshes[0].vertices.len(), 3);
    for vertex in &output.meshes[0].vertices {
        assert_eq!(vertex.atlas_index, -1);
    }

    let valid_first = [
        AtlasInput {
            positions: &TRI_POSITIONS,
            normals: None,
            uvs: None,
            faces: &valid_faces,
        },
        AtlasInput {
            positions: &invalid_positions,
            normals: None,
            uvs: None,
            faces: &invalid_faces,
        },
    ];
    let output = run_atlas(
        &valid_first,
        &ChartOptions::default(),
        &PackOptions::default(),
    )
    .expect("mixed valid-first atlas");
    assert_eq!(output.meshes.len(), 2);
    assert!(output.meshes[0].chart_count >= 1);
    assert_eq!(output.meshes[1].chart_count, 0);
    assert_eq!(output.meshes[1].faces[0], [0, 1, 2]);
    assert_eq!(output.chart_count, output.meshes[0].chart_count);
    assert!(output.atlas_width > 0);
    assert!(output.atlas_height > 0);
}

#[test]
fn zero_area_face_mixed_with_valid_face_keeps_face_count() {
    let positions = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0],
    ];
    let faces = [[0_u32, 1, 2], [0, 1, 3]];
    let output = run_single(&positions, None, None, &faces).expect("mixed-face mesh");
    let mesh = &output.meshes[0];
    assert_eq!(mesh.faces.len(), 2, "both faces preserved");
    assert!(mesh.chart_count >= 1);
    assert_eq!(output.chart_count, mesh.chart_count);
    for (face_index, face) in mesh.faces.iter().enumerate() {
        for (corner, &output_index) in face.iter().enumerate() {
            assert_eq!(
                mesh.vertices[output_index as usize].xref,
                faces[face_index][corner]
            );
        }
    }
}

#[test]
fn mixed_repeated_index_and_valid_face_is_admitted() {
    let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = [[0_u32, 1, 2], [0, 0, 1]];
    assert!(face_accepted(&positions, None, None, faces[0]));
    assert!(!face_accepted(&positions, None, None, faces[1]));
    let output = run_single(&positions, None, None, &faces).expect("mixed rejected face");
    let mesh = &output.meshes[0];
    assert_eq!(mesh.faces.len(), 2);
    assert!(mesh.chart_count >= 1);
    for (face_index, face) in mesh.faces.iter().enumerate() {
        for (corner, &output_index) in face.iter().enumerate() {
            assert_eq!(
                mesh.vertices[output_index as usize].xref,
                faces[face_index][corner]
            );
        }
    }
}

#[test]
fn out_of_range_index_returns_invalid_input() {
    let faces = [[0_u32, 1, 3]];
    let error = run_single(&TRI_POSITIONS, None, None, &faces).expect_err("out-of-range index");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
    assert!(
        error.to_string().contains("references vertex 3"),
        "unexpected error: {error}"
    );
}

#[test]
fn non_finite_option_validation_errors() {
    let invalid_chart_options = [
        ChartOptions::default().with_max_chart_area(f32::NAN),
        ChartOptions::default().with_max_cost(f32::INFINITY),
        ChartOptions::default().with_roundness_weight(f32::NEG_INFINITY),
    ];
    for options in invalid_chart_options {
        let error =
            run_atlas(&[], &options, &PackOptions::default()).expect_err("invalid chart options");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "got {error:?}"
        );
    }

    let invalid_pack_options = [
        PackOptions::default().with_texels_per_unit(f32::NAN),
        PackOptions::default().with_texels_per_unit(f32::INFINITY),
        PackOptions::default().with_texels_per_unit(-1.0),
    ];
    for options in invalid_pack_options {
        let error =
            run_atlas(&[], &ChartOptions::default(), &options).expect_err("invalid pack options");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "got {error:?}"
        );
    }
}

#[test]
fn repeated_runs_are_deterministic() {
    let model = fixture_model("cube.obj");
    let input = AtlasInput {
        positions: &model.positions,
        normals: model.normals.as_deref(),
        uvs: model.uvs.as_deref(),
        faces: &model.faces,
    };
    let first =
        run_atlas(&[input], &ChartOptions::default(), &PackOptions::default()).expect("first run");
    let second =
        run_atlas(&[input], &ChartOptions::default(), &PackOptions::default()).expect("second run");
    assert_eq!(first, second, "repeated run_atlas must be identical");
}

#[test]
fn uv_normalization_division_and_zero_dims() {
    assert_eq!(normalize_uv([2.0, 4.0], 4, 8), [0.5, 0.5]);
    // No clamp: components above one stay above one.
    assert_eq!(normalize_uv([10.0, 20.0], 4, 8), [2.5, 2.5]);
    assert_eq!(normalize_uv([2.0, 4.0], 0, 8), [0.0, 0.0]);
    assert_eq!(normalize_uv([2.0, 4.0], 4, 0), [0.0, 0.0]);
    assert_eq!(normalize_uv([2.0, 4.0], 0, 0), [0.0, 0.0]);
}

#[test]
fn optional_attribute_length_mismatch_errors() {
    let normals = [[0.0_f32, 0.0, 1.0]; 2];
    let uvs = [[0.0_f32, 0.0]; 2];
    let error =
        run_single(&TRI_POSITIONS, Some(&normals), None, &TRI_FACES).expect_err("short normals");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
    let error = run_single(&TRI_POSITIONS, None, Some(&uvs), &TRI_FACES).expect_err("short uvs");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
    let long_normals = [[0.0_f32, 0.0, 1.0]; 4];
    let error = run_single(&TRI_POSITIONS, Some(&long_normals), None, &TRI_FACES)
        .expect_err("long normals");
    assert!(
        matches!(error, WgMeshError::InvalidInput(_)),
        "got {error:?}"
    );
}

#[test]
fn default_option_conversion_matches_cumesh_defaults() {
    let chart = to_xatlas_chart_options(&ChartOptions::default());
    assert!(chart.param_func.is_none());
    assert_eq!(chart.max_chart_area, 0.0);
    assert_eq!(chart.max_boundary_length, 0.0);
    assert_eq!(chart.normal_deviation_weight, 2.0);
    assert_eq!(chart.roundness_weight, 0.01);
    assert_eq!(chart.straightness_weight, 6.0);
    assert_eq!(chart.normal_seam_weight, 4.0);
    assert_eq!(chart.texture_seam_weight, 0.5);
    assert_eq!(chart.max_cost, 2.0);
    assert_eq!(chart.max_iterations, 1);
    assert!(!chart.use_input_mesh_uvs);
    assert!(!chart.fix_winding);

    let pack = to_xatlas_pack_options(&PackOptions::default());
    assert_eq!(pack.max_chart_size, 0);
    assert_eq!(pack.padding, 0);
    assert_eq!(pack.texels_per_unit, 0.0);
    assert_eq!(pack.resolution, 0);
    assert!(pack.bilinear);
    assert!(!pack.block_align);
    assert!(!pack.brute_force);
    assert!(!pack.create_image);
    assert!(pack.rotate_charts_to_axis);
    assert!(pack.rotate_charts);
}

#[test]
fn custom_option_conversion_mirrors_every_field() {
    let chart_core = ChartOptions::default()
        .with_max_chart_area(1.5)
        .with_max_boundary_length(2.5)
        .with_normal_deviation_weight(3.5)
        .with_roundness_weight(0.25)
        .with_straightness_weight(7.5)
        .with_normal_seam_weight(5.5)
        .with_texture_seam_weight(0.75)
        .with_max_cost(4.5)
        .with_max_iterations(3)
        .with_use_input_mesh_uvs(true)
        .with_fix_winding(true);
    let chart = to_xatlas_chart_options(&chart_core);
    assert!(chart.param_func.is_none());
    assert_eq!(chart.max_chart_area, 1.5);
    assert_eq!(chart.max_boundary_length, 2.5);
    assert_eq!(chart.normal_deviation_weight, 3.5);
    assert_eq!(chart.roundness_weight, 0.25);
    assert_eq!(chart.straightness_weight, 7.5);
    assert_eq!(chart.normal_seam_weight, 5.5);
    assert_eq!(chart.texture_seam_weight, 0.75);
    assert_eq!(chart.max_cost, 4.5);
    assert_eq!(chart.max_iterations, 3);
    assert!(chart.use_input_mesh_uvs);
    assert!(chart.fix_winding);

    let pack_core = PackOptions::default()
        .with_max_chart_size(1024)
        .with_padding(4)
        .with_texels_per_unit(16.0)
        .with_resolution(512)
        .with_bilinear(false)
        .with_block_align(true)
        .with_brute_force(true)
        .with_rotate_charts(false)
        .with_rotate_charts_to_axis(false);
    let pack = to_xatlas_pack_options(&pack_core);
    assert_eq!(pack.max_chart_size, 1024);
    assert_eq!(pack.padding, 4);
    assert_eq!(pack.texels_per_unit, 16.0);
    assert_eq!(pack.resolution, 512);
    assert!(!pack.bilinear);
    assert!(pack.block_align);
    assert!(pack.brute_force);
    assert!(!pack.create_image);
    assert!(!pack.rotate_charts_to_axis);
    assert!(!pack.rotate_charts);
}

#[test]
fn face_predicate_rejects_nan_position_normal_and_uv() {
    let face = [0_u32, 1, 2];
    assert!(face_accepted(&TRI_POSITIONS, None, None, face));

    let nan_positions = [[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert!(!face_accepted(&nan_positions, None, None, face));

    let good_normals = [[0.0_f32, 0.0, 1.0]; 3];
    let nan_normals = [[0.0, 0.0, 1.0], [0.0, f32::NAN, 1.0], [0.0, 0.0, 1.0]];
    assert!(face_accepted(
        &TRI_POSITIONS,
        Some(&good_normals),
        None,
        face
    ));
    assert!(!face_accepted(
        &TRI_POSITIONS,
        Some(&nan_normals),
        None,
        face
    ));

    let good_uvs = [[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]];
    let nan_uvs = [[0.0, 0.0], [0.5, f32::NAN], [1.0, 1.0]];
    assert!(face_accepted(
        &TRI_POSITIONS,
        Some(&good_normals),
        Some(&good_uvs),
        face
    ));
    assert!(!face_accepted(
        &TRI_POSITIONS,
        Some(&good_normals),
        Some(&nan_uvs),
        face
    ));
}

#[test]
fn face_predicate_matches_xatlas_edge_and_area_rules() {
    assert!(face_accepted(&TRI_POSITIONS, None, None, [0, 1, 2]));
    // Repeated consecutive index.
    assert!(!face_accepted(&TRI_POSITIONS, None, None, [0, 0, 1]));
    assert!(!face_accepted(&TRI_POSITIONS, None, None, [2, 2, 0]));
    // Zero-length edge between distinct indices.
    let duplicated = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    assert!(!face_accepted(&duplicated, None, None, [0, 1, 2]));
    // Collinear zero area.
    let collinear = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    assert!(!face_accepted(&collinear, None, None, [0, 1, 2]));
    // Area below FLT_EPSILON rejected; larger area accepted.
    let tiny = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0e-7, 0.0]];
    assert!(!face_accepted(&tiny, None, None, [0, 1, 2]));
    let small = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0e-3, 0.0]];
    assert!(face_accepted(&small, None, None, [0, 1, 2]));
}

/// Prevalidation is stricter than xatlas for infinities: xatlas only rejects
/// NaN positions/normals/UVs, the wrapper rejects NaN and +/-inf before FFI.
#[test]
fn non_finite_positions_are_rejected_before_ffi() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let positions = [[0.0, 0.0, 0.0], [bad, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let error = run_single(&positions, None, None, &TRI_FACES)
            .expect_err("non-finite position must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "got {error:?}"
        );
    }
}

/// NaN and +/-inf normals/UVs return InvalidInput before FFI, including
/// infinities xatlas itself would accept.
#[test]
fn non_finite_normals_and_uvs_are_rejected_before_ffi() {
    let good_normals = [[0.0_f32, 0.0, 1.0]; 3];
    let good_uvs = [[0.0_f32, 0.0]; 3];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut normals = good_normals;
        normals[1][2] = bad;
        let error = run_single(&TRI_POSITIONS, Some(&normals), None, &TRI_FACES)
            .expect_err("non-finite normal must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "got {error:?}"
        );

        let mut uvs = good_uvs;
        uvs[2][0] = bad;
        let error = run_single(&TRI_POSITIONS, None, Some(&uvs), &TRI_FACES)
            .expect_err("non-finite uv must be rejected");
        assert!(
            matches!(error, WgMeshError::InvalidInput(_)),
            "got {error:?}"
        );
    }
}

#[test]
fn single_valid_triangle_produces_normalized_atlas() {
    let output = run_single(&TRI_POSITIONS, None, None, &TRI_FACES).expect("single triangle");
    assert_eq!(output.meshes.len(), 1);
    let mesh = &output.meshes[0];
    assert_eq!(mesh.faces.len(), 1);
    assert!(mesh.chart_count >= 1);
    assert_eq!(output.chart_count, mesh.chart_count);
    assert!(output.atlas_width > 0);
    assert!(output.atlas_height > 0);
    assert!(output.atlas_count >= 1);
    assert!(mesh.vertices.len() >= TRI_POSITIONS.len());
    for vertex in &mesh.vertices {
        assert!(vertex.uv.iter().all(|component| component.is_finite()));
        assert!(
            vertex.uv[0] >= 0.0 && vertex.uv[0] <= 1.0,
            "u out of [0,1]: {}",
            vertex.uv[0]
        );
        assert!(
            vertex.uv[1] >= 0.0 && vertex.uv[1] <= 1.0,
            "v out of [0,1]: {}",
            vertex.uv[1]
        );
    }
    for corner in 0..3 {
        let output_index = mesh.faces[0][corner] as usize;
        assert_eq!(mesh.vertices[output_index].xref, TRI_FACES[0][corner]);
    }
}

/// Defense-in-depth: a zero-chart mesh returned by the wrapper (which the
/// tested build should never produce for an admitted mesh) is rejected by
/// `convert_mesh_output` instead of being emitted as an empty-chart success.
#[test]
fn convert_mesh_output_rejects_zero_chart_mesh() {
    let mesh = xatlas_rs_v2::Mesh {
        index_array: &[],
        chart_array: Vec::new(),
        vertex_array: Vec::new(),
    };
    let input = OwnedMesh {
        positions: TRI_POSITIONS.iter().flatten().copied().collect(),
        normals: None,
        uvs: None,
        indices: TRI_FACES.iter().flatten().copied().collect(),
        face_count: TRI_FACES.len(),
        vertex_count: TRI_POSITIONS.len(),
    };
    let error =
        convert_mesh_output(&mesh, &input, 16, 16).expect_err("zero-chart mesh must be rejected");
    assert!(matches!(error, WgMeshError::XatlasError(_)), "{error:?}");
    assert!(error.to_string().contains("zero charts"), "{error}");
}

/// Every admitted mesh must report at least one chart, and the global chart
/// count equals the sum of per-mesh chart counts (admission invariant used to
/// justify calling `meshes()`).
#[test]
fn multiple_admitted_meshes_each_report_at_least_one_chart() {
    let positions_a = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let positions_b = [[10.0_f32, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0]];
    let faces_mesh: [[u32; 3]; 1] = [[0, 1, 2]];
    let inputs = [
        AtlasInput {
            positions: &positions_a,
            normals: None,
            uvs: None,
            faces: &faces_mesh,
        },
        AtlasInput {
            positions: &positions_b,
            normals: None,
            uvs: None,
            faces: &faces_mesh,
        },
    ];
    let output = run_atlas(&inputs, &ChartOptions::default(), &PackOptions::default())
        .expect("two admitted meshes");
    assert_eq!(1, output.atlas_count);
    assert_eq!(2, output.meshes.len());
    let sum: u32 = output.meshes.iter().map(|mesh| mesh.chart_count).sum();
    assert_eq!(
        sum, output.chart_count,
        "global chart count is per-mesh sum"
    );
    for (index, mesh) in output.meshes.iter().enumerate() {
        assert!(mesh.chart_count >= 1, "mesh {index} must have a chart");
        assert!(!mesh.faces.is_empty());
        assert!(!mesh.vertices.is_empty());
    }
}

#[test]
fn add_mesh_error_mapping_is_explicit_and_has_no_source() {
    let cases = [
        (AddMeshError::Error, "xatlas failed to accept the mesh"),
        (
            AddMeshError::IndexOutOfRange,
            "xatlas rejected a face index outside the vertex buffer",
        ),
        (
            AddMeshError::InvalidFaceVertexCount,
            "xatlas rejected an invalid face vertex count",
        ),
        (
            AddMeshError::InvalidIndexCount,
            "xatlas rejected an index count not divisible by 3",
        ),
    ];
    for (upstream, message) in cases {
        let error = map_add_mesh_error(upstream);
        assert!(matches!(error, WgMeshError::XatlasError(_)), "{error:?}");
        assert_eq!(error.to_string(), format!("xatlas error: {message}"));
        assert!(
            std::error::Error::source(&error).is_none(),
            "AddMeshError does not implement std::error::Error"
        );
    }
}
