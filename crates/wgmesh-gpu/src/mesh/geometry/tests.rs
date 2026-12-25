use super::*;
use crate::mesh::GpuMeshData;
use crate::mesh::connectivity::build_vert2face;
use crate::tests::gpu::shared_gpu_context;
use wgmesh_core::cu_math::rsqrtf;
use wgmesh_core::{MeshData, WgMeshError};

fn gpu_context() -> Option<GpuContext> {
    shared_gpu_context()
}

#[test]
fn empty_vec4_outputs_are_bindably_sized_and_zeroed() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let empty = GpuMeshData::upload(&ctx, &MeshData::default()).expect("empty upload");

    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &empty).expect("face");
    assert!(face.crosses.size() >= 16);
    assert!(face.normals.size() >= 16);
    assert!(face.areas.size() >= 4);
    assert_eq!(
        pool.readback::<u32>(&face.crosses, 4).expect("crosses"),
        vec![0; 4]
    );

    let vert2face = build_vert2face(&ctx, &mut pool, &mut cache, &empty).expect("vert2face");
    let (vertex_normals, _) =
        build_vertex_normals(&ctx, &mut pool, &mut cache, &empty, &vert2face.csr)
            .expect("vertex normals");
    assert!(vertex_normals.size() >= 16);
    assert_eq!(
        pool.readback::<u32>(&vertex_normals, 4)
            .expect("vertex normals readback"),
        vec![0; 4]
    );

    let geometry = build_geometry(&ctx, &mut pool, &mut cache, &empty).expect("geometry");
    assert!(geometry.face.crosses.size() >= 16);
    assert!(geometry.face.normals.size() >= 16);
    assert!(geometry.face.areas.size() >= 4);
    assert!(geometry.vertex_normals.size() >= 16);
    assert_eq!(geometry.passes.dispatches(), 0);

    let isolated = GpuMeshData::upload(
        &ctx,
        &MeshData::new(vec![[0.0; 3]; 3], Vec::new()).expect("isolated mesh"),
    )
    .expect("isolated upload");
    let face_only = build_face_geometry(&ctx, &mut pool, &mut cache, &isolated)
        .expect("isolated face geometry");
    assert!(face_only.crosses.size() >= 16);
    assert!(face_only.normals.size() >= 16);
    assert!(face_only.areas.size() >= 4);
    let isolated_geometry =
        build_geometry(&ctx, &mut pool, &mut cache, &isolated).expect("isolated geometry");
    assert!(isolated_geometry.face.crosses.size() >= 16);
    assert!(isolated_geometry.face.normals.size() >= 16);
    assert!(isolated_geometry.face.areas.size() >= 4);
    assert!(isolated_geometry.vertex_normals.size() >= 16);
}

#[test]
fn geometry_helpers_reject_faces_without_vertices() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let mesh = GpuMeshData::from_buffers(
        pool.upload(&[0u32]).expect("positions"),
        pool.upload(&[[0u32, 1, 2, 0]]).expect("faces"),
        0,
        1,
    )
    .expect("from_buffers");
    let err = match build_face_geometry(&ctx, &mut pool, &mut cache, &mesh) {
        Ok(_) => panic!("faces without vertices must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
    let err = match build_geometry(&ctx, &mut pool, &mut cache, &mesh) {
        Ok(_) => panic!("faces without vertices must fail"),
        Err(err) => err,
    };
    assert!(matches!(err, WgMeshError::InvalidInput(_)), "{err}");
}

fn next_u32(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 32) as u32
}

fn random_coord(state: &mut u64) -> f32 {
    let bits = next_u32(state);
    let sign = (bits & 1) << 31;
    let exponent = 120 + ((bits >> 1) % 14);
    let mantissa = next_u32(state) & 0x007f_ffff;
    f32::from_bits(sign | (exponent << 23) | mantissa)
}

fn cpu_cross(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> [f32; 3] {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    [
        e1[1].mul_add(e2[2], -(e1[2] * e2[1])),
        e1[2].mul_add(e2[0], -(e1[0] * e2[2])),
        e1[0].mul_add(e2[1], -(e1[1] * e2[0])),
    ]
}

fn cpu_norm_sq(value: [f32; 3]) -> f32 {
    let y_sq = value[1] * value[1];
    let xy_sq = value[0].mul_add(value[0], y_sq);
    value[2].mul_add(value[2], xy_sq)
}

fn cpu_valid_direction(value: [f32; 3]) -> bool {
    if !value.iter().all(|component| component.is_finite()) {
        return false;
    }
    let norm_sq = cpu_norm_sq(value);
    norm_sq.is_finite() && norm_sq > 0.0
}

fn cpu_normalize(value: [f32; 3]) -> [f32; 3] {
    if !cpu_valid_direction(value) {
        return [0.0; 3];
    }
    let inv_length = rsqrtf(cpu_norm_sq(value));
    let normalized = [
        value[0] * inv_length,
        value[1] * inv_length,
        value[2] * inv_length,
    ];
    if !normalized.iter().all(|component| component.is_finite()) {
        return [0.0; 3];
    }
    normalized
}

fn cpu_face_geometry(mesh: &MeshData) -> Vec<([f32; 3], f32, [f32; 3])> {
    mesh.faces()
        .iter()
        .map(|face| {
            let cross = cpu_cross(
                mesh.positions()[face[0] as usize],
                mesh.positions()[face[1] as usize],
                mesh.positions()[face[2] as usize],
            );
            let area = 0.5 * cpu_norm_sq(cross).sqrt();
            let normal = cpu_normalize(cross);
            (cross, area, normal)
        })
        .collect()
}

fn cpu_vertex_normals(mesh: &MeshData) -> Vec<[f32; 3]> {
    let crosses: Vec<[f32; 3]> = mesh
        .faces()
        .iter()
        .map(|face| {
            cpu_cross(
                mesh.positions()[face[0] as usize],
                mesh.positions()[face[1] as usize],
                mesh.positions()[face[2] as usize],
            )
        })
        .collect();
    (0..mesh.num_vertices())
        .map(|vertex| {
            let vertex = vertex as u32;
            let mut sum = [0.0_f32; 3];
            let mut first_cross = None;
            for (face_index, face) in mesh.faces().iter().enumerate() {
                if face.contains(&vertex) {
                    let cross = crosses[face_index];
                    if first_cross.is_none() {
                        first_cross = Some(cross);
                    }
                    sum[0] += cross[0];
                    sum[1] += cross[1];
                    sum[2] += cross[2];
                }
            }
            if cpu_valid_direction(sum) {
                cpu_normalize(sum)
            } else if let Some(first) = first_cross
                && cpu_valid_direction(first)
            {
                first
            } else {
                [0.0; 3]
            }
        })
        .collect()
}

fn assert_vec3_bits(actual: [f32; 3], expected: [f32; 3], label: &str) {
    for axis in 0..3 {
        assert_eq!(
            actual[axis].to_bits(),
            expected[axis].to_bits(),
            "{label}[{axis}]: got {:?} (0x{:08x}), expected {:?} (0x{:08x})",
            actual[axis],
            actual[axis].to_bits(),
            expected[axis],
            expected[axis].to_bits()
        );
    }
}

fn discriminating_mesh() -> MeshData {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let positions: Vec<[f32; 3]> = (0..32)
        .map(|_| {
            [
                random_coord(&mut state),
                random_coord(&mut state),
                random_coord(&mut state),
            ]
        })
        .collect();
    let mut faces = Vec::new();
    while faces.len() < 48 {
        let i = next_u32(&mut state) % positions.len() as u32;
        let j = next_u32(&mut state) % positions.len() as u32;
        let k = next_u32(&mut state) % positions.len() as u32;
        if i == j || j == k || i == k {
            continue;
        }
        faces.push([i, j, k]);
    }
    MeshData::new(positions, faces).expect("discriminating mesh")
}

#[test]
fn face_geometry_matches_exact_cumesh_arithmetic() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = discriminating_mesh();
    let positions = mesh.positions();

    // The fixture must actually exercise fused-vs-split cross rounding and
    // raw reciprocal-square-root-vs-correctly-rounded normalization.
    let mut split_differences = 0usize;
    let mut rounded_rsqrt_differences = 0usize;
    for face in mesh.faces() {
        let p0 = positions[face[0] as usize];
        let p1 = positions[face[1] as usize];
        let p2 = positions[face[2] as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fused = e1[1].mul_add(e2[2], -(e1[2] * e2[1]));
        let product = std::hint::black_box(e1[1] * e2[2]);
        let other = std::hint::black_box(e1[2] * e2[1]);
        let split = product - other;
        if fused.to_bits() != split.to_bits() {
            split_differences += 1;
        }
        let cross = cpu_cross(p0, p1, p2);
        let norm_sq = cpu_norm_sq(cross);
        if norm_sq.is_finite() && norm_sq > 0.0 {
            let raw = rsqrtf(norm_sq);
            let rounded = 1.0 / norm_sq.sqrt();
            if raw.to_bits() != rounded.to_bits() {
                rounded_rsqrt_differences += 1;
            }
        }
    }
    assert!(
        split_differences > 0,
        "fixture must expose FMA contract order"
    );
    assert!(
        rounded_rsqrt_differences > 0,
        "fixture must expose raw MUFU.RSQ vs correctly rounded rsqrt"
    );

    let gpu_mesh = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("face geometry");
    let face_count = mesh.num_faces();
    let crosses = pool
        .readback::<[f32; 4]>(&face.crosses, face_count)
        .expect("crosses readback");
    let areas = pool
        .readback::<f32>(&face.areas, face_count)
        .expect("areas readback");
    let normals = pool
        .readback::<[f32; 4]>(&face.normals, face_count)
        .expect("normals readback");

    let expected = cpu_face_geometry(&mesh);
    for face_index in 0..face_count {
        let (cross, area, normal) = expected[face_index];
        assert_vec3_bits(
            [
                crosses[face_index][0],
                crosses[face_index][1],
                crosses[face_index][2],
            ],
            cross,
            &format!("face {face_index} cross"),
        );
        assert_eq!(crosses[face_index][3].to_bits(), 0);
        assert_eq!(
            areas[face_index].to_bits(),
            area.to_bits(),
            "face {face_index} area: got {:?}, expected {:?}",
            areas[face_index],
            area
        );
        assert_vec3_bits(
            [
                normals[face_index][0],
                normals[face_index][1],
                normals[face_index][2],
            ],
            normal,
            &format!("face {face_index} normal"),
        );
        assert_eq!(normals[face_index][3].to_bits(), 0);
    }

    // Degenerate collinear and repeated-vertex faces produce zero crosses and
    // zero normals while staying finite.
    let degenerate = MeshData::new(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        vec![[0, 1, 2], [0, 0, 1]],
    )
    .expect("degenerate mesh");
    let gpu_degenerate = GpuMeshData::upload(&ctx, &degenerate).expect("degenerate upload");
    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &gpu_degenerate)
        .expect("degenerate face geometry");
    let normals = pool
        .readback::<[f32; 4]>(&face.normals, 2)
        .expect("degenerate normals");
    let areas = pool
        .readback::<f32>(&face.areas, 2)
        .expect("degenerate areas");
    for normal in &normals {
        assert_eq!(normal, &[0.0, 0.0, 0.0, 0.0]);
    }
    assert_eq!(areas, vec![0.0, 0.0]);
}

#[test]
fn face_cross_fma_matches_cpu_mul_add_on_probe_values() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut triples = Vec::new();
    while triples.len() < 48 {
        let a = random_coord(&mut state);
        let b = random_coord(&mut state);
        let c = random_coord(&mut state);
        let fused = a.mul_add(b, c);
        let product = std::hint::black_box(a * b);
        let split = std::hint::black_box(product + c);
        if fused.to_bits() != split.to_bits() && fused.is_finite() {
            triples.push((a, b, c));
        }
    }
    // Curated cancellation, overflow-cancellation, subnormal and signed-zero
    // cases in addition to the fused-vs-split random checks.
    triples.extend([
        (1.5, 2.0, -3.0),
        (
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0x3f7f_ffff),
            -1.0,
        ),
        (f32::MAX, 2.0, -f32::MAX),
        (f32::MAX, f32::MAX, 0.0),
        (f32::MIN_POSITIVE, 0.5, 0.0),
        (f32::from_bits(0x0000_0001), 2.0, 0.0),
        (f32::from_bits(0x0000_0001), 0.5, 0.0),
        (
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x3f80_0001),
            -f32::from_bits(0x007f_ffff),
        ),
        (-0.0, 1.5, -0.0),
        (-0.0, 1.5, 0.0),
    ]);
    let mut positions = vec![[0.0_f32; 3]];
    let mut faces = Vec::new();
    for (a, b, c) in &triples {
        let v1 = positions.len() as u32;
        positions.push([0.0, *a, 1.0]);
        let v2 = positions.len() as u32;
        positions.push([0.0, -c, *b]);
        faces.push([0, v1, v2]);
    }
    let mesh = MeshData::new(positions, faces).expect("fma probe mesh");
    let gpu_mesh = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("face geometry");
    let crosses = pool
        .readback::<[f32; 4]>(&face.crosses, triples.len())
        .expect("crosses readback");
    for (index, (a, b, c)) in triples.iter().enumerate() {
        let expected_fused = a.mul_add(*b, *c);
        assert_eq!(
            crosses[index][0].to_bits(),
            expected_fused.to_bits(),
            "probe {index}: fma({a}, {b}, {c}) got {} (0x{:08x}), expected {} (0x{:08x})",
            crosses[index][0],
            crosses[index][0].to_bits(),
            expected_fused,
            expected_fused.to_bits()
        );
        let expected_cross = cpu_cross([0.0, 0.0, 0.0], [0.0, *a, 1.0], [0.0, -c, *b]);
        assert_vec3_bits(
            [crosses[index][0], crosses[index][1], crosses[index][2]],
            expected_cross,
            &format!("probe {index} cross"),
        );
    }
}

#[test]
fn subnormal_cross_components_and_normals_match_cpu_bits() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let a = f32::from_bits(0x007f_ffff);
    let b = f32::from_bits(0x3f80_0001);
    let tiny = f32::from_bits(53 << 23); // 2^-74: squared norm is subnormal
    let mesh = MeshData::new(
        vec![
            // Shared base vertex.
            [0.0, 0.0, 0.0],
            // x component: fma(a, b, -a) cancels to subnormal 0x00000001.
            [0.0, a, 1.0],
            [0.0, a, b],
            // y component uses the same subnormal cancellation.
            [1.0, 0.0, a],
            [b, 0.0, a],
            // z component uses the same subnormal cancellation.
            [a, 1.0, 0.0],
            [a, b, 0.0],
            // Subnormal cross whose squared norm is subnormal.
            [1.0, 0.0, 0.0],
            [0.0, tiny, 0.0],
        ],
        vec![[0, 1, 2], [0, 3, 4], [0, 5, 6], [0, 7, 8]],
    )
    .expect("subnormal probe mesh");
    let expected_faces = cpu_face_geometry(&mesh);
    let expected_vertices = cpu_vertex_normals(&mesh);
    let gpu_mesh = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("face geometry");
    let crosses = pool
        .readback::<[f32; 4]>(&face.crosses, mesh.num_faces())
        .expect("crosses readback");
    let areas = pool
        .readback::<f32>(&face.areas, mesh.num_faces())
        .expect("areas readback");
    let normals = pool
        .readback::<[f32; 4]>(&face.normals, mesh.num_faces())
        .expect("normals readback");
    for face_index in 0..mesh.num_faces() {
        let (cross, area, normal) = expected_faces[face_index];
        assert_vec3_bits(
            [
                crosses[face_index][0],
                crosses[face_index][1],
                crosses[face_index][2],
            ],
            cross,
            &format!("subnormal face {face_index} cross"),
        );
        assert_eq!(
            areas[face_index].to_bits(),
            area.to_bits(),
            "subnormal face {face_index} area: got {:?} (0x{:08x}), expected {:?} (0x{:08x})",
            areas[face_index],
            areas[face_index].to_bits(),
            area,
            area.to_bits()
        );
        assert_vec3_bits(
            [
                normals[face_index][0],
                normals[face_index][1],
                normals[face_index][2],
            ],
            normal,
            &format!("subnormal face {face_index} normal"),
        );
    }
    let vert2face = build_vert2face(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("vert2face");
    let (vertex_normals, _) =
        build_vertex_normals(&ctx, &mut pool, &mut cache, &gpu_mesh, &vert2face.csr)
            .expect("vertex normals");
    let actual_vertices = pool
        .readback::<[f32; 4]>(&vertex_normals, mesh.num_vertices())
        .expect("vertex normals readback");
    for vertex in 0..mesh.num_vertices() {
        assert_vec3_bits(
            [
                actual_vertices[vertex][0],
                actual_vertices[vertex][1],
                actual_vertices[vertex][2],
            ],
            expected_vertices[vertex],
            &format!("subnormal vertex {vertex} normal"),
        );
    }
}

#[test]
fn face_geometry_raw_rsqrt_and_sqrt_match_reference_across_segments() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mut covered = [false; 128];
    let mut values = Vec::new();
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut attempts = 0usize;
    while covered.iter().any(|covered| !covered) && attempts < 200_000 {
        let state_bits = next_u32(&mut state);
        let exponent = 64 + (state_bits % 127);
        let mantissa = next_u32(&mut state) & 0x007f_ffff;
        let value = f32::from_bits((exponent << 23) | mantissa);
        let norm_sq = value * value;
        if norm_sq.is_finite() && norm_sq > 0.0 {
            let bits = norm_sq.to_bits();
            let norm_exp = (bits >> 23) & 0xff;
            if norm_exp != 0 && norm_exp != 0xff {
                let odd = 1 - (norm_exp & 1);
                let segment = (bits & 0x007f_ffff) >> 17;
                let key = ((odd as usize) << 6) | segment as usize;
                if !covered[key] {
                    covered[key] = true;
                    values.push(value);
                }
            }
        }
        attempts += 1;
    }
    assert!(
        covered.iter().all(|covered| *covered),
        "fixture must cover all 128 MUFU.RSQ parity/segment tables, missing {:?}",
        covered
            .iter()
            .enumerate()
            .filter_map(|(index, covered)| (!covered).then_some(index))
            .collect::<Vec<_>>()
    );
    // Exact powers, neighboring mantissas, sign symmetry, extreme normals and
    // subnormal norm-squared products.
    for value in [
        1.0_f32,
        -1.0,
        2.0,
        -2.0,
        0.5,
        f32::from_bits(0x3f7f_ffff),
        f32::from_bits(0x3f80_0001),
        f32::from_bits(0x3fb5_04f3),
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        f32::from_bits(63 << 23),
        -f32::from_bits(63 << 23),
        f32::from_bits((63 << 23) | 0x0012_3456),
        f32::from_bits((63 << 23) | 0x007f_ffff),
        f32::from_bits((62 << 23) | 0x0040_0000),
        f32::from_bits(53 << 23),
        f32::from_bits((53 << 23) | 0x001f_ffff),
    ] {
        values.push(value);
    }

    let mut positions = vec![[0.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let mut faces = Vec::new();
    for &value in &values {
        let vertex = positions.len() as u32;
        positions.push([0.0, 0.0, value]);
        faces.push([0, 1, vertex]);
    }
    let mesh = MeshData::new(positions, faces).expect("rsqrt probe mesh");
    let gpu_mesh = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let face = build_face_geometry(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("face geometry");
    let face_count = values.len();
    let areas = pool
        .readback::<f32>(&face.areas, face_count)
        .expect("areas readback");
    let normals = pool
        .readback::<[f32; 4]>(&face.normals, face_count)
        .expect("normals readback");

    for (index, &value) in values.iter().enumerate() {
        let cross = cpu_cross([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, value]);
        let norm_sq = cpu_norm_sq(cross);
        let expected_area = 0.5 * norm_sq.sqrt();
        let expected_normal = cpu_normalize(cross);
        assert_eq!(
            areas[index].to_bits(),
            expected_area.to_bits(),
            "value {value:?} (0x{:08x}) area: got {:?} (0x{:08x}), expected {:?} (0x{:08x})",
            value.to_bits(),
            areas[index],
            areas[index].to_bits(),
            expected_area,
            expected_area.to_bits()
        );
        assert_vec3_bits(
            [normals[index][0], normals[index][1], normals[index][2]],
            expected_normal,
            &format!("value {value:?} (0x{:08x}) normal", value.to_bits()),
        );
    }
}

fn vertex_fallback_mesh() -> MeshData {
    // Vertex 0: three incident faces with a non-canceling sum.
    // Vertices 5, 6, 7: two opposite faces cancel; fallback to first cross.
    // Vertex 8: only degenerate collinear face; first cross invalid -> zero.
    // Vertex 11: isolated -> zero.
    MeshData::new(
        vec![
            [0.123_456_7, -0.765_432_1, 0.314_159_3],
            [1.234_567, 0.987_654, -0.345_678],
            [-0.777_777, 2.345_678, 1.111_111],
            [0.333_337, 1.397_531, 2.641_271],
            [0.666_671, -1.701_233, 0.571_249],
            [5.25, 1.125, 2.75],
            [5.75, 1.375, 2.25],
            [4.5, 1.75, 3.25],
            [-4.0, 0.5, 1.5],
            [-3.5, 0.75, 1.75],
            [-3.0, 1.0, 2.0],
            [-2.5, 3.5, -1.25],
        ],
        vec![
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [5, 6, 7],
            [5, 7, 6],
            [8, 9, 10],
        ],
    )
    .expect("vertex fallback mesh")
}

#[test]
fn vertex_normals_match_exact_arithmetic_and_fallback_rules() {
    let Some(ctx) = gpu_context() else {
        return;
    };
    let mesh = vertex_fallback_mesh();
    let positions = mesh.positions();
    let cancel_a = cpu_cross(positions[5], positions[6], positions[7]);
    let cancel_b = cpu_cross(positions[5], positions[7], positions[6]);
    for axis in 0..3 {
        assert_eq!(
            cancel_a[axis] + cancel_b[axis],
            0.0,
            "canceling crosses must sum to zero"
        );
    }
    let expected = cpu_vertex_normals(&mesh);
    let fallback = cancel_a;
    assert!(
        fallback.iter().any(|component| *component != 0.0),
        "first incident cross must have a valid direction"
    );
    assert_vec3_bits(expected[5], fallback, "expected fallback normal");
    assert_eq!(expected[8], [0.0; 3], "degenerate first cross yields zero");
    assert_eq!(expected[11], [0.0; 3], "isolated vertex yields zero");

    let gpu_mesh = GpuMeshData::upload(&ctx, &mesh).expect("upload");
    let mut pool = BufferPool::from_context(&ctx).expect("pool");
    let mut cache = PipelineCache::new(ctx.device().expect("device"));
    let vert2face = build_vert2face(&ctx, &mut pool, &mut cache, &gpu_mesh).expect("vert2face");
    let (vertex_normals, _) =
        build_vertex_normals(&ctx, &mut pool, &mut cache, &gpu_mesh, &vert2face.csr)
            .expect("vertex normals");
    let actual = pool
        .readback::<[f32; 4]>(&vertex_normals, mesh.num_vertices())
        .expect("vertex normals readback");
    for vertex in 0..mesh.num_vertices() {
        assert_vec3_bits(
            [actual[vertex][0], actual[vertex][1], actual[vertex][2]],
            expected[vertex],
            &format!("vertex {vertex} normal"),
        );
        assert_eq!(actual[vertex][3].to_bits(), 0);
    }
    assert_eq!(
        [
            actual[8][0].to_bits(),
            actual[8][1].to_bits(),
            actual[8][2].to_bits()
        ],
        [0, 0, 0]
    );
    assert_eq!(
        [
            actual[11][0].to_bits(),
            actual[11][1].to_bits(),
            actual[11][2].to_bits()
        ],
        [0, 0, 0]
    );
}
