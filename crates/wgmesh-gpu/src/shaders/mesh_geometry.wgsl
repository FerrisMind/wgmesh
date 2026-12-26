// Deterministic face and vertex geometry for canonical triangle meshes.
//
// Face geometry follows the reference operation order in f32: cross of
// `(v1 - v0)` and `(v2 - v0)` with fused multiply-add, area
// `0.5 * sqrt(norm2)`, and normalized cross using the exact reference
// reciprocal-square-root model, including the subnormal scaling and
// special-value paths. `norm2` uses the reference order
// `fma(z, z, fma(x, x, y * y))`.
//
// All float operations route through the shared portable exact arithmetic
// fragment (`xm_*`) prepended by the host: guarded held fast paths for normal
// ranges, exact integer fallbacks for subnormal/extreme/special inputs, and
// bitwise sign operations so every adapter and backend produce identical bits.
//
// Zero or non-finite crosses produce zero face normals instead of NaN.
//
// Vertex normals sum unnormalized face crosses over the vertex-to-face CSR row
// in ascending incident face order (the row is canonically sorted ascending)
// with exact sequential componentwise f32 additions, then normalize with the
// same exact `rsqrtf` model and norm2 order. When the sum has no valid
// direction the raw (unnormalized) first incident face cross is used if it
// has a valid direction; isolated vertices and invalid first crosses yield
// zero.

struct MeshGeometryParams {
    vertex_count: u32,
    face_count: u32,
    // Runtime-loaded zero bits, supplied as +0.0 by the host. Held arithmetic
    // helpers XOR with this word to block compiler folding/reassociation.
    zero: f32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MeshGeometryParams;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<vec4<u32>>;

// face_geometry outputs
@group(0) @binding(3) var<storage, read_write> crosses: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> areas: array<f32>;
@group(0) @binding(5) var<storage, read_write> normals: array<vec4<f32>>;

// vertex_normals inputs/output
@group(0) @binding(6) var<storage, read> vert2face_offsets: array<u32>;
@group(0) @binding(7) var<storage, read> vert2face_indices: array<u32>;
@group(0) @binding(8) var<storage, read_write> vertex_normals_out: array<vec4<f32>>;

fn mesh_vec3_finite(value: vec3<f32>) -> bool {
    return xm_is_finite(value.x) && xm_is_finite(value.y) && xm_is_finite(value.z);
}

// `norm2(x, y, z) = fma(z, z, fma(x, x, y * y))` in reference order.
fn mesh_norm_sq(value: vec3<f32>, z: u32) -> f32 {
    let y_sq = xm_mul(value.y, value.y, z);
    let xy_sq = xm_fma(value.x, value.x, y_sq, z);
    return xm_fma(value.z, value.z, xy_sq, z);
}

fn mesh_has_valid_direction(value: vec3<f32>, z: u32) -> bool {
    if (!mesh_vec3_finite(value)) {
        return false;
    }
    let length_sq = mesh_norm_sq(value, z);
    let bits = bitcast<u32>(length_sq);
    return bits != 0u && bits < 0x7f800000u;
}

fn mesh_normalize_vec3(value: vec3<f32>, z: u32) -> vec3<f32> {
    if (!mesh_has_valid_direction(value, z)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let length_sq = mesh_norm_sq(value, z);
    let length_bits = bitcast<u32>(length_sq);
    if (length_bits == 0u || length_bits >= 0x7f800000u) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let inv_length = xm_rsqrtf(length_sq);
    let normalized = vec3<f32>(
        xm_mul(value.x, inv_length, z),
        xm_mul(value.y, inv_length, z),
        xm_mul(value.z, inv_length, z)
    );
    if (!mesh_vec3_finite(normalized)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return normalized;
}

fn mesh_face_cross(face: vec4<u32>, z: u32) -> vec3<f32> {
    let v0 = positions[face.x].xyz;
    let v1 = positions[face.y].xyz;
    let v2 = positions[face.z].xyz;
    let e1 = vec3<f32>(
        xm_sub(v1.x, v0.x, z),
        xm_sub(v1.y, v0.y, z),
        xm_sub(v1.z, v0.z, z)
    );
    let e2 = vec3<f32>(
        xm_sub(v2.x, v0.x, z),
        xm_sub(v2.y, v0.y, z),
        xm_sub(v2.z, v0.z, z)
    );
    let nx = xm_fma(e1.y, e2.z, xm_bneg(xm_mul(e1.z, e2.y, z)), z);
    let ny = xm_fma(e1.z, e2.x, xm_bneg(xm_mul(e1.x, e2.z, z)), z);
    let nz = xm_fma(e1.x, e2.y, xm_bneg(xm_mul(e1.y, e2.x, z)), z);
    return vec3<f32>(nx, ny, nz);
}

@compute @workgroup_size(64)
fn face_geometry(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    let cross = mesh_face_cross(faces[face_id], z);
    let length_sq = mesh_norm_sq(cross, z);
    let area = xm_mul(0.5, xm_sqrt(length_sq, z), z);
    let normal = mesh_normalize_vec3(cross, z);
    crosses[face_id] = vec4<f32>(cross.x, cross.y, cross.z, 0.0);
    areas[face_id] = area;
    normals[face_id] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}

@compute @workgroup_size(64)
fn vertex_normals(@builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>) {
    let vertex = global_id.x + global_id.y * grid.x * 64u;
    if (vertex >= params.vertex_count) {
        return;
    }
    let z = bitcast<u32>(params.zero);
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    var first_cross = vec3<f32>(0.0, 0.0, 0.0);
    var has_first = false;
    let start = vert2face_offsets[vertex];
    let end = vert2face_offsets[vertex + 1u];
    var index = start;
    loop {
        if (index >= end) {
            break;
        }
        let face_id = vert2face_indices[index];
        let cross = mesh_face_cross(faces[face_id], z);
        if (!has_first) {
            first_cross = cross;
            has_first = true;
        }
        sum.x = xm_add(sum.x, cross.x, z);
        sum.y = xm_add(sum.y, cross.y, z);
        sum.z = xm_add(sum.z, cross.z, z);
        index = index + 1u;
    }
    var normal = vec3<f32>(0.0, 0.0, 0.0);
    if (mesh_has_valid_direction(sum, z)) {
        normal = mesh_normalize_vec3(sum, z);
    } else if (has_first && mesh_has_valid_direction(first_cross, z)) {
        normal = first_cross;
    }
    vertex_normals_out[vertex] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}
