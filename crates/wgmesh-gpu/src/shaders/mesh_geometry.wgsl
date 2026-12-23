// Deterministic face and vertex geometry for canonical triangle meshes.
//
// Face geometry follows the reference behavior operation order in f32: cross of
// `(v1 - v0)` and `(v2 - v0)`, area `0.5 * norm(cross)`, normalized cross.
// Zero or non-finite crosses produce zero face normals instead of NaN.
//
// Vertex normals sum unnormalized face crosses over the vertex-to-face CSR row
// in ascending incident face order (the row is canonically sorted ascending).
// When the sum has no valid direction the normalized first incident face cross
// is used; isolated vertices and invalid first crosses yield zero.

struct MeshGeometryParams {
    vertex_count: u32,
    face_count: u32,
    _pad0: u32,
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

fn mesh_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn mesh_vec3_finite(value: vec3<f32>) -> bool {
    return mesh_finite(value.x) && mesh_finite(value.y) && mesh_finite(value.z);
}

fn mesh_has_valid_direction(value: vec3<f32>) -> bool {
    if (!mesh_vec3_finite(value)) {
        return false;
    }
    let length_sq = value.x * value.x + value.y * value.y + value.z * value.z;
    return mesh_finite(length_sq) && length_sq > 0.0;
}

fn mesh_normalize_vec3(value: vec3<f32>) -> vec3<f32> {
    if (!mesh_has_valid_direction(value)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let length_sq = value.x * value.x + value.y * value.y + value.z * value.z;
    let inv_length = 1.0 / sqrt(length_sq);
    let normalized = vec3<f32>(
        value.x * inv_length,
        value.y * inv_length,
        value.z * inv_length
    );
    if (!mesh_vec3_finite(normalized)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return normalized;
}

fn mesh_face_cross(face: vec4<u32>) -> vec3<f32> {
    let v0 = positions[face.x].xyz;
    let v1 = positions[face.y].xyz;
    let v2 = positions[face.z].xyz;
    let e1 = vec3<f32>(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    let e2 = vec3<f32>(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
    return vec3<f32>(
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x
    );
}

@compute @workgroup_size(64)
fn face_geometry(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let face_id = global_id.x;
    if (face_id >= params.face_count) {
        return;
    }
    let cross = mesh_face_cross(faces[face_id]);
    let length_sq = cross.x * cross.x + cross.y * cross.y + cross.z * cross.z;
    let area = 0.5 * sqrt(length_sq);
    let normal = mesh_normalize_vec3(cross);
    crosses[face_id] = vec4<f32>(cross.x, cross.y, cross.z, 0.0);
    areas[face_id] = area;
    normals[face_id] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}

@compute @workgroup_size(64)
fn vertex_normals(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let vertex = global_id.x;
    if (vertex >= params.vertex_count) {
        return;
    }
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
        let cross = mesh_face_cross(faces[face_id]);
        if (!has_first) {
            first_cross = cross;
            has_first = true;
        }
        sum.x = sum.x + cross.x;
        sum.y = sum.y + cross.y;
        sum.z = sum.z + cross.z;
        index = index + 1u;
    }
    var normal = vec3<f32>(0.0, 0.0, 0.0);
    if (mesh_has_valid_direction(sum)) {
        normal = mesh_normalize_vec3(sum);
    } else if (has_first) {
        normal = mesh_normalize_vec3(first_cross);
    }
    vertex_normals_out[vertex] = vec4<f32>(normal.x, normal.y, normal.z, 0.0);
}
