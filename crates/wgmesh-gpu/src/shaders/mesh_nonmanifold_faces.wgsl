// Non-manifold face selection.
//
// Operates on the valid-face mesh (distinct vertex indices, compacted in input
// order). For every face and each of its three edges, count incident faces with
// a smaller face id by walking the ascending `edge2face` row. A face is removed
// when any edge already has at least two earlier incident faces, so the first
// two faces per edge in ascending face-id order survive.

struct NonManifoldParams {
    face_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: NonManifoldParams;
@group(0) @binding(1) var<storage, read> face2edge: array<u32>;
@group(0) @binding(2) var<storage, read> edge2face_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> edge2face_indices: array<u32>;
@group(0) @binding(4) var<storage, read_write> keep_flags: array<u32>;

@compute @workgroup_size(64)
fn non_manifold_keep(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let face_id = global_id.x + global_id.y * grid.x * 64u;
    if (face_id >= params.face_count) {
        return;
    }
    var keep = 1u;
    var local = 0u;
    loop {
        if (local >= 3u) {
            break;
        }
        let edge_id = face2edge[face_id * 3u + local];
        let start = edge2face_offsets[edge_id];
        let end = edge2face_offsets[edge_id + 1u];
        var earlier = 0u;
        var cursor = start;
        loop {
            if (cursor >= end) {
                break;
            }
            let other = edge2face_indices[cursor];
            if (other >= face_id) {
                break;
            }
            earlier = earlier + 1u;
            if (earlier >= 2u) {
                keep = 0u;
                break;
            }
            cursor = cursor + 1u;
        }
        if (keep == 0u) {
            break;
        }
        local = local + 1u;
    }
    keep_flags[face_id] = keep;
}
