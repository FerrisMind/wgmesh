#![allow(dead_code)]

use wgmesh_core::MeshData;

pub fn sample_mesh() -> MeshData {
    MeshData::new(
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
    .expect("sample mesh is valid")
}

pub fn binary_ply_bytes(big_endian: bool) -> Vec<u8> {
    let format = if big_endian {
        "binary_big_endian"
    } else {
        "binary_little_endian"
    };
    let header = format!(
        "ply\nformat {format} 1.0\n\
         comment handcrafted binary\n\
         element vertex 3\n\
         property float x\n\
         property float y\n\
         property float z\n\
         property uchar red\n\
         element face 1\n\
         property list uchar int vertex_indices\n\
         end_header\n"
    );
    let mut bytes = header.into_bytes();
    let vertices = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    for (index, vertex) in vertices.iter().enumerate() {
        for &coordinate in vertex {
            if big_endian {
                bytes.extend_from_slice(&coordinate.to_be_bytes());
            } else {
                bytes.extend_from_slice(&coordinate.to_le_bytes());
            }
        }
        bytes.push(index as u8 * 10);
    }
    bytes.push(3u8);
    for index in 0..3i32 {
        if big_endian {
            bytes.extend_from_slice(&index.to_be_bytes());
        } else {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
    }
    bytes
}

pub fn binary_stl_bytes(triangles: &[[[f32; 3]; 3]], header: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0u8; 80];
    let length = header.len().min(80);
    bytes[..length].copy_from_slice(&header[..length]);
    let count = u32::try_from(triangles.len()).expect("triangle count fits in u32");
    bytes.extend_from_slice(&count.to_le_bytes());
    for triangle in triangles {
        for _ in 0..3 {
            bytes.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for vertex in triangle {
            for coordinate in vertex {
                bytes.extend_from_slice(&coordinate.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    bytes
}

pub fn two_triangles() -> [[[f32; 3]; 3]; 2] {
    [
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
    ]
}

pub fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

pub fn temp_path(name: &str, file_name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let directory = std::env::temp_dir().join(format!("wgmesh-io-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("create temp directory");
    let path = directory.join(file_name);
    (directory, path)
}
