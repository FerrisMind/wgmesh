//! Wavefront OBJ triangle mesh reader and writer.

use std::fmt::Write as _;
use wgmesh_core::ErrorDetail;

use wgmesh_core::{MeshData, Result, WgMeshError};

/// Per-corner texture coordinates loaded from an OBJ file.
///
/// `texcoords` follows `vt` order and `face_uv_indices` holds one index into
/// `texcoords` for each face corner, in [`MeshData::faces`] corner order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjUvs {
    /// Texture coordinates in `vt` file order, keeping the first two
    /// components of each `vt` line.
    pub texcoords: Vec<[f32; 2]>,
    /// Texture-coordinate indices, one triple per face.
    pub face_uv_indices: Vec<[u32; 3]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseMode {
    Geometry,
    WithUvs,
}

struct ParsedObj {
    mesh: MeshData,
    texcoords: Vec<[f32; 2]>,
    face_uv_indices: Vec<[u32; 3]>,
}

pub(crate) fn parse(bytes: &[u8]) -> Result<MeshData> {
    Ok(parse_impl(bytes, ParseMode::Geometry)?.mesh)
}

pub(crate) fn parse_with_uvs(bytes: &[u8]) -> Result<(MeshData, ObjUvs)> {
    let parsed = parse_impl(bytes, ParseMode::WithUvs)?;
    let uvs = ObjUvs {
        texcoords: parsed.texcoords,
        face_uv_indices: parsed.face_uv_indices,
    };
    Ok((parsed.mesh, uvs))
}

fn parse_impl(bytes: &[u8], mode: ParseMode) -> Result<ParsedObj> {
    let text = std::str::from_utf8(bytes).map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            format!("OBJ input is not valid UTF-8: {error}"),
            error,
        ))
    })?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut texcoords: Vec<[f32; 2]> = Vec::new();
    let mut face_uvs: Vec<[u32; 3]> = Vec::new();
    let mut normals = 0usize;
    let mut corners: Vec<(i64, Option<i64>, Option<i64>)> = Vec::with_capacity(3);

    for (line_index, raw_line) in text.lines().enumerate() {
        let line_number = line_index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_ascii_whitespace();
        let Some(keyword) = tokens.next() else {
            continue;
        };
        match keyword {
            "v" => {
                let mut coordinates = [0.0f32; 3];
                for coordinate in &mut coordinates {
                    let token = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "line {line_number}: OBJ vertex has fewer than 3 coordinates"
                        )))
                    })?;
                    *coordinate = parse_f32(token, line_number, "vertex coordinate")?;
                }
                // An optional fourth homogeneous coordinate is accepted and ignored.
                if let Some(token) = tokens.next() {
                    parse_f32(token, line_number, "vertex coordinate")?;
                }
                if tokens.next().is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ vertex has more than 4 coordinates"
                    ))));
                }
                positions.push(coordinates);
            }
            "f" => {
                corners.clear();
                let mut corner_count = 0usize;
                for token in tokens {
                    corner_count += 1;
                    if corner_count > 3 {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "line {line_number}: OBJ faces must be triangles, found more than 3 vertices"
                        ))));
                    }
                    corners.push(parse_face_corner(token, line_number)?);
                }
                if corner_count != 3 {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ faces must be triangles, found {corner_count} vertices"
                    ))));
                }
                let mut face = [0u32; 3];
                for (slot, &(raw_vertex, _, raw_normal)) in corners.iter().enumerate() {
                    face[slot] = resolve_index(raw_vertex, positions.len(), line_number)?;
                    if let Some(raw_normal) = raw_normal {
                        resolve_index(raw_normal, normals, line_number)?;
                    }
                }
                if mode == ParseMode::WithUvs {
                    let mut face_uv = [0u32; 3];
                    for (slot, &(_, raw_texcoord, _)) in corners.iter().enumerate() {
                        let raw_texcoord = raw_texcoord.ok_or_else(|| {
                            WgMeshError::InvalidInput(ErrorDetail::new(format!(
                                "line {line_number}: OBJ face corner is missing a texture index"
                            )))
                        })?;
                        face_uv[slot] = resolve_index(raw_texcoord, texcoords.len(), line_number)?;
                    }
                    face_uvs.push(face_uv);
                }
                faces.push(face);
            }
            "vn" => {
                for _ in 0..3 {
                    let token = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "line {line_number}: OBJ normal has fewer than 3 components"
                        )))
                    })?;
                    parse_f32(token, line_number, "normal component")?;
                }
                if tokens.next().is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ normal has more than 3 components"
                    ))));
                }
                normals += 1;
            }
            "vt" if mode == ParseMode::WithUvs => {
                let u = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ texture coordinate has fewer than 2 components"
                    )))
                })?;
                let v = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ texture coordinate has fewer than 2 components"
                    )))
                })?;
                let u = parse_f32(u, line_number, "texture coordinate")?;
                let v = parse_f32(v, line_number, "texture coordinate")?;
                // An optional third component is accepted and ignored.
                if let Some(token) = tokens.next() {
                    parse_f32(token, line_number, "texture coordinate")?;
                }
                if tokens.next().is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {line_number}: OBJ texture coordinate has more than 3 components"
                    ))));
                }
                texcoords.push([u, v]);
            }
            _ => {}
        }
    }

    let mesh = MeshData::new(positions, faces)?;
    Ok(ParsedObj {
        mesh,
        texcoords,
        face_uv_indices: face_uvs,
    })
}

fn parse_f32(token: &str, line_number: usize, what: &str) -> Result<f32> {
    let value = token.parse::<f32>().map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            format!("line {line_number}: invalid OBJ {what} {token:?}"),
            error,
        ))
    })?;
    if !value.is_finite() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: OBJ {what} must be finite, found {token:?}"
        ))));
    }
    Ok(value)
}

fn parse_integer(token: &str, line_number: usize, what: &str) -> Result<i64> {
    token.parse::<i64>().map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            format!("line {line_number}: invalid OBJ {what} index {token:?}"),
            error,
        ))
    })
}

/// Parses one face token in `v`, `v/vt`, `v/vt/vn` or `v//vn` form.
fn parse_face_corner(token: &str, line_number: usize) -> Result<(i64, Option<i64>, Option<i64>)> {
    let mut parts = token.split('/');
    let vertex = parts.next().unwrap_or_default();
    if vertex.is_empty() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: OBJ face corner {token:?} is missing its vertex index"
        ))));
    }
    let vertex = parse_integer(vertex, line_number, "vertex")?;
    if vertex == 0 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: OBJ indices are 1-based, found 0"
        ))));
    }
    let texcoord = parts.next();
    let normal = parts.next();
    if parts.next().is_some() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: OBJ face corner {token:?} has too many components"
        ))));
    }
    let texcoord = match texcoord {
        None => None,
        Some("") => {
            if normal.is_none() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "line {line_number}: OBJ face corner {token:?} has an empty texture index"
                ))));
            }
            None
        }
        Some(value) => {
            let index = parse_integer(value, line_number, "texture")?;
            if index == 0 {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "line {line_number}: OBJ indices are 1-based, found 0"
                ))));
            }
            Some(index)
        }
    };
    let normal = if let Some(normal) = normal {
        if normal.is_empty() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: OBJ face corner {token:?} has an empty normal index"
            ))));
        }
        let index = parse_integer(normal, line_number, "normal")?;
        if index == 0 {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: OBJ indices are 1-based, found 0"
            ))));
        }
        Some(index)
    } else {
        None
    };
    Ok((vertex, texcoord, normal))
}

fn resolve_index(raw: i64, count: usize, line_number: usize) -> Result<u32> {
    let count_i64 = i64::try_from(count).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "OBJ element count {count} exceeds i64 range"
        )))
    })?;
    let resolved = if raw < 0 { count_i64 + raw + 1 } else { raw };
    if resolved < 1 || resolved > count_i64 {
        return Err(WgMeshError::IndexOutOfBounds {
            index: resolved.max(0) as u64,
            len: count as u64,
        });
    }
    let index = u32::try_from(resolved - 1).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "line {line_number}: OBJ index {resolved} does not fit in u32"
        )))
    })?;
    Ok(index)
}

pub(crate) fn write(mesh: &MeshData) -> Result<Vec<u8>> {
    mesh.validate()?;
    let mut output = String::with_capacity(mesh.num_vertices() * 24 + mesh.num_faces() * 24);
    for position in mesh.positions() {
        writeln!(output, "v {} {} {}", position[0], position[1], position[2])
            .expect("writing to a String cannot fail");
    }
    for face in mesh.faces() {
        writeln!(
            output,
            "f {} {} {}",
            u64::from(face[0]) + 1,
            u64::from(face[1]) + 1,
            u64::from(face[2]) + 1
        )
        .expect("writing to a String cannot fail");
    }
    Ok(output.into_bytes())
}

pub(crate) fn write_with_uv(
    mesh: &MeshData,
    uvs: &[[f32; 2]],
    face_uvs: &[[u32; 3]],
) -> Result<Vec<u8>> {
    mesh.validate()?;
    if face_uvs.len() != mesh.num_faces() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "face_uvs has {} entries but the mesh has {} faces",
            face_uvs.len(),
            mesh.num_faces()
        ))));
    }
    for (uv_index, uv) in uvs.iter().enumerate() {
        if !uv.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "texture coordinate {uv_index} has a non-finite component"
            ))));
        }
    }
    for face_uv in face_uvs {
        for &uv_index in face_uv {
            if uv_index as usize >= uvs.len() {
                return Err(WgMeshError::IndexOutOfBounds {
                    index: u64::from(uv_index),
                    len: uvs.len() as u64,
                });
            }
        }
    }

    let mut output =
        String::with_capacity(mesh.num_vertices() * 24 + uvs.len() * 18 + mesh.num_faces() * 32);
    for position in mesh.positions() {
        writeln!(output, "v {} {} {}", position[0], position[1], position[2])
            .expect("writing to a String cannot fail");
    }
    for uv in uvs {
        writeln!(output, "vt {} {}", uv[0], uv[1]).expect("writing to a String cannot fail");
    }
    for (face, face_uv) in mesh.faces().iter().zip(face_uvs) {
        writeln!(
            output,
            "f {}/{} {}/{} {}/{}",
            u64::from(face[0]) + 1,
            u64::from(face_uv[0]) + 1,
            u64::from(face[1]) + 1,
            u64::from(face_uv[1]) + 1,
            u64::from(face[2]) + 1,
            u64::from(face_uv[2]) + 1
        )
        .expect("writing to a String cannot fail");
    }
    Ok(output.into_bytes())
}
