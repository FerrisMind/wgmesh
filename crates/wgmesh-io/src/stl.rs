//! STL triangle mesh reader and writer.
//!
//! Reading auto-detects binary and ASCII STL content. Binary triangles are
//! welded by exact vertex bit pattern in first-occurrence order so shared
//! topology is reconstructed. Writing emits binary STL by default;
//! [`StlEncoding::Ascii`] selects ASCII output.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use wgmesh_core::ErrorDetail;

use wgmesh_core::{MeshData, Result, WgMeshError};

/// STL output encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StlEncoding {
    /// Human-readable ASCII STL.
    Ascii,
    /// Compact binary STL.
    Binary,
}

pub(crate) fn parse(bytes: &[u8]) -> Result<MeshData> {
    if let Some(triangle_count) = binary_triangle_count(bytes) {
        return parse_binary(bytes, triangle_count);
    }
    if starts_with_solid(bytes) {
        return parse_ascii(bytes);
    }
    if bytes.len() < 84 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "truncated STL input: {} bytes is shorter than a binary header",
            bytes.len()
        ))));
    }
    Err(WgMeshError::InvalidInput(ErrorDetail::new(
        "binary STL size does not match its triangle count".to_owned(),
    )))
}

/// Strips an optional UTF-8 byte-order mark before text detection/parsing.
fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes)
}

fn binary_triangle_count(bytes: &[u8]) -> Option<usize> {
    let header = bytes.get(80..84)?;
    let mut count_bytes = [0u8; 4];
    count_bytes.copy_from_slice(header);
    let count = u32::from_le_bytes(count_bytes) as usize;
    let expected = 84usize.checked_add(count.checked_mul(50)?)?;
    (expected == bytes.len()).then_some(count)
}

fn starts_with_solid(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(strip_utf8_bom(bytes)) else {
        return false;
    };
    let first_word = text
        .trim_start()
        .split_ascii_whitespace()
        .next()
        .unwrap_or_default();
    first_word.eq_ignore_ascii_case("solid")
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32> {
    let end = offset.checked_add(4).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("binary STL offset overflow".to_owned()))
    })?;
    let slice = bytes.get(offset..end).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("truncated binary STL".to_owned()))
    })?;
    let mut array = [0u8; 4];
    array.copy_from_slice(slice);
    Ok(u32::from_le_bytes(array))
}

fn weld_vertex(
    index_map: &mut BTreeMap<[u32; 3], u32>,
    positions: &mut Vec<[f32; 3]>,
    bits: [u32; 3],
) -> Result<u32> {
    if let Some(&index) = index_map.get(&bits) {
        return Ok(index);
    }
    let index = u32::try_from(positions.len()).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "STL mesh exceeds u32 vertex limit: {} vertices",
            positions.len()
        )))
    })?;
    positions.push([
        f32::from_bits(bits[0]),
        f32::from_bits(bits[1]),
        f32::from_bits(bits[2]),
    ]);
    index_map.insert(bits, index);
    Ok(index)
}

fn parse_binary(bytes: &[u8], triangle_count: usize) -> Result<MeshData> {
    let mut positions = Vec::new();
    let mut faces = Vec::with_capacity(triangle_count);
    let mut index_map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
    for triangle in 0..triangle_count {
        let base = 84 + triangle * 50;
        let mut face = [0u32; 3];
        for (corner, slot) in face.iter_mut().enumerate() {
            let vertex_base = base + 12 + corner * 12;
            let bits = [
                read_u32_le(bytes, vertex_base)?,
                read_u32_le(bytes, vertex_base + 4)?,
                read_u32_le(bytes, vertex_base + 8)?,
            ];
            *slot = weld_vertex(&mut index_map, &mut positions, bits)?;
        }
        faces.push(face);
    }
    MeshData::new(positions, faces)
}

struct NonEmptyLines<'a> {
    lines: std::str::Lines<'a>,
    line_number: usize,
}

impl<'a> NonEmptyLines<'a> {
    fn next(&mut self) -> Option<(usize, &'a str)> {
        loop {
            let line = self.lines.next()?;
            self.line_number += 1;
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                return Some((self.line_number, trimmed));
            }
        }
    }
}

fn expect_keywords(lines: &mut NonEmptyLines<'_>, expected: &[&str]) -> Result<()> {
    let (line_number, line) = lines.next().ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("truncated STL ASCII input".to_owned()))
    })?;
    let mut tokens = line.split_ascii_whitespace();
    for word in expected {
        let matched = tokens
            .next()
            .is_some_and(|token| token.eq_ignore_ascii_case(word));
        if !matched {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: expected {word:?} in STL ASCII input"
            ))));
        }
    }
    if tokens.next().is_some() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: unexpected tokens in STL ASCII input"
        ))));
    }
    Ok(())
}

fn parse_ascii_f32(token: &str, line_number: usize, what: &str) -> Result<f32> {
    let value = token.parse::<f32>().map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            format!("line {line_number}: invalid STL ASCII {what} {token:?}"),
            error,
        ))
    })?;
    if !value.is_finite() {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: STL ASCII {what} must be finite, found {token:?}"
        ))));
    }
    Ok(value)
}

fn parse_ascii(bytes: &[u8]) -> Result<MeshData> {
    let text = std::str::from_utf8(strip_utf8_bom(bytes)).map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            format!("STL ASCII input is not valid UTF-8: {error}"),
            error,
        ))
    })?;
    let mut lines = NonEmptyLines {
        lines: text.lines(),
        line_number: 0,
    };
    let (line_number, first) = lines.next().ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("STL input is empty".to_owned()))
    })?;
    let first_word = first.split_ascii_whitespace().next().unwrap_or_default();
    if !first_word.eq_ignore_ascii_case("solid") {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "line {line_number}: STL ASCII input must start with 'solid'"
        ))));
    }

    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut index_map: BTreeMap<[u32; 3], u32> = BTreeMap::new();
    loop {
        let (line_number, line) = lines.next().ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "STL ASCII input is missing 'endsolid'".to_owned(),
            ))
        })?;
        let mut tokens = line.split_ascii_whitespace();
        let keyword = tokens.next().unwrap_or_default();
        if keyword.eq_ignore_ascii_case("endsolid") {
            if lines.next().is_some() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                    "unexpected content after STL 'endsolid'".to_owned(),
                )));
            }
            break;
        }
        if !keyword.eq_ignore_ascii_case("facet") {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: expected 'facet' or 'endsolid', found {keyword:?}"
            ))));
        }
        let has_normal = tokens
            .next()
            .is_some_and(|token| token.eq_ignore_ascii_case("normal"));
        if !has_normal {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: STL facet is missing 'normal'"
            ))));
        }
        for _ in 0..3 {
            let token = tokens.next().ok_or_else(|| {
                WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "line {line_number}: STL facet normal has fewer than 3 components"
                )))
            })?;
            parse_ascii_f32(token, line_number, "facet normal")?;
        }
        if tokens.next().is_some() {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "line {line_number}: STL facet normal has more than 3 components"
            ))));
        }
        expect_keywords(&mut lines, &["outer", "loop"])?;

        let mut face = [0u32; 3];
        for slot in &mut face {
            let (vertex_line, vertex_text) = lines.next().ok_or_else(|| {
                WgMeshError::InvalidInput(ErrorDetail::new("truncated STL ASCII facet".to_owned()))
            })?;
            let mut vertex_tokens = vertex_text.split_ascii_whitespace();
            let has_vertex = vertex_tokens
                .next()
                .is_some_and(|token| token.eq_ignore_ascii_case("vertex"));
            if !has_vertex {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "line {vertex_line}: STL facet corner must start with 'vertex'"
                ))));
            }
            let mut coordinates = [0.0f32; 3];
            for coordinate in &mut coordinates {
                let token = vertex_tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "line {vertex_line}: STL vertex has fewer than 3 coordinates"
                    )))
                })?;
                *coordinate = parse_ascii_f32(token, vertex_line, "vertex coordinate")?;
            }
            if vertex_tokens.next().is_some() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "line {vertex_line}: STL vertex has more than 3 coordinates"
                ))));
            }
            let bits = [
                coordinates[0].to_bits(),
                coordinates[1].to_bits(),
                coordinates[2].to_bits(),
            ];
            *slot = weld_vertex(&mut index_map, &mut positions, bits)?;
        }
        expect_keywords(&mut lines, &["endloop"])?;
        expect_keywords(&mut lines, &["endfacet"])?;
        faces.push(face);
    }
    MeshData::new(positions, faces)
}

fn face_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let edge1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let edge2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let normal = [
        edge1[1] * edge2[2] - edge1[2] * edge2[1],
        edge1[2] * edge2[0] - edge1[0] * edge2[2],
        edge1[0] * edge2[1] - edge1[1] * edge2[0],
    ];
    let length = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if length > 0.0 && length.is_finite() {
        let inverse = 1.0 / length;
        let unit = [
            normal[0] * inverse,
            normal[1] * inverse,
            normal[2] * inverse,
        ];
        if unit.iter().all(|component| component.is_finite()) {
            return unit;
        }
    }
    [0.0; 3]
}

pub(crate) fn write(mesh: &MeshData) -> Result<Vec<u8>> {
    write_with_encoding(mesh, StlEncoding::Binary)
}

pub(crate) fn write_with_encoding(mesh: &MeshData, encoding: StlEncoding) -> Result<Vec<u8>> {
    mesh.validate()?;
    match encoding {
        StlEncoding::Ascii => write_ascii(mesh),
        StlEncoding::Binary => write_binary(mesh),
    }
}

fn write_ascii(mesh: &MeshData) -> Result<Vec<u8>> {
    let mut output = String::with_capacity(mesh.num_faces() * 180 + 32);
    writeln!(output, "solid wgmesh").expect("writing to a String cannot fail");
    for face in mesh.faces() {
        let a = mesh.positions()[face[0] as usize];
        let b = mesh.positions()[face[1] as usize];
        let c = mesh.positions()[face[2] as usize];
        let normal = face_normal(a, b, c);
        writeln!(
            output,
            "facet normal {} {} {}",
            normal[0], normal[1], normal[2]
        )
        .expect("writing to a String cannot fail");
        writeln!(output, "  outer loop").expect("writing to a String cannot fail");
        writeln!(output, "    vertex {} {} {}", a[0], a[1], a[2])
            .expect("writing to a String cannot fail");
        writeln!(output, "    vertex {} {} {}", b[0], b[1], b[2])
            .expect("writing to a String cannot fail");
        writeln!(output, "    vertex {} {} {}", c[0], c[1], c[2])
            .expect("writing to a String cannot fail");
        writeln!(output, "  endloop").expect("writing to a String cannot fail");
        writeln!(output, "endfacet").expect("writing to a String cannot fail");
    }
    writeln!(output, "endsolid wgmesh").expect("writing to a String cannot fail");
    Ok(output.into_bytes())
}

fn write_binary(mesh: &MeshData) -> Result<Vec<u8>> {
    let triangle_count = u32::try_from(mesh.num_faces()).map_err(|_| {
        WgMeshError::LimitExceeded(ErrorDetail::new(format!(
            "mesh has {} faces, more than binary STL can store",
            mesh.num_faces()
        )))
    })?;
    let mut output = Vec::with_capacity(84 + mesh.num_faces() * 50);
    let mut header = [0u8; 80];
    let banner = b"WgMesh binary STL";
    header[..banner.len()].copy_from_slice(banner);
    output.extend_from_slice(&header);
    output.extend_from_slice(&triangle_count.to_le_bytes());
    for face in mesh.faces() {
        let a = mesh.positions()[face[0] as usize];
        let b = mesh.positions()[face[1] as usize];
        let c = mesh.positions()[face[2] as usize];
        let normal = face_normal(a, b, c);
        for coordinate in normal {
            output.extend_from_slice(&coordinate.to_le_bytes());
        }
        for vertex in [a, b, c] {
            for coordinate in vertex {
                output.extend_from_slice(&coordinate.to_le_bytes());
            }
        }
        output.extend_from_slice(&0u16.to_le_bytes());
    }
    Ok(output)
}
