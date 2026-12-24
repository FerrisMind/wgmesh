//! Stanford PLY polygon mesh reader and writer.
//!
//! Reading supports ASCII, binary little-endian and binary big-endian input.
//! Writing uses binary little-endian by default through [`write_mesh`], or
//! the encoding selected with [`write_ply_with_encoding`].

use std::fmt::Write as _;
use wgmesh_core::ErrorDetail;

use wgmesh_core::{MeshData, Result, WgMeshError};

/// PLY output encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlyEncoding {
    /// Human-readable ASCII text.
    Ascii,
    /// Compact binary little-endian layout.
    BinaryLittleEndian,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputEncoding {
    Ascii,
    BinaryLittleEndian,
    BinaryBigEndian,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl ScalarType {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "char" | "int8" => Some(Self::I8),
            "uchar" | "uint8" => Some(Self::U8),
            "short" | "int16" => Some(Self::I16),
            "ushort" | "uint16" => Some(Self::U16),
            "int" | "int32" => Some(Self::I32),
            "uint" | "uint32" => Some(Self::U32),
            "float" | "float32" => Some(Self::F32),
            "double" | "float64" => Some(Self::F64),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::I8 => "int8",
            Self::U8 => "uint8",
            Self::I16 => "int16",
            Self::U16 => "uint16",
            Self::I32 => "int32",
            Self::U32 => "uint32",
            Self::F32 => "float32",
            Self::F64 => "float64",
        }
    }

    fn is_integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }

    fn parse_ascii(self, token: &str) -> Result<Numeric> {
        match self {
            Self::I8 => token
                .parse::<i8>()
                .map(|value| Numeric::Signed(i64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::U8 => token
                .parse::<u8>()
                .map(|value| Numeric::Unsigned(u64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::I16 => token
                .parse::<i16>()
                .map(|value| Numeric::Signed(i64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::U16 => token
                .parse::<u16>()
                .map(|value| Numeric::Unsigned(u64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::I32 => token
                .parse::<i32>()
                .map(|value| Numeric::Signed(i64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::U32 => token
                .parse::<u32>()
                .map(|value| Numeric::Unsigned(u64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::F32 => token
                .parse::<f32>()
                .map(|value| Numeric::Float(f64::from(value)))
                .map_err(|error| invalid_ascii_value(token, self, error)),
            Self::F64 => token
                .parse::<f64>()
                .map(Numeric::Float)
                .map_err(|error| invalid_ascii_value(token, self, error)),
        }
    }

    fn read_binary(self, bytes: &[u8], pos: &mut usize, big_endian: bool) -> Result<Numeric> {
        let value = match self {
            Self::I8 => Numeric::Signed(i64::from(read_slice::<1>(bytes, pos)?[0] as i8)),
            Self::U8 => Numeric::Unsigned(u64::from(read_slice::<1>(bytes, pos)?[0])),
            Self::I16 => Numeric::Signed(i64::from(i16::from_bytes(
                read_slice::<2>(bytes, pos)?,
                big_endian,
            ))),
            Self::U16 => Numeric::Unsigned(u64::from(u16::from_bytes(
                read_slice::<2>(bytes, pos)?,
                big_endian,
            ))),
            Self::I32 => Numeric::Signed(i64::from(i32::from_bytes(
                read_slice::<4>(bytes, pos)?,
                big_endian,
            ))),
            Self::U32 => Numeric::Unsigned(u64::from(u32::from_bytes(
                read_slice::<4>(bytes, pos)?,
                big_endian,
            ))),
            Self::F32 => Numeric::Float(f64::from(f32::from_bits(u32::from_bytes(
                read_slice::<4>(bytes, pos)?,
                big_endian,
            )))),
            Self::F64 => Numeric::Float(f64::from_bits(u64::from_bytes(
                read_slice::<8>(bytes, pos)?,
                big_endian,
            ))),
        };
        Ok(value)
    }
}

fn invalid_ascii_value(
    token: &str,
    scalar: ScalarType,
    error: impl std::error::Error + Send + Sync + 'static,
) -> WgMeshError {
    WgMeshError::InvalidInput(ErrorDetail::with_source(
        format!("invalid {} value {token:?} in PLY body", scalar.name()),
        error,
    ))
}

trait IntBytes: Sized {
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self;
    type Bytes;
}

impl IntBytes for i16 {
    type Bytes = [u8; 2];
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self {
        if big_endian {
            Self::from_be_bytes(bytes)
        } else {
            Self::from_le_bytes(bytes)
        }
    }
}

impl IntBytes for u16 {
    type Bytes = [u8; 2];
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self {
        if big_endian {
            Self::from_be_bytes(bytes)
        } else {
            Self::from_le_bytes(bytes)
        }
    }
}

impl IntBytes for i32 {
    type Bytes = [u8; 4];
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self {
        if big_endian {
            Self::from_be_bytes(bytes)
        } else {
            Self::from_le_bytes(bytes)
        }
    }
}

impl IntBytes for u32 {
    type Bytes = [u8; 4];
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self {
        if big_endian {
            Self::from_be_bytes(bytes)
        } else {
            Self::from_le_bytes(bytes)
        }
    }
}

impl IntBytes for u64 {
    type Bytes = [u8; 8];
    fn from_bytes(bytes: Self::Bytes, big_endian: bool) -> Self {
        if big_endian {
            Self::from_be_bytes(bytes)
        } else {
            Self::from_le_bytes(bytes)
        }
    }
}

fn read_slice<const N: usize>(bytes: &[u8], pos: &mut usize) -> Result<[u8; N]> {
    let end = pos.checked_add(N).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("PLY body offset overflow".to_owned()))
    })?;
    let slice = bytes.get(*pos..end).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("truncated PLY body".to_owned()))
    })?;
    let mut array = [0u8; N];
    array.copy_from_slice(slice);
    *pos = end;
    Ok(array)
}

#[derive(Clone, Copy)]
enum Numeric {
    Signed(i64),
    Unsigned(u64),
    Float(f64),
}

impl Numeric {
    fn to_f32(self) -> f32 {
        match self {
            Self::Signed(value) => value as f32,
            Self::Unsigned(value) => value as f32,
            Self::Float(value) => value as f32,
        }
    }

    fn to_u32(self, what: &str) -> Result<u32> {
        match self {
            Self::Signed(value) => u32::try_from(value).map_err(|_| {
                WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "PLY {what} {value} is negative or does not fit in u32"
                )))
            }),
            Self::Unsigned(value) => u32::try_from(value).map_err(|_| {
                WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                    "PLY {what} {value} does not fit in u32"
                )))
            }),
            Self::Float(_) => Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                "PLY {what} must be an integer"
            )))),
        }
    }

    fn to_count(self) -> Result<usize> {
        match self {
            Self::Signed(value) => usize::try_from(value).map_err(|_| {
                WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "PLY list count {value} is negative"
                )))
            }),
            Self::Unsigned(value) => usize::try_from(value).map_err(|_| {
                WgMeshError::LimitExceeded(ErrorDetail::new(format!(
                    "PLY list count {value} exceeds usize range"
                )))
            }),
            Self::Float(_) => Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "PLY list count must be an integer".to_owned(),
            ))),
        }
    }
}

struct Element {
    name: String,
    count: usize,
    properties: Vec<Property>,
}

struct Property {
    name: String,
    kind: PropertyKind,
}

enum PropertyKind {
    Scalar(ScalarType),
    List { count: ScalarType, item: ScalarType },
}

struct Header {
    encoding: InputEncoding,
    elements: Vec<Element>,
}

enum ElementPlan {
    Vertex { x: usize, y: usize, z: usize },
    Face { indices: Option<usize> },
    Skip,
}

pub(crate) fn parse(bytes: &[u8], expected: Option<PlyEncoding>) -> Result<MeshData> {
    let (header, cursor) = parse_header(bytes)?;
    if let Some(expected) = expected {
        let expected = match expected {
            PlyEncoding::Ascii => InputEncoding::Ascii,
            PlyEncoding::BinaryLittleEndian => InputEncoding::BinaryLittleEndian,
        };
        if header.encoding != expected {
            return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                "PLY header encoding does not match the requested encoding".to_owned(),
            )));
        }
    }
    let plans = plan_elements(&header)?;
    let body = &bytes[cursor..];
    let mut reader = match header.encoding {
        InputEncoding::Ascii => {
            let text = std::str::from_utf8(body).map_err(|error| {
                WgMeshError::InvalidInput(ErrorDetail::with_source(
                    format!("PLY ASCII body is not valid UTF-8: {error}"),
                    error,
                ))
            })?;
            BodyReader::Ascii(text.split_ascii_whitespace())
        }
        InputEncoding::BinaryLittleEndian => BodyReader::Binary {
            bytes: body,
            pos: 0,
            big_endian: false,
        },
        InputEncoding::BinaryBigEndian => BodyReader::Binary {
            bytes: body,
            pos: 0,
            big_endian: true,
        },
    };

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new();
    let mut polygon: Vec<u32> = Vec::new();

    for (element, plan) in header.elements.iter().zip(&plans) {
        match plan {
            ElementPlan::Vertex { x, y, z } => {
                positions.reserve(element.count.min(1 << 16));
                for _ in 0..element.count {
                    let mut position = [0.0f32; 3];
                    for (property_index, property) in element.properties.iter().enumerate() {
                        match property.kind {
                            PropertyKind::Scalar(scalar) => {
                                let value = reader.read(scalar)?;
                                if property_index == *x {
                                    position[0] = value.to_f32();
                                } else if property_index == *y {
                                    position[1] = value.to_f32();
                                } else if property_index == *z {
                                    position[2] = value.to_f32();
                                }
                            }
                            PropertyKind::List { count, item } => {
                                let len = read_count(&mut reader, count)?;
                                skip_items(&mut reader, item, len)?;
                            }
                        }
                    }
                    positions.push(position);
                }
            }
            ElementPlan::Face { indices } => {
                faces.reserve(element.count.min(1 << 16));
                for _ in 0..element.count {
                    polygon.clear();
                    let mut saw_polygon = false;
                    for (property_index, property) in element.properties.iter().enumerate() {
                        match property.kind {
                            PropertyKind::Scalar(scalar) => {
                                reader.skip(scalar)?;
                            }
                            PropertyKind::List { count, item } => {
                                let len = read_count(&mut reader, count)?;
                                if Some(property_index) == *indices {
                                    polygon.reserve(len.min(1 << 16));
                                    for _ in 0..len {
                                        let value = reader.read(item)?;
                                        polygon.push(value.to_u32("vertex index")?);
                                    }
                                    saw_polygon = true;
                                } else {
                                    skip_items(&mut reader, item, len)?;
                                }
                            }
                        }
                    }
                    if !saw_polygon {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                            "PLY face element has no vertex_indices list".to_owned(),
                        )));
                    }
                    triangulate_fan(&polygon, &mut faces)?;
                }
            }
            ElementPlan::Skip => skip_element(&mut reader, element)?,
        }
    }

    MeshData::new(positions, faces)
}

fn triangulate_fan(polygon: &[u32], faces: &mut Vec<[u32; 3]>) -> Result<()> {
    if polygon.len() < 3 {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
            "PLY face has {} vertices; at least 3 are required",
            polygon.len()
        ))));
    }
    let first = polygon[0];
    for pair in polygon[1..].windows(2) {
        faces.push([first, pair[0], pair[1]]);
    }
    Ok(())
}

enum BodyReader<'a> {
    Ascii(std::str::SplitAsciiWhitespace<'a>),
    Binary {
        bytes: &'a [u8],
        pos: usize,
        big_endian: bool,
    },
}

impl BodyReader<'_> {
    fn read(&mut self, ty: ScalarType) -> Result<Numeric> {
        match self {
            Self::Ascii(tokens) => {
                let token = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new("truncated PLY body".to_owned()))
                })?;
                ty.parse_ascii(token)
            }
            Self::Binary {
                bytes,
                pos,
                big_endian,
            } => ty.read_binary(bytes, pos, *big_endian),
        }
    }

    fn skip(&mut self, ty: ScalarType) -> Result<()> {
        self.read(ty).map(|_| ())
    }
}

fn read_count(reader: &mut BodyReader<'_>, count: ScalarType) -> Result<usize> {
    reader.read(count)?.to_count()
}

fn skip_items(reader: &mut BodyReader<'_>, item: ScalarType, count: usize) -> Result<()> {
    for _ in 0..count {
        reader.skip(item)?;
    }
    Ok(())
}

fn skip_element(reader: &mut BodyReader<'_>, element: &Element) -> Result<()> {
    if element.properties.is_empty() {
        // A property-less element consumes no body bytes, so iterating its
        // count would do nothing for an attacker-controlled count.
        return Ok(());
    }
    for _ in 0..element.count {
        for property in &element.properties {
            match property.kind {
                PropertyKind::Scalar(scalar) => reader.skip(scalar)?,
                PropertyKind::List { count, item } => {
                    let len = read_count(reader, count)?;
                    skip_items(reader, item, len)?;
                }
            }
        }
    }
    Ok(())
}

fn plan_elements(header: &Header) -> Result<Vec<ElementPlan>> {
    let mut plans = Vec::with_capacity(header.elements.len());
    let mut saw_vertex = false;
    let mut saw_face = false;
    for element in &header.elements {
        if element.name.eq_ignore_ascii_case("vertex") {
            if saw_vertex {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                    "PLY header declares more than one vertex element".to_owned(),
                )));
            }
            saw_vertex = true;
            let mut x = None;
            let mut y = None;
            let mut z = None;
            for (index, property) in element.properties.iter().enumerate() {
                if !matches!(property.name.as_str(), "x" | "y" | "z") {
                    continue;
                }
                let scalar = match &property.kind {
                    PropertyKind::Scalar(scalar) => *scalar,
                    PropertyKind::List { .. } => {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "PLY vertex property {} must be a float scalar",
                            property.name
                        ))));
                    }
                };
                if !matches!(scalar, ScalarType::F32 | ScalarType::F64) {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "PLY vertex property {} must use float32 or float64, found {}",
                        property.name,
                        scalar.name()
                    ))));
                }
                if property.name == "x" {
                    x = Some(index);
                } else if property.name == "y" {
                    y = Some(index);
                } else {
                    z = Some(index);
                }
            }
            let (Some(x), Some(y), Some(z)) = (x, y, z) else {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                    "PLY vertex element must have float x, y and z properties".to_owned(),
                )));
            };
            plans.push(ElementPlan::Vertex { x, y, z });
        } else if element.name.eq_ignore_ascii_case("face") {
            if saw_face {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                    "PLY header declares more than one face element".to_owned(),
                )));
            }
            saw_face = true;
            let mut indices = None;
            for (index, property) in element.properties.iter().enumerate() {
                if let PropertyKind::List { item, .. } = property.kind
                    && (property.name == "vertex_indices" || property.name == "vertex_index")
                {
                    if !item.is_integer() {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "PLY face list {} must use an integer item type, found {}",
                            property.name,
                            item.name()
                        ))));
                    }
                    indices = Some(index);
                    break;
                }
            }
            if element.count > 0 && indices.is_none() {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                    "PLY face element must have a vertex_indices list property".to_owned(),
                )));
            }
            plans.push(ElementPlan::Face { indices });
        } else {
            plans.push(ElementPlan::Skip);
        }
    }
    if !saw_vertex {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "PLY header is missing a vertex element".to_owned(),
        )));
    }
    Ok(plans)
}

fn next_header_line<'a>(bytes: &'a [u8], cursor: &mut usize) -> Option<&'a [u8]> {
    if *cursor >= bytes.len() {
        return None;
    }
    let start = *cursor;
    let relative_end = bytes[start..]
        .iter()
        .position(|&byte| byte == b'\n')
        .unwrap_or(bytes.len() - start);
    let mut end = start + relative_end;
    *cursor = (end + 1).min(bytes.len());
    if end > start && bytes[end - 1] == b'\r' {
        end -= 1;
    }
    Some(&bytes[start..end])
}

fn parse_header(bytes: &[u8]) -> Result<(Header, usize)> {
    let mut cursor = 0usize;
    let first = next_header_line(bytes, &mut cursor).ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new("PLY input is empty".to_owned()))
    })?;
    let first = std::str::from_utf8(first).map_err(|error| {
        WgMeshError::InvalidInput(ErrorDetail::with_source(
            "PLY header is not valid UTF-8",
            error,
        ))
    })?;
    let first = first.trim_start_matches('\u{feff}').trim();
    if first != "ply" {
        return Err(WgMeshError::InvalidInput(ErrorDetail::new(
            "PLY input must start with 'ply'".to_owned(),
        )));
    }

    let mut encoding = None;
    let mut elements: Vec<Element> = Vec::new();
    loop {
        let raw_line = next_header_line(bytes, &mut cursor).ok_or_else(|| {
            WgMeshError::InvalidInput(ErrorDetail::new(
                "PLY header is missing 'end_header'".to_owned(),
            ))
        })?;
        let line = std::str::from_utf8(raw_line)
            .map_err(|error| {
                WgMeshError::InvalidInput(ErrorDetail::with_source(
                    "PLY header is not valid UTF-8",
                    error,
                ))
            })?
            .trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_ascii_whitespace();
        let keyword = tokens.next().unwrap_or_default();
        match keyword {
            "format" => {
                if encoding.is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY header has more than one format line".to_owned(),
                    )));
                }
                let encoding_name = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY format line is missing an encoding".to_owned(),
                    ))
                })?;
                let version = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY format line is missing a version".to_owned(),
                    ))
                })?;
                if tokens.next().is_some() || version != "1.0" {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "unsupported PLY format line {line:?}"
                    ))));
                }
                encoding = Some(match encoding_name {
                    "ascii" => InputEncoding::Ascii,
                    "binary_little_endian" => InputEncoding::BinaryLittleEndian,
                    "binary_big_endian" => InputEncoding::BinaryBigEndian,
                    _ => {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "unsupported PLY encoding {encoding_name:?}"
                        ))));
                    }
                });
            }
            "comment" | "obj_info" => {}
            "element" => {
                let name = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY element line is missing a name".to_owned(),
                    ))
                })?;
                let count = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY element line is missing a count".to_owned(),
                    ))
                })?;
                if tokens.next().is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                        "malformed PLY element line {line:?}"
                    ))));
                }
                let count = count.parse::<usize>().map_err(|error| {
                    WgMeshError::InvalidInput(ErrorDetail::with_source(
                        format!("invalid PLY element count {count:?}"),
                        error,
                    ))
                })?;
                elements.push(Element {
                    name: name.to_owned(),
                    count,
                    properties: Vec::new(),
                });
            }
            "property" => {
                let element = elements.last_mut().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY property appears before any element".to_owned(),
                    ))
                })?;
                let first = tokens.next().ok_or_else(|| {
                    WgMeshError::InvalidInput(ErrorDetail::new(
                        "PLY property line is missing a type".to_owned(),
                    ))
                })?;
                if first == "list" {
                    let count_name = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(
                            "PLY list property is missing a count type".to_owned(),
                        ))
                    })?;
                    let item_name = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(
                            "PLY list property is missing an item type".to_owned(),
                        ))
                    })?;
                    let name = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(
                            "PLY list property is missing a name".to_owned(),
                        ))
                    })?;
                    if tokens.next().is_some() {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "malformed PLY list property line {line:?}"
                        ))));
                    }
                    let count = ScalarType::parse(count_name).ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "unsupported PLY list count type {count_name:?}"
                        )))
                    })?;
                    if !count.is_integer() {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "PLY list count type must be an integer, found {count_name:?}"
                        ))));
                    }
                    let item = ScalarType::parse(item_name).ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "unsupported PLY value type {item_name:?}"
                        )))
                    })?;
                    element.properties.push(Property {
                        name: name.to_owned(),
                        kind: PropertyKind::List { count, item },
                    });
                } else {
                    let ty = ScalarType::parse(first).ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "unsupported PLY property type {first:?}"
                        )))
                    })?;
                    let name = tokens.next().ok_or_else(|| {
                        WgMeshError::InvalidInput(ErrorDetail::new(
                            "PLY property line is missing a name".to_owned(),
                        ))
                    })?;
                    if tokens.next().is_some() {
                        return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                            "malformed PLY property line {line:?}"
                        ))));
                    }
                    element.properties.push(Property {
                        name: name.to_owned(),
                        kind: PropertyKind::Scalar(ty),
                    });
                }
            }
            "end_header" => {
                if tokens.next().is_some() {
                    return Err(WgMeshError::InvalidInput(ErrorDetail::new(
                        "malformed PLY end_header line".to_owned(),
                    )));
                }
                break;
            }
            _ => {
                return Err(WgMeshError::InvalidInput(ErrorDetail::new(format!(
                    "unsupported PLY header directive {keyword:?}"
                ))));
            }
        }
    }
    let encoding = encoding.ok_or_else(|| {
        WgMeshError::InvalidInput(ErrorDetail::new(
            "PLY header is missing a format line".to_owned(),
        ))
    })?;
    Ok((Header { encoding, elements }, cursor))
}

pub(crate) fn write(mesh: &MeshData, encoding: PlyEncoding) -> Result<Vec<u8>> {
    mesh.validate()?;
    match encoding {
        PlyEncoding::Ascii => write_ascii(mesh),
        PlyEncoding::BinaryLittleEndian => write_binary(mesh),
    }
}

fn write_ascii(mesh: &MeshData) -> Result<Vec<u8>> {
    let mut output = String::with_capacity(mesh.num_vertices() * 32 + mesh.num_faces() * 20);
    write_header(&mut output, "ascii", mesh);
    for position in mesh.positions() {
        writeln!(output, "{} {} {}", position[0], position[1], position[2])
            .expect("writing to a String cannot fail");
    }
    for face in mesh.faces() {
        writeln!(output, "3 {} {} {}", face[0], face[1], face[2])
            .expect("writing to a String cannot fail");
    }
    Ok(output.into_bytes())
}

fn write_binary(mesh: &MeshData) -> Result<Vec<u8>> {
    let mut header = String::new();
    write_header(&mut header, "binary_little_endian", mesh);
    let mut output =
        Vec::with_capacity(header.len() + mesh.num_vertices() * 12 + mesh.num_faces() * 13);
    output.extend_from_slice(header.as_bytes());
    for position in mesh.positions() {
        for coordinate in position {
            output.extend_from_slice(&coordinate.to_le_bytes());
        }
    }
    for face in mesh.faces() {
        output.push(3u8);
        for &index in face {
            output.extend_from_slice(&index.to_le_bytes());
        }
    }
    Ok(output)
}

fn write_header(output: &mut String, encoding: &str, mesh: &MeshData) {
    writeln!(output, "ply").expect("writing to a String cannot fail");
    writeln!(output, "format {encoding} 1.0").expect("writing to a String cannot fail");
    writeln!(output, "comment written by wgmesh-io").expect("writing to a String cannot fail");
    writeln!(output, "element vertex {}", mesh.num_vertices())
        .expect("writing to a String cannot fail");
    writeln!(output, "property float x").expect("writing to a String cannot fail");
    writeln!(output, "property float y").expect("writing to a String cannot fail");
    writeln!(output, "property float z").expect("writing to a String cannot fail");
    writeln!(output, "element face {}", mesh.num_faces()).expect("writing to a String cannot fail");
    writeln!(output, "property list uchar uint vertex_indices")
        .expect("writing to a String cannot fail");
    writeln!(output, "end_header").expect("writing to a String cannot fail");
}
