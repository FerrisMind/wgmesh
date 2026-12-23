//! Primitive-wide guard tests: shader constraints, constants and root re-exports.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use super::*;
use crate::{BufferPool, GpuContext, PipelineCache};

/// All WGSL shaders compiled into the crate, with their source for static guard checks.
const SHADERS: &[(&str, &str)] = &[
    (
        "compact_scatter.wgsl",
        include_str!("../shaders/compact_scatter.wgsl"),
    ),
    ("csr_count.wgsl", include_str!("../shaders/csr_count.wgsl")),
    (
        "csr_gather.wgsl",
        include_str!("../shaders/csr_gather.wgsl"),
    ),
    (
        "hash_table.wgsl",
        include_str!("../shaders/hash_table.wgsl"),
    ),
    (
        "pair_dedup.wgsl",
        include_str!("../shaders/pair_dedup.wgsl"),
    ),
    (
        "pair_gather.wgsl",
        include_str!("../shaders/pair_gather.wgsl"),
    ),
    (
        "pair_lookup.wgsl",
        include_str!("../shaders/pair_lookup.wgsl"),
    ),
    (
        "pair_records.wgsl",
        include_str!("../shaders/pair_records.wgsl"),
    ),
    (
        "radix_block_prefix.wgsl",
        include_str!("../shaders/radix_block_prefix.wgsl"),
    ),
    (
        "radix_hist.wgsl",
        include_str!("../shaders/radix_hist.wgsl"),
    ),
    (
        "radix_reduce_bins.wgsl",
        include_str!("../shaders/radix_reduce_bins.wgsl"),
    ),
    (
        "radix_scan_bins.wgsl",
        include_str!("../shaders/radix_scan_bins.wgsl"),
    ),
    (
        "radix_scatter.wgsl",
        include_str!("../shaders/radix_scatter.wgsl"),
    ),
    ("scan.wgsl", include_str!("../shaders/scan.wgsl")),
    (
        "segmented_reduce_f32.wgsl",
        include_str!("../shaders/segmented_reduce_f32.wgsl"),
    ),
    (
        "segmented_reduce_u32.wgsl",
        include_str!("../shaders/segmented_reduce_u32.wgsl"),
    ),
    (
        "union_find.wgsl",
        include_str!("../shaders/union_find.wgsl"),
    ),
];

#[test]
fn shader_directory_matches_guard_list() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("shaders");
    let mut actual = Vec::new();
    for entry in fs::read_dir(&dir).expect("shader directory must be readable") {
        let entry = entry.expect("shader directory entry must be readable");
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("wgsl") {
            actual.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    actual.sort();

    let mut listed: Vec<String> = SHADERS.iter().map(|(name, _)| (*name).to_owned()).collect();
    listed.sort();
    assert_eq!(
        listed, actual,
        "guard shader list must match src/shaders/*.wgsl exactly"
    );
    assert_eq!(listed.len(), 17, "expected 17 shader files");
}

#[test]
fn all_wgsl_shaders_meet_constraints() {
    for &(file, source) in SHADERS {
        assert!(!source.contains("u64"), "{file}: u64 is not allowed");
        assert!(!source.contains("f64"), "{file}: f64 is not allowed");
        assert!(
            !source.contains("atomic<f32>"),
            "{file}: atomic<f32> is not allowed"
        );

        let cleaned = strip_comments(source);
        let workgroup_sizes = parse_workgroup_sizes(&cleaned);
        assert!(
            !workgroup_sizes.is_empty(),
            "{file}: no @workgroup_size attribute found"
        );
        for size in workgroup_sizes {
            assert_eq!(size, "64", "{file}: every @workgroup_size must be 64");
        }

        let bindings = parse_module_bindings(&cleaned);
        let functions = parse_functions(&cleaned);
        let entry_points = parse_entry_points(&cleaned, &functions);
        assert!(
            !entry_points.is_empty(),
            "{file}: no compute entry point found"
        );

        for entry in entry_points {
            let body = reachable_body(&entry, &functions);
            let storage = count_referenced(&body, &bindings.storage);
            let uniform = count_referenced(&body, &bindings.uniform);
            assert!(
                storage <= 8,
                "{file}::{}: {storage} storage bindings exceed 8",
                entry.name
            );
            assert!(
                uniform <= 1,
                "{file}::{}: {uniform} uniform bindings exceed 1",
                entry.name
            );
            assert!(
                storage + uniform <= 12,
                "{file}::{}: {} total bindings exceed 12",
                entry.name,
                storage + uniform
            );
        }
    }
}

#[test]
fn primitive_constants_are_consistent() {
    assert_eq!(WORKGROUP_SIZE, 64);
    assert_eq!(workgroup_count(0), 0);
    assert_eq!(workgroup_count(64), 1);
    assert_eq!(workgroup_count(65), 2);
    let max_len = usize::try_from(u32::MAX).expect("usize must be able to represent u32 lengths");
    assert_eq!(
        validate_len(max_len).expect("u32::MAX length must be valid"),
        u32::MAX
    );
}

#[test]
fn root_reexports_resolve() {
    type BinaryFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[u32],
        &[u32],
    ) -> wgmesh_core::Result<Vec<u32>>;
    type ScanFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[u32],
    ) -> wgmesh_core::Result<Vec<u32>>;
    type PairSortFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[u32],
        &[u32],
    ) -> wgmesh_core::Result<(Vec<u32>, Vec<u32>)>;
    type SegF32Fn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[u32],
        &[f32],
    ) -> wgmesh_core::Result<Vec<f32>>;
    type UnionFindFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        u32,
        &[[u32; 2]],
    ) -> wgmesh_core::Result<Vec<u32>>;
    type CsrFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        u32,
        &[u32],
        &[u32],
    ) -> wgmesh_core::Result<CsrResult>;
    type HashFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[KeyValueU32],
        &[u32],
        u32,
    ) -> wgmesh_core::Result<Vec<Option<u32>>>;
    type PairTableFn = fn(
        &GpuContext,
        &mut BufferPool,
        &mut PipelineCache,
        &[PairKeyValue],
        &[PairKey],
    ) -> wgmesh_core::Result<Vec<Option<u32>>>;

    let _: BinaryFn = compact_u32;
    let _: CsrFn = csr_build_u32;
    let _: HashFn = hash_table_u32;
    let _: PairTableFn = pair_table_u32;
    let _: PairSortFn = radix_sort_pairs_u32;
    let _: ScanFn = scan_exclusive_u32;
    let _: ScanFn = scan_inclusive_u32;
    let _: BinaryFn = segmented_reduce_u32;
    let _: SegF32Fn = segmented_reduce_f32;
    let _: UnionFindFn = union_find_u32;

    let _ = CsrResult::clone;
    let _ = KeyValueU32 { key: 1, value: 2 };
    let _ = PairKey { hi: 3, lo: 4 };
    let _ = PairKeyValue {
        key_hi: 3,
        key_lo: 4,
        value: 5,
    };
}

struct Bindings {
    storage: Vec<String>,
    uniform: Vec<String>,
}

struct FunctionDef {
    name: String,
    body: String,
    start: usize,
}

struct EntryPoint {
    name: String,
    body: String,
}

/// Remove WGSL line and block comments while preserving the surrounding code.
fn strip_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).expect("shader source must remain valid UTF-8")
}

fn is_ident_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn parse_module_bindings(source: &str) -> Bindings {
    let mut bindings = Bindings {
        storage: Vec::new(),
        uniform: Vec::new(),
    };
    for (needle, storage) in [("var<storage", true), ("var<uniform", false)] {
        for (idx, _) in source.match_indices(needle) {
            let after_kind = &source[idx + needle.len()..];
            let Some(close) = after_kind.find('>') else {
                continue;
            };
            if let Some(name) = first_identifier(&after_kind[close + 1..]) {
                if storage {
                    bindings.storage.push(name);
                } else {
                    bindings.uniform.push(name);
                }
            }
        }
    }
    bindings
}

fn first_identifier(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    while i < bytes.len() && is_ident_byte(bytes[i]) {
        i += 1;
    }
    (i > start).then(|| text[start..i].to_owned())
}

fn parse_workgroup_sizes(source: &str) -> Vec<String> {
    let mut sizes = Vec::new();
    for (idx, _) in source.match_indices("@workgroup_size") {
        let rest = source[idx + "@workgroup_size".len()..].trim_start();
        let Some(inner) = rest.strip_prefix('(') else {
            continue;
        };
        let Some(close) = inner.find(')') else {
            continue;
        };
        sizes.push(inner[..close].trim().to_owned());
    }
    sizes
}

fn parse_functions(source: &str) -> Vec<FunctionDef> {
    let bytes = source.as_bytes();
    let mut functions = Vec::new();
    let mut i = 0;
    while i + 2 <= bytes.len() {
        let is_fn = &bytes[i..i + 2] == b"fn"
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && (i + 2 >= bytes.len() || !is_ident_byte(bytes[i + 2]));
        if !is_fn {
            i += 1;
            continue;
        }
        let mut j = i + 2;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let name_start = j;
        while j < bytes.len() && is_ident_byte(bytes[j]) {
            j += 1;
        }
        if j == name_start {
            i += 2;
            continue;
        }
        let name = source[name_start..j].to_owned();
        let Some(open_rel) = source[j..].find('{') else {
            break;
        };
        let open = j + open_rel;
        let Some(close) = find_matching_brace(source, open) else {
            break;
        };
        functions.push(FunctionDef {
            name,
            body: source[open + 1..close].to_owned(),
            start: i,
        });
        i = close + 1;
    }
    functions
}

fn find_matching_brace(source: &str, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, ch) in source[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(open + offset);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_entry_points(source: &str, functions: &[FunctionDef]) -> Vec<EntryPoint> {
    let mut entry_points = Vec::new();
    for (compute_idx, _) in source.match_indices("@compute") {
        if let Some(function) = functions.iter().find(|f| f.start > compute_idx) {
            entry_points.push(EntryPoint {
                name: function.name.clone(),
                body: function.body.clone(),
            });
        }
    }
    entry_points
}

fn identifiers(text: &str) -> BTreeSet<String> {
    let bytes = text.as_bytes();
    let mut tokens = BTreeSet::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            tokens.insert(text[start..i].to_owned());
        } else {
            i += 1;
        }
    }
    tokens
}

/// Collect the entry point body plus bodies of all helper functions it calls.
fn reachable_body(entry: &EntryPoint, functions: &[FunctionDef]) -> String {
    let mut seen = BTreeSet::new();
    seen.insert(entry.name.clone());
    let mut bodies = vec![entry.body.clone()];
    loop {
        let joined = bodies.join("\n");
        let tokens = identifiers(&joined);
        let mut added = false;
        for function in functions {
            if !seen.contains(&function.name) && tokens.contains(&function.name) {
                seen.insert(function.name.clone());
                bodies.push(function.body.clone());
                added = true;
            }
        }
        if !added {
            return joined;
        }
    }
}

fn count_referenced(body: &str, variable_names: &[String]) -> usize {
    let tokens = identifiers(body);
    variable_names
        .iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|name| tokens.contains(*name))
        .count()
}
