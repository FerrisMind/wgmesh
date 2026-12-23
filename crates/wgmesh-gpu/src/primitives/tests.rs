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
        let errors = shader_guard_errors(source);
        assert!(
            errors.is_empty(),
            "{file}: shader guard violations: {errors:?}"
        );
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Ident(String),
    Number(String),
    Punct(char),
}

#[derive(Debug, Clone)]
struct Attribute {
    name: String,
    args: Option<Vec<Token>>,
}

struct FunctionDef {
    name: String,
    body: Vec<Token>,
    attributes: Vec<Attribute>,
}

struct Bindings {
    storage: Vec<String>,
    uniform: Vec<String>,
}

struct ParsedShader {
    tokens: Vec<Token>,
    bindings: Bindings,
    functions: Vec<FunctionDef>,
}

/// Tokenize WGSL after removing line and block comments. Comments terminate the preceding
/// token and start a boundary before the next one, so `fn/*c*/helper` stays two identifiers.
fn tokenize(source: &str) -> Vec<Token> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            let mut depth = 1usize;
            i += 2;
            while i < chars.len() && depth > 0 {
                if chars[i] == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
                    depth += 1;
                    i += 2;
                } else if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(Token::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if ch.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            tokens.push(Token::Number(chars[start..i].iter().collect()));
            continue;
        }
        tokens.push(Token::Punct(ch));
        i += 1;
    }
    tokens
}

fn is_ident(token: &Token, name: &str) -> bool {
    matches!(token, Token::Ident(ident) if ident == name)
}

fn parse_attribute(tokens: &[Token], at: usize) -> Option<(Attribute, usize)> {
    let Token::Ident(name) = tokens.get(at + 1)? else {
        return None;
    };
    let mut j = at + 2;
    if matches!(tokens.get(j), Some(Token::Punct('('))) {
        let mut depth = 1usize;
        let start = j + 1;
        j += 1;
        while j < tokens.len() && depth > 0 {
            match tokens[j] {
                Token::Punct('(') => depth += 1,
                Token::Punct(')') => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        if depth != 0 {
            return None;
        }
        let args = tokens[start..j].to_vec();
        Some((
            Attribute {
                name: name.clone(),
                args: Some(args),
            },
            j + 1,
        ))
    } else {
        Some((
            Attribute {
                name: name.clone(),
                args: None,
            },
            j,
        ))
    }
}

fn find_token(tokens: &[Token], start: usize, needle: &Token) -> Option<usize> {
    tokens
        .iter()
        .enumerate()
        .skip(start)
        .find_map(|(idx, token)| (token == needle).then_some(idx))
}

fn find_matching_brace(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (offset, token) in tokens[open..].iter().enumerate() {
        match token {
            Token::Punct('{') => depth += 1,
            Token::Punct('}') => {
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

fn parse_var_binding(tokens: &[Token], at: usize) -> Option<(String, String, usize)> {
    let mut j = at + 1;
    if !matches!(tokens.get(j), Some(Token::Punct('<'))) {
        return None;
    }
    j += 1;
    let Token::Ident(space) = tokens.get(j)? else {
        return None;
    };
    j += 1;
    let mut close = j;
    while close < tokens.len() && tokens[close] != Token::Punct('>') {
        close += 1;
    }
    if close >= tokens.len() {
        return None;
    }
    let Token::Ident(name) = tokens.get(close + 1)? else {
        return None;
    };
    Some((space.clone(), name.clone(), close + 2))
}

fn parse_shader(source: &str) -> ParsedShader {
    let tokens = tokenize(source);
    let mut bindings = Bindings {
        storage: Vec::new(),
        uniform: Vec::new(),
    };
    let mut functions = Vec::new();
    let mut pending_attrs = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == Token::Punct('@') {
            if let Some((attr, next)) = parse_attribute(&tokens, i) {
                pending_attrs.push(attr);
                i = next;
                continue;
            }
            i += 1;
            continue;
        }
        match &tokens[i] {
            Token::Ident(keyword) if keyword == "fn" => {
                let name_idx = i + 1;
                if let Some(Token::Ident(name)) = tokens.get(name_idx)
                    && let Some(open) = find_token(&tokens, name_idx + 1, &Token::Punct('{'))
                    && let Some(close) = find_matching_brace(&tokens, open)
                {
                    functions.push(FunctionDef {
                        name: name.clone(),
                        body: tokens[open + 1..close].to_vec(),
                        attributes: std::mem::take(&mut pending_attrs),
                    });
                    i = close + 1;
                } else {
                    pending_attrs.clear();
                    i += 1;
                }
            }
            Token::Ident(keyword) if keyword == "var" => {
                pending_attrs.clear();
                if let Some((space, name, next)) = parse_var_binding(&tokens, i) {
                    if space == "storage" {
                        bindings.storage.push(name);
                    } else if space == "uniform" {
                        bindings.uniform.push(name);
                    }
                    i = next;
                } else {
                    i += 1;
                }
            }
            Token::Punct('{') => {
                pending_attrs.clear();
                if let Some(close) = find_matching_brace(&tokens, i) {
                    i = close + 1;
                } else {
                    break;
                }
            }
            _ => {
                pending_attrs.clear();
                i += 1;
            }
        }
    }
    ParsedShader {
        tokens,
        bindings,
        functions,
    }
}

fn identifiers(tokens: &[Token]) -> BTreeSet<String> {
    tokens
        .iter()
        .filter_map(|token| match token {
            Token::Ident(name) => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// Collect identifiers in the entry point body plus all transitively called helpers.
fn reachable_identifiers(entry: &FunctionDef, functions: &[FunctionDef]) -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    seen.insert(entry.name.clone());
    let mut used = identifiers(&entry.body);
    loop {
        let mut added = false;
        for function in functions {
            if !seen.contains(&function.name) && used.contains(&function.name) {
                seen.insert(function.name.clone());
                used.extend(identifiers(&function.body));
                added = true;
            }
        }
        if !added {
            return used;
        }
    }
}

fn count_referenced(used: &BTreeSet<String>, variable_names: &[String]) -> usize {
    variable_names
        .iter()
        .filter(|name| used.contains(name.as_str()))
        .collect::<BTreeSet<_>>()
        .len()
}

fn is_workgroup_size_64(attr: &Attribute) -> bool {
    matches!(attr.args.as_deref(), Some([Token::Number(value)]) if value == "64")
}

/// Check every shader guard constraint and return all violations as readable messages.
fn shader_guard_errors(source: &str) -> Vec<String> {
    let parsed = parse_shader(source);
    let mut errors = Vec::new();

    for token in &parsed.tokens {
        if let Token::Ident(name) = token
            && (name == "u64" || name == "f64")
        {
            errors.push(format!("{name} is not allowed"));
        }
    }
    for window in parsed.tokens.windows(4) {
        if is_ident(&window[0], "atomic")
            && window[1] == Token::Punct('<')
            && is_ident(&window[2], "f32")
            && window[3] == Token::Punct('>')
        {
            errors.push("atomic<f32> is not allowed".to_owned());
        }
    }

    for function in &parsed.functions {
        for attr in function
            .attributes
            .iter()
            .filter(|attr| attr.name == "workgroup_size")
        {
            if !is_workgroup_size_64(attr) {
                errors.push(format!(
                    "function {}: @workgroup_size must be exactly 64",
                    function.name
                ));
            }
        }
    }

    let entries: Vec<&FunctionDef> = parsed
        .functions
        .iter()
        .filter(|function| {
            function
                .attributes
                .iter()
                .any(|attr| attr.name == "compute")
        })
        .collect();
    if entries.is_empty() {
        errors.push("no compute entry point found".to_owned());
    }

    for entry in entries {
        let has_workgroup_size = entry
            .attributes
            .iter()
            .any(|attr| attr.name == "workgroup_size");
        if !has_workgroup_size {
            errors.push(format!(
                "entry point {}: missing @workgroup_size",
                entry.name
            ));
        }
        let used = reachable_identifiers(entry, &parsed.functions);
        let storage = count_referenced(&used, &parsed.bindings.storage);
        let uniform = count_referenced(&used, &parsed.bindings.uniform);
        if storage > 8 {
            errors.push(format!(
                "entry point {}: {storage} storage bindings exceed 8",
                entry.name
            ));
        }
        if uniform > 1 {
            errors.push(format!(
                "entry point {}: {uniform} uniform bindings exceed 1",
                entry.name
            ));
        }
        if storage + uniform > 12 {
            errors.push(format!(
                "entry point {}: {} total bindings exceed 12",
                entry.name,
                storage + uniform
            ));
        }
    }

    errors
}

#[test]
fn shader_guard_handles_comment_separated_tokens() {
    let mut source = String::new();
    for i in 0..9u32 {
        source.push_str(&format!(
            "@group(0) @binding({i}) var/*c*/</*c*/storage, read> d{i}: array<u32>;\n"
        ));
    }
    source.push_str("fn/*c*/helper() -> u32 {\n");
    for i in 0..9u32 {
        source.push_str(&format!("    let v{i} = d{i}[0];\n"));
    }
    source.push_str("    return d0[0];\n}\n");
    source.push_str(
        "@compute/*c*/@workgroup_size/*c*/( 64 ) fn/*c*/main() {\n    let x = helper();\n}\n",
    );

    let parsed = parse_shader(&source);
    let names: Vec<&str> = parsed.functions.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["helper", "main"]);
    assert_eq!(parsed.bindings.storage.len(), 9);
    assert!(
        parsed.functions[1]
            .attributes
            .iter()
            .any(|attr| attr.name == "compute")
    );
    assert!(reachable_identifiers(&parsed.functions[1], &parsed.functions).contains("d8"));

    let errors = shader_guard_errors(&source);
    assert!(
        errors.iter().any(|err| err.contains("9 storage bindings")),
        "comment-separated helper must still count bindings: {errors:?}"
    );
}

#[test]
fn shader_guard_handles_spaced_bindings_and_attributes() {
    let source = concat!(
        "@group(0) @binding(0) var < storage > data: array<u32>;\n",
        "@group(0) @binding(1) var < uniform > params: Params;\n",
        "@ compute @ workgroup_size ( 64 )\n",
        "fn main() {\n    let x = data[0];\n    let p = params;\n}\n",
    );

    let parsed = parse_shader(source);
    assert_eq!(parsed.bindings.storage, ["data"]);
    assert_eq!(parsed.bindings.uniform, ["params"]);
    assert_eq!(parsed.functions.len(), 1);
    assert!(
        parsed.functions[0]
            .attributes
            .iter()
            .any(|attr| attr.name == "compute")
    );
    assert!(
        parsed.functions[0]
            .attributes
            .iter()
            .any(|attr| attr.name == "workgroup_size" && is_workgroup_size_64(attr))
    );
    assert!(shader_guard_errors(source).is_empty());
}

#[test]
fn shader_guard_detects_spaced_and_commented_atomic_f32() {
    for atomic_type in ["atomic < f32 >", "atomic</*c*/f32>"] {
        let source = format!(
            "@group(0) @binding(0) var<storage, read_write> data: array<{atomic_type}>;\n\
             @compute @workgroup_size(64)\n\
             fn main() {{\n    let x = data[0];\n}}\n"
        );
        let errors = shader_guard_errors(&source);
        assert!(
            errors.iter().any(|err| err.contains("atomic<f32>")),
            "{atomic_type} must be rejected: {errors:?}"
        );
    }
}

#[test]
fn shader_guard_ignores_forbidden_text_in_comments() {
    let source = concat!(
        "// no u64, f64 or atomic<f32> in this shader\n",
        "/* nested /* comment */ u64 f64 atomic < f32 > */\n",
        "@group(0) @binding(0) var<storage, read> data: array<u32>;\n",
        "fn helper_u64_name() -> u32 {\n    return data[0];\n}\n",
        "@compute @workgroup_size(64)\n",
        "fn main() {\n    let x = helper_u64_name();\n}\n",
    );
    let errors = shader_guard_errors(source);
    assert!(
        errors.is_empty(),
        "comment text and identifiers must not trigger forbidden checks: {errors:?}"
    );
}

#[test]
fn shader_guard_rejects_missing_or_wrong_workgroup_size() {
    let missing = "@compute fn main() {\n}\n";
    let errors = shader_guard_errors(missing);
    assert!(
        errors
            .iter()
            .any(|err| err.contains("missing @workgroup_size")),
        "undecorated entry point must be rejected: {errors:?}"
    );

    let wrong = "@compute @workgroup_size(32) fn main() {\n}\n";
    let errors = shader_guard_errors(wrong);
    assert!(
        errors.iter().any(|err| err.contains("must be exactly 64")),
        "wrong workgroup size must be rejected: {errors:?}"
    );

    let multi_dim = "@compute @workgroup_size(64, 1, 1) fn main() {\n}\n";
    let errors = shader_guard_errors(multi_dim);
    assert!(
        errors.iter().any(|err| err.contains("must be exactly 64")),
        "multi-dimensional workgroup size must be rejected: {errors:?}"
    );

    let partial = concat!(
        "@compute @workgroup_size(64) fn decorated() {\n}\n",
        "@compute fn undecorated() {\n}\n",
    );
    let errors = shader_guard_errors(partial);
    assert!(
        errors
            .iter()
            .any(|err| err.contains("undecorated") && err.contains("missing @workgroup_size")),
        "every entry point must carry the attribute: {errors:?}"
    );
}
