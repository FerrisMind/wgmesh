use super::*;

const TEST_WGSL: &str = r"
@compute @workgroup_size(1)
fn main() {}
";

const BOUND_WGSL: &str = r"
struct Params { n: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < params.n) { output[gid.x] = input[gid.x] + 1u; }
}
";

fn bound_bindings() -> [BindingSpec; 3] {
    [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
    ]
}

#[test]
fn shader_key_is_content_addressed() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));

    let first = TEST_WGSL.to_owned();
    let second = String::from(TEST_WGSL);
    assert!(!std::ptr::eq(first.as_ptr(), second.as_ptr()));

    cache.shader_module(&first).expect("first module");
    cache.shader_module(&second).expect("second module");
    assert_eq!(cache.lock().modules.len(), 1);
}

#[test]
fn binding_specs_are_sorted_in_layout_key() {
    let canonical = canonical_bindings(&[
        BindingSpec::storage(3),
        BindingSpec::uniform(1),
        BindingSpec::storage(2),
    ])
    .expect("canonical bindings");
    assert_eq!(
        canonical,
        vec![
            BindingSpec::uniform(1),
            BindingSpec::storage(2),
            BindingSpec::storage(3),
        ]
    );

    match canonical_bindings(&[BindingSpec::storage(1), BindingSpec::uniform(1)]) {
        Err(WgMeshError::InvalidInput(_)) => {}
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn pipeline_key_depends_on_source_entry_point_and_layout() {
    let key =
        |entry: &str, bindings: Vec<BindingSpec>| -> PipelineKey { (Arc::from(entry), bindings) };
    let base = key("main", vec![BindingSpec::uniform(0)]);
    let same = key("main", vec![BindingSpec::uniform(0)]);
    let other_entry = key("other", vec![BindingSpec::uniform(0)]);
    let other_layout = key("main", vec![BindingSpec::storage(0)]);

    assert_eq!(base, same);
    assert_ne!(base, other_entry);
    assert_ne!(base, other_layout);

    let mut map: FxHashMap<Arc<str>, FxHashMap<PipelineKey, u32>> = FxHashMap::default();
    map.entry(Arc::from("src")).or_default().insert(base, 1u32);
    map.entry(Arc::from("src")).or_default().insert(same, 2u32);
    map.entry(Arc::from("src2"))
        .or_default()
        .insert(other_layout, 3u32);
    assert_eq!(map["src"].len(), 1);
    assert_eq!(map.len(), 2);
}

#[test]
fn layout_cache_reuses_layouts_and_clear_resets_state() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));
    let bindings = [BindingSpec::uniform(0), BindingSpec::storage(1)];

    let _first = cache.bind_group_layout(&bindings).expect("first layout");
    let _second = cache
        .bind_group_layout(&[bindings[1], bindings[0]])
        .expect("permuted layout");
    assert_eq!(cache.lock().layouts.len(), 1);
    assert_eq!(cache.lock().pipeline_layouts.len(), 1);

    cache
        .compute_pipeline(TEST_WGSL, "main", &[])
        .expect("pipeline");
    assert_eq!(cache.cached_pipeline_count(), 1);

    cache.clear();
    {
        let shared = cache.lock();
        assert_eq!(shared.modules.len(), 0);
        assert_eq!(shared.layouts.len(), 0);
        assert_eq!(shared.pipeline_layouts.len(), 0);
    }
    assert_eq!(cache.cached_pipeline_count(), 0);
}

#[test]
fn shared_handles_see_one_cache() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut first = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));
    let mut second = first.share();
    let bindings = bound_bindings();

    first
        .compute_pipeline(BOUND_WGSL, "main", &bindings)
        .expect("pipeline through first handle");
    assert_eq!(second.cached_pipeline_count(), 1);
    second
        .compute_pipeline(BOUND_WGSL, "main", &bindings)
        .expect("pipeline through second handle");
    assert_eq!(first.cached_pipeline_count(), 1);
    assert_eq!(first.lock().modules.len(), 1);
}

#[test]
fn distinct_sources_and_specs_create_distinct_pipelines() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));
    let bindings = bound_bindings();
    let changed_specs = [
        BindingSpec::uniform(0),
        BindingSpec::storage_read_only(1),
        BindingSpec::storage(2),
        BindingSpec::uniform(3),
    ];
    let other_source = format!("{BOUND_WGSL}\n// distinct source");

    cache
        .compute_pipeline(BOUND_WGSL, "main", &bindings)
        .expect("base pipeline");
    cache
        .compute_pipeline(BOUND_WGSL, "main", &changed_specs)
        .expect("changed specs pipeline");
    cache
        .compute_pipeline(&other_source, "main", &bindings)
        .expect("other source pipeline");

    assert_eq!(cache.cached_pipeline_count(), 3);
    assert_eq!(cache.lock().modules.len(), 2);
}

#[test]
fn clear_on_one_handle_empties_the_shared_cache() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut first = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));
    let mut second = first.share();
    let bindings = bound_bindings();

    first
        .compute_pipeline(BOUND_WGSL, "main", &bindings)
        .expect("pipeline");
    second.clear();

    assert_eq!(first.cached_pipeline_count(), 0);
    let shared = first.lock();
    assert_eq!(shared.modules.len(), 0);
    assert_eq!(shared.layouts.len(), 0);
    assert_eq!(shared.pipeline_layouts.len(), 0);
}

#[test]
fn poisoned_lock_is_recovered() {
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    let mut cache = PipelineCache::new(ctx.device().expect("shared GPU context has a device"));
    let shared = Arc::clone(&cache.shared);
    let result = std::thread::spawn(move || {
        let _guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
        panic!("poison the pipeline cache mutex");
    })
    .join();
    assert!(result.is_err());

    assert_eq!(cache.cached_pipeline_count(), 0);
    let bindings = bound_bindings();
    cache
        .compute_pipeline(BOUND_WGSL, "main", &bindings)
        .expect("pipeline through poisoned cache");
    assert_eq!(cache.cached_pipeline_count(), 1);
    cache.clear();
    assert_eq!(cache.cached_pipeline_count(), 0);
}
