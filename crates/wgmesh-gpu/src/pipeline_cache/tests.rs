use super::*;

const TEST_WGSL: &str = r"
@compute @workgroup_size(1)
fn main() {}
";

fn test_gpu() -> Option<wgmesh_gpu_testkit::TestGpu> {
    match wgmesh_gpu_testkit::TestGpu::new(wgpu::Backends::PRIMARY) {
        Ok(gpu) => Some(gpu),
        Err(err) if std::env::var_os("WGMESH_REQUIRE_GPU").is_some() => {
            panic!("GPU required but testkit initialization failed: {err}");
        }
        Err(err) => {
            eprintln!("skipping GPU test: {err}");
            None
        }
    }
}

#[test]
fn shader_key_is_content_addressed() {
    let Some(gpu) = test_gpu() else {
        return;
    };
    let mut cache = PipelineCache::new(&gpu.device);

    let first = TEST_WGSL.to_owned();
    let second = String::from(TEST_WGSL);
    assert!(!std::ptr::eq(first.as_ptr(), second.as_ptr()));

    cache.shader_module(&first).expect("first module");
    cache.shader_module(&second).expect("second module");
    assert_eq!(cache.modules.len(), 1);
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
    let key = |source: &str, entry_point: &str, bindings: Vec<BindingSpec>| PipelineKey {
        source: source.to_owned(),
        entry_point: entry_point.to_owned(),
        bindings,
    };
    let base = key("src", "main", vec![BindingSpec::uniform(0)]);
    let same = key("src", "main", vec![BindingSpec::uniform(0)]);
    let other_source = key("src2", "main", vec![BindingSpec::uniform(0)]);
    let other_entry = key("src", "other", vec![BindingSpec::uniform(0)]);
    let other_layout = key("src", "main", vec![BindingSpec::storage(0)]);

    assert_eq!(base, same);
    assert_ne!(base, other_source);
    assert_ne!(base, other_entry);
    assert_ne!(base, other_layout);

    let mut map = FxHashMap::default();
    map.insert(base, 1u32);
    map.insert(same, 2u32);
    assert_eq!(map.len(), 1);
}

#[test]
fn layout_cache_reuses_layouts_and_clear_resets_state() {
    let Some(gpu) = test_gpu() else {
        return;
    };
    let mut cache = PipelineCache::new(&gpu.device);
    let bindings = [BindingSpec::uniform(0), BindingSpec::storage(1)];

    let _first = cache.bind_group_layout(&bindings).expect("first layout");
    let _second = cache
        .bind_group_layout(&[bindings[1], bindings[0]])
        .expect("permuted layout");
    assert_eq!(cache.layouts.len(), 1);
    assert_eq!(cache.pipeline_layouts.len(), 1);

    cache
        .compute_pipeline(TEST_WGSL, "main", &[])
        .expect("pipeline");
    assert_eq!(cache.cached_pipeline_count(), 1);

    cache.clear();
    assert_eq!(cache.modules.len(), 0);
    assert_eq!(cache.layouts.len(), 0);
    assert_eq!(cache.pipeline_layouts.len(), 0);
    assert_eq!(cache.cached_pipeline_count(), 0);
}
