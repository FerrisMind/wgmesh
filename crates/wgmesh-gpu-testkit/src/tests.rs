use super::*;

use std::sync::{Mutex, MutexGuard};

// Windows Vulkan adapter enumeration can fail transiently when two testkit
// tests initialize independent instances concurrently. Serialize the two
// device-initializing smoke tests within this test binary.
static GPU_INIT_LOCK: Mutex<()> = Mutex::new(());

fn lock_gpu_init() -> MutexGuard<'static, ()> {
    GPU_INIT_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn flag_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|value| {
        let value = value.to_string_lossy();
        !matches!(value.to_ascii_lowercase().as_str(), "0" | "false")
    })
}

fn require_gpu() -> bool {
    flag_enabled(std::env::var_os("WGMESH_REQUIRE_GPU").as_deref())
}

#[test]
fn require_gpu_flag_parsing_matches_contract() {
    assert!(!flag_enabled(None));
    for disabled in ["0", "false", "FALSE", "False"] {
        assert!(
            !flag_enabled(Some(std::ffi::OsStr::new(disabled))),
            "{disabled}"
        );
    }
    for enabled in ["1", "true", "TRUE", "yes", ""] {
        assert!(
            flag_enabled(Some(std::ffi::OsStr::new(enabled))),
            "{enabled}"
        );
    }
}

#[test]
fn backend_parser_maps_names_and_lists() {
    assert_eq!(
        parse_test_backends("vulkan").ok(),
        Some(wgpu::Backends::VULKAN)
    );
    assert_eq!(parse_test_backends("dx12").ok(), Some(wgpu::Backends::DX12));
    assert_eq!(
        parse_test_backends("metal").ok(),
        Some(wgpu::Backends::METAL)
    );
    assert_eq!(
        parse_test_backends("primary").ok(),
        Some(wgpu::Backends::PRIMARY)
    );
    assert_eq!(
        parse_test_backends(" VULKAN, dx12 ").ok(),
        Some(wgpu::Backends::VULKAN | wgpu::Backends::DX12)
    );
    assert_eq!(
        parse_test_backends("metal,vulkan").ok(),
        Some(wgpu::Backends::METAL | wgpu::Backends::VULKAN)
    );
    assert_eq!(
        parse_test_backends("none").ok(),
        Some(wgpu::Backends::empty())
    );
    assert_eq!(
        parse_test_backends(" NONE ").ok(),
        Some(wgpu::Backends::empty())
    );
    assert_eq!(
        parse_test_backends(",none,").ok(),
        Some(wgpu::Backends::empty()),
        "empty list entries are ignored around none"
    );
}

#[test]
fn backend_parser_defaults_blank_to_primary() {
    assert_eq!(parse_test_backends("").ok(), Some(wgpu::Backends::PRIMARY));
    assert_eq!(
        parse_test_backends("  ").ok(),
        Some(wgpu::Backends::PRIMARY)
    );
    assert_eq!(
        parse_test_backends(" , ").ok(),
        Some(wgpu::Backends::PRIMARY),
        "empty list entries should behave like a blank spec"
    );
    assert_eq!(
        TestSelection::from_parts(None, None).expect("default selection"),
        TestSelection {
            backends: wgpu::Backends::PRIMARY,
            adapter_filter: None,
        }
    );
}

#[test]
fn backend_parser_rejects_unknown_names() {
    for spec in [
        "gl",
        "vulkan,opengl",
        "primary,unknown",
        "vulkan,,bogus",
        "none,vulkan",
        "vulkan,none",
        "none,dx12,metal",
        "none,none,dx12",
    ] {
        assert!(
            matches!(parse_test_backends(spec), Err(WgMeshError::InvalidInput(_))),
            "expected InvalidInput for {spec:?}, got {:?}",
            parse_test_backends(spec)
        );
    }
}

#[test]
fn selector_normalizes_adapter_filter() {
    let none = TestSelection::from_parts(Some("vulkan"), Some("   ")).expect("blank filter");
    assert_eq!(none.adapter_filter, None);
    assert_eq!(none.backends, wgpu::Backends::VULKAN);

    let filtered =
        TestSelection::from_parts(Some("dx12,metal"), Some("  Alpha GPU ")).expect("filtered");
    assert_eq!(filtered.adapter_filter.as_deref(), Some("Alpha GPU"));
    assert_eq!(
        filtered.backends,
        wgpu::Backends::DX12 | wgpu::Backends::METAL
    );
}

#[test]
fn adapter_matching_is_unique_case_insensitive_substring() {
    let names = ["Example Compute 100", "Example Compute 200"];
    assert_eq!(select_adapter_index(names, "compute 100").ok(), Some(0));
    assert_eq!(
        select_adapter_index(names, "EXAMPLE COMPUTE 200").ok(),
        Some(1)
    );
    assert!(matches!(
        select_adapter_index(names, "absent"),
        Err(WgMeshError::NoAdapter(_))
    ));
    assert!(matches!(
        select_adapter_index(names, "example"),
        Err(WgMeshError::NoAdapter(_))
    ));
}

#[test]
fn env_unicode_error_preserves_var_error_source() {
    let upstream = std::env::VarError::NotUnicode(std::ffi::OsString::from("invalid"));
    let error = env_error(TEST_BACKEND_ENV, upstream);
    assert!(matches!(error, WgMeshError::InvalidInput(_)), "{error:?}");
    assert_eq!(
        error.to_string(),
        format!("invalid input: {TEST_BACKEND_ENV} is not valid UTF-8")
    );
    let source = std::error::Error::source(&error).expect("VarError source is preserved");
    assert!(matches!(
        source.downcast_ref::<std::env::VarError>(),
        Some(std::env::VarError::NotUnicode(_))
    ));
}

#[test]
fn empty_backend_selection_preserves_request_adapter_source() {
    let selection = TestSelection::new(wgpu::Backends::empty(), None);
    let error = match TestGpu::with_selection(&selection) {
        Ok(_) => panic!("empty backend mask cannot provide an adapter"),
        Err(error) => error,
    };
    assert!(matches!(error, WgMeshError::NoAdapter(_)), "{error:?}");
    let source = std::error::Error::source(&error).expect("adapter source is preserved");
    assert!(source.downcast_ref::<wgpu::RequestAdapterError>().is_some());
}

#[test]
fn testkit_initializes_or_reports_explicit_skip() {
    let _guard = lock_gpu_init();
    match TestGpu::new(wgpu::Backends::PRIMARY) {
        Ok(gpu) => assert!(!gpu.adapter_info.name.is_empty()),
        Err(err) if require_gpu() => {
            panic!("GPU required but initialization failed: {err}");
        }
        Err(WgMeshError::NoAdapter(reason)) => {
            eprintln!("skipping GPU testkit smoke: no adapter ({reason})");
        }
        Err(other) => panic!("unexpected GPU testkit error: {other}"),
    }
}

#[test]
fn testkit_initializes_with_environment_selection_or_reports_skip() {
    let _guard = lock_gpu_init();
    let selection = TestSelection::from_env();
    assert!(
        selection.is_ok(),
        "matrix selector environment is invalid: {:?}",
        selection.err()
    );
    let Ok(selection) = selection else {
        return;
    };
    match TestGpu::with_selection(&selection) {
        Ok(gpu) => {
            assert!(!gpu.adapter_info.name.is_empty());
            if let Some(filter) = &selection.adapter_filter {
                assert!(
                    gpu.adapter_info
                        .name
                        .to_ascii_lowercase()
                        .contains(&filter.to_ascii_lowercase()),
                    "selected adapter {:?} does not match filter {filter:?}",
                    gpu.adapter_info.name
                );
            }
        }
        Err(err) if require_gpu() => {
            panic!("GPU required but selected initialization failed: {err}");
        }
        Err(
            WgMeshError::NoAdapter(reason)
            | WgMeshError::BackendUnsupported(reason)
            | WgMeshError::DeviceLost(reason),
        ) => {
            eprintln!("skipping GPU testkit selection smoke: {reason}");
        }
        Err(other) => panic!("unexpected selected GPU testkit error: {other}"),
    }
}

#[test]
fn max_workgroups_parser_maps_decimal_and_blank() {
    assert_eq!(parse_test_max_workgroups("").expect("empty"), None);
    assert_eq!(parse_test_max_workgroups("   ").expect("blank"), None);
    assert_eq!(parse_test_max_workgroups("1").expect("one"), Some(1));
    assert_eq!(
        parse_test_max_workgroups(" 256 ").expect("trimmed"),
        Some(256)
    );
    assert_eq!(parse_test_max_workgroups("0").expect("zero"), Some(0));
    assert_eq!(
        parse_test_max_workgroups(&u32::MAX.to_string()).expect("max"),
        Some(u32::MAX)
    );
}

#[test]
fn max_workgroups_parser_rejects_invalid_values() {
    for spec in ["abc", "-1", "1.5", "4294967296", "3x"] {
        let err = parse_test_max_workgroups(spec).expect_err(spec);
        assert!(matches!(err, WgMeshError::InvalidInput(_)), "{spec}: {err}");
        assert!(
            err.to_string().contains(TEST_MAX_WORKGROUPS_ENV),
            "{spec}: {err}"
        );
    }
}
