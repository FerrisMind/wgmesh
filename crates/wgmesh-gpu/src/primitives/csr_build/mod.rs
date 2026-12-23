//! CSR adjacency structure build primitive.
//!
//! Builds row offsets and row-grouped values from per-element rows. The build runs as a count
//! pass with atomic increments, an exclusive scan of the counts, a stable radix sort of element
//! indices by row, and a gather pass that reorders values through the sorted indices.

use bytemuck::{Pod, Zeroable};
use wgmesh_core::{Result, WgMeshError};

use super::radix_sort_pairs::{RadixScratch, encode_radix_sort_pairs};
use super::scan::{ScanParams, ScanScratch, encode_scan};
use super::{validate_len, workgroup_count};
use crate::error::capture_gpu_errors;
use crate::{BindingSpec, BufferKind, BufferPool, GpuContext, PipelineCache};

const CSR_COUNT_WGSL: &str = include_str!("../../shaders/csr_count.wgsl");
const CSR_GATHER_WGSL: &str = include_str!("../../shaders/csr_gather.wgsl");

/// Uniform control block matching the count shader's `CsrCountParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CsrCountParams {
    m: u32,
    n_rows: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Uniform control block matching the gather shader's `CsrGatherParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CsrGatherParams {
    n: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// CSR build result: `offsets` has `n_rows + 1` entries, `data` holds input values grouped by row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrResult {
    offsets: Vec<u32>,
    data: Vec<u32>,
}

impl CsrResult {
    /// Row offsets (`len == n_rows + 1`), exclusive, `offsets[0] == 0`.
    pub fn offsets(&self) -> &[u32] {
        &self.offsets
    }

    /// Values grouped by row; within a row values preserve their original input order.
    pub fn data(&self) -> &[u32] {
        &self.data
    }

    /// Consume the result into `(offsets, data)`.
    pub fn into_parts(self) -> (Vec<u32>, Vec<u32>) {
        (self.offsets, self.data)
    }
}

/// Validate host-side CSR inputs and return the number of elements as `u32`.
fn validate_inputs(n_rows: u32, rows: &[u32], values: &[u32]) -> Result<u32> {
    if rows.len() != values.len() {
        return Err(WgMeshError::InvalidInput(format!(
            "rows length {} does not match values length {}",
            rows.len(),
            values.len()
        )));
    }
    let m = validate_len(rows.len())?;
    if n_rows == 0 {
        if m == 0 {
            return Ok(0);
        }
        return Err(WgMeshError::InvalidInput(format!(
            "n_rows is 0 but rows has {m} entries"
        )));
    }
    if n_rows == u32::MAX {
        return Err(WgMeshError::InvalidInput(
            "n_rows == u32::MAX does not fit offsets length n_rows + 1 in u32".to_owned(),
        ));
    }
    if let Some(&row) = rows.iter().find(|&&row| row >= n_rows) {
        return Err(WgMeshError::InvalidInput(format!(
            "row {row} is out of range for n_rows {n_rows}"
        )));
    }
    Ok(m)
}

fn validate_blocks(ctx: &GpuContext, n: u32, what: &str) -> Result<()> {
    let blocks = workgroup_count(n);
    let max = ctx.limits()?.max_compute_workgroups_per_dimension;
    if blocks > max {
        return Err(WgMeshError::LimitExceeded(format!(
            "csr build {what} requires {blocks} workgroups, exceeding max_compute_workgroups_per_dimension {max}"
        )));
    }
    Ok(())
}

fn validate_offsets_size(ctx: &GpuContext, n_rows: u32) -> Result<()> {
    let bytes = u64::from(n_rows).saturating_add(1) * 4;
    let limits = ctx.limits()?;
    if bytes > limits.max_buffer_size {
        return Err(WgMeshError::LimitExceeded(format!(
            "csr offsets buffer size {bytes} exceeds max_buffer_size {}",
            limits.max_buffer_size
        )));
    }
    if bytes > limits.max_storage_buffer_binding_size {
        return Err(WgMeshError::LimitExceeded(format!(
            "csr offsets buffer size {bytes} exceeds max_storage_buffer_binding_size {}",
            limits.max_storage_buffer_binding_size
        )));
    }
    Ok(())
}

/// Build CSR adjacency from per-element `rows` and `values`.
///
/// `rows.len() == values.len()`; every row must be `< n_rows`. The output `data` is stable with
/// respect to input order within each row (built via count -> exclusive scan -> stable radix
/// scatter).
///
/// # Errors
/// - `InvalidInput` if `rows.len() != values.len()`, `n_rows == 0` with non-empty `rows`, any row
///   `>= n_rows`, `n_rows == u32::MAX`, or lengths exceed `u32::MAX`.
/// - `LimitExceeded` if buffers or dispatch counts exceed device limits.
pub fn csr_build_u32(
    ctx: &GpuContext,
    pool: &mut BufferPool,
    cache: &mut PipelineCache,
    n_rows: u32,
    rows: &[u32],
    values: &[u32],
) -> Result<CsrResult> {
    let m = validate_inputs(n_rows, rows, values)?;
    if n_rows == 0 {
        return Ok(CsrResult {
            offsets: vec![0],
            data: Vec::new(),
        });
    }
    validate_offsets_size(ctx, n_rows)?;
    if m == 0 {
        return Ok(CsrResult {
            offsets: vec![0; n_rows as usize + 1],
            data: Vec::new(),
        });
    }
    validate_blocks(ctx, n_rows, "scan")?;
    validate_blocks(ctx, m, "count/gather")?;

    let count_params = CsrCountParams {
        m,
        n_rows,
        _pad0: 0,
        _pad1: 0,
    };
    let scan_params = ScanParams::new(n_rows, false);
    let gather_params = CsrGatherParams {
        n: m,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };

    let mut tracked: Vec<(BufferKind, wgpu::Buffer)> = Vec::new();
    let result = (|| -> Result<CsrResult> {
        let device = ctx.device()?;
        let queue = ctx.queue()?;

        let zeros = vec![0u32; n_rows as usize];
        let counts_buf = upload_tracked(pool, &zeros, &mut tracked)?;
        let rows_buf = upload_tracked(pool, rows, &mut tracked)?;
        let values_buf = upload_tracked(pool, values, &mut tracked)?;
        let offsets_buf =
            acquire_tracked(pool, u64::from(n_rows).saturating_add(1) * 4, &mut tracked)?;
        let data_buf = acquire_tracked(pool, u64::from(m) * 4, &mut tracked)?;
        let count_params_buf = uniform_tracked(pool, &count_params, &mut tracked)?;
        let scan_params_buf = uniform_tracked(pool, &scan_params, &mut tracked)?;
        let gather_params_buf = uniform_tracked(pool, &gather_params, &mut tracked)?;

        let scan_scratch = ScanScratch::new(pool, n_rows)?;
        let mut radix_scratch = match RadixScratch::new(pool, m) {
            Ok(scratch) => scratch,
            Err(err) => {
                scan_scratch.release(pool);
                return Err(err);
            }
        };
        let indices: Vec<u32> = (0..m).collect();
        let idx_buf = match upload_tracked(pool, &indices, &mut tracked) {
            Ok(buffer) => buffer,
            Err(err) => {
                scan_scratch.release(pool);
                radix_scratch.release(pool);
                return Err(err);
            }
        };

        let run = (|| -> Result<CsrResult> {
            let count_specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage(2),
            ];
            let count_layout = cache.bind_group_layout(&count_specs)?;
            let count_pipeline = cache.compute_pipeline(CSR_COUNT_WGSL, "main", &count_specs)?;
            let count_group = capture_gpu_errors(device, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wgmesh-csr-count"),
                    layout: &count_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: count_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: rows_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: counts_buf.as_entire_binding(),
                        },
                    ],
                })
            })?;

            let gather_specs = [
                BindingSpec::uniform(0),
                BindingSpec::storage_read_only(1),
                BindingSpec::storage_read_only(2),
                BindingSpec::storage(3),
            ];
            let gather_layout = cache.bind_group_layout(&gather_specs)?;
            let gather_pipeline = cache.compute_pipeline(CSR_GATHER_WGSL, "main", &gather_specs)?;
            let gather_group = capture_gpu_errors(device, || {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("wgmesh-csr-gather"),
                    layout: &gather_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: gather_params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: radix_scratch.values_a.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: values_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: data_buf.as_entire_binding(),
                        },
                    ],
                })
            })?;

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("wgmesh-csr-build"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wgmesh-csr-count-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&count_pipeline);
                pass.set_bind_group(0, &count_group, &[]);
                pass.dispatch_workgroups(workgroup_count(m), 1, 1);
            }
            encode_scan(
                ctx,
                cache,
                &mut encoder,
                &counts_buf,
                &offsets_buf,
                n_rows,
                &scan_params_buf,
                &scan_scratch,
            )?;
            encode_radix_sort_pairs(
                ctx,
                cache,
                &mut encoder,
                &rows_buf,
                &idx_buf,
                &mut radix_scratch,
            )?;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("wgmesh-csr-gather-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gather_pipeline);
                pass.set_bind_group(0, &gather_group, &[]);
                pass.dispatch_workgroups(workgroup_count(m), 1, 1);
            }
            // Offsets[0..n_rows] are written by the scan; the sentinel offsets[n_rows] = m is
            // queued before the compute submit so it completes ahead of the scan writes.
            queue.write_buffer(&offsets_buf, u64::from(n_rows) * 4, bytemuck::bytes_of(&m));
            let _ = queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|err| {
                    WgMeshError::BufferMapFailed(format!("device poll failed: {err}"))
                })?;
            let offsets = pool.readback::<u32>(&offsets_buf, n_rows as usize + 1)?;
            let data = pool.readback::<u32>(&data_buf, m as usize)?;
            Ok(CsrResult { offsets, data })
        })();

        scan_scratch.release(pool);
        radix_scratch.release(pool);
        run
    })();

    for (kind, buffer) in tracked {
        pool.release(kind, buffer);
    }
    result
}

fn upload_tracked<T: Pod>(
    pool: &mut BufferPool,
    data: &[T],
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload(data)?;
    tracked.push((BufferKind::Storage, buffer.clone()));
    Ok(buffer)
}

fn acquire_tracked(
    pool: &mut BufferPool,
    bytes: u64,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.acquire(BufferKind::Storage, bytes)?;
    tracked.push((BufferKind::Storage, buffer.clone()));
    Ok(buffer)
}

fn uniform_tracked<T: Pod>(
    pool: &mut BufferPool,
    params: &T,
    tracked: &mut Vec<(BufferKind, wgpu::Buffer)>,
) -> Result<wgpu::Buffer> {
    let buffer = pool.upload_uniform(params)?;
    tracked.push((BufferKind::Uniform, buffer.clone()));
    Ok(buffer)
}

#[cfg(test)]
mod tests;
