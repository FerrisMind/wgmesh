use super::*;

#[test]
fn radix_pass_and_bin_constants() {
    assert_eq!(RADIX_PASSES, 4);
    assert_eq!(RADIX_BINS, 256);
    assert_eq!(std::mem::size_of::<RadixParams>(), 16);
    for pass in 0..RADIX_PASSES {
        assert_eq!(shift_for_pass(pass), pass * 8);
    }
}

#[test]
fn bin_major_constant_layout() {
    assert_eq!(RADIX_BINS, 256);
    assert_eq!(RADIX_BINS % crate::primitives::WORKGROUP_SIZE, 0);
    let Some(ctx) = crate::tests::gpu::shared_gpu_context() else {
        return;
    };
    for n in [1u32, 64, 65, 4097] {
        let blocks = workgroup_count(n);
        let expected = u64::from(blocks) * u64::from(RADIX_BINS) * 4;
        assert_eq!(hist_bytes_for(n), expected, "n {n} formula bytes");
        // Buffers allocated by `RadixScratch::new` must have exactly the bin-major size.
        let mut pool = BufferPool::from_context(&ctx).expect("buffer pool");
        let scratch = RadixScratch::new(&mut pool, n).expect("radix scratch");
        assert_eq!(scratch.hist.size(), expected, "n {n} hist bytes");
        assert_eq!(
            scratch.hist_offsets.size(),
            expected,
            "n {n} hist_offsets bytes"
        );
        scratch.release(&mut pool);
    }
}
