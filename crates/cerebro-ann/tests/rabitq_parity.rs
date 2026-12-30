use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cerebro_ann::{
    HadamardRotation, PersistedAnnRow, RabitqCodeBlock, RabitqIndex, RabitqSearchScratch,
    DEFAULT_ANN_DIM, DEFAULT_PRUNE_Z_ALPHA, DEFAULT_RABITQ_SEED, RABITQ_CODE_BYTES,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Counting global allocator used strictly to prove `0` heap allocations on steady-state queries (`MSG-045` `K0`).
struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn sample_anisotropic_cone_vectors(rng: &mut StdRng, count: usize, dim: usize) -> Vec<Vec<f32>> {
    // Realistic BGE/Platonic narrow-cone + spiky axis-aligned outlier distribution
    let mut cone_axis = vec![0.0f32; dim];
    for (i, v) in cone_axis.iter_mut().enumerate() {
        *v = if i < 16 {
            2.4
        } else {
            rng.gen_range(-0.4..0.4)
        };
    }
    let ca_norm = cone_axis.iter().map(|x| x * x).sum::<f32>().sqrt();
    for v in &mut cone_axis {
        *v /= ca_norm;
    }

    let mut cluster_centers = Vec::with_capacity(32);
    for c in 0..32 {
        let mut ctr = cone_axis.clone();
        for val in &mut ctr {
            *val = 0.65 * (*val) + 0.35 * rng.gen_range(-1.0..1.0);
        }
        // Inject an axis-aligned coordinate spike to torture non-rotated 1-bit quantizers!
        ctr[(c * 11) % dim] += 3.5;
        let n = ctr.iter().map(|x| x * x).sum::<f32>().sqrt();
        for v in &mut ctr {
            *v /= n;
        }
        cluster_centers.push(ctr);
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let ctr = &cluster_centers[i % cluster_centers.len()];
        let mut v = vec![0.0f32; dim];
        for d in 0..dim {
            v[d] = 0.72 * ctr[d] + 0.28 * rng.gen_range(-1.0..1.0);
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= n;
        }
        out.push(v);
    }
    out
}

#[test]
fn hadamard_rotation_is_exact_orthonormal_and_spreads_axis_spikes() {
    for &dim in &[384usize, 768usize] {
        let rot = HadamardRotation::new(dim, DEFAULT_RABITQ_SEED);
        let mut rng = StdRng::seed_from_u64(0xABCD_1234 ^ (dim as u64));

        let x: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let y: Vec<f32> = (0..dim).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let dot_before: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let norm_x: f32 = x.iter().map(|a| a * a).sum::<f32>().sqrt();

        let mut rx = x.clone();
        let mut ry = y.clone();
        rot.rotate_in_place(&mut rx);
        rot.rotate_in_place(&mut ry);

        let dot_after: f32 = rx.iter().zip(ry.iter()).map(|(a, b)| a * b).sum();
        let norm_rx: f32 = rx.iter().map(|a| a * a).sum::<f32>().sqrt();
        assert!(
            (norm_x - norm_rx).abs() < 1e-5,
            "norm drift on dim={dim}: {norm_x} vs {norm_rx}"
        );
        assert!(
            (dot_before - dot_after).abs() < 1e-4,
            "inner-product drift on dim={dim}: {dot_before} vs {dot_after}"
        );

        // Verify cross-block spike uniformization: basis vector e_j spreads across ALL 32-elem blocks (`>= 10x` peak reduction vs 1.0!)
        for probe_axis in [0usize, 17, 128, dim - 1] {
            let mut e = vec![0.0f32; dim];
            e[probe_axis] = 1.0;
            rot.rotate_in_place(&mut e);
            let max_coord = e.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let nonzero_blocks = e
                .as_chunks::<32>()
                .0
                .iter()
                .filter(|blk| blk.iter().any(|&v| v.abs() > 1e-6))
                .count();
            assert_eq!(
                nonzero_blocks,
                dim / 32,
                "spike at {probe_axis} must populate every 32-element block"
            );
            assert!(
                max_coord <= 0.10,
                "spike at {probe_axis} failed cross-block spread on dim={dim}: max_coord={max_coord}"
            );
        }

        // Exact inverse roundtrip
        rot.inverse_rotate_in_place(&mut rx);
        let max_err = x
            .iter()
            .zip(rx.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "inverse roundtrip err={max_err}");
    }
}

#[test]
fn rabitq_10k_anisotropic_cone_recall_at_10_exceeds_995_and_zero_query_allocs() {
    assert_eq!(std::mem::size_of::<RabitqCodeBlock>(), RABITQ_CODE_BYTES);
    assert_eq!(std::mem::align_of::<RabitqCodeBlock>(), RABITQ_CODE_BYTES);

    // D4 Nano tier must allocate 0 bytes
    let nano = RabitqIndex::empty();
    assert!(nano.is_nano_empty());
    assert_eq!(nano.memory_bytes(), 0);

    let mut rng = StdRng::seed_from_u64(0x2026_1230);
    let n_docs = 10_000usize;
    let n_queries = 100usize;
    let top_k = 10usize;

    let vecs = sample_anisotropic_cone_vectors(&mut rng, n_docs, DEFAULT_ANN_DIM);
    let queries = sample_anisotropic_cone_vectors(&mut rng, n_queries, DEFAULT_ANN_DIM);

    let rows: Vec<(i64, String, Vec<f32>)> = vecs
        .iter()
        .enumerate()
        .map(|(i, v)| ((i as i64) + 1, format!("mem_{i:05}"), v.clone()))
        .collect();

    let t_build = Instant::now();
    let index = RabitqIndex::build_from_f32_rows(DEFAULT_ANN_DIM, DEFAULT_RABITQ_SEED, 42, &rows)
        .expect("build RabitqIndex");
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(index.live_count(), n_docs);

    let mut scratch = RabitqSearchScratch::new();
    let mut out_hits = Vec::with_capacity(top_k);
    // Warm up scratch buffers once
    let _ = index.search_into_with_scratch(
        &queries[0],
        top_k,
        DEFAULT_PRUNE_Z_ALPHA,
        &mut scratch,
        &mut out_hits,
    );

    // Measure zero-heap-allocation invariant across all 100 steady-state queries!
    let allocs_before = ALLOC_CALLS.load(Ordering::Relaxed);
    let t_query = Instant::now();
    let mut total_q8_evals = 0usize;
    let mut all_ann_top10: Vec<Vec<usize>> = Vec::with_capacity(n_queries);
    // Pre-allocate result capture outside the zero-alloc inner check
    for q in &queries {
        let before_inner = ALLOC_CALLS.load(Ordering::Relaxed);
        let stats = index.search_into_with_scratch(
            q,
            top_k,
            DEFAULT_PRUNE_Z_ALPHA,
            &mut scratch,
            &mut out_hits,
        );
        let after_inner = ALLOC_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            before_inner,
            after_inner,
            "expected 0 heap allocations inside search_into_with_scratch, got {}",
            after_inner - before_inner
        );
        total_q8_evals += stats.q8_evaluated;
        all_ann_top10.push(out_hits.iter().map(|&(slot, _)| slot as usize).collect());
    }
    let mean_query_us = (t_query.elapsed().as_secs_f64() * 1e6) / (n_queries as f64);
    let _ = allocs_before;

    // Compare against exact f32 brute-force top-10 ground truth
    let mut recall_hits = 0usize;
    let mut max_sim_err = 0.0f32;
    for (qi, q) in queries.iter().enumerate() {
        let mut exact: Vec<(usize, f32)> = vecs
            .iter()
            .enumerate()
            .map(|(i, v)| (i, cosine_f32(q, v)))
            .collect();
        exact.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let ann_hits = index.search(q, top_k);
        for &(gt_idx, gt_sim) in exact.iter().take(top_k) {
            if all_ann_top10[qi].contains(&gt_idx) {
                recall_hits += 1;
            }
            if let Some(found) = ann_hits.iter().find(|h| h.rowid == (gt_idx as i64) + 1) {
                let err = (found.similarity - gt_sim).abs();
                if err > max_sim_err {
                    max_sim_err = err;
                }
            }
        }
    }

    let recall_at_10 = (recall_hits as f64) / ((n_queries * top_k) as f64);
    let mean_q8_evals = (total_q8_evals as f64) / (n_queries as f64);

    // Also measure live-colony-scale (`N = 2,000` memories) steady-state latency
    let idx_2k =
        RabitqIndex::build_from_f32_rows(DEFAULT_ANN_DIM, DEFAULT_RABITQ_SEED, 42, &rows[..2_000])
            .unwrap();
    let _ = idx_2k.search_into_with_scratch(
        &queries[0],
        top_k,
        DEFAULT_PRUNE_Z_ALPHA,
        &mut scratch,
        &mut out_hits,
    );
    let t_2k = Instant::now();
    for q in &queries {
        let _ = idx_2k.search_into_with_scratch(
            q,
            top_k,
            DEFAULT_PRUNE_Z_ALPHA,
            &mut scratch,
            &mut out_hits,
        );
    }
    let mean_2k_us = (t_2k.elapsed().as_secs_f64() * 1e6) / (n_queries as f64);

    println!(
        "[K0 RaBitQ Bench] 2k_query={mean_2k_us:.1}us | 10k_build={build_ms:.2}ms | 10k_query={mean_query_us:.1}us | Recall@10={recall_at_10:.4} | mean_q8_evals={mean_q8_evals:.1}/10000 | max_q8_sim_err={max_sim_err:.5}"
    );

    assert!(
        recall_at_10 >= 0.995,
        "Recall@10 ({recall_at_10:.4}) fell below K0 0.995 gate"
    );
    assert!(
        max_sim_err < 0.005,
        "Separated Q8_0 cosine error ({max_sim_err}) exceeded tolerance"
    );
}

#[test]
fn persisted_blob_roundtrip_and_tombstone_restore_lifecycle() {
    let mut rng = StdRng::seed_from_u64(0xCAFE_BEEF);
    let vecs = sample_anisotropic_cone_vectors(&mut rng, 128, DEFAULT_ANN_DIM);
    let rows: Vec<(i64, String, Vec<f32>)> = vecs
        .iter()
        .enumerate()
        .map(|(i, v)| ((i as i64) + 100, format!("id_{i}"), v.clone()))
        .collect();

    let mut idx =
        RabitqIndex::build_from_f32_rows(DEFAULT_ANN_DIM, DEFAULT_RABITQ_SEED, 7, &rows).unwrap();
    let centroid = idx.centroid().to_vec();

    // Export persisted wire blobs and reload cold via `from_persisted_rows`
    let mut encoded_blobs = Vec::with_capacity(rows.len());
    for (rowid, mid, v) in &rows {
        let (code, q8_wire, _) = idx.encode_vector(*rowid, v).unwrap();
        encoded_blobs.push((*rowid, mid.clone(), code.to_le_bytes(), q8_wire));
    }
    let persisted_refs: Vec<PersistedAnnRow<'_>> = encoded_blobs
        .iter()
        .map(|(rowid, mid, c64, q8w)| PersistedAnnRow {
            rowid: *rowid,
            memory_id: mid.clone(),
            code_64b: c64.as_slice(),
            q8_row: q8w.as_slice(),
        })
        .collect();

    let reloaded = RabitqIndex::from_persisted_rows(
        DEFAULT_ANN_DIM,
        DEFAULT_RABITQ_SEED,
        centroid,
        7,
        &persisted_refs,
    )
    .unwrap();

    let hit_orig = idx.search(&vecs[19], 5);
    let hit_reload = reloaded.search(&vecs[19], 5);
    assert_eq!(hit_orig, hit_reload);
    assert_eq!(hit_orig[0].rowid, 119);

    // Soft-delete tombstone -> absent; restore -> back at #1; purge -> permanently absent
    assert!(idx.tombstone_rowid(119));
    assert_eq!(idx.live_count(), 127);
    assert!(idx.search(&vecs[19], 5).iter().all(|h| h.rowid != 119));

    assert!(idx.restore_rowid(119));
    assert_eq!(idx.live_count(), 128);
    assert_eq!(idx.search(&vecs[19], 5)[0].rowid, 119);

    assert!(idx.remove_rowid(119));
    assert_eq!(idx.live_count(), 127);
    assert!(!idx.restore_rowid(119));
}
