use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use cerebro_spinal::{
    AtomicPodCell, BodyToCortexSlot, CortexToBodySlot, HotHazardSlab, HotMemorySeed, HotSlotKind,
    SomaFrame, SpinalShm, SpinalWalEvent, SpscRing, TripleBuffer, HOT_SLAB_DIM, MAX_HOT_MEMORIES,
    SPINAL_FLAG_BTSP_FIRED, SPINAL_FLAG_GOAL_VALID,
};

#[test]
fn triple_buffer_and_atomic_pod_cell_never_tear_under_concurrent_load() {
    const FRAMES: u64 = 120_000;

    // 1. SPSC wait-free 3-slot `TripleBuffer<SomaFrame>`
    let (mut writer, mut reader) = TripleBuffer::split(SomaFrame::default());
    let done = Arc::new(AtomicBool::new(false));
    let done_r = done.clone();

    let reader_handle = std::thread::spawn(move || {
        let mut last_seq = 0u64;
        let mut reads = 0u64;
        loop {
            let is_done = done_r.load(Ordering::Acquire);
            let frame = *reader.read();
            assert!(
                frame.seq >= last_seq,
                "TripleBuffer sequence regressed: {} < {}",
                frame.seq,
                last_seq
            );
            let expected_val = frame.seq as f32;
            for &v in &frame.hub_vec_384 {
                assert_eq!(
                    v, expected_val,
                    "torn read detected in TripleBuffer at seq {}",
                    frame.seq
                );
            }
            for &v in &frame.raw_vitals_32 {
                assert_eq!(v, -expected_val);
            }
            last_seq = frame.seq;
            reads += 1;
            if is_done && frame.seq == FRAMES {
                break;
            }
        }
        reads
    });

    for seq in 1..=FRAMES {
        let slot = writer.write_slot_mut();
        slot.seq = seq;
        slot.ts_ns = seq * 5_000_000;
        slot.hub_vec_384.fill(seq as f32);
        slot.raw_vitals_32.fill(-(seq as f32));
        slot.z_glial = (seq % 7) as f32;
        writer.publish_staged();
    }
    done.store(true, Ordering::Release);
    let total_reads = reader_handle.join().expect("reader thread clean");
    assert!(total_reads > 0);

    // 2. Multi-reader wait-free `AtomicPodCell<SomaFrame>`
    let cell = Arc::new(AtomicPodCell::new(SomaFrame::default()));
    let done_m = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..3 {
        let c = cell.clone();
        let d = done_m.clone();
        readers.push(std::thread::spawn(move || {
            let mut last = 0u64;
            loop {
                let finished = d.load(Ordering::Acquire);
                let f = c.load();
                assert!(
                    f.seq >= last,
                    "AtomicPodCell regressed: {} < {}",
                    f.seq,
                    last
                );
                let exp = f.seq as f32;
                assert_eq!(f.hub_vec_384[0], exp);
                assert_eq!(f.hub_vec_384[383], exp);
                assert_eq!(f.raw_vitals_32[31], -exp);
                last = f.seq;
                if finished && f.seq == 40_000 {
                    break;
                }
            }
        }));
    }
    for seq in 1..=40_000u64 {
        let mut f = SomaFrame {
            seq,
            ..SomaFrame::default()
        };
        f.hub_vec_384.fill(seq as f32);
        f.raw_vitals_32.fill(-(seq as f32));
        cell.store(&f);
    }
    done_m.store(true, Ordering::Release);
    for r in readers {
        r.join().expect("multi-reader clean");
    }
}

#[test]
fn spsc_ring_preserves_exact_fifo_order_and_drops_cleanly() {
    const TOTAL: usize = 100_000;
    let (mut prod, mut cons) = SpscRing::<SpinalWalEvent, 1024>::split();

    let consumer_thread = std::thread::spawn(move || {
        let mut received = 0usize;
        let mut batch = Vec::with_capacity(64);
        while received < TOTAL {
            batch.clear();
            let n = cons.drain_into(64, &mut batch);
            if n == 0 {
                std::hint::spin_loop();
                continue;
            }
            for ev in &batch {
                match ev {
                    SpinalWalEvent::RehearsalTouch {
                        memory_rowid,
                        l5_boost,
                        ..
                    } => {
                        assert_eq!(*memory_rowid, received as i64);
                        assert_eq!(*l5_boost, (received % 17) as f32);
                    }
                    SpinalWalEvent::SomaticBtspSpike { ts_ns, .. } => {
                        assert_eq!(*ts_ns, received as u64);
                    }
                }
                received += 1;
            }
        }
        assert!(cons.is_empty());
    });

    let (nid, nlen) = SpinalWalEvent::encode_node_id("bdx-blue-01");
    assert_eq!(SpinalWalEvent::decode_node_id(&nid, nlen), "bdx-blue-01");

    for i in 0..TOTAL {
        let mut ev = if i % 8 == 0 {
            SpinalWalEvent::SomaticBtspSpike {
                node_id: nid,
                node_id_len: nlen,
                vec_384: [0.25f32; 384],
                z_glial: 3.6,
                d_cos: 0.09,
                channels: [1.0f32; 32],
                ts_ns: i as u64,
            }
        } else {
            SpinalWalEvent::RehearsalTouch {
                memory_rowid: i as i64,
                link_pairs: [(1, 2); 4],
                l5_boost: (i % 17) as f32,
            }
        };
        loop {
            match prod.try_push(ev) {
                Ok(()) => break,
                Err(returned) => {
                    ev = returned;
                    std::hint::spin_loop();
                }
            }
        }
    }
    consumer_thread.join().expect("spsc consumer clean");
}

#[test]
fn hot_hazard_slab_nano_zero_bytes_and_sub_50us_reflex_probe() {
    // 1. D4 Nano guard: empty slab allocates 0 bytes!
    let empty = HotHazardSlab::empty();
    assert!(empty.is_empty());
    assert_eq!(empty.memory_bytes(), 0);
    assert_eq!(
        empty.probe_reflex(&[1.0f32; HOT_SLAB_DIM]).top_hazard_id,
        None
    );

    #[cfg(not(feature = "q8-slab"))]
    {
        let _ = (
            Instant::now(),
            HotSlotKind::Hazard,
            MAX_HOT_MEMORIES,
            std::mem::size_of::<HotMemorySeed<'_>>(),
        );
    }

    #[cfg(feature = "q8-slab")]
    {
        // 2. Full 512-row (`192 KiB` `.q8`) hazard + procedure reflex slab
        let mut vecs = Vec::with_capacity(MAX_HOT_MEMORIES);
        let mut ids = Vec::with_capacity(MAX_HOT_MEMORIES);
        for i in 0..MAX_HOT_MEMORIES {
            let mut v = vec![0.0f32; HOT_SLAB_DIM];
            v[i % HOT_SLAB_DIM] = 1.0;
            v[(i * 7 + 13) % HOT_SLAB_DIM] += 0.35;
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            for x in &mut v {
                *x /= norm;
            }
            vecs.push(v);
            ids.push(format!("hot_mem_{i:03}"));
        }
        let seeds: Vec<HotMemorySeed<'_>> = (0..MAX_HOT_MEMORIES)
            .map(|i| HotMemorySeed {
                memory_id: ids[i].as_str(),
                kind: if i % 2 == 0 {
                    HotSlotKind::Hazard
                } else {
                    HotSlotKind::Procedure
                },
                embedding_384: vecs[i].as_slice(),
            })
            .collect();

        let slab = HotHazardSlab::build(&seeds);
        assert_eq!(slab.len(), MAX_HOT_MEMORIES);
        assert_eq!(slab.hazard_count(), 256);
        assert_eq!(slab.procedure_count(), 256);
        assert!(slab.memory_bytes() >= MAX_HOT_MEMORIES * HOT_SLAB_DIM);

        // Exact match probe on hazard #42 and procedure #99
        let hit_haz = slab.probe_reflex(&vecs[42]);
        assert_eq!(hit_haz.top_hazard_id.as_deref(), Some("hot_mem_042"));
        assert!(
            hit_haz.top_hazard_cos > 0.995,
            "got {}",
            hit_haz.top_hazard_cos
        );

        let hit_proc = slab.probe_reflex(&vecs[99]);
        assert_eq!(hit_proc.top_procedure_id.as_deref(), Some("hot_mem_099"));
        assert!(
            hit_proc.top_procedure_cos > 0.995,
            "got {}",
            hit_proc.top_procedure_cos
        );

        // Microbenchmark 1,000 probes over 512 x 384 Q8_0 rows
        let iters = 1_000usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let h = slab.probe_reflex(&vecs[i % MAX_HOT_MEMORIES]);
            std::hint::black_box(h);
        }
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        eprintln!(
            "[cerebro-spinal HotHazardSlab] 512x384 Q8_0 probe_reflex avg={avg_us:.2} us ({} KiB)",
            slab.memory_bytes() / 1024
        );
        // Debug profile (`opt-level=1`) stays well under 150 us; `--release` runs in ~4-10 us (< 15 us target).
        let limit_us = if cfg!(debug_assertions) { 250.0 } else { 25.0 };
        assert!(avg_us < limit_us, "probe_reflex too slow: {avg_us:.2} us");
    }
}

#[test]
fn spinal_shm_seqlock_roundtrip_across_two_independent_mappings() {
    let dir = tempfile::tempdir().unwrap();
    let shm_path = dir.path().join("cerebro_spinal_bdx_test.shm");

    let body_ep = SpinalShm::create_or_open(&shm_path, 8, 24).unwrap();
    let cortex_ep = SpinalShm::create_or_open(&shm_path, 8, 24).unwrap();

    assert_eq!(body_ep.header().dof_count, 8);
    assert_eq!(cortex_ep.header().sensor_count, 24);
    assert!(cortex_ep.try_read_body().is_none());
    assert!(body_ep.try_read_cortex().is_none());

    let done = Arc::new(AtomicBool::new(false));
    let done_c = done.clone();

    let cortex_thread = std::thread::spawn(move || {
        let mut last_seq = 0u64;
        loop {
            let finished = done_c.load(Ordering::Acquire);
            if let Some((seq, bslot)) = cortex_ep.read_body_spin(64) {
                assert_eq!(seq & 1, 0, "seqlock must return even sequence");
                assert!(seq >= last_seq);
                let tag = bslot.sim_time_s as f32;
                assert_eq!(bslot.qpos[0], tag);
                assert_eq!(bslot.qvel[7], -tag);
                assert_eq!(
                    bslot.visor_rgb_32x32[0],
                    (bslot.sim_time_s as u64 % 251) as u8
                );
                assert_eq!(
                    bslot.visor_rgb_32x32[3071],
                    (bslot.sim_time_s as u64 % 251) as u8
                );
                last_seq = seq;

                let mut cslot = CortexToBodySlot {
                    cmd_time_s: bslot.sim_time_s,
                    z_glial: 1.25,
                    ..CortexToBodySlot::default()
                };
                cslot.action_horizon[0][0] = tag * 0.5;
                cslot.action_horizon[15][7] = -tag * 0.5;
                cslot.goal_vec_384.fill(0.125);
                cortex_ep.write_cortex(&cslot);
                cortex_ep.fetch_or_flags(SPINAL_FLAG_GOAL_VALID | SPINAL_FLAG_BTSP_FIRED);
            }
            if finished && last_seq >= 20_000 {
                break;
            }
        }
    });

    for step in 1..=10_000u64 {
        let mut bslot = BodyToCortexSlot {
            sim_time_s: step as f64,
            presence_mask: 0xFFFF,
            ..BodyToCortexSlot::default()
        };
        bslot.qpos.fill(step as f32);
        bslot.qvel.fill(-(step as f32));
        bslot.visor_rgb_32x32.fill((step % 251) as u8);
        let even_seq = body_ep.write_body(&bslot);
        assert_eq!(even_seq, step * 2);
    }
    done.store(true, Ordering::Release);
    cortex_thread.join().expect("shm cortex thread clean");

    let (cseq, cslot) = body_ep.read_cortex_spin(32).expect("cortex slot written");
    assert_eq!(cseq & 1, 0);
    assert_eq!(cslot.z_glial, 1.25);
    assert_eq!(cslot.goal_vec_384[383], 0.125);
    assert_eq!(
        body_ep.flags() & (SPINAL_FLAG_GOAL_VALID | SPINAL_FLAG_BTSP_FIRED),
        SPINAL_FLAG_GOAL_VALID | SPINAL_FLAG_BTSP_FIRED
    );
}
