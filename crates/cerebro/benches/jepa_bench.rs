use cerebro::{
    config::EMBEDDING_DIM,
    jepa::{
        train_epochs, CerebellumPredictor, MicroJepaPredictor, TrainSample, TransitionCondition,
    },
};
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn bench_jepa_predict_384(c: &mut Criterion) {
    let model = MicroJepaPredictor::new_default(42);
    let mut sx = vec![0.0f32; EMBEDDING_DIM];
    sx[0] = 1.0;

    c.bench_function("jepa_predict_384x512x3", |b| {
        b.iter(|| model.predict(black_box(&sx), black_box(TransitionCondition::CausalLink)))
    });
}

fn bench_jepa_train_64_pairs(c: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(99);
    let mut samples = Vec::with_capacity(64);
    for _ in 0..64 {
        let rx: Vec<f32> = (0..EMBEDDING_DIM)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let ry: Vec<f32> = (0..EMBEDDING_DIM)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        samples.push(
            TrainSample::sanitized(
                &rx,
                TransitionCondition::TemporalNext,
                &ry,
                1.0,
                EMBEDDING_DIM,
            )
            .unwrap(),
        );
    }

    c.bench_function("jepa_train_1epoch_64_384d", |b| {
        let base = MicroJepaPredictor::new_default(7);
        b.iter(|| {
            let mut m = base.clone();
            train_epochs(black_box(&mut m), black_box(&samples), 1, 64, 1e-3, 1e-4, 1)
        })
    });
}

fn bench_cerebellum_predict_384(c: &mut Criterion) {
    let model = CerebellumPredictor::new_default(42);
    let mut s_ctx = vec![0.0f32; EMBEDDING_DIM];
    let mut s_proc = vec![0.0f32; EMBEDDING_DIM];
    s_ctx[0] = 1.0;
    s_proc[1] = 1.0;

    c.bench_function("cerebellum_predict_768x128x1", |b| {
        b.iter(|| model.predict_win_prob(black_box(&s_ctx), black_box(&s_proc)))
    });
}

criterion_group!(
    benches,
    bench_jepa_predict_384,
    bench_jepa_train_64_pairs,
    bench_cerebellum_predict_384
);
criterion_main!(benches);
