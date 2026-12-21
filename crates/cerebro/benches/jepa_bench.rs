use cerebro::{
    config::EMBEDDING_DIM,
    jepa::{train_epochs, MicroJepaPredictor, TrainSample, TransitionCondition},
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

criterion_group!(benches, bench_jepa_predict_384, bench_jepa_train_64_pairs);
criterion_main!(benches);
