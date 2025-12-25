use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use seize::Collector;

fn enter_leave(c: &mut Criterion) {
    let mut group = c.benchmark_group("enter_leave");
    group.bench_function("seize", |b| {
        let collector: Collector<1> = seize::Collector::new();
        b.iter(|| {
            black_box(collector.handle().pin(0));
        });
    });

    group.bench_function("crossbeam", |b| {
        b.iter(|| {
            black_box(crossbeam_epoch::pin());
        });
    });
}

criterion_group!(benches, enter_leave);
criterion_main!(benches);
