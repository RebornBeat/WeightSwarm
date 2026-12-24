//! The unpacked int8 kernels against the prepacked ones, one thread:
//! `cargo run --release -p ws-quant --example packed_bench [rows] [cols]`.
use ws_quant::formats::{Format, QuantMatrix};
use ws_quant::int8::quantize_batch;
use ws_quant::prepack::{PackedMatrix, best_kernel};

fn main() {
    let arg = |i: usize, d: usize| {
        std::env::args()
            .nth(i)
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (rows, cols) = (arg(1, 2048), arg(2, 2048));
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5)
        .collect();
    println!("{rows}x{cols}, packed kernel {:?}", best_kernel());
    ws_quant::int8::set_enabled(true);
    for fmt in [Format::Q4_0, Format::Q8_0] {
        let m = QuantMatrix::quantize(fmt, &w, cols, None);
        let t = std::time::Instant::now();
        let p = PackedMatrix::new(&m).unwrap();
        let pack = t.elapsed().as_secs_f64();
        println!(
            "{fmt:?}: packed in {:.1} ms, {:.3}x the bytes",
            pack * 1e3,
            p.bytes() as f64 / m.data.len() as f64
        );
        for batch in [1usize, 4, 16, 64] {
            let xs: Vec<f32> = (0..batch * cols)
                .map(|i| ((i * 31) % 97) as f32 * 0.01 - 0.5)
                .collect();
            let acts = quantize_batch(&xs, cols, batch);
            let mut y = vec![0f32; batch * rows];
            let mut time = |f: &mut dyn FnMut(&mut [f32])| {
                (0..(200 / batch).max(5))
                    .map(|_| {
                        let t = std::time::Instant::now();
                        f(&mut y);
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min)
            };
            let a = time(&mut |y| m.matmul_rows_acts(&acts, 0, rows, y));
            let b = time(&mut |y| p.matmul_rows(&acts, 0, rows, y));
            let g = |t: f64| (rows * cols * batch) as f64 / t / 1e9;
            println!(
                "  batch {batch:3}: {:6.1} -> {:6.1} G products/s ({:.2}x)",
                g(a),
                g(b),
                a / b
            );
        }
    }
}
