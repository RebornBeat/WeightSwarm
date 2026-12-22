//! Q8_0/Q4_0 matrix-vector throughput: float path (decode row, f32 dot) against the int8 path, one thread.
//! `cargo run --release -p ws-quant --example matvec_bench`
use std::time::Instant;
use ws_quant::formats::{Format, QuantMatrix};

fn main() {
    let (rows, cols) = (60_000usize, 640usize);
    let rowsb: usize = std::env::var("ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let mut s = 1u64;
    let w: Vec<f32> = (0..rows * cols)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
        })
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();
    for fmt in [Format::Q8_0, Format::Q4_0] {
        let m = QuantMatrix::quantize(fmt, &w, cols, None);
        let mut y = vec![0f32; rows];
        for int8 in [false, true] {
            ws_quant::int8::set_enabled(int8);
            m.matvec(&x, &mut y);
            let t = Instant::now();
            let reps = 10;
            for _ in 0..reps {
                m.matvec(&x, &mut y);
            }
            let secs = t.elapsed().as_secs_f64() / reps as f64;
            let batch = std::env::var("B")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(512usize);
            let xs: Vec<f32> = (0..batch * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let mut ys = vec![0f32; batch * rowsb];
            m.matmul_rows(&xs, batch, 0, rowsb, &mut ys);
            let t2 = Instant::now();
            for _ in 0..reps {
                m.matmul_rows(&xs, batch, 0, rowsb, &mut ys);
            }
            let s2 = t2.elapsed().as_secs_f64() / reps as f64;
            println!(
                "{fmt:?} {:>5} batch {batch}: {:6.1} ms for rowsb rows, {:5.1} GFLOP/s",
                if int8 { "int8" } else { "float" },
                s2 * 1e3,
                2.0 * (batch * rowsb * cols) as f64 / s2 / 1e9
            );
            println!(
                "{fmt:?} {:>5}: {:6.1} ms/matvec, {:5.1} GB/s of weights, {:5.1} GFLOP/s",
                if int8 { "int8" } else { "float" },
                secs * 1e3,
                m.data.len() as f64 / secs / 1e9,
                2.0 * (rows * cols) as f64 / secs / 1e9
            );
        }
    }
}
