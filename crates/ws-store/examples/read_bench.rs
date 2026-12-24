//! Cold sequential reads of a file in chunks, ordinary against io_uring (Linux):
//! `cargo run --release -p ws-store --example read_bench FILE [chunk KiB]`. Run it once plain and
//! once with WEIGHTSWARM_URING=1, dropping the page cache before each (`echo 3 > /proc/sys/vm/drop_caches`, as root).
fn main() {
    let path = std::env::args().nth(1).expect("a file");
    let chunk = std::env::args()
        .nth(2)
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024usize)
        << 10;
    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    let mut buf = vec![0u8; chunk];
    {
        let t = std::time::Instant::now();
        for i in 0..len / chunk as u64 {
            ws_store::fsutil::read_exact_at(&file, &mut buf, i * chunk as u64).unwrap();
        }
        let s = t.elapsed().as_secs_f64();
        println!(
            "{:.2} GB/s in {} KiB chunks",
            (len / chunk as u64 * chunk as u64) as f64 / s / 1e9,
            chunk >> 10
        );
    }
}
