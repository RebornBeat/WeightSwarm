//! A bounded fetch → quantize → deliver pipeline.
//!
//! Tensors arrive from a producer (typically the network-backed provider),
//! are quantized by a pool of worker threads while the next ones are still
//! being fetched, and are delivered in the original order. The channel
//! between stages is bounded, so a slow consumer or slow network
//! back-pressures the rest instead of ballooning memory. Run serially, the
//! same work takes `fetch + compute`; pipelined it approaches
//! `max(fetch, compute / workers)`.

use crate::convert::decode_float;
use crate::formats::{Format, QuantMatrix};
use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread;

/// A source tensor as fetched.
pub struct RawTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
pub struct Derived {
    pub name: String,
    pub shape: Vec<usize>,
    /// `None` when the tensor was kept in full precision (1-D, odd shape, unsupported dtype).
    pub quantized: Option<QuantMatrix>,
    /// The original bytes when `quantized` is `None`.
    pub passthrough: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub format: Format,
    pub workers: usize,
    /// Tensors that may be in flight between stages.
    pub queue_depth: usize,
}

type Job = (u64, RawTensor);

fn derive_one(t: RawTensor, fmt: Format) -> Derived {
    let quantizable = t.shape.len() == 2 && t.shape[1].is_multiple_of(fmt.block_elems());
    if quantizable
        && let Some(f) = decode_float(&t.dtype, &t.bytes)
        && f.len() == t.shape[0] * t.shape[1]
    {
        return Derived {
            quantized: Some(QuantMatrix::quantize(fmt, &f, t.shape[1], None)),
            name: t.name,
            shape: t.shape,
            passthrough: None,
        };
    }
    Derived {
        name: t.name,
        shape: t.shape,
        quantized: None,
        passthrough: Some(t.bytes),
    }
}

/// Runs the pipeline. `produce` is called on the calling thread and must
/// feed tensors via the sender (so it can block on the network); `consume`
/// receives results in production order on a dedicated thread.
pub fn run<P, C>(cfg: Config, produce: P, mut consume: C)
where
    P: FnOnce(&mut dyn FnMut(RawTensor)),
    C: FnMut(Derived) + Send,
{
    let workers = cfg.workers.max(1);
    let depth = cfg.queue_depth.max(1);
    let (in_tx, in_rx): (SyncSender<Job>, Receiver<Job>) = sync_channel(depth);
    let (out_tx, out_rx) = sync_channel::<(u64, Derived)>(depth);
    let in_rx = Arc::new(Mutex::new(in_rx));
    // Credits bound everything between the producer and the consumer, including the reorder buffer: without them a
    // slow tensor at the head of the line lets the others finish and pile up behind it without limit.
    let (credit_tx, credit_rx) = sync_channel::<()>(workers + 2 * depth + 2);

    thread::scope(|scope| {
        for _ in 0..workers {
            let (rx, tx, fmt) = (in_rx.clone(), out_tx.clone(), cfg.format);
            scope.spawn(move || {
                loop {
                    let job = rx.lock().unwrap_or_else(|p| p.into_inner()).recv();
                    let Ok((seq, t)) = job else { break };
                    if tx.send((seq, derive_one(t, fmt))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(out_tx);
        // reorders completed tensors back into production order
        scope.spawn(move || {
            let mut next = 0u64;
            let mut held: BTreeMap<u64, Derived> = BTreeMap::new();
            for (seq, d) in out_rx {
                held.insert(seq, d);
                while let Some(d) = held.remove(&next) {
                    consume(d);
                    next += 1;
                    let _ = credit_rx.try_recv();
                }
            }
        });
        let mut seq = 0u64;
        produce(&mut |t| {
            // blocks while the pipeline already holds its limit of unconsumed tensors
            let _ = credit_tx.send(());
            let _ = in_tx.send((seq, t));
            seq += 1;
        });
        drop(in_tx);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    fn tensor(i: usize, rows: usize, cols: usize) -> RawTensor {
        let mut s = i as u64 + 1;
        let bytes: Vec<u8> = (0..rows * cols)
            .flat_map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5).to_le_bytes()
            })
            .collect();
        RawTensor {
            name: format!("t{i}"),
            dtype: "F32".into(),
            shape: vec![rows, cols],
            bytes,
        }
    }

    #[test]
    fn results_arrive_in_order_and_match_serial_quantization() {
        let cfg = Config {
            format: Format::Q8_0,
            workers: 4,
            queue_depth: 2,
        };
        let mut got = Vec::new();
        run(
            cfg,
            |emit| (0..20).for_each(|i| emit(tensor(i, 8, 64))),
            |d| got.push(d),
        );
        assert_eq!(got.len(), 20);
        for (i, d) in got.iter().enumerate() {
            assert_eq!(d.name, format!("t{i}"));
            let want = {
                let t = tensor(i, 8, 64);
                QuantMatrix::quantize(
                    Format::Q8_0,
                    &decode_float("F32", &t.bytes).unwrap(),
                    64,
                    None,
                )
            };
            assert_eq!(d.quantized.as_ref().unwrap().data, want.data, "tensor {i}");
        }
    }

    #[test]
    fn unquantizable_tensors_pass_through_untouched() {
        let cfg = Config {
            format: Format::Q4_0,
            workers: 2,
            queue_depth: 1,
        };
        let one_d = RawTensor {
            name: "bias".into(),
            dtype: "F32".into(),
            shape: vec![5],
            bytes: vec![7; 20],
        };
        let odd = RawTensor {
            name: "odd".into(),
            dtype: "F32".into(),
            shape: vec![2, 33],
            bytes: vec![1; 2 * 33 * 4],
        };
        let int = RawTensor {
            name: "ids".into(),
            dtype: "I32".into(),
            shape: vec![2, 32],
            bytes: vec![2; 256],
        };
        let mut got = Vec::new();
        run(
            cfg,
            |emit| [one_d, odd, int].into_iter().for_each(&mut *emit),
            |d| got.push(d),
        );
        assert!(got.iter().all(|d| d.quantized.is_none()));
        assert_eq!(got[0].passthrough.as_deref(), Some(&[7u8; 20][..]));
        assert_eq!(got.len(), 3);
    }

    #[test]
    fn overlapping_fetch_with_compute_beats_doing_them_in_sequence() {
        // a "network" that takes 15 ms per tensor, and quantization of ~15 ms-equivalent work
        let n = 16;
        let cfg = Config {
            format: Format::Q5_1,
            workers: 4,
            queue_depth: 4,
        };
        // size the tensors so one takes at least ~8 ms to quantize on this machine (a fast CPU makes the fixed
        // 128-row size too cheap for overlap to show), measured warm
        let mut rows = 128;
        let compute_probe = loop {
            let t = tensor(0, rows, 512);
            derive_one(tensor(0, rows, 512), Format::Q5_1); // warm up
            let s = Instant::now();
            derive_one(t, Format::Q5_1);
            let e = s.elapsed();
            if e >= Duration::from_millis(8) || rows >= 1 << 16 {
                break e;
            }
            rows *= 2;
        };
        let mut inputs: Vec<RawTensor> = (0..n).map(|i| tensor(i, rows, 512)).collect(); // built before timing starts
        let fetch = Duration::from_millis(15).max(compute_probe);
        inputs.reverse();
        let serial_estimate = (fetch + compute_probe) * n as u32;
        assert!(
            compute_probe > Duration::from_micros(200),
            "probe too small to be meaningful"
        );
        let done = AtomicUsize::new(0);
        let start = Instant::now();
        run(
            cfg,
            |emit| {
                while let Some(t) = inputs.pop() {
                    thread::sleep(fetch); // the network delivering the next tensor
                    emit(t);
                }
            },
            |_| {
                done.fetch_add(1, Ordering::SeqCst);
            },
        );
        let took = start.elapsed();
        assert_eq!(done.load(Ordering::SeqCst), n);
        assert!(
            took < serial_estimate.mul_f64(0.8),
            "pipelined {took:?} vs serial estimate {serial_estimate:?}"
        );
    }

    #[test]
    fn a_slow_consumer_back_pressures_the_producer_so_memory_stays_bounded() {
        let cfg = Config {
            format: Format::Q8_0,
            workers: 2,
            queue_depth: 2,
        };
        let produced = Arc::new(AtomicUsize::new(0));
        let consumed = Arc::new(AtomicUsize::new(0));
        let max_gap = Arc::new(AtomicUsize::new(0));
        let (p, c, g) = (produced.clone(), consumed.clone(), max_gap.clone());
        run(
            cfg,
            move |emit| {
                for i in 0..30 {
                    emit(tensor(i, 4, 32));
                    let made = p.fetch_add(1, Ordering::SeqCst) + 1;
                    let gap = made - c.load(Ordering::SeqCst).min(made);
                    g.fetch_max(gap, Ordering::SeqCst);
                }
            },
            {
                let c = consumed.clone();
                move |_| {
                    thread::sleep(Duration::from_millis(3));
                    c.fetch_add(1, Ordering::SeqCst);
                }
            },
        );
        assert_eq!(consumed.load(Ordering::SeqCst), 30);
        // queue(2) + queue(2) + workers(2) + one being consumed + one being sent
        assert!(
            max_gap.load(Ordering::SeqCst) <= 10,
            "in-flight tensors were unbounded: {}",
            max_gap.load(Ordering::SeqCst)
        );
    }
}
