//! Splitting a model's layers across several GPUs (pipeline partition).
//!
//! Layers stay contiguous; each stage must fit its device's memory; the
//! objective is the slowest stage (the pipeline's steady-state rate), with a
//! transfer cost charged at each boundary. Solved exactly by dynamic
//! programming over (layers placed, devices used).

#[derive(Clone, Debug)]
pub struct GpuSlot {
    pub name: String,
    pub mem_bytes: u64,
    /// Relative compute/bandwidth speed (1.0 = baseline).
    pub speed: f64,
}

#[derive(Clone, Debug)]
pub struct LayerCost {
    pub weight_bytes: u64,
    /// Per-token KV bytes this layer holds at the planned context.
    pub kv_bytes: u64,
    /// Time to run the layer on a speed-1.0 device.
    pub time_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub device: usize,
    pub layers: std::ops::Range<usize>,
    pub bytes: u64,
    pub time_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Partition {
    pub stages: Vec<Stage>,
    /// Slowest stage including its outgoing transfer.
    pub bottleneck_s: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PartitionError {
    NoDevices,
    /// Even using every device the model does not fit.
    DoesNotFit,
}

impl std::fmt::Display for PartitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PartitionError::NoDevices => write!(f, "no GPUs available"),
            PartitionError::DoesNotFit => {
                write!(f, "the model does not fit in the combined GPU memory")
            }
        }
    }
}
impl std::error::Error for PartitionError {}

/// Partitions `layers` over `devices` (used in the given order — order them
/// by link adjacency first, see `topology::GpuTopology::best_group`).
/// `boundary_s` is the activation-transfer time at each stage boundary.
/// `reserve_bytes` is held back per device for activations and workspace.
pub fn partition(
    layers: &[LayerCost],
    devices: &[GpuSlot],
    boundary_s: f64,
    reserve_bytes: u64,
) -> Result<Partition, PartitionError> {
    if devices.is_empty() {
        return Err(PartitionError::NoDevices);
    }
    let n = layers.len();
    let d = devices.len();
    let mut pre_bytes = vec![0u64; n + 1];
    let mut pre_time = vec![0f64; n + 1];
    for (i, l) in layers.iter().enumerate() {
        pre_bytes[i + 1] = pre_bytes[i] + l.weight_bytes + l.kv_bytes;
        pre_time[i + 1] = pre_time[i] + l.time_s;
    }
    let stage = |dev: usize, a: usize, b: usize| -> Option<f64> {
        // layers a..b on device dev
        let bytes = pre_bytes[b] - pre_bytes[a];
        if bytes + reserve_bytes > devices[dev].mem_bytes {
            return None;
        }
        Some((pre_time[b] - pre_time[a]) / devices[dev].speed.max(1e-9))
    };
    // best[j][i]: minimal bottleneck placing the first i layers on devices 0..j (device j-1 holds the tail; it may hold zero layers and be skipped)
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; n + 1]; d + 1];
    let mut cut = vec![vec![0usize; n + 1]; d + 1];
    best[0][0] = 0.0;
    for j in 1..=d {
        for i in 0..=n {
            // device j-1 takes layers k..i (possibly none)
            for k in 0..=i {
                let prev = best[j - 1][k];
                if !prev.is_finite() {
                    continue;
                }
                let cost = if k == i {
                    0.0
                } else {
                    match stage(j - 1, k, i) {
                        // transfer out of the stage unless it is the final one
                        Some(t) => t + if i < n { boundary_s } else { 0.0 },
                        None => continue,
                    }
                };
                let v = prev.max(cost);
                // prefer fewer devices on ties: skipping a device (k==i) is already cheapest
                if v < best[j][i] - 1e-15 {
                    best[j][i] = v;
                    cut[j][i] = k;
                }
            }
        }
    }
    if !best[d][n].is_finite() {
        return Err(PartitionError::DoesNotFit);
    }
    let mut stages = Vec::new();
    let (mut i, mut j) = (n, d);
    while j > 0 {
        let k = cut[j][i];
        if k < i {
            let t = stage(j - 1, k, i).expect("feasible by construction");
            stages.push(Stage {
                device: j - 1,
                layers: k..i,
                bytes: pre_bytes[i] - pre_bytes[k],
                time_s: t,
            });
        }
        i = k;
        j -= 1;
    }
    stages.reverse();
    Ok(Partition {
        stages,
        bottleneck_s: best[d][n],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers(n: usize, bytes: u64, t: f64) -> Vec<LayerCost> {
        vec![
            LayerCost {
                weight_bytes: bytes,
                kv_bytes: 0,
                time_s: t
            };
            n
        ]
    }
    fn gpu(mem: u64, speed: f64) -> GpuSlot {
        GpuSlot {
            name: format!("gpu-{mem}-{speed}"),
            mem_bytes: mem,
            speed,
        }
    }

    #[test]
    fn identical_gpus_split_evenly() {
        let p = partition(
            &layers(32, 1 << 30, 0.001),
            &[gpu(40 << 30, 1.0), gpu(40 << 30, 1.0)],
            0.0,
            0,
        )
        .unwrap();
        assert_eq!(p.stages.len(), 2);
        assert_eq!(p.stages[0].layers.len(), 16);
        assert!((p.bottleneck_s - 0.016).abs() < 1e-9);
    }

    #[test]
    fn a_model_that_fits_one_gpu_stays_on_one_when_transfers_cost() {
        let p = partition(
            &layers(10, 1 << 30, 0.001),
            &[gpu(40 << 30, 1.0), gpu(40 << 30, 1.0)],
            0.02,
            0,
        )
        .unwrap();
        assert_eq!(
            p.stages.len(),
            1,
            "splitting would add a 20 ms hop for a 5 ms gain"
        );
        assert_eq!(p.stages[0].layers, 0..10);
    }

    #[test]
    fn faster_devices_take_more_layers_and_memory_is_respected() {
        let p = partition(
            &layers(30, 1 << 30, 0.001),
            &[gpu(40 << 30, 2.0), gpu(40 << 30, 1.0)],
            0.0,
            0,
        )
        .unwrap();
        assert!(
            p.stages[0].layers.len() > p.stages[1].layers.len(),
            "{:?}",
            p.stages
        );
        // a small-memory fast card cannot take its fair share
        let p = partition(
            &layers(30, 1 << 30, 0.001),
            &[gpu(8 << 30, 4.0), gpu(40 << 30, 1.0)],
            0.0,
            0,
        )
        .unwrap();
        assert!(
            p.stages
                .iter()
                .all(|s| s.bytes <= devices_mem(&p, s.device))
        );
        fn devices_mem(_: &Partition, d: usize) -> u64 {
            if d == 0 { 8 << 30 } else { 40 << 30 }
        }
        assert!(p.stages[0].layers.len() <= 8);
    }

    #[test]
    fn it_matches_brute_force_on_small_cases() {
        let ls: Vec<LayerCost> = [3, 1, 4, 1, 5, 9, 2, 6]
            .iter()
            .map(|t| LayerCost {
                weight_bytes: 1,
                kv_bytes: 0,
                time_s: *t as f64,
            })
            .collect();
        let devs = [gpu(100, 1.0), gpu(100, 1.5), gpu(100, 0.8)];
        let got = partition(&ls, &devs, 0.5, 0).unwrap().bottleneck_s;
        // brute force over all cut pairs (stages may be empty)
        let mut best = f64::INFINITY;
        for a in 0..=8usize {
            for b in a..=8usize {
                let cuts = [0, a, b, 8];
                let mut worst: f64 = 0.0;
                for (j, w) in cuts.windows(2).enumerate() {
                    if w[0] == w[1] {
                        continue;
                    }
                    let t: f64 = ls[w[0]..w[1]].iter().map(|l| l.time_s).sum::<f64>()
                        / devs[j].speed
                        + if w[1] < 8 { 0.5 } else { 0.0 };
                    worst = worst.max(t);
                }
                best = best.min(worst);
            }
        }
        assert!((got - best).abs() < 1e-9, "dp {got} vs brute force {best}");
    }

    #[test]
    fn errors_are_reported() {
        assert_eq!(
            partition(&layers(4, 1, 1.0), &[], 0.0, 0),
            Err(PartitionError::NoDevices)
        );
        assert_eq!(
            partition(
                &layers(5, 10 << 30, 1.0),
                &[gpu(24 << 30, 1.0), gpu(24 << 30, 1.0)],
                0.0,
                0
            ),
            Err(PartitionError::DoesNotFit)
        );
        // the per-device reserve counts
        assert!(partition(&layers(2, 12 << 30, 1.0), &[gpu(24 << 30, 1.0)], 0.0, 0).is_ok());
        assert!(
            partition(
                &layers(2, 12 << 30, 1.0),
                &[gpu(24 << 30, 1.0)],
                0.0,
                1 << 30
            )
            .is_err()
        );
    }
}
