//! NUMA and PCIe topology: which CPUs and GPUs are close to which memory,
//! so weight buffers are placed and pinned where the device that reads them
//! is attached. Parsers are pure (and tested on captured output); `probe`
//! reads the live system.

use std::collections::BTreeMap;

/// Parses a kernel cpulist such as `0-3,8,10-11`.
pub fn parse_cpulist(s: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b): (usize, usize) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
                if b < a || b - a > 65_536 {
                    return None;
                }
                out.extend(a..=b);
            }
            None => out.push(part.trim().parse().ok()?),
        }
    }
    Some(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Link {
    /// Same device.
    SelfLink,
    /// NVLink with `n` lanes.
    NvLink(u32),
    /// Same PCIe switch.
    Pix,
    /// Several PCIe switches, no host bridge.
    Pxb,
    /// Same NUMA node's host bridge.
    Phb,
    /// Crosses the inter-socket link.
    Sys,
    /// Same NUMA node, via the CPU's root complex.
    Node,
}

impl Link {
    fn parse(s: &str) -> Option<Link> {
        Some(match s {
            "X" => Link::SelfLink,
            "PIX" => Link::Pix,
            "PXB" => Link::Pxb,
            "PHB" => Link::Phb,
            "SYS" => Link::Sys,
            "NODE" => Link::Node,
            _ => Link::NvLink(s.strip_prefix("NV")?.parse().ok()?),
        })
    }

    /// Approximate one-direction bandwidth in GB/s, for placement scoring.
    pub fn bandwidth_gbs(&self) -> f64 {
        match self {
            Link::SelfLink => f64::INFINITY,
            Link::NvLink(n) => 25.0 * *n as f64,
            Link::Pix => 24.0,
            Link::Pxb => 20.0,
            Link::Phb | Link::Node => 16.0,
            Link::Sys => 9.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuTopology {
    pub gpus: usize,
    /// `links[i][j]` is the connection between GPU i and j.
    pub links: Vec<Vec<Link>>,
    /// Preferred CPUs and NUMA node of each GPU.
    pub cpu_affinity: Vec<Vec<usize>>,
    pub numa_node: Vec<Option<usize>>,
}

/// Parses the matrix printed by `nvidia-smi topo -m`.
pub fn parse_topo_matrix(text: &str) -> Option<GpuTopology> {
    let mut lines = text
        .lines()
        .map(str::trim_end)
        .filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = lines.next()?.split_whitespace().collect();
    let gpus = header.iter().take_while(|h| h.starts_with("GPU")).count();
    if gpus == 0 {
        return None;
    }
    let col_cpu = header.iter().position(|h| *h == "CPU")?;
    let col_numa = header.iter().position(|h| *h == "NUMA");
    let mut links = Vec::new();
    let mut cpu_affinity = Vec::new();
    let mut numa_node = Vec::new();
    for _ in 0..gpus {
        let cells: Vec<&str> = lines.next()?.split_whitespace().collect();
        if cells.len() <= col_cpu + 1 || !cells[0].starts_with("GPU") {
            return None;
        }
        let row: Option<Vec<Link>> = cells[1..=gpus].iter().map(|c| Link::parse(c)).collect();
        links.push(row?);
        // header has a "GPU0 GPU1 ... CPU Affinity NUMA Affinity" tail; row cells are offset by the label column
        cpu_affinity.push(parse_cpulist(cells[col_cpu + 1])?);
        // "CPU Affinity" is two header words but one cell, so the NUMA cell follows the CPU cell
        numa_node.push(
            col_numa
                .and_then(|_| cells.get(col_cpu + 2))
                .and_then(|s| s.parse().ok()),
        );
    }
    Some(GpuTopology {
        gpus,
        links,
        cpu_affinity,
        numa_node,
    })
}

impl GpuTopology {
    /// The `n` GPUs with the best total pairwise bandwidth (small n, exhaustive).
    pub fn best_group(&self, n: usize) -> Option<Vec<usize>> {
        if n == 0 || n > self.gpus || self.gpus > 16 {
            return None;
        }
        let mut best: Option<(f64, Vec<usize>)> = None;
        for mask in 0u32..(1 << self.gpus) {
            if mask.count_ones() as usize != n {
                continue;
            }
            let ids: Vec<usize> = (0..self.gpus).filter(|i| mask >> i & 1 == 1).collect();
            let mut score = 0.0;
            for (a, i) in ids.iter().enumerate() {
                for j in &ids[a + 1..] {
                    score += self.links[*i][*j].bandwidth_gbs();
                }
            }
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, ids));
            }
        }
        best.map(|b| b.1)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NumaTopology {
    /// node → cpus
    pub nodes: BTreeMap<usize, Vec<usize>>,
}

impl NumaTopology {
    /// Builds from `(node, cpulist)` pairs as found under `/sys/devices/system/node`.
    pub fn from_cpulists(items: &[(usize, &str)]) -> Option<NumaTopology> {
        let mut nodes = BTreeMap::new();
        for (n, l) in items {
            nodes.insert(*n, parse_cpulist(l)?);
        }
        Some(NumaTopology { nodes })
    }

    pub fn node_of_cpu(&self, cpu: usize) -> Option<usize> {
        self.nodes
            .iter()
            .find(|(_, cpus)| cpus.contains(&cpu))
            .map(|(n, _)| *n)
    }

    /// CPUs to pin loader threads to for a device attached to `node`.
    pub fn cpus_for(&self, node: usize) -> &[usize] {
        self.nodes.get(&node).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

/// Reads the live NUMA layout (empty on systems without sysfs NUMA info).
pub fn probe_numa() -> NumaTopology {
    let mut t = NumaTopology::default();
    let Ok(rd) = std::fs::read_dir("/sys/devices/system/node") else {
        return t;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(n) = name
            .strip_prefix("node")
            .and_then(|s| s.parse::<usize>().ok())
        else {
            continue;
        };
        if let Some(cpus) = std::fs::read_to_string(e.path().join("cpulist"))
            .ok()
            .and_then(|s| parse_cpulist(&s))
        {
            t.nodes.insert(n, cpus);
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATRIX: &str = "\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity
GPU0\t X \tNV4\tSYS\tSYS\t0-15\t0
GPU1\tNV4\t X \tSYS\tSYS\t0-15\t0
GPU2\tSYS\tSYS\t X \tNV4\t16-31\t1
GPU3\tSYS\tSYS\tNV4\t X \t16-31\t1

Legend:
  X    = Self
";

    #[test]
    fn cpulists_parse_and_reject_garbage() {
        assert_eq!(
            parse_cpulist("0-3,8,10-11\n").unwrap(),
            vec![0, 1, 2, 3, 8, 10, 11]
        );
        assert_eq!(parse_cpulist("").unwrap(), Vec::<usize>::new());
        assert!(
            parse_cpulist("3-1").is_none()
                && parse_cpulist("a-b").is_none()
                && parse_cpulist("0-99999999").is_none()
        );
    }

    #[test]
    fn the_nvidia_smi_matrix_parses_into_links_and_affinity() {
        let t = parse_topo_matrix(MATRIX).unwrap();
        assert_eq!(t.gpus, 4);
        assert_eq!(t.links[0][1], Link::NvLink(4));
        assert_eq!(t.links[0][2], Link::Sys);
        assert_eq!(t.links[2][2], Link::SelfLink);
        assert_eq!(t.cpu_affinity[3], (16..32).collect::<Vec<_>>());
        assert_eq!(t.numa_node, vec![Some(0), Some(0), Some(1), Some(1)]);
        assert!(parse_topo_matrix("nothing useful").is_none());
    }

    #[test]
    fn groups_prefer_nvlinked_pairs() {
        let t = parse_topo_matrix(MATRIX).unwrap();
        let g = t.best_group(2).unwrap();
        assert!(g == vec![0, 1] || g == vec![2, 3], "{g:?}");
        assert_eq!(t.best_group(4).unwrap().len(), 4);
        assert!(t.best_group(5).is_none() && t.best_group(0).is_none());
    }

    #[test]
    fn numa_maps_cpus_to_nodes() {
        let n = NumaTopology::from_cpulists(&[(0, "0-3,8-11"), (1, "4-7,12-15")]).unwrap();
        assert_eq!(n.node_of_cpu(9), Some(0));
        assert_eq!(n.node_of_cpu(13), Some(1));
        assert_eq!(n.node_of_cpu(99), None);
        assert_eq!(n.cpus_for(1).len(), 8);
        assert!(n.cpus_for(7).is_empty());
        let _ = probe_numa(); // must not panic on any machine
    }
}
