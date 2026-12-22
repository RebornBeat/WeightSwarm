//! Memory tiers: NUMA nodes, and CXL/persistent-memory expansion nodes (lever 58).
//!
//! Linux presents a CXL memory expander (or persistent memory in system-ram mode) as a NUMA node that has memory but
//! no CPUs. [`Topology::detect`] reads `/sys/devices/system/node` and classifies each node that way; the policy
//! functions then ask the kernel to place this process's future allocations on local nodes, on the expansion nodes, or
//! interleaved across all of them (`set_mempolicy`). Weights mapped from a file or allocated after the call land
//! where the policy says; memory already resident does not move.
//!
//! Detection is pure and takes the sysfs root as an argument, so it is tested against fabricated trees; the policy
//! call needs a multi-node machine to have any visible effect.

use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub id: u32,
    pub mem_total_kib: u64,
    pub cpus: usize,
}

impl Node {
    /// Memory with no CPUs attached: a CXL expander, persistent memory or another far tier.
    pub fn is_expansion(&self) -> bool {
        self.cpus == 0 && self.mem_total_kib > 0
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    pub nodes: Vec<Node>,
    /// CXL devices the kernel enumerated under `/sys/bus/cxl/devices`.
    pub cxl_devices: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// The kernel default: allocate near the running CPU.
    Local,
    /// Prefer the expansion nodes (falls back to anywhere when they are full).
    Expansion,
    /// Spread pages across every node with memory.
    Interleave,
}

impl std::str::FromStr for Policy {
    type Err = String;
    fn from_str(s: &str) -> Result<Policy, String> {
        match s.to_ascii_lowercase().as_str() {
            "local" | "default" => Ok(Policy::Local),
            "expansion" | "cxl" | "far" => Ok(Policy::Expansion),
            "interleave" => Ok(Policy::Interleave),
            o => Err(format!(
                "unknown memory policy '{o}' (local, expansion, interleave)"
            )),
        }
    }
}

/// Number of CPUs in a sysfs list such as `0-3,8,10-11`. None on malformed input.
pub fn count_cpulist(s: &str) -> Option<usize> {
    let s = s.trim();
    if s.is_empty() {
        return Some(0);
    }
    let mut n = 0usize;
    for part in s.split(',') {
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (
                a.trim().parse::<usize>().ok()?,
                b.trim().parse::<usize>().ok()?,
            ),
            None => {
                let v = part.trim().parse::<usize>().ok()?;
                (v, v)
            }
        };
        if b < a || b - a > 1 << 20 {
            return None;
        }
        n += b - a + 1;
    }
    Some(n)
}

fn mem_total_kib(meminfo: &str) -> u64 {
    meminfo
        .lines()
        .find_map(|l| l.split_once("MemTotal:"))
        .and_then(|(_, rest)| rest.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

impl Topology {
    /// Reads the topology below `sysfs` (normally `/sys`). A missing tree gives an empty topology.
    pub fn detect_from(sysfs: &Path) -> Topology {
        let mut nodes = Vec::new();
        if let Ok(rd) = std::fs::read_dir(sysfs.join("devices/system/node")) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some(id) = name
                    .strip_prefix("node")
                    .and_then(|n| n.parse::<u32>().ok())
                else {
                    continue;
                };
                let dir = e.path();
                let cpus = std::fs::read_to_string(dir.join("cpulist"))
                    .ok()
                    .and_then(|s| count_cpulist(&s))
                    .unwrap_or(0);
                let mem = std::fs::read_to_string(dir.join("meminfo"))
                    .map(|s| mem_total_kib(&s))
                    .unwrap_or(0);
                nodes.push(Node {
                    id,
                    mem_total_kib: mem,
                    cpus,
                });
            }
        }
        nodes.sort_by_key(|n| n.id);
        let cxl_devices = std::fs::read_dir(sysfs.join("bus/cxl/devices"))
            .map(|r| r.flatten().count())
            .unwrap_or(0);
        Topology { nodes, cxl_devices }
    }

    pub fn detect() -> Topology {
        Topology::detect_from(Path::new("/sys"))
    }

    pub fn expansion_nodes(&self) -> Vec<u32> {
        self.nodes
            .iter()
            .filter(|n| n.is_expansion())
            .map(|n| n.id)
            .collect()
    }

    fn memory_nodes(&self) -> Vec<u32> {
        self.nodes
            .iter()
            .filter(|n| n.mem_total_kib > 0)
            .map(|n| n.id)
            .collect()
    }

    /// One line for `doctor`.
    pub fn summary(&self) -> String {
        if self.nodes.is_empty() {
            return "unknown (no NUMA information on this platform)".into();
        }
        let exp = self.expansion_nodes();
        let mut s = format!(
            "{} node(s), {} GiB",
            self.nodes.len(),
            self.nodes.iter().map(|n| n.mem_total_kib).sum::<u64>() / (1 << 20)
        );
        if exp.is_empty() {
            s.push_str(", no expansion tier");
        } else {
            s.push_str(&format!(", expansion tier on node(s) {exp:?}"));
        }
        if self.cxl_devices > 0 {
            s.push_str(&format!(", {} CXL device(s)", self.cxl_devices));
        }
        s
    }

    /// The node ids a policy covers, or None for `Local`, or when the policy has nothing to act on (no expansion
    /// node, a single node).
    pub fn target_nodes(&self, policy: Policy) -> Option<Vec<u32>> {
        let v = match policy {
            Policy::Local => return None,
            Policy::Expansion => self.expansion_nodes(),
            Policy::Interleave => self.memory_nodes(),
        };
        let enough = if policy == Policy::Interleave {
            v.len() > 1
        } else {
            !v.is_empty()
        };
        enough.then_some(v)
    }
}

/// Applies `policy` to this process. Returns what was done, or why nothing was.
pub fn apply(topology: &Topology, policy: Policy) -> Result<String, String> {
    let Some(nodes) = topology.target_nodes(policy) else {
        return Ok(match policy {
            Policy::Local => "memory policy: local (kernel default)".into(),
            Policy::Expansion => {
                "memory policy: no expansion node on this machine, staying local".into()
            }
            Policy::Interleave => {
                "memory policy: fewer than two memory nodes, staying local".into()
            }
        });
    };
    set_policy(policy, &nodes)?;
    Ok(format!("memory policy: {policy:?} over node(s) {nodes:?}"))
}

#[cfg(target_os = "linux")]
fn set_policy(policy: Policy, nodes: &[u32]) -> Result<(), String> {
    const MPOL_PREFERRED: libc::c_long = 1;
    const MPOL_INTERLEAVE: libc::c_long = 3;
    let max = nodes.iter().copied().max().unwrap_or(0) as usize;
    let words = max / 64 + 1;
    let mut mask = vec![0u64; words];
    for n in nodes {
        mask[*n as usize / 64] |= 1 << (*n % 64);
    }
    // PREFERRED takes one node; the first expansion node is the preferred far tier and the kernel falls back from it
    let mode = if policy == Policy::Interleave {
        MPOL_INTERLEAVE
    } else {
        MPOL_PREFERRED
    };
    if mode == MPOL_PREFERRED {
        mask = vec![0u64; words];
        mask[nodes[0] as usize / 64] |= 1 << (nodes[0] % 64);
    }
    // SAFETY: set_mempolicy(mode, nodemask, maxnode) reads `maxnode` bits from `mask`, which has words*64 >= max+1.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_set_mempolicy,
            mode,
            mask.as_ptr(),
            (words * 64 + 1) as libc::c_ulong,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(format!(
            "set_mempolicy failed: {}",
            std::io::Error::last_os_error()
        ))
    }
}

#[cfg(not(target_os = "linux"))]
fn set_policy(_: Policy, _: &[u32]) -> Result<(), String> {
    Err("memory policies are only implemented on Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fake(name: &str, nodes: &[(u32, &str, u64)], cxl: usize) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("ws_memtier_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for (id, cpulist, kib) in nodes {
            let d = root.join(format!("devices/system/node/node{id}"));
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join("cpulist"), format!("{cpulist}\n")).unwrap();
            fs::write(
                d.join("meminfo"),
                format!("Node {id} MemTotal:       {kib} kB\nNode {id} MemFree: 1 kB\n"),
            )
            .unwrap();
        }
        fs::create_dir_all(root.join("devices/system/node/possible_not_a_node")).unwrap();
        for i in 0..cxl {
            fs::create_dir_all(root.join(format!("bus/cxl/devices/mem{i}"))).unwrap();
        }
        root
    }

    #[test]
    fn cpu_lists_count_ranges_and_reject_junk() {
        assert_eq!(count_cpulist("0-3,8,10-11"), Some(7));
        assert_eq!(count_cpulist(""), Some(0));
        assert_eq!(count_cpulist("\n"), Some(0));
        assert_eq!(count_cpulist("5"), Some(1));
        for bad in ["a", "3-1", "1,,2", "0-99999999999", "-", "1-"] {
            assert_eq!(count_cpulist(bad), None, "{bad}");
        }
    }

    #[test]
    fn a_cpuless_node_is_the_expansion_tier() {
        let root = fake(
            "cxl",
            &[
                (0, "0-15", 64 << 20),
                (1, "16-31", 64 << 20),
                (2, "", 256 << 20),
            ],
            2,
        );
        let t = Topology::detect_from(&root);
        assert_eq!(t.nodes.len(), 3);
        assert_eq!(t.expansion_nodes(), vec![2]);
        assert_eq!(t.cxl_devices, 2);
        assert_eq!(t.target_nodes(Policy::Expansion), Some(vec![2]));
        assert_eq!(t.target_nodes(Policy::Interleave), Some(vec![0, 1, 2]));
        assert_eq!(t.target_nodes(Policy::Local), None);
        let s = t.summary();
        assert!(s.contains("expansion tier") && s.contains("2 CXL"), "{s}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_plain_machine_has_nothing_to_act_on() {
        let root = fake("plain", &[(0, "0-7", 32 << 20)], 0);
        let t = Topology::detect_from(&root);
        assert!(t.expansion_nodes().is_empty());
        assert_eq!(t.target_nodes(Policy::Expansion), None);
        assert_eq!(t.target_nodes(Policy::Interleave), None);
        // applying then is a reported no-op, not an error
        assert!(
            apply(&t, Policy::Expansion)
                .unwrap()
                .contains("staying local")
        );
        assert!(
            Topology::detect_from(&root.join("missing"))
                .nodes
                .is_empty()
        );
        assert!(Topology::default().summary().starts_with("unknown"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn this_machine_can_be_detected_and_the_kernel_default_applied() {
        let t = Topology::detect();
        eprintln!("topology: {}", t.summary());
        assert!(apply(&t, Policy::Local).is_ok());
    }

    #[test]
    fn policy_names_parse() {
        assert_eq!("cxl".parse(), Ok(Policy::Expansion));
        assert_eq!("Interleave".parse(), Ok(Policy::Interleave));
        assert!("bogus".parse::<Policy>().is_err());
    }
}
