//! Turning a finished matrix run into files: `results.json` (everything), `REPORT.md` (what a person reads),
//! and `bundle/` (the redacted subset a user sends back).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::hw::Fingerprint;
use crate::matrix::{Analysis, Results, Versus, analyze, headline, higher_is_better};
use crate::redact::redact;

fn fmt(v: f64) -> String {
    if !v.is_finite() {
        "-".into()
    } else if v.abs() >= 100.0 {
        format!("{v:.0}")
    } else if v.abs() >= 10.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.3}")
    }
}

fn verdict(v: &Versus) -> &'static str {
    if !v.significant {
        "no significant difference"
    } else if v.speedup > 1.0 {
        "faster / better"
    } else {
        "slower / worse"
    }
}

fn versus_table(out: &mut String, rows: &[Versus]) {
    if rows.is_empty() {
        out.push_str("_No paired data (an arm or the reference did not complete in the same repetitions)._\n\n");
        return;
    }
    out.push_str("| arm | reference | workload | metric | speedup | 95% CI | pairs | verdict |\n|---|---|---|---|---:|---|---:|---|\n");
    for v in rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {:.3}x | {:.3} to {:.3} | {} | {} |",
            v.arm,
            v.reference,
            v.workload,
            v.metric,
            v.speedup,
            v.ci_low,
            v.ci_high,
            v.pairs,
            verdict(v)
        );
    }
    out.push('\n');
}

pub fn markdown(res: &Results, an: &Analysis, fp: Option<&Fingerprint>) -> String {
    let mut o = String::new();
    o.push_str("# WeightSwarm engine matrix report\n\n");
    if let Some(c) = &res.config {
        let _ = writeln!(
            o,
            "Model: `{}`  |  reps: {}  |  threads: {}  |  ctx: {}  |  seed: {}  |  page cache dropped before launches: {}\n",
            c.model.name, c.reps, c.threads, c.ctx, c.seed, res.page_cache_dropped
        );
    }
    if let Some(f) = fp {
        let _ = writeln!(
            o,
            "## Machine\n\n- CPU: {} ({} logical, flags: {})\n- RAM: {:.1} GiB, measured bandwidth {:.1} GB/s, disk {:.2} GB/s\n- OS: {} / kernel {} / {}{}\n- GPU: {}\n- WeightSwarm: {}",
            f.cpu_model,
            f.logical_cpus,
            f.cpu_flags.join(" "),
            f.ram_total_gib,
            f.ram_bw_gbps,
            f.disk_read_gbps,
            f.os,
            f.kernel,
            f.arch,
            if f.virtualized { " (virtualised)" } else { "" },
            if f.gpus.is_empty() {
                "none detected".into()
            } else {
                f.gpus.join("; ")
            },
            f.weightswarm
        );
        for (n, v) in &f.tools {
            let _ = writeln!(o, "- {n}: {v}");
        }
        o.push('\n');
    }
    o.push_str("## Engines and versions\n\n");
    let mut seen = std::collections::BTreeSet::new();
    for l in &res.launches {
        if seen.insert((l.arm.clone(), l.engine_version.clone())) {
            let _ = writeln!(
                o,
                "- `{}`: {}",
                l.arm,
                if l.engine_version.is_empty() {
                    "version not reported"
                } else {
                    &l.engine_version
                }
            );
        }
    }
    o.push('\n');
    if !res.skipped.is_empty() {
        o.push_str("## Arms that did not run\n\n");
        for s in &res.skipped {
            let _ = writeln!(o, "- `{}`: {}", s.arm, s.reason);
        }
        o.push('\n');
    }
    let failed: Vec<_> = res.launches.iter().filter(|l| !l.ok).collect();
    if !failed.is_empty() {
        o.push_str("## Failed launches\n\n");
        for l in failed {
            let _ = writeln!(
                o,
                "- `{}` rep {}: {}",
                l.arm,
                l.rep + 1,
                l.error.lines().next().unwrap_or("")
            );
        }
        o.push('\n');
    }
    o.push_str("## Medians (per arm, per workload)\n\nDirection: `*_tps` higher is better; times and memory lower is better. Median with interquartile range over repetitions.\n\n");
    let mut wls: Vec<&str> = an.rows.iter().map(|r| r.workload.as_str()).collect();
    wls.sort();
    wls.dedup();
    for wl in wls {
        let heads = headline(wl);
        if heads.is_empty() {
            continue;
        }
        let _ = writeln!(o, "### {wl}\n");
        o.push_str("| arm |");
        for h in heads {
            let _ = write!(o, " {h} |");
        }
        o.push_str("\n|---|");
        for _ in heads {
            o.push_str("---:|");
        }
        o.push('\n');
        let mut arms: Vec<&str> = an
            .rows
            .iter()
            .filter(|r| r.workload == wl)
            .map(|r| r.arm.as_str())
            .collect();
        arms.sort();
        arms.dedup();
        for a in arms {
            let _ = write!(o, "| {a} |");
            for h in heads {
                match an
                    .rows
                    .iter()
                    .find(|r| r.arm == a && r.workload == wl && r.metric == *h)
                {
                    Some(r) => {
                        let _ = write!(
                            o,
                            " {} ({} to {}, n={}) |",
                            fmt(r.median),
                            fmt(r.p25),
                            fmt(r.p75),
                            r.n
                        );
                    }
                    None => o.push_str(" - |"),
                }
            }
            o.push('\n');
        }
        o.push('\n');
    }
    o.push_str("## Each engine's WeightSwarm arms against that engine standalone\n\nSpeedup above 1 is better for every metric (latencies are inverted). A difference smaller than 0.5% is never called significant.\n\n");
    versus_table(&mut o, &an.versus_engine);
    o.push_str("## Everything against the global reference\n\n");
    versus_table(&mut o, &an.versus_global);
    o.push_str("## Output quality against the reference (greedy decoding)\n\n");
    if an.quality.is_empty() {
        o.push_str("_No decode output to compare._\n\n");
    } else {
        o.push_str("| arm | reference | identical text | common prefix | unstable across reps |\n|---|---|---|---:|---|\n");
        for q in &an.quality {
            let _ = writeln!(
                o,
                "| {} | {} | {} | {}/{} chars | {} |",
                q.arm,
                q.reference,
                q.identical,
                q.common_prefix_chars,
                q.chars,
                if q.unstable_across_reps { "YES" } else { "no" }
            );
        }
        o.push_str("\nDifferent text between *different engines* is expected when their numerics differ (quantised kernels, accumulation order); text that differs between repetitions of the *same* arm is a determinism problem and should be reported.\n\n");
    }
    o.push_str("## How to read this\n\n- `X/standalone` is the baseline: engine X on the original file.\n- `X/ws-export` and `X/ws-mount` are engine X fed by WeightSwarm; `launch.cold_start_total_s` includes the export or mount cost.\n- `X/ws-optimized` is engine X plus the acceleration the planner chose.\n- `weightswarm/*` is the native engine: `baseline` has every optimisation off, `default` is what a user gets by default, `planned` is the planner's choice for this machine.\n- Repetitions are interleaved in a seeded random order; every launch is a fresh process.\n");
    let _ = higher_is_better("x");
    o
}

pub struct Written {
    pub json: PathBuf,
    pub markdown: PathBuf,
    pub bundle: PathBuf,
}

/// Writes `results.json`, `REPORT.md` and `bundle/{results.json,REPORT.md,logs/*}` (redacted) under `dir`.
pub fn write_all(res: &Results, fp: Option<&Fingerprint>, dir: &Path) -> Result<Written, String> {
    let an = analyze(res);
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let json = dir.join("results.json");
    let doc = serde_json::json!({ "results": res, "analysis": an, "fingerprint": fp });
    std::fs::write(
        &json,
        serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let md = markdown(res, &an, fp);
    let markdown_path = dir.join("REPORT.md");
    std::fs::write(&markdown_path, &md).map_err(|e| e.to_string())?;

    let bundle = dir.join("bundle");
    let _ = std::fs::remove_dir_all(&bundle);
    std::fs::create_dir_all(bundle.join("logs")).map_err(|e| e.to_string())?;
    let home = std::env::var("HOME").ok();
    let user = std::env::var("USER").ok();
    let clean = |t: &str| redact(t, home.as_deref(), user.as_deref());
    std::fs::write(
        bundle.join("results.json"),
        clean(&std::fs::read_to_string(&json).map_err(|e| e.to_string())?),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(bundle.join("REPORT.md"), clean(&md)).map_err(|e| e.to_string())?;
    let work = dir.join("work");
    if let Ok(rd) = std::fs::read_dir(&work) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "log") {
                let text = std::fs::read_to_string(&p).unwrap_or_default();
                // keep the tail: enough to see why a launch failed without shipping megabytes
                let lines: Vec<&str> = text.lines().collect();
                let tail = lines[lines.len().saturating_sub(400)..].join("\n");
                std::fs::write(bundle.join("logs").join(e.file_name()), clean(&tail))
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(Written {
        json,
        markdown: markdown_path,
        bundle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{Config, ModelSpec, launch_record, sample};

    fn results() -> Results {
        let cfg = Config {
            model: ModelSpec {
                name: "m".into(),
                file: None,
                dir: None,
            },
            ws_bin: "ws".into(),
            home: "/h".into(),
            engines: vec![],
            arms: vec![],
            workloads: vec![],
            reps: 4,
            threads: 2,
            ctx: 512,
            seed: 7,
            out_dir: "/o".into(),
            drop_caches: false,
            readahead_mib: 0,
            reference: None,
        };
        let mut r = Results {
            config: Some(cfg),
            ..Default::default()
        };
        for rep in 0..4 {
            for (arm, d) in [
                ("e/standalone", 10.0),
                ("e/ws-mount", 10.0),
                ("weightswarm/default", 18.0),
            ] {
                r.samples.push(sample(
                    rep,
                    arm,
                    "decode",
                    &[("decode_tps", d + rep as f64 * 0.01), ("ttft_s", 1.0)],
                    "Paris",
                ));
                r.launches.push(launch_record(
                    rep,
                    arm,
                    &[("cold_start_total_s", 3.0), ("peak_rss_mb", 250.0)],
                ));
            }
        }
        r.skipped.push(crate::matrix::Skipped {
            arm: "vllm/standalone".into(),
            reason: "not installed: vllm".into(),
        });
        r
    }

    #[test]
    fn markdown_has_every_section_and_the_numbers() {
        let r = results();
        let md = markdown(&r, &analyze(&r), None);
        for s in [
            "## Engines and versions",
            "## Arms that did not run",
            "vllm/standalone",
            "### decode",
            "weightswarm/default",
            "## Each engine's WeightSwarm arms",
            "## Output quality",
            "faster / better",
            "no significant difference",
        ] {
            assert!(md.contains(s), "missing {s}\n{md}");
        }
    }

    #[test]
    fn write_all_produces_a_bundle_with_secrets_removed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("work")).unwrap();
        std::fs::write(
            dir.path().join("work/a.log"),
            "token hf_AbCdEfGhIjKlMnOpQrStUvWx at 10.1.2.3\nok\n",
        )
        .unwrap();
        let mut r = results();
        r.skipped[0].reason = "HF_TOKEN=hf_ZzYyXxWwVvUuTtSsRrQqPp missing".into();
        let w = write_all(&r, None, dir.path()).unwrap();
        for f in [&w.json, &w.markdown] {
            assert!(f.exists());
        }
        let log = std::fs::read_to_string(w.bundle.join("logs/a.log")).unwrap();
        assert!(!log.contains("AbCdEf") && !log.contains("10.1.2.3") && log.contains("ok"));
        let rep = std::fs::read_to_string(w.bundle.join("REPORT.md")).unwrap();
        assert!(!rep.contains("ZzYyXx"));
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(w.bundle.join("results.json")).unwrap())
                .unwrap();
        assert!(
            j["analysis"]["rows"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        // the unredacted local copy is kept for the user
        assert!(std::fs::read_to_string(&w.json).unwrap().contains("ZzYyXx"));
    }
}
