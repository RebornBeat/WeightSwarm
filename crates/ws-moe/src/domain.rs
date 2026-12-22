//! Domain-conditioned routing. Different kinds of prompt (code, prose,
//! maths, another language) use different experts. Rather than one global
//! popularity table, a prompt is matched to a learned *domain* from the
//! expert usage its own prefill revealed, and that domain's table seeds the
//! decode-time predictions. Domains are discovered online; none are labelled.

use crate::predict::FrequencyModel;

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub struct Domains {
    layers: usize,
    experts: usize,
    threshold: f64,
    max_domains: usize,
    prototypes: Vec<Vec<f64>>,
    tables: Vec<FrequencyModel>,
    counts: Vec<u64>,
}

impl Domains {
    pub fn new(layers: usize, experts: usize, threshold: f64, max_domains: usize) -> Self {
        Domains {
            layers,
            experts,
            threshold,
            max_domains,
            prototypes: Vec::new(),
            tables: Vec::new(),
            counts: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.prototypes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }

    /// Expert-usage signature of a prefill: `routes[layer]` lists the experts
    /// each token used at that layer (flattened over tokens).
    pub fn signature(&self, routes: &[Vec<usize>]) -> Vec<f64> {
        let mut s = vec![0.0; self.layers * self.experts];
        for (l, experts) in routes.iter().enumerate().take(self.layers) {
            for e in experts {
                if *e < self.experts {
                    s[l * self.experts + e] += 1.0;
                }
            }
        }
        let total: f64 = s.iter().sum();
        if total > 0.0 {
            s.iter_mut().for_each(|x| *x /= total);
        }
        s
    }

    /// Best matching domain and its similarity, if any exist.
    pub fn classify(&self, sig: &[f64]) -> Option<(usize, f64)> {
        self.prototypes
            .iter()
            .enumerate()
            .map(|(i, p)| (i, cosine(p, sig)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Learns from a finished prompt: assigns it to a domain (creating one
    /// when nothing is similar enough) and updates that domain's table.
    /// Returns the domain index.
    pub fn learn(&mut self, routes: &[Vec<usize>]) -> usize {
        let sig = self.signature(routes);
        let d = match self.classify(&sig) {
            Some((i, sim))
                if sim >= self.threshold || self.prototypes.len() >= self.max_domains =>
            {
                i
            }
            _ => {
                self.prototypes.push(sig.clone());
                self.tables
                    .push(FrequencyModel::new(self.layers, self.experts, 0.999));
                self.counts.push(0);
                self.prototypes.len() - 1
            }
        };
        // prototype moves towards the new signature (running mean)
        self.counts[d] += 1;
        let w = 1.0 / self.counts[d] as f64;
        for (p, s) in self.prototypes[d].iter_mut().zip(&sig) {
            *p += w * (s - *p);
        }
        for (l, experts) in routes.iter().enumerate().take(self.layers) {
            self.tables[d].observe(l, experts);
        }
        d
    }

    /// The domain's expert distribution for `layer`.
    pub fn probs(&self, domain: usize, layer: usize) -> Vec<f64> {
        self.tables[domain].probs(layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ws_telemetry::stats::Rng;

    /// Two domains with different favourite experts at every layer.
    fn prompt(domain: usize, rng: &mut Rng, layers: usize, experts: usize) -> Vec<Vec<usize>> {
        (0..layers)
            .map(|_| {
                (0..60)
                    .map(|_| {
                        let fav = if domain == 0 {
                            0..4
                        } else {
                            (experts - 4)..experts
                        };
                        if rng.unit() < 0.85 {
                            fav.start + rng.below(fav.len())
                        } else {
                            rng.below(experts)
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn domains_are_discovered_without_labels_and_new_prompts_are_matched() {
        let (layers, experts) = (4, 32);
        let mut d = Domains::new(layers, experts, 0.6, 8);
        let mut rng = Rng::new(1);
        for i in 0..40 {
            d.learn(&prompt(i % 2, &mut rng, layers, experts));
        }
        assert_eq!(d.len(), 2, "exactly the two underlying domains");
        let mut right = 0;
        for i in 0..100 {
            let truth = i % 2;
            let sig = d.signature(&prompt(truth, &mut rng, layers, experts));
            let (found, sim) = d.classify(&sig).unwrap();
            // the same domain index must be consistent: domain of prompt 0 vs 1
            let reference = d
                .classify(&d.signature(&prompt(
                    truth,
                    &mut Rng::new(77 + truth as u64),
                    layers,
                    experts,
                )))
                .unwrap()
                .0;
            if found == reference && sim > 0.6 {
                right += 1;
            }
        }
        assert!(right >= 95, "{right}/100");
    }

    #[test]
    fn a_domain_table_predicts_better_than_a_global_one() {
        let (layers, experts) = (3, 32);
        let mut d = Domains::new(layers, experts, 0.6, 8);
        let mut global = FrequencyModel::new(layers, experts, 0.999);
        let mut rng = Rng::new(2);
        for i in 0..60 {
            let p = prompt(i % 2, &mut rng, layers, experts);
            d.learn(&p);
            for (l, e) in p.iter().enumerate() {
                global.observe(l, e);
            }
        }
        // a fresh domain-1 prompt: how much probability mass does each prior put on the experts it uses?
        let test = prompt(1, &mut rng, layers, experts);
        let sig = d.signature(&test);
        let (dom, _) = d.classify(&sig).unwrap();
        let mass = |p: &[f64]| test[0].iter().map(|e| p[*e]).sum::<f64>() / test[0].len() as f64;
        let domain_mass = mass(&d.probs(dom, 0));
        let global_mass = mass(&global.probs(0));
        assert!(
            domain_mass > global_mass * 1.5,
            "domain {domain_mass:.3} vs global {global_mass:.3}"
        );
    }

    #[test]
    fn the_domain_count_is_capped_and_degenerate_input_is_safe() {
        let mut d = Domains::new(2, 8, 0.99, 3); // nearly everything looks "new"
        let mut rng = Rng::new(3);
        for _ in 0..30 {
            let p: Vec<Vec<usize>> = (0..2)
                .map(|_| (0..20).map(|_| rng.below(8)).collect())
                .collect();
            d.learn(&p);
        }
        assert_eq!(d.len(), 3, "never exceeds the cap");
        assert!(
            d.learn(&[vec![], vec![]]) < 3,
            "an empty prompt does not crash"
        );
        assert!(Domains::new(2, 8, 0.5, 2).classify(&[0.0; 16]).is_none());
        assert!(Domains::new(1, 4, 0.5, 2).is_empty());
    }
}
