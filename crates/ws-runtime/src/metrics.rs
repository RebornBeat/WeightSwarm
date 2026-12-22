//! Serving metrics: the latency distributions of a serving process (Roadmap 6.1, "Inference").
//! The histogram and process statistics themselves live in `ws_core::metrics`.

pub use ws_core::metrics::{Histogram, ProcessStats, process_stats, render_process};

/// Latency distributions of a serving process.
#[derive(Default)]
pub struct Latency {
    /// From submission to admission into a decoding slot (continuous batching only).
    pub queue: std::sync::Arc<Histogram>,
    /// From the accepted request to its first generated text.
    pub ttft: Histogram,
    /// Mean time per output token after the first, one observation per request.
    pub tpot: Histogram,
    /// From the accepted request to its last token.
    pub e2e: Histogram,
}

impl Latency {
    pub fn render(&self, out: &mut String) {
        self.queue.render(
            "weightswarm_queue_seconds",
            "Time a request waited for a decoding slot.",
            out,
        );
        self.ttft.render(
            "weightswarm_time_to_first_token_seconds",
            "Time from an accepted request to its first generated text.",
            out,
        );
        self.tpot.render(
            "weightswarm_time_per_output_token_seconds",
            "Mean time per output token after the first, per request.",
            out,
        );
        self.e2e.render(
            "weightswarm_request_seconds",
            "Time from an accepted request to its last token.",
            out,
        );
    }

    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({"queue": self.queue.summary(), "ttft": self.ttft.summary(), "tpot": self.tpot.summary(), "request": self.e2e.summary()})
    }
}
