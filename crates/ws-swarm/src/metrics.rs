//! Swarm-side metrics: a Prometheus text exposition of this node's state, and a minimal HTTP listener
//! that serves it. The listener answers `GET /metrics` and nothing else, reads at most a few KiB of
//! request, and gives up on slow clients, so exposing it cannot be used to tie the node up.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use crate::swarm::Swarm;

fn metric(out: &mut String, name: &str, help: &str, kind: &str, value: impl std::fmt::Display) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n"
    ));
}

impl Swarm {
    /// The node's state in Prometheus text format (version 0.0.4).
    pub fn metrics_text(&self) -> String {
        let mut o = String::new();
        metric(
            &mut o,
            "weightswarm_routing_table_peers",
            "Contacts in the DHT routing table.",
            "gauge",
            self.dht.routing_len(),
        );
        metric(
            &mut o,
            "weightswarm_dht_provider_keys",
            "Keys for which this node stores provider records.",
            "gauge",
            self.dht.stored_keys(),
        );
        metric(
            &mut o,
            "weightswarm_ledger_peers",
            "Peers with a reciprocity account.",
            "gauge",
            self.ledger.peers(),
        );
        if let Ok(s) = self.store.stats() {
            metric(
                &mut o,
                "weightswarm_store_objects",
                "Objects in the local store.",
                "gauge",
                s.objects,
            );
            metric(
                &mut o,
                "weightswarm_store_bytes",
                "Bytes in the local store.",
                "gauge",
                s.bytes,
            );
        }
        if let Ok(b) = self.frags.bytes() {
            metric(
                &mut o,
                "weightswarm_fragment_bytes",
                "Bytes of erasure fragments held for others.",
                "gauge",
                b,
            );
        }
        metric(
            &mut o,
            "weightswarm_requests_handled_total",
            "Peer requests answered.",
            "counter",
            self.service.requests_handled.load(Relaxed),
        );
        metric(
            &mut o,
            "weightswarm_requests_rate_limited_total",
            "Peer requests refused by the per-peer rate limiter.",
            "counter",
            self.service.requests_limited.load(Relaxed),
        );
        self.fetch_stats.render(&mut o);
        ws_core::metrics::render_process(&mut o);
        o
    }

    /// Serves [`metrics_text`](Self::metrics_text) at `GET /metrics` on `addr`. Returns the bound
    /// address (useful with port 0) and the task running the listener.
    pub async fn serve_metrics(
        self: &Arc<Self>,
        addr: SocketAddr,
    ) -> std::io::Result<(SocketAddr, JoinHandle<()>)> {
        let listener = TcpListener::bind(addr).await?;
        let bound = listener.local_addr()?;
        let this = self.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    continue;
                };
                let this = this.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let mut n = 0;
                    // read the request head (to the blank line) within 3 s and 4 KiB
                    let head = tokio::time::timeout(Duration::from_secs(3), async {
                        while n < buf.len() {
                            match stream.read(&mut buf[n..]).await {
                                Ok(0) | Err(_) => return false,
                                Ok(k) => n += k,
                            }
                            if buf[..n].windows(4).any(|w| w == b"\r\n\r\n") {
                                return true;
                            }
                        }
                        false
                    })
                    .await
                    .unwrap_or(false);
                    let (status, ctype, body) = if !head {
                        ("400 Bad Request", "text/plain", "bad request\n".to_string())
                    } else if buf[..n].starts_with(b"GET /metrics ")
                        || buf[..n].starts_with(b"GET /metrics?")
                    {
                        ("200 OK", "text/plain; version=0.0.4", this.metrics_text())
                    } else {
                        (
                            "404 Not Found",
                            "text/plain",
                            "only GET /metrics is served\n".to_string(),
                        )
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        Ok((bound, task))
    }
}
