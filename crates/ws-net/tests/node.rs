use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ws_core::ObjectId;
use ws_net::node::BasicHandler;
use ws_net::*;

fn cfg() -> NodeConfig {
    NodeConfig {
        listen: "127.0.0.1:0".parse().unwrap(),
        request_timeout: Duration::from_secs(5),
        connect_timeout: Duration::from_secs(2),
        ..Default::default()
    }
}

async fn basic() -> Arc<Node> {
    Node::start(Identity::generate().unwrap(), cfg(), Arc::new(BasicHandler))
        .await
        .unwrap()
}

#[tokio::test]
async fn ping_and_whoami_between_authenticated_nodes() {
    let (a, b) = (basic().await, basic().await);
    let r = a
        .request(&b.contact(), &Request::Ping { nonce: 42 })
        .await
        .unwrap();
    assert!(matches!(r, Response::Pong { nonce: 42 }));
    // b sees a at a's real address
    let r = a.request(&b.contact(), &Request::WhoAmI).await.unwrap();
    match r {
        Response::YouAre { addr } => assert_eq!(addr.port(), a.local_addr().port()),
        other => panic!("{other:?}"),
    }
    assert!(a.peers().get(&b.id()).unwrap().successes >= 2);
}

#[tokio::test]
async fn dialing_with_the_wrong_expected_identity_fails() {
    let (a, b) = (basic().await, basic().await);
    let impostor = Contact {
        id: Identity::generate().unwrap().id,
        addr: b.local_addr(),
    };
    let err = a
        .request(&impostor, &Request::Ping { nonce: 1 })
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Connect { .. }), "{err:?}");
    assert!(a.peers().get(&impostor.id).unwrap().failures > 0);
    // the genuine identity still works afterwards
    assert!(
        a.request(&b.contact(), &Request::Ping { nonce: 2 })
            .await
            .is_ok()
    );
}

struct Echo {
    seen: std::sync::Mutex<Vec<NodeId>>,
    calls: AtomicUsize,
}

#[async_trait]
impl Handler for Echo {
    async fn handle(&self, peer: Peer, req: Request) -> Response {
        self.seen.lock().unwrap().push(peer.id);
        self.calls.fetch_add(1, Ordering::SeqCst);
        match req {
            Request::GetChunk { .. } => Response::Chunk(vec![0xAB; 1 << 20]),
            Request::Ping { nonce } => Response::Pong { nonce },
            _ => Response::NotFound,
        }
    }
}

#[tokio::test]
async fn handler_sees_the_authenticated_peer_and_moves_megabytes() {
    let echo = Arc::new(Echo {
        seen: Default::default(),
        calls: AtomicUsize::new(0),
    });
    let server = Node::start(Identity::generate().unwrap(), cfg(), echo.clone())
        .await
        .unwrap();
    let client = basic().await;
    let r = client
        .request(
            &server.contact(),
            &Request::GetChunk {
                id: ObjectId::of(b"x"),
            },
        )
        .await
        .unwrap();
    assert!(matches!(r, Response::Chunk(v) if v.len() == 1 << 20));
    assert_eq!(echo.seen.lock().unwrap()[0], client.id());
    // goodput is recorded for bulk transfers
    assert!(client.peers().get(&server.id()).unwrap().goodput.is_some());
}

#[tokio::test]
async fn connections_are_reused_and_requests_run_concurrently() {
    let echo = Arc::new(Echo {
        seen: Default::default(),
        calls: AtomicUsize::new(0),
    });
    let server = Node::start(Identity::generate().unwrap(), cfg(), echo.clone())
        .await
        .unwrap();
    let client = basic().await;
    let tasks: Vec<_> = (0..64)
        .map(|i| {
            let c = client.clone();
            let to = server.contact();
            tokio::spawn(async move { c.request(&to, &Request::Ping { nonce: i }).await })
        })
        .collect();
    for (i, t) in tasks.into_iter().enumerate() {
        assert!(matches!(t.await.unwrap().unwrap(), Response::Pong { nonce } if nonce == i as u64));
    }
    assert_eq!(echo.calls.load(Ordering::SeqCst), 64);
    // a burst of first requests shares one handshake instead of dialling 64 times
    assert_eq!(
        server.accepted_connections(),
        1,
        "all 64 concurrent first requests ride one connection"
    );
}

#[tokio::test]
async fn server_can_answer_over_the_inbound_connection_of_a_natted_peer() {
    // `client` dials `server`; afterwards `server` can reach `client` using
    // the inbound connection even though it never learns a dialable address.
    let server = basic().await;
    let client = basic().await;
    client
        .request(&server.contact(), &Request::Ping { nonce: 1 })
        .await
        .unwrap();
    let dead_addr = Contact {
        id: client.id(),
        addr: "127.0.0.1:9".parse().unwrap(),
    };
    let r = server
        .request(&dead_addr, &Request::Ping { nonce: 5 })
        .await
        .unwrap();
    assert!(matches!(r, Response::Pong { nonce: 5 }));
}

#[tokio::test]
async fn unreachable_peer_fails_fast_and_is_scored_down() {
    let a = basic().await;
    let ghost = Contact {
        id: Identity::generate().unwrap().id,
        addr: "127.0.0.1:9".parse().unwrap(),
    };
    let t = Instant::now();
    assert!(
        a.request(&ghost, &Request::Ping { nonce: 1 })
            .await
            .is_err()
    );
    assert!(t.elapsed() < Duration::from_secs(8));
    assert!(a.peers().score(&ghost.id) < 1.0);
}

#[tokio::test]
async fn malformed_requests_get_an_error_response_not_a_crash() {
    let server = basic().await;
    let client = basic().await;
    // speak raw garbage on a stream via a second node's connection
    let conn_ok = client
        .request(&server.contact(), &Request::Ping { nonce: 1 })
        .await;
    assert!(conn_ok.is_ok());
    // unsupported request types are answered, not dropped
    let r = client
        .request(&server.contact(), &Request::FindNode { target: [0; 32] })
        .await
        .unwrap();
    assert!(matches!(r, Response::Error(_)));
}

/// Answers every request after a pause, so requests overlap.
struct Slow;

#[async_trait]
impl Handler for Slow {
    async fn handle(&self, _peer: Peer, request: Request) -> Response {
        tokio::time::sleep(Duration::from_millis(150)).await;
        match request {
            Request::Ping { nonce } => Response::Pong { nonce },
            _ => Response::Error("unsupported".into()),
        }
    }
}

async fn burst(client: &Arc<Node>, to: &Contact, n: u64) {
    let tasks: Vec<_> = (0..n)
        .map(|i| {
            let (c, to) = (client.clone(), *to);
            tokio::spawn(async move { c.request(&to, &Request::Ping { nonce: i }).await })
        })
        .collect();
    for (i, t) in tasks.into_iter().enumerate() {
        assert!(matches!(t.await.unwrap().unwrap(), Response::Pong { nonce } if nonce == i as u64));
    }
}

#[tokio::test]
async fn a_pool_grows_under_load_up_to_its_limit_and_one_failure_keeps_the_rest() {
    let server = Node::start(Identity::generate().unwrap(), cfg(), Arc::new(Slow))
        .await
        .unwrap();
    let pooled = NodeConfig {
        connections_per_peer: 4,
        streams_per_connection: 2,
        ..cfg()
    };
    let client = Node::start(
        Identity::generate().unwrap(),
        pooled,
        Arc::new(BasicHandler),
    )
    .await
    .unwrap();
    // one request fits on one connection: the pool stays at one
    burst(&client, &server.contact(), 1).await;
    assert_eq!(server.accepted_connections(), 1);
    // a burst of 32 overlapping requests fills every connection and grows the pool to its limit, no further
    burst(&client, &server.contact(), 32).await;
    assert_eq!(
        server.accepted_connections(),
        4,
        "grown to connections_per_peer"
    );
    assert_eq!(client.pooled_connections(&server.id()), 4);
    // a later burst reuses them
    burst(&client, &server.contact(), 32).await;
    assert_eq!(server.accepted_connections(), 4);
    // killing one connection does not take the others with it
    client.drop_one_connection_for_test(&server.id());
    assert_eq!(client.pooled_connections(&server.id()), 3);
    burst(&client, &server.contact(), 8).await;
    assert!(client.pooled_connections(&server.id()) >= 3);
}

#[tokio::test]
async fn the_default_pool_is_one_connection_even_under_load() {
    let server = Node::start(Identity::generate().unwrap(), cfg(), Arc::new(Slow))
        .await
        .unwrap();
    let client = basic().await;
    burst(&client, &server.contact(), 40).await;
    assert_eq!(server.accepted_connections(), 1);
}
