//! A small run of the swarm laboratory: real nodes, a fifth of them hostile, others leaving, and the original holders gone half way.
//! `cargo run --release -p ws-swarm --example swarm_lab -- --nodes 400 --hostile 35` is the large one.

#[path = "../examples/swarm_lab.rs"]
#[allow(dead_code)]
mod swarm_lab;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn everybody_gets_the_model_among_hostile_and_leaving_peers() {
    let lab = swarm_lab::Lab {
        nodes: 40,
        hostile: 25,
        downloads: 10,
        megabytes: 1,
        seconds: 8,
        seeders: 2,
        seed: 3,
    };
    let r = swarm_lab::run(lab).await;
    assert_eq!((r.complete, r.wrong), (10, 0), "{r:?}");
}
