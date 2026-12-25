A copy of the crate `librqbit-tracker-comms` (Apache-2.0, https://github.com/ikatson/rqbit) with one change in
`src/tracker_comms_udp.rs`: on a machine without IPv6 it opens an IPv4 socket instead of failing. Remove it, and the
`[patch.crates-io]` entry in the workspace's `Cargo.toml`, once the original does so.
