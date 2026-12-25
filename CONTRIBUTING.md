# Contributing

**The most useful thing is a run on a machine we do not have**: any GPU, a Mac, Windows, a home network behind an ordinary router. The [testing guide](docs/TESTING_GUIDE.md) has one command for each and says what to send.
`weightswarm redact FILE` removes names, addresses and tokens from a log first.

## Code

```sh
cargo build --release
cargo test --workspace --release                              # about 860 tests; the GPU ones need a Vulkan device, Mesa's software one will do
cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all -- --check
python3 scripts/check_trace.py --unwired
```

CI runs the same. [ARCHITECTURE.md](docs/ARCHITECTURE.md) is the map of the crates.

- One subject per pull request, with a test that fails without it.
- Everything that reads bytes from outside needs a mutation test: no panic, no unbounded work.
- Numbers come from a run that others can repeat. What was not measured is called unmeasured.
- A new dependency needs a reason in the pull request.
- Items in [CHECKLIST.md](CHECKLIST.md) cite the design (`**Ref:**`); `check_trace.py` checks that.

Something larger: open an issue first, so that nobody builds the same thing twice.

## Model support

`scripts/verify_tiny.py` and `scripts/verify_model.py` compare a model with transformers. A new family needs that comparison in the pull request.

By contributing you agree that your work is published under the MIT licence.
