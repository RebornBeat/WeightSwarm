# Launch plan

**The program is ready for testers. It is not ready for a public announcement until the steps marked ● are done.** They need the owner's account, servers or other people's machines.

## 1. Before anything is public

| | Step | Why |
|---|---|---|
| ● | Push the repository, and let CI pass on Linux, macOS and Windows | None of the CI jobs has ever run. The code compiles for all five targets; expect a few tests to need repairs on macOS and Windows |
| ● | Run two or three seed nodes ([OPERATOR_GUIDE.md](OPERATOR_GUIDE.md), "A seed node") and write them into `crates/ws-cli/seeds.txt` | Without them a new user joins nothing |
| ● | Put ten to twenty small, freely licensed models on them: `weightswarm source import hf:...` | The first `pull` should come from the network |
| ● | Two people in different homes: one runs `node`, the other `pull` | Nobody has done this across the internet yet. It is the claim the whole project rests on |
| ● | Repository settings: private vulnerability reports on, branch protection on `main`, topics (`llm`, `p2p`, `rust`, `ollama`, `local-llm`) | SECURITY.md points to the first |
| ● | A run on one NVIDIA card and one Mac: `scripts/hardware_report.sh`, `scripts/tester.sh` | So that the page can say what happens there |
| | Create a signing key (`weightswarm keygen`), keep it offline, publish its public half, sign statements about the models on the seeds | Users then have somebody to trust when a page disappears |

## 2. The release

1. Set the date in `CHANGELOG.md`; commit; `git tag v0.1.0 && git push origin v0.1.0`.
2. `release.yml` builds five targets, checksums, an attestation, a container image and `weightswarm.rb`, and leaves a **draft**.
3. Download each file on a real machine and run `weightswarm doctor`, `pull`, `chat`. Then publish the draft.
4. Tag the image: `docker buildx imagetools create -t ghcr.io/rebornbeat/weightswarm:latest ghcr.io/rebornbeat/weightswarm:v0.1.0`. Make the package public.
5. For Homebrew: a repository `RebornBeat/homebrew-tap` with `Formula/weightswarm.rb`.
6. Try both install lines of the README on a clean machine.

## 3. The announcement

Quiet first, loud last. Each step only if the one before went well.

| When | Where | What for |
|---|---|---|
| Week 1 | Ten to twenty people you know; the Discord servers of projects you use | To find what breaks in the first five minutes |
| Week 2 | GitHub release, Mastodon and Bluesky, X, LinkedIn | People who follow you already |
| Week 3, Tuesday to Thursday, morning in New York | Hacker News | Be there for the whole day. One try |
| Two days later | r/LocalLLaMA, r/selfhosted | The people who will really use it |
| Week 4 | Hugging Face article, dev.to, Lobsters | How it works |
| When it is stable | Product Hunt, video | The widest and least patient audience |

Texts for each: [launch/](launch/README.md).

**Watch:** how many `pull`s come from the network rather than from outside; how many nodes stay for a week; the first question everybody asks (it belongs into the README).

**If something serious breaks:** say so at the top of the README and in the thread, take the release back to draft, fix it, tell people. Do not delete the thread.

## 4. Questions that will come

| Question | Answer |
|---|---|
| Is this legal? | Only models whose licence lets anyone pass them on are offered. Others stay on the user's machine |
| Why not BitTorrent? | A torrent is one fixed set of files. Here equal data is shared between models, quantizations and versions, each piece can be checked alone, parts can be read while the rest is missing, and nodes repair what gets rare. Torrents are supported as a source |
| Why not Hugging Face? | It is where models come from, and the program sends its first request there. This is for the second user, and for the day the page is gone |
| IPFS? | Similar ideas. This one knows model files: tensors, quantizations, licences, versions, and it feeds engines |
| Can somebody send me a poisoned model? | Not in place of one whose hashes are known. Somebody can publish a bad model under their own name, as on any site |
| Who sees what I download? | The nodes you ask. There is no anonymity |
| How fast is it? | See [BENCHMARKS.md](BENCHMARKS.md). No GPU number exists yet |
| Was this written with AI? | Yes, with Claude. Say so when asked, and where a community wants it said at once |
