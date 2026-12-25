# GitHub release: v0.1.0

**The first public alpha.** WeightSwarm keeps open model weights on the computers of the people who use them, and gives them to Ollama, llama.cpp, transformers and others without changing those programs.

**Start:** `curl -fsSL https://raw.githubusercontent.com/RebornBeat/WeightSwarm/main/packaging/install.sh | sh`, then `weightswarm node --gateway 127.0.0.1:7448`. On Windows see the [README](https://github.com/RebornBeat/WeightSwarm#install).

**Know this first**
- A node holds up to 20 GB for others and joins Pirate Face's torrents. Other nodes, peers and trackers see your address. `weightswarm settings --hold 0 --torrents off` ends both.
- Formats and the network protocol may change before 1.0.
- GPU code has not run on a real card, unless [RESULTS] say otherwise.

**Checking the files:** `sha256sum -c SHA256SUMS --ignore-missing`, and `gh attestation verify FILE --repo RebornBeat/WeightSwarm`.

**Everything in it:** [CHANGELOG](https://github.com/RebornBeat/WeightSwarm/blob/main/CHANGELOG.md) · **What works and what does not:** [STATUS](https://github.com/RebornBeat/WeightSwarm/blob/main/docs/STATUS.md)
