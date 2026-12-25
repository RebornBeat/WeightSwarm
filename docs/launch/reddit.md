# Reddit

Read the rules on the day. Use the account you use otherwise. Answer comments for a day or two.

## r/LocalLLaMA

**Title:** I built a P2P store for open weights that sits under Ollama / llama.cpp / transformers. Looking for people to break it

**Text:**

Models disappear, and everybody downloads the same 20 GB from the same place. So I built WeightSwarm: the first person who asks for a model brings it in from Hugging Face, and the next one gets it from the people who already have it. Every
piece is checked by its hash, whoever sent it.

You don't have to change your tools. A node answers in Hugging Face's place on your own machine:

    weightswarm node --gateway 127.0.0.1:7448
    ollama pull 127.0.0.1:7448/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M --insecure
    HF_ENDPOINT=http://127.0.0.1:7448 llama-cli -hf bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M

Already have a library? `weightswarm register --scan` offers it from where it lies, without a copy.

**What you should know before you run it**

- It's an alpha. It has mostly been tested on one machine.
- By default a node holds up to 20 GB of models others may lose, and joins torrents for them. Peers see your IP. `weightswarm settings --hold 0 --torrents off` stops both.
- Only models with a licence that allows it are passed on.
- It has its own CPU engine, at 0.86× of llama.cpp's decode speed in the one comparison I have. The CUDA/ROCm/Vulkan code has never run on a real card. If you have one, `scripts/tester.sh` writes a report without your name in it.
- MIT, Rust. Much of the code was written with Claude, and I'm glad about every review.

Repo: https://github.com/RebornBeat/WeightSwarm

What would stop you from running a node?

## r/selfhosted

**Title:** WeightSwarm: share your local LLM library with other self-hosters, and get theirs [alpha, MIT]

**Text:**

If you run Ollama or llama.cpp at home, you store tens of gigabytes that thousands of others store too. WeightSwarm turns those copies into one network: your node offers the open models you have, from where they lie, and fetches others
from people instead of a website. In a house, `--lan` gives the second computer the model from the first.

- One binary, a systemd unit, or a container. UDP 7447. State in one folder.
- Prometheus metrics, upload limit, disk budget.
- No account, no server of mine that anything depends on, except seed nodes for the first contact. You can name your own.
- Peers see your IP address and what you ask for.
- On by default: 20 GB held for others, and torrents. One command turns off either.

It's an alpha, and much of it was written with Claude. https://github.com/RebornBeat/WeightSwarm
