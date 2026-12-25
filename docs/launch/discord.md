# Discord and Telegram

Only where projects are welcome. Ask a moderator if unsure.

**Short**

Hi! I released an alpha of WeightSwarm, a P2P store for open model weights (MIT, Rust). A node answers in Hugging Face's place on your machine, so [PROGRAM OF THIS SERVER] gets models from other users without a change:
`weightswarm node --gateway 127.0.0.1:7448`, then `HF_ENDPOINT=http://127.0.0.1:7448`.
By default it keeps 20 GB for others and joins torrents (peers see your IP); `weightswarm settings --hold 0 --torrents off` stops that.
I tested it with [WHAT YOU REALLY TESTED]. I'd like to know what breaks for you: https://github.com/RebornBeat/WeightSwarm

**For the first testers**

Thank you for trying this. It takes ten minutes:
1. Install: see the README.
2. `weightswarm doctor`
3. `weightswarm pull hf:[SMALL MODEL ON THE SEEDS]` and send me the lines that begin with "from".
4. `weightswarm chat [THE SAME MODEL]`
Anything odd: `weightswarm redact FILE` cleans the log, then send it.
