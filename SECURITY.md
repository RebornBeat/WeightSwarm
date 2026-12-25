# Security

**Report a weakness privately**: "Report a vulnerability" under this repository's Security tab. Please do not open an issue. The aim is an answer within a week. There is no bounty.

Only the newest release gets fixes while the version is below 1.0.

## What the program defends against

| Attack | Defence |
|---|---|
| A peer sends wrong data | Every piece is named by its BLAKE3 hash and checked before use |
| A peer lies about a model's origin | Published hashes while the page exists; then signatures you trust, or three different nodes |
| A peer floods a node | A budget for each peer, limits on message sizes, connection limits |
| A web page in your browser talks to the local gateway or server | Only this machine's own names are answered when there is no API key |
| A model's description points outside its folder | Absolute paths, `..` and similar are refused |
| A damaged or hostile model file, message or form | Parsers have mutation tests; no `pickle` file is ever executed |

## What it does not defend against

- **Being seen.** Peers, trackers and the network's lookup nodes see your address and which models you ask for or hold. There is no anonymity.
- **Three nodes run by one person** count as three voices about a model whose page is gone. A trusted key (`source trust`) is the answer.
- **What a model says or does.** The checks prove that you have the published weights, not that they are good.
- **Pickle checkpoints given to other programs.** `.bin` and `.pt` files can run code in programs that load them. Prefer safetensors and GGUF.
- **People with an account on your machine.** The store and the gateway trust local users.

No outside audit has been done.
