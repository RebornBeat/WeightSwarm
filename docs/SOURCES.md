# Sources: where models come from, and why there is only one of each

**The rule: the network keeps the full copy. A place outside (Hugging Face, ModelScope, Pirate Face) is read to bring a model in, and to replace a part of which no node has a copy left. Everything else comes
from the network.** Built 2026-12-25; what was tried, and what was not, is at the end.

## The life of a model

| Step | What happens | Who reads the place outside |
|---|---|---|
| 1. First request | `pull hf:org/name`: nobody has it. One node reads it, compares every file with the hashes the place publishes, keeps it, announces it | One node, once (several that start together divide it) |
| 2. Every later request | Found in the network under the place's name. The data comes from nodes | Nobody. Only the list of files and hashes is asked for, to compare |
| 3. Always | Every node checks what it stores, completes what is missing, and gives disk space to models with too few copies | Only for a part no node has |
| 4. The place is gone | Three holders per model ask once a day and tell the network. The model is found by its old name and compared with the hashes it had | Nobody can |

## One model, one id

| | Made from | How many |
|---|---|---|
| **Package id** | The files: path, size, content | One per exact set of files, whoever imports it, whenever, from wherever |
| **Weights id** | The tensors: name, type, shape, content | One per set of weights, however packed |
| **Statements** | Signed notes about an id: is at this place, is gone there, was made from that, is called so and has this licence | Any number, merged |

Names, dates and places are not part of an id. Equal data is stored once, also when two models share only part of it. Stores of the earlier format are converted when opened; old ids keep working.

## Places

| Written | Place | Compared with |
|---|---|---|
| `hf:org/name[@revision]` | Hugging Face, or the mirror in `HF_ENDPOINT` | SHA-256 of large files, git hash of small ones |
| `ms:org/name` | ModelScope | SHA-256 of every file |
| `pf:org/name` | Pirate Face, by BitTorrent or from the address it names | SHA-256 of every file, and Hugging Face's hashes while that has the same commit |
| `import PATH` | Files on this computer | `source add` or `source search` finds out where they are |
| `import-url` | Any HTTPS address | Nothing: an address publishes no hash |

A revision is always stored as its commit. One differing file stops the import, and nothing is stored as a model. The page address of a model works as well. A package takes the model without the conversions, logs and
second copies beside it (`--all`, `--include` change that); the rule is the same for every place, so the same repository gives the same package.

**Before the first complete read nothing can be checked piece by piece**: the published hashes are for whole files. After it, every piece from anywhere is checked by its own hash before use.

## How the network stays complete

- **Comparing.** For a model, a node asks every known holder which chunks it has and compares that with the model's full list. A chunk nobody lists is looked up by itself. Above 60,000 chunks (roughly 17 GB)
  one chunk of every 8 MB is compared, another one each time.
- **Self repair** (`sync`, every hour in a running node). Reads part of the store and compares it with the ids, throws away what is damaged, and fetches what is missing: from other nodes; from the place outside only what no
  node has, or what the network twice failed to deliver.
- **Holding for others** (`rescue`). Every node gives 20 GB unless told otherwise (`node --rescue SIZE`, 0 for none) and always leaves 20 GB of the disk free. It takes what is most at risk; of a model too large for it, the
  parts fewest others have. It gives something up only when more than the wanted number of other nodes have it.

| State | Meaning |
|---|---|
| at risk | No place outside has it, and there are too few copies |
| thin | Too few copies; a place outside still has it |
| origin only | No copy in the network |
| filling | Nodes are fetching it |
| held | Enough copies (3 unless changed) |
| rescued | Enough copies, and no place outside has it any more |

A place outside never counts as a copy.

## Pirate Face: seed and rescue

- `source import pf:org/name` fetches from the torrent's peers; files no peer gives are read from the site's address, or from Hugging Face where the site has no copy. All are compared afterwards.
- `source seed`, or a running `node`, gives stored models back to the torrent from the same store. There is no second copy.
- `rescue --pirateface`, or a running `node`, asks the site what is most needed for the space that is left after the network's own needs, fetches those files and gives them on. A single file of a large model is
  stored as "org/name (part)".
- `source torrent` writes the torrent file everybody gets who packs the same files by Pirate Face's standard. `source request org/name` asks the site to take a model in.
- **Peers and trackers see your address.** A node takes part by default and says so when it starts; `settings --torrents off` ends that.
- Some licences must be accepted there first: `PIRATEFACE_KEY` and `--accept-terms`. The key goes to pirateface.co only.

## Your own files

`register` offers files where they lie, without a copy. The node looks at them every five minutes:

| It finds | What happens |
|---|---|
| All there, size and time unchanged, eight parts compared with their hashes | Offered. Later looks take other parts, so that all are compared in the course of time |
| A file is gone | Not offered; others are not sent there. Offered again when it is back |
| Another time, the same content | The record is brought up to date |
| Other content | A version of its own with the label `changed-<time>`, made from the earlier one, private until registered again |

`versions MODEL` asks the network who has the same model and says how each package differs: the same files, the same weights with other small files, some of the weight files, other weights. If a source you trust says that something else
is the very same version, that is pointed out as a conflict.

## Whom to believe

A statement counts when a key you trust signed it (`source trust KEY`), or three different nodes. While the place answers, belief is not needed: the files are compared with its hashes. Three nodes can belong to one
person, so for a model whose place is gone a trusted key is worth more. Statements can point only to the known hubs; other servers need `source allow HOST`. Local paths, private networks, logins and tokens are never sent.

## Changed models ("uncensored", merged, quantized)

They have their own id and their own name, and are stored as the difference. `source family MODEL` shows what was made from what and how much data is shared. The label comes from the author's own words (the model
card, or `source made-from`). The program sees that and how much weights differ, not what the change does. Edits that touch every tensor share almost nothing and cost the full size.

Only models whose licence lets anyone pass them on are held for others or announced by name.

## What was tried

| | Result |
|---|---|
| Real Hugging Face, ModelScope and Pirate Face, SmolLM2-135M-Instruct (260 MB) | Hugging Face and Pirate Face give the same package id; ModelScope the same weights id (its model card differs) |
| Real Pirate Face through the network, same model | First user: 260 MB from the site, 49 s. Second user: 260 MB from the network, 0 from the site, 11 s. The engine then answered from it |
| Real Pirate Face, `rescue --pirateface --budget 12MB` | Four files it asked for fetched, compared and held |
| `scripts/sources_lab.py`, same model, stand-in for Hugging Face switched off on the way | Every step passes; the engine writes the same text at the end; the second user reads nothing from the origin |
| `scripts/integrations_lab.py`: a model asked for by transformers through the gateway | Brought in from Hugging Face once; a second user, for whom Hugging Face did not answer at all, loaded the same weights from the network |
| `scripts/bt_interop.py`, with libtorrent on one machine | Files go both ways, identical; a wrong hash is refused |
| Four nodes fetching a new 384 MB model together | The origin sent it 1.04 to 1.25 times in all, not four times |
| One chunk damaged, one lost here, one lost everywhere (`tests/rescue.rs`) | The first two came back from the network, only the third from the origin |
| A 160 MB model, three nodes with room for half each | Together they held all of it, and it could be fetched after its owner left |

**Not tried:** real BitTorrent peers (this test machine reaches the web only through a proxy, so files from the real Pirate Face came from its address, not from peers); nodes across the internet; models above 1 GB through the
network; a model whose licence Pirate Face makes you accept.
