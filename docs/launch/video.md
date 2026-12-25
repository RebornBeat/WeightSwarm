# Video, about two minutes

Record on a clean machine. Real time, except where the text says otherwise.

| Time | On screen | Say |
|---|---|---|
| 0:00 | A model page that answers "404" | Open models live on a page. When the page goes, the model goes, although thousands of people still have it |
| 0:10 | Title: WeightSwarm | WeightSwarm lets those people keep it for each other |
| 0:15 | Computer A: `weightswarm node --gateway 127.0.0.1:7448` | This is a node. It says what it does: it keeps up to 20 gigabytes for others, and others see its address. You can turn that off |
| 0:30 | A: `ollama pull 127.0.0.1:7448/...` | Ollama asks the node for a model. Nobody has it yet, so it comes from Hugging Face, once |
| 0:45 | Computer B, in another home: `weightswarm pull hf:...`, then the line "from" | The second person asks for the same one. This line says where it came from: from the first |
| 1:00 | B: `weightswarm chat ...`, a question and its answer | And it runs |
| 1:15 | A: `weightswarm register --scan --dry-run` | If you already have models, it finds them where they are. Nothing is copied |
| 1:30 | `weightswarm versions MODEL` | You see who else has it, and whether theirs is the same |
| 1:40 | The README's list of limits | It is early. There are no graphics card numbers yet, and few nodes |
| 1:50 | The repository's address | It is free and open. Try it, and tell me what breaks |

**Short version, 30 seconds:** 0:15 to 0:30, 0:45 to 1:15, address.

**Do not show:** other people's addresses, your home folder's name, tokens. `weightswarm redact` cleans texts, not pictures.
