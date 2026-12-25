# Article for Hugging Face and dev.to

**Title:** Open weights that stay: how WeightSwarm keeps models on the computers of their users

---

An open model is a set of files on a page. While the page is there, all is well. When it goes, the model is gone for everybody who had not downloaded it, although thousands of copies still exist on disks around the world. Those disks do not
know of each other.

WeightSwarm connects them. This article explains how, and what is still missing.

## The first user and the second

The first person who asks for a model gets it from Hugging Face. Every file is compared with the hashes the page publishes, cut into pieces, and offered to others. The second person gets the pieces from the first. In our test with
a 260 MB model, the first user read 260 MB from outside in 49 seconds. The second read nothing from outside and had it in 11.

## One model, one name

A piece is named by the hash of its content, and a model by its files. Two people who add the same files get the same id, whatever they call it. Files are cut at the borders of tensors, so a fine-tune that changes one layer
shares the rest with its base. In one test, three related models of 15 MB together took 7 MB.

## When the page is gone

While a page exists it is the judge of what the real model is. Afterwards somebody has to remember. Nodes keep signed notes: this id was at that place, with these hashes, on that day. A note counts if you trust who signed it, or if three
different nodes say the same. That second rule is weak, as one person can run three nodes. A key you trust is better.

## Your programs do not notice

The part that surprised me most was the smallest. A node can answer in Hugging Face's place:

```sh
weightswarm node --gateway 127.0.0.1:7448
export HF_ENDPOINT=http://127.0.0.1:7448
```

transformers, diffusers, faster-whisper, sentence-transformers and llama.cpp then load models through the network. The same door speaks the protocol of Ollama's registry. All of these were tried with the unchanged programs.

## What a node takes from you

By default up to 20 GB of disk for models that have too few copies, and part in the torrents of Pirate Face, a site that archives open models. Other nodes and trackers see your IP address. `weightswarm settings --hold 0 --torrents off`
ends both. Prompts and answers never leave your machine.

## What is missing

This is an alpha. No GPU speed has been measured. The network is as large as the number of people who run it, and on the first day that is few. Nobody outside the project has checked the security.

If you have a graphics card, a Mac, or simply a home router, a test from you would help more than anything else: https://github.com/RebornBeat/WeightSwarm

*Much of the code and documentation was written with Claude.*
