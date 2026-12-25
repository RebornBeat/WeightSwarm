# X

## English

**1/**
Open models disappear, and everybody downloads the same 20 GB from the same place.

WeightSwarm: the first person brings a model in, the next gets it from those who have it, checked by hash.

Works under Ollama and llama.cpp. MIT, Rust, alpha.

https://github.com/RebornBeat/WeightSwarm

**2/**
Your tools stay as they are. A node answers in Hugging Face's place on your machine:

weightswarm node --gateway 127.0.0.1:7448
ollama pull 127.0.0.1:7448/ORG/MODEL:Q4_K_M --insecure

[recording: two computers in two homes]

**3/**
Already have a library? `weightswarm register --scan` finds what Ollama, LM Studio and the HF cache have, and offers it from where it lies. Nothing is copied. If a file changes, it is no longer offered.

**4/**
What it is not: finished. No GPU numbers yet, few nodes, peers see your IP. By default a node keeps 20 GB for others and joins torrents; one command turns that off.

If you have a GPU or a Mac, a test run from you is worth more than a star.

## Español

**1/**
Los modelos abiertos desaparecen, y todos descargamos los mismos 20 GB del mismo sitio.

WeightSwarm: la primera persona trae el modelo; la siguiente lo recibe de quienes lo tienen.

Funciona con Ollama y llama.cpp. Alfa, MIT. Hecho en RD 🇩🇴

https://github.com/RebornBeat/WeightSwarm

**2/**
No está terminado: todavía no hay medidas con GPU, hay pocos nodos, y los demás ven tu dirección IP. Un nodo guarda hasta 20 GB para otros y participa en torrents; un comando lo desactiva.

Si tienes una GPU o una Mac, una prueba tuya me ayuda más que una estrella.
