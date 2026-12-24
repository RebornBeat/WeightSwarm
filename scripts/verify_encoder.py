#!/usr/bin/env python3
"""Verify text encoders and their tokenizers against transformers and tokenizers.

Builds tiny random BERT and XLM-RoBERTa checkpoints with tokenizers trained on the spot (WordPiece with BERT's rules; Unigram,
with SentencePiece's compiled character map when the `sentencepiece` package is installed), and compares token ids and mean-pooled,
length-one vectors with `weightswarm embed`.

    python3 scripts/verify_encoder.py [--weightswarm target/release/weightswarm]
"""
import argparse, json, os, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--weightswarm", default="target/release/weightswarm")
a = ap.parse_args()
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
from transformers import BertConfig, BertModel, XLMRobertaConfig, XLMRobertaModel

CORPUS = ["The quick brown fox jumps over the lazy dog.", "Pack my box with five dozen liquor jugs!", "naïve café résumé, coöperate",
          "世界 hello 日本語 mixed", "numbers 12345 and symbols (a+b)=c; e-mail: x@y.org", "ﬁne ligature Ⅷ ½ ﾊﾝｶｸ"] * 30
TEXTS = ["The quick brown dog.", "NAÏVE  café\tCoöperate!!", "日本語 is mixed (世界)", "unknownword zzzq \u200b x@y.org 1/2", "ﬁne Ⅷ ﾊﾝｶｸ ½", "a",
         "  spaces   everywhere  ", "हिन्दी नमस्ते", "emoji 🙂 end"]


def bert():
    t = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    t.normalizer = normalizers.BertNormalizer()
    t.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    t.train_from_iterator(CORPUS, trainers.WordPieceTrainer(vocab_size=300, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    t.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    m = BertModel(BertConfig(vocab_size=t.get_vocab_size(), hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=128,
                             max_position_embeddings=128), add_pooling_layer=False)
    return t, m


def xlmr(charsmap):
    t = Tokenizer(models.Unigram())
    if charsmap:
        t.normalizer = normalizers.Sequence([normalizers.Precompiled(charsmap), normalizers.Replace(__import__("tokenizers").Regex(" {2,}"), " ")])
    else:
        t.normalizer = normalizers.NFKC()
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace()])
    t.train_from_iterator(CORPUS, trainers.UnigramTrainer(vocab_size=250, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"], unk_token="<unk>"))
    t.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    m = XLMRobertaModel(XLMRobertaConfig(vocab_size=t.get_vocab_size(), hidden_size=48, num_hidden_layers=2, num_attention_heads=3, intermediate_size=96,
                                         max_position_embeddings=100, type_vocab_size=1, pad_token_id=1), add_pooling_layer=False)
    return t, m


def charsmap():
    try:
        import sentencepiece as spm
    except ImportError:
        print("sentencepiece is not installed: the compiled character map is not checked")
        return None
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "c.txt"), "w") as f:
            f.write("\n".join(CORPUS))
        spm.SentencePieceTrainer.train(input=os.path.join(d, "c.txt"), model_prefix=os.path.join(d, "m"), vocab_size=120, model_type="unigram",
                                       hard_vocab_limit=False, minloglevel=2)
        b = open(os.path.join(d, "m.model"), "rb").read()
        from sentencepiece import sentencepiece_model_pb2 as pb
        p = pb.ModelProto(); p.ParseFromString(b)
        return p.normalizer_spec.precompiled_charsmap


ok = True
cm = charsmap()
cases = [("bert", *bert()), ("xlm-r nfkc", *xlmr(None))] + ([("xlm-r charsmap", *xlmr(cm))] if cm else [])
for name, t, m in cases:
    m.eval()
    with tempfile.TemporaryDirectory() as d:
        src, env = os.path.join(d, "src"), dict(os.environ, WEIGHTSWARM_HOME=os.path.join(d, "home"))
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        m.save_pretrained(src)
        t.save(os.path.join(src, "tokenizer.json"))
        ws = lambda *x: subprocess.run([a.weightswarm, *x], env=env, capture_output=True, text=True)
        r = ws("import", src, "--name", "enc", "--revision", "1")
        assert r.returncode == 0, r.stderr
        r = ws("embed", "enc", "--", *TEXTS)
        assert r.returncode == 0, r.stderr
        got = [torch.tensor(json.loads(l)) for l in r.stdout.splitlines()]
        for s, g in zip(TEXTS, got, strict=True):
            ids = t.encode(s).ids
            with torch.no_grad():
                w = m(torch.tensor([ids])).last_hidden_state[0].mean(0)
            worst = (g - w / w.norm()).abs().max().item()
            if worst > 1e-5:
                ok = False
                print(f"{name}: {s!r} differs by {worst:.2e} (reference token ids {ids})")
    print(f"{name}: {len(TEXTS)} texts compared")
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
