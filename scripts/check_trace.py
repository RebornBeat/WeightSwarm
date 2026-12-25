#!/usr/bin/env python3
"""Keeps CHECKLIST.md honest against the original documents and the code.

Fails (exit 1) when
  1. a checklist item (`- [x]`, `- [~]`, `- [ ]`, `- [!]`) has no `Ref:` naming the original section it comes from;
  2. a reference names a section, phase or lever that does not exist;
  3. a lever is registered as Implemented although nothing outside its own module calls the module in production code
     (a tested library nobody calls is not a feature).

Reference syntax, separated by `;`:
  README §5.2   Roadmap P1.4   Roadmap P9   Roadmap VII.B   Roadmap X   Review §38.2   Inference §6.1   Lever 40
  Owner (a rule or request of the owner, not in the documents)

    python3 scripts/check_trace.py [--unwired]     # --unwired also lists every module without a production caller
"""
import glob
import re
import sys

DOCS = {
    "README": "docs/DESIGN.md",
    "Review": "WeightSwarm_Full_Optimization_Review.md",
    "Inference": "inference/README.md",
}


def headings(path):
    out = set()
    for line in open(path, encoding="utf-8"):
        m = re.match(r"#{2,4} (?:Appendix )?(\d+(?:\.\d+)*|[A-D])[. ]", line)
        if m:
            out.add(m.group(1))
    return out


def roadmap():
    out, part = set(), None
    for line in open("Roadmap.md", encoding="utf-8"):
        if m := re.match(r"# Part ([IVX]+)\b", line):
            part = m.group(1)
            out.add(part)
        elif m := re.match(r"## Phase (\d+)\b", line):
            out.add("P" + m.group(1))
        elif m := re.match(r"### (\d+\.\d+) ", line):
            out.add("P" + m.group(1))
        elif part and (m := re.match(r"## ([A-E])\. ", line)):
            out.add(f"{part}.{m.group(1)}")
    return out


def check_refs(errors):
    known = {k: headings(p) for k, p in DOCS.items()}
    known["Roadmap"] = roadmap()
    text = open("CHECKLIST.md", encoding="utf-8").read().split("\n")
    items, cur = [], None
    for n, line in enumerate(text, 1):
        if re.match(r"- \[[x~ !]\]", line):
            cur = [n, line]
            items.append(cur)
        elif re.match(r"(#|- |\d+\. |\||```)", line) or line.strip() == "---":
            cur = None
        elif cur:
            cur[1] += "\n" + line
    refs = 0
    for n, body in items:
        m = re.search(r"\*\*Ref:\*\* ([^\n]*)", body)
        if not m:
            errors.append(f"CHECKLIST.md:{n}: item has no Ref: {body[:80]}")
            continue
        for ref in m.group(1).rstrip(".").split(";"):
            ref = ref.strip()
            refs += 1
            if ref == "Owner":
                continue
            if m2 := re.fullmatch(r"Levers? (\d+(?:, \d+)*)", ref):
                ok = all(1 <= int(x) <= 120 for x in m2.group(1).split(", "))
            elif m2 := re.fullmatch(r"(README|Review|Inference) §(\S+)", ref):
                ok = m2.group(2) in known[m2.group(1)]
            elif m2 := re.fullmatch(r"Roadmap (\S+)", ref):
                ok = m2.group(1) in known["Roadmap"]
            else:
                ok = False
            if not ok:
                errors.append(f"CHECKLIST.md:{n}: unknown reference '{ref}'")
    return len(items), refs


def production_sources():
    src = {}
    for f in glob.glob("crates/*/src/**/*.rs", recursive=True):
        t = open(f, encoding="utf-8").read()
        i = t.find("#[cfg(test)]\nmod ")
        t = t if i < 0 else t[:i]
        t = re.sub(r"^\s*//.*$", "", t, flags=re.M)
        # a re-export is not a use
        src[f] = re.sub(r"^pub (?:use [^;]*|mod \w+);", "", t, flags=re.M)
    return src


def unwired(src):
    """Modules none of whose public items is named by production code of a crate the product runs."""
    parts = {f: (f.split("/")[1], f.split("/src/")[1][:-3].replace("/", "::")) for f in src}
    words = {f: set(re.findall(r"\w+", t)) for f, t in src.items()}
    uses = {f: {c for c in {p[0] for p in parts.values()} if c.replace("-", "_") + "::" in t} for f, t in src.items()}
    syms = {f: set(re.findall(r"^pub (?:async )?(?:fn|struct|enum|trait|const) (\w+)", t, re.M)) for f, t in src.items()}
    for f, t in src.items():
        # a file that only adds methods to a type defined elsewhere is used through those methods
        foreign = [x for x in re.findall(r"^impl (\w+) \{", t, re.M) if not re.search(rf"(struct|enum) {x}\b", t)]
        if foreign:
            syms[f] |= set(re.findall(r"^    pub (?:async )?fn (\w+)", t, re.M))
    # live = reachable from a program or library surface, following "uses a symbol of"
    live = {f for f, (c, m) in parts.items() if c in ("ws-cli", "ws-ffi", "ws-bench", "ws-mount")}
    grew = True
    while grew:
        grew = False
        for f in src:
            if f in live or not syms[f]:
                continue
            c = parts[f][0]
            for g in live:
                if (parts[g][0] == c or c in uses[g]) and syms[f] & words[g]:
                    live.add(f)
                    grew = True
                    break
    skip = {("ws-foundry", "levers"), ("ws-runtime", "testing")}
    return sorted("::".join(parts[f]) for f in src if f not in live and syms[f] and parts[f] not in skip and parts[f][1] != "lib")


def check_levers(errors, dead):
    t = open("crates/ws-foundry/src/levers.rs", encoding="utf-8").read()
    impl = 0
    for m in re.finditer(r'lever!\(\s*(\d+),\s*"([^"]*)",\s*Ly::\w+,\s*S::\w+,\s*(\w),\s*"((?:[^"\\]|\\.)*)"', t):
        num, name, state, module = m.groups()
        if state != "I":
            continue
        impl += 1
        named = re.findall(r"ws-\w+(?:::\w+)+", module)
        hits = [d for d in dead for n in named if n == d or n.startswith(d + "::")]
        if named and len({n for n in named for d in dead if n == d or n.startswith(d + "::")}) == len(set(named)):
            errors.append(f"lever {num} ({name}) is Implemented but nothing calls {', '.join(sorted(set(hits)))}")
    return impl


def main():
    errors = []
    items, refs = check_refs(errors)
    dead = unwired(production_sources())
    impl = check_levers(errors, dead)
    if "--unwired" in sys.argv:
        print("modules without a production caller:", *(dead or ["none"]), sep="\n  ")
    for e in errors:
        print("error:", e)
    print(f"{items} checklist items, {refs} references, {impl} levers marked implemented, {len(dead)} unwired modules, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
