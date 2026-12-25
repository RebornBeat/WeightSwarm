#!/usr/bin/env python3
"""Networks with real routers on one Linux machine, to test what loopback cannot: nodes behind NAT finding each other, and one
connection over two links. Uses network namespaces, veth pairs and nftables, so it needs root, iproute2 and nft.

    cargo build --release -p ws-net --example lab
    sudo python3 scripts/net_lab.py [--lab target/release/examples/lab] [--only nat]

The links have no added delay, and speed limits drop what exceeds them. It is a test of behaviour, not of internet speed.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--lab", default="target/release/examples/lab")
ap.add_argument("--only", default="")
a = ap.parse_args()
LAB = os.path.abspath(a.lab)
P = "wslab"


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"{cmd}\n{r.stderr}")
    return r.stdout


def ns(name, cmd, check=True):
    return sh(f"ip netns exec {P}{name} {cmd}", check)


class Net:
    def __init__(self):
        self.clean()
        self.procs, self.spaces, self.dir = [], [], tempfile.mkdtemp(prefix="wslab-")

    def clean(self):
        for n in re.findall(rf"^({P}\w+)", sh("ip netns list", False), re.M):
            sh(f"ip netns del {n}", False)

    def space(self, *names):
        for n in names:
            sh(f"ip netns add {P}{n}")
            ns(n, "ip link set lo up")

    def link(self, x, xi, xa, y, yi, ya):
        """A cable between two machines, with an address at each end."""
        sh(f"ip link add {xi} netns {P}{x} type veth peer name {yi} netns {P}{y}")
        for n, i, ad in ((x, xi, xa), (y, yi, ya)):
            ns(n, f"ip addr add {ad} dev {i}")
            ns(n, f"ip link set {i} up")

    def router(self, n, out, kind=None):
        ns(n, "sysctl -qw net.ipv4.ip_forward=1")
        if kind:
            how = {"cone": "masquerade", "symmetric": "masquerade random,fully-random"}[kind]
            ns(n, "nft add table ip n")
            ns(n, "nft 'add chain ip n post { type nat hook postrouting priority 100; }'")
            ns(n, f"nft add rule ip n post oifname {out} {how}")
            # like a home router: nothing comes in that was not asked for
            ns(n, "nft 'add chain ip n through { type filter hook forward priority 0; }'")
            ns(n, f"nft add rule ip n through iifname {out} ct state new drop")
            ns(n, "nft 'add chain ip n here { type filter hook input priority 0; }'")
            ns(n, f"nft add rule ip n here iifname {out} ct state new drop")

    def limit(self, n, dev, mbyte):
        ns(n, "nft add table ip l", False)
        ns(n, f"nft 'add chain ip l {dev} {{ type filter hook output priority 0; }}'")
        ns(n, f"nft add rule ip l {dev} oifname {dev} limit rate over {int(mbyte * 1000)} kbytes/second burst 200 kbytes drop")

    def start(self, n, *args):
        self.procs.append(subprocess.Popen(["ip", "netns", "exec", P + n, LAB, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

    def run(self, n, *args, during=None):
        p = subprocess.Popen(["ip", "netns", "exec", P + n, LAB, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if during:
            during()
        return p.communicate(timeout=180)[0]

    def file(self, name):
        return os.path.join(self.dir, name)

    def close(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.clean()
        shutil.rmtree(self.dir, ignore_errors=True)


def homes(left, right):
    """Two homes behind routers of the given kinds, a helper on the open internet between them."""
    n = Net()
    n.space("inet", "ra", "rb", "a", "b", "h")
    ns("inet", "sysctl -qw net.ipv4.ip_forward=1")
    for i, (who, addr) in enumerate((("ra", "203.0.113.1"), ("rb", "198.51.100.1"), ("h", "192.0.2.1"))):
        n.link("inet", f"i{i}", addr[:-1] + "254/24", who, "wan", addr + "/24")
        ns(who, f"ip route add default via {addr[:-1]}254")
    for r, home, net, kind in (("ra", "a", "192.168.1", left), ("rb", "b", "192.168.2", right)):
        n.link(r, "lan", f"{net}.1/24", home, "eth", f"{net}.2/24")
        ns(home, f"ip route add default via {net}.1")
        n.router(r, "wan", kind)
        if not kind:
            ns("inet", f"ip route add {net}.0/24 via {ns(r, 'ip -4 -o addr show wan').split()[3][:-3]}")
    return n


def nat(name, left, right, helper, expect):
    n = homes(left, right)
    try:
        n.start("h", "serve", "--me", n.file("h"), "--listen", "0.0.0.0:4000", "--at", "192.0.2.1:4000")
        n.start("b", "serve", "--me", n.file("b"), "--join", n.file("h"))
        time.sleep(1)
        out = n.run("a", "fetch", "--from", n.file("b"), "--mb", "20", *(["--join", n.file("h")] if helper else []))
        got = "connected=true" in out and "failed=0" in out
        first = " ".join(l for l in out.splitlines() if l.startswith(("connected", "mb=")))
        print(f"{'ok    ' if got == expect else 'FAILED'} {name}: {first}", flush=True)
        return got == expect
    finally:
        n.close()


def two_links(name, paths, cut, check, limits=(10, 10)):
    """Two machines joined by two cables, each limited to some megabytes per second."""
    n = Net()
    n.space("a", "b")
    try:
        n.link("a", "w0", "10.1.0.1/24", "b", "w0", "10.1.0.2/24")
        n.link("a", "w1", "10.2.0.1/24", "b", "w1", "10.2.0.2/24")
        for d, l in zip(("w0", "w1"), limits):
            n.limit("b", d, l)
        n.start("b", "serve", "--me", n.file("b"), "--listen", "0.0.0.0:4000", "--at", "10.1.0.2:4000", "--paths", str(paths))

        def during():
            time.sleep(4)
            ns("a", "ip link set w0 down")

        out = n.run("a", "fetch", "--from", n.file("b"), "--mb", "80", "--paths", str(paths), during=during if cut else None)
        mbps = float(re.search(r"mb_per_s=([\d.]+)", out)[1]) if "mb_per_s" in out else 0.0
        ok = check(out, mbps)
        line = next((l for l in out.splitlines() if l.startswith("mb=")), out.strip())
        print(f"{'ok    ' if ok else 'FAILED'} {name}: {line}", flush=True)
        for l in out.splitlines():
            if l.startswith("path"):
                print("         ", l)
        return ok
    finally:
        n.close()


CASES = {
    "nat: no helper": lambda k: nat(k, "cone", "cone", False, False),
    "nat: ordinary home routers, one helper": lambda k: nat(k, "cone", "cone", True, True),
    "nat: only the other side has a router": lambda k: nat(k, None, "cone", True, True),
    "nat: a symmetric router on one side": lambda k: nat(k, "symmetric", "cone", True, False),
    "links: one path": lambda k: two_links(k, 1, False, lambda o, s: "failed=0" in o and s < 11),
    "links: two paths": lambda k: two_links(k, 4, False, lambda o, s: "failed=0" in o and o.count("path to") == 2 and s > 11),
    "links: one path, its cable cut": lambda k: two_links(k, 1, True, lambda o, s: "failed=0" not in o),
    "links: two paths, one cable cut": lambda k: two_links(k, 4, True, lambda o, s: "failed=0" in o),
}
results = [f(k) for k, f in CASES.items() if a.only in k]
sys.exit(0 if results and all(results) else 1)
