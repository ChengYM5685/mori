# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""AsyncLL packed-fp4 dispatch (bf16 combine) against the v2 intranode op.

A torchrun script, like test_asyncll.py:

    MORI_ENABLE_SDMA=1 torchrun --standalone --nproc_per_node=4 test_asyncll_fp4.py

fp4x2 tokens with an MXFP4 scale row (one e8m0 byte per 32 elements, hidden / 32
bytes) are dispatched by the v2 intranode op and by AsyncLL ops on the same
inputs. Dispatch only copies bytes, so per source token (decoded from the reverse
map) the two must agree byte for byte on the token, the scale row, the top-k
weights and the indices, and both must equal the source row. The bf16 combine
of an expert that returns a per-origin integer row must equal
distinct-destination-ranks x that row exactly, on both ops.

AsyncLL variants: SDMA compact, SDMA segmented (async_ll_recv_layout, every
segment's live rows compared, every other row invalidated with zeroed scales),
LSA compact. Each runs the ordinary and the split API.

Env: SHAPES ("hidden,topk,epr,m;..."), LOOP (rounds per shape, default 3),
VARIANTS (comma list of sdma_compact, sdma_segmented, lsa_compact).
"""

import os
import sys

import torch
import torch.distributed as dist
from mori.cco.communicator import Communicator
from mori.ops.dispatch_combine_v2 import EpDispatchCombineConfig, EpDispatchCombineOp

FP4 = torch.float4_e2m1fn_x2

# (hidden, topk, experts_per_rank, max_tokens). 6144 / top-4 / 32 experts a rank
# is MiniMax-M3.1 at EP4: a 192 B (48 dword) scale row and 3072 B tokens.
_DEFAULT_SHAPES = [(6144, 4, 32, 256), (6144, 4, 32, 4096), (7168, 8, 32, 128)]
_VARIANTS = ("sdma_compact", "sdma_segmented", "lsa_compact")


def _shapes():
    raw = os.environ.get("SHAPES")
    if not raw:
        return _DEFAULT_SHAPES
    return [tuple(int(x) for x in row.split(",")) for row in raw.split(";")]


class Dist:
    def __init__(self):
        self.rank = int(os.environ["RANK"])
        self.world = int(os.environ["WORLD_SIZE"])
        self.local_rank = int(os.environ.get("LOCAL_RANK", self.rank))
        if not dist.is_initialized():
            dist.init_process_group(backend="gloo")
        torch.cuda.set_device(self.local_rank)

    def bcast_uid(self, uid):
        objs = [uid if self.rank == 0 else None]
        dist.broadcast_object_list(objs, src=0)
        return objs[0]

    def allreduce_sum(self, value):
        t = torch.tensor([value], dtype=torch.int64)
        dist.all_reduce(t)
        return int(t.item())


def _config(d, hidden, topk, epr, m, variant=None):
    extra = {}
    if variant is not None:
        transport, layout = variant.split("_")
        extra = dict(
            async_ll=True, async_ll_transport=transport, async_ll_recv_layout=layout
        )
    return EpDispatchCombineConfig(
        rank=d.rank,
        world_size=d.world,
        hidden_dim=hidden,
        max_num_inp_token_per_rank=m,
        num_experts_per_rank=epr,
        num_experts_per_token=topk,
        data_type=torch.bfloat16,
        dispatch_data_type=FP4,
        combine_data_type=torch.bfloat16,
        scale_dim=hidden // 32,
        scale_type_size=1,
        kernel_backend="hip",
        **extra,
    )


def _counts(world, m, it):
    """Per-rank token counts: a full rank, an empty rank, and ragged ones."""
    counts = [((r + 1) * 7919 * (it + 1)) % (m + 1) for r in range(world)]
    counts[it % world] = m
    if world > 1:
        counts[(it + 1) % world] = 0
    return counts


def _inputs(d, dev, hidden, topk, epr, m, it):
    """This rank's round-`it` inputs and the expert table of every rank.

    The table row of origin (pe, t) is small integers, so a bf16 combine of up to
    top-k of them is exact and the round trip can be compared with torch.equal."""
    n = _counts(d.world, m, it)[d.rank]
    gen = torch.Generator(device=dev).manual_seed(1000 * it + 17 * d.rank + 5)
    tok = torch.randint(0, 256, (m, hidden // 2), generator=gen, device=dev).to(
        torch.uint8
    )
    sc = torch.randint(0, 256, (m, hidden // 32), generator=gen, device=dev).to(
        torch.uint8
    )
    w = torch.rand(m, topk, generator=gen, device=dev, dtype=torch.float32)
    total_experts = epr * d.world
    idx = torch.stack(
        [
            torch.randperm(total_experts, generator=gen, device=dev)[:topk]
            for _ in range(m)
        ]
    ).to(torch.int32)
    table = []
    for pe in range(d.world):
        g = torch.Generator(device=dev).manual_seed(777 + 31 * it + pe)
        table.append(
            torch.randint(-4, 5, (m, hidden), generator=g, device=dev).to(
                torch.bfloat16
            )
        )
    return n, tok[:n], sc[:n], w[:n].contiguous(), idx[:n].contiguous(), table


def _canon(out, scales, weights, indices, origins, rows):
    """Live rows (origin >= 0) sorted by origin, every field as CPU tensors."""
    origins = origins[:rows].cpu().to(torch.int64)
    live = (origins >= 0).nonzero().flatten()
    order = live[torch.argsort(origins[live])]
    return {
        "origin": origins[order],
        "token": out[:rows].view(torch.uint8).cpu()[order],
        "scale": scales[:rows].contiguous().view(torch.uint8).cpu()[order],
        "weight": weights[:rows].cpu()[order],
        "index": indices[:rows].cpu()[order],
    }


def _check_source(d, ref, gathered, m, epr, tag):
    """The reference itself: every token routed here, exactly once, field for field."""
    failures = 0
    want = []
    for pe, (n, idx) in enumerate(gathered):
        for t in range(n):
            if d.rank in {int(e) // epr for e in idx[t].tolist()}:
                want.append(pe * m + t)
    if ref["origin"].tolist() != want:
        print(
            f"[rank {d.rank}] {tag}: ref origins {len(ref['origin'])} != {len(want)}",
            flush=True,
        )
        failures += 1
    return failures


def _compare(d, got, ref, tag):
    failures = 0
    for field in ("origin", "token", "scale", "weight", "index"):
        a, b = got[field], ref[field]
        if a.shape != b.shape or not torch.equal(a, b):
            rows = -1
            if a.shape == b.shape and a.dim() > 1:
                rows = int((a != b).any(dim=1).sum().item())
            print(
                f"[rank {d.rank}] {tag}: {field} differs from v2 "
                f"({tuple(a.shape)} vs {tuple(b.shape)}, {rows} rows)",
                flush=True,
            )
            failures += 1
    return failures


def _expected_combine(d, table, idx, epr):
    n = idx.shape[0]
    if not n:
        return None
    uniq = torch.tensor(
        [len({int(e) // epr for e in row.tolist()}) for row in idx.cpu()],
        dtype=torch.float32,
    )
    return (table[d.rank][:n].float().cpu() * uniq[:, None]).to(torch.bfloat16)


def _run_round(d, op, inputs, m, epr, stride, split):
    """One dispatch + identity-expert combine. Returns (canon, combined)."""
    n, tok, sc, w, idx, table = inputs
    dispatch = op.dispatch_send if split else op.dispatch
    kw = {} if stride is None else {"segment_stride": stride}
    out, out_w, out_s, out_idx, total, routing = dispatch(
        tok.view(FP4), w, sc, idx, return_routing=True, **kw
    )
    if split:
        op.dispatch_recv()
    torch.cuda.synchronize()
    dist.barrier()
    reverse = routing.disp_tok_id_to_src_tok_id_local
    rows = int(total[0].item())
    canon = _canon(out, out_s, out_w, out_idx, reverse, rows)
    canon["rows"] = rows
    canon["dead_scales"] = None
    if stride is not None:
        origins = reverse[:rows].cpu().to(torch.int64)
        dead = (origins < 0).nonzero().flatten()
        canon["dead_scales"] = out_s[:rows].contiguous().view(torch.uint8).cpu()[dead]
        canon["dead_index"] = out_idx[:rows].cpu()[dead]
        canon["dead_weight"] = out_w[:rows].cpu()[dead]

    flat = torch.cat(table, 0)
    origins = reverse[:rows].to(torch.int64)
    if stride is None:
        expert = flat[origins.clamp(min=0)]
    else:
        expert = op.combine_in_view()
        live = origins >= 0
        expert.fill_(float("nan"))
        expert[live] = flat[origins[live]]
    combine = op.combine_send if split else op.combine
    combined, _ = combine(expert, None, idx, routing=routing)
    if split:
        op.combine_recv()
    torch.cuda.synchronize()
    dist.barrier()
    return canon, combined[:n].cpu()


def run_shape(d, comm, hidden, topk, epr, m, loops, variants):
    dev = torch.device("cuda", d.local_rank)
    rounds = [_inputs(d, dev, hidden, topk, epr, m, it) for it in range(loops)]
    gathered = []
    for inputs in rounds:
        g = [None] * d.world
        dist.all_gather_object(g, (inputs[0], inputs[4].cpu()))
        gathered.append(g)
    failures = 0

    refs = []
    with EpDispatchCombineOp(_config(d, hidden, topk, epr, m), comm) as op:
        for it, inputs in enumerate(rounds):
            tag = f"v2 h={hidden} k={topk} m={m} it={it}"
            canon, combined = _run_round(d, op, inputs, m, epr, None, False)
            failures += _check_source(d, canon, gathered[it], m, epr, tag)
            src = {
                "token": inputs[1].cpu(),
                "scale": inputs[2].cpu(),
                "weight": inputs[3].cpu(),
                "index": inputs[4].cpu(),
            }
            # Rows that came from this rank must equal its own source rows.
            own = canon["origin"] // m == d.rank
            toks = canon["origin"][own] % m
            for field, ref_src in src.items():
                if not torch.equal(canon[field][own], ref_src[toks]):
                    print(f"[rank {d.rank}] {tag}: own {field} mismatch", flush=True)
                    failures += 1
            want = _expected_combine(d, inputs[5], inputs[4], epr)
            if want is not None and not torch.equal(combined, want):
                print(f"[rank {d.rank}] {tag}: v2 combine mismatch", flush=True)
                failures += 1
            refs.append((canon, combined))

    # Cross-rank source check: gather each rank's sources once per round and
    # compare the reference's rows from every peer.
    for it, inputs in enumerate(rounds):
        srcs = [None] * d.world
        dist.all_gather_object(
            srcs,
            (inputs[1].cpu(), inputs[2].cpu(), inputs[3].cpu(), inputs[4].cpu()),
        )
        canon = refs[it][0]
        for pe in range(d.world):
            sel = canon["origin"] // m == pe
            toks = canon["origin"][sel] % m
            for k, field in enumerate(("token", "scale", "weight", "index")):
                if not torch.equal(canon[field][sel], srcs[pe][k][toks]):
                    print(
                        f"[rank {d.rank}] v2 it={it}: {field} from rank {pe} "
                        "differs from its source",
                        flush=True,
                    )
                    failures += 1

    for variant in variants:
        with EpDispatchCombineOp(_config(d, hidden, topk, epr, m, variant), comm) as op:
            layout = op.cfg.async_ll_recv_layout
            if variant.endswith("segmented") and layout != "segmented":
                print(f"[rank {d.rank}] {variant}: resolved to {layout}", flush=True)
                failures += 1
                continue
            for it, inputs in enumerate(rounds):
                ref, ref_combined = refs[it]
                counts = _counts(d.world, m, it)
                stride = None
                if layout == "segmented":
                    stride = max(max(counts), 1)
                for split in (False, True):
                    api = "split" if split else "ordinary"
                    tag = f"{variant} h={hidden} k={topk} m={m} it={it} api={api}"
                    canon, combined = _run_round(d, op, inputs, m, epr, stride, split)
                    failures += _compare(d, canon, ref, tag)
                    if stride is not None:
                        if canon["rows"] != d.world * stride:
                            print(f"[rank {d.rank}] {tag}: rows {canon['rows']}")
                            failures += 1
                        if not bool((canon["dead_scales"] == 0).all()):
                            print(f"[rank {d.rank}] {tag}: dead scales not zeroed")
                            failures += 1
                        if not bool((canon["dead_weight"] == 0).all()):
                            print(f"[rank {d.rank}] {tag}: dead weights not zeroed")
                            failures += 1
                        bad = (canon["dead_index"] // epr == d.rank).any()
                        if bool(bad):
                            print(f"[rank {d.rank}] {tag}: dead row hits my expert")
                            failures += 1
                    elif canon["rows"] != ref["rows"]:
                        print(f"[rank {d.rank}] {tag}: total {canon['rows']}")
                        failures += 1
                    if not torch.equal(combined, ref_combined):
                        diff = (combined.float() - ref_combined.float()).abs().max()
                        print(
                            f"[rank {d.rank}] {tag}: combine differs from v2 "
                            f"(max |diff| {diff.item()})",
                            flush=True,
                        )
                        failures += 1
            if d.rank == 0:
                print(
                    f"# asyncll fp4 {variant} ({layout}) hidden={hidden} topk={topk} "
                    f"m={m}: done",
                    flush=True,
                )
    return failures


def main():
    d = Dist()
    loops = int(os.environ.get("LOOP", "3"))
    variants = [
        v for v in os.environ.get("VARIANTS", ",".join(_VARIANTS)).split(",") if v
    ]
    if os.environ.get("MORI_ENABLE_SDMA", "") not in ("1", "true", "True"):
        variants = [v for v in variants if not v.startswith("sdma")]
    failures = 0
    shapes = _shapes()
    # One communicator for every op, as an inference process has: re-creating
    # one in the same process is not what is under test here (and its SDMA setup
    # fails on some ROCm builds).
    win_bytes = max(d.world * h * m * 2 * 4 for h, _, _, m in shapes) + (1 << 24)
    uid = Communicator.get_unique_id() if d.rank == 0 else None
    uid = d.bcast_uid(uid)
    with Communicator.init(
        d.world, d.rank, uid, per_rank_vmm=12 * win_bytes + (1 << 28)
    ) as comm:
        for hidden, topk, epr, m in shapes:
            failures += run_shape(d, comm, hidden, topk, epr, m, loops, variants)
            if d.rank == 0:
                print(f"# shape hidden={hidden} topk={topk} epr={epr} m={m}: done")
    total = d.allreduce_sum(failures)
    if d.rank == 0:
        verdict = "PASS" if total == 0 else "FAIL"
        print(f"# {verdict}: {total} failed checks", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
