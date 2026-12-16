"""Falsify zero-recompute recovery with a forced mid-decode retraction."""

import asyncio
import json
import re

from replay import digest


async def run_pair(engine, prompts):
    async def single(key):
        ids = prompts[key]
        result = await engine.async_generate(
            input_ids=ids,
            sampling_params=dict(
                temperature=0, top_k=1, ignore_eos=True, max_new_tokens=48
            ),
            stream=False,
            cache_salt=f"restore-{key}",
        )
        meta = result["meta_info"]
        if (
            meta["prompt_tokens"] != len(ids)
            or meta["completion_tokens"] != 48
            or len(result["output_ids"]) != 48
        ):
            raise RuntimeError("Incomplete request")
        return key, dict(
            tokens=len(ids),
            output_hash=digest(result["output_ids"]),
            retractions=meta["num_retractions"],
        )

    return dict(await asyncio.gather(single("anchor"), single("a")))


def analyze(records, text, control):
    # All tensor-parallel ranks log the release, while TP0 logs batch stats.
    text = "\n".join(
        line for line in text.splitlines() if not re.search(r"\bTP[1-9]\d*\b", line)
    )
    events = list(
        re.finditer(
            r"Testing retraction\. #retracted_reqs: 1, #new_tokens_gained: (-?\d+)",
            text,
        )
    )
    counts = [r["retractions"] for r in records.values()]
    if control is None:
        if any(n != 0 for n in counts) or events:
            raise RuntimeError("Control retracted")
        return dict(records=records)
    if len(events) != 1 or sorted(counts) != [0, 1]:
        raise RuntimeError("Expected exactly one retraction")
    event = events[0]
    before, after = text[: event.start()], text[event.end() :]
    if sum(int(x) for x in re.findall(r"#new-token: (\d+)", before)) != sum(
        r["tokens"] for r in records.values()
    ):
        raise RuntimeError("Both initial prefills must finish before the retraction")
    if not re.search(r"Decode batch.*#running-req: 2,", before) or not re.search(
        r"Decode batch.*#running-req: 2,", after
    ):
        raise RuntimeError("Missing concurrent decode before or after release")
    gained = int(event.group(1))
    if gained <= 0:
        raise RuntimeError("No freed KV observed")
    rows = sum(int(x) for x in re.findall(r"#(?:new|replay)-token: (\d+)", after))
    matched = {
        k: r["output_hash"] == control["records"][k]["output_hash"]
        for k, r in records.items()
    }
    restored = re.findall(
        r"QSA restored (\d+) committed tokens directly to decode", after
    )
    if rows:
        verdict = "recomputed"
    elif not all(matched.values()):
        verdict = "diverged"
    elif len(restored) != 1 or not 0 < int(restored[0]) <= gained:
        verdict = "no_replay_observed_state_unverified"
    else:
        verdict = "restored"
    return dict(
        records=records,
        restored_tokens=list(map(int, restored)),
        kv_tokens_freed=gained,
        post_retraction_prefill_rows=rows,
        matched=matched,
        verdict=verdict,
    )


def probe(engine, prompts, log, root, stage):
    control = None
    if stage == "forced":
        control = json.loads((root / "control.json").read_text())
    offset = log.stat().st_size
    records = engine.loop.run_until_complete(run_pair(engine, prompts))
    # Keep the response evidence even if a scheduler log format changes.
    with (root / f"{stage}.responses.json").open("x") as f:
        json.dump(records, f)
    with log.open("rb") as f:
        f.seek(offset)
        report = analyze(records, f.read().decode(errors="replace"), control)
    with (root / f"{stage}.json").open("x") as f:
        json.dump(report, f)
    print("RECOVERY", stage, json.dumps(report), flush=True)
    if stage == "forced" and report["verdict"] != "restored":
        raise RuntimeError(f"QSA recovery failed: {report['verdict']}")
