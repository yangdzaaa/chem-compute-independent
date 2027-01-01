"""Cross-check explicitly selected early/late/whole flow_review receipts without integrating again."""

import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def receipt(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = data.get("response", data)
    if "required_followups" in data:
        require(data["status"] == "ok", "need successful flow_review receipt")
        data, = data["required_followups"]
    require(data["type"] == "batch_net_amounts" and data["unit"] == "umol", "need batch liquid results")
    return data


def check(liquid, current, early, late, whole):
    raw = Path(liquid).read_bytes()
    hashes = hashlib.sha256(raw).hexdigest(), hashlib.sha256(Path(current).read_bytes()).hexdigest()
    sheet = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))
    windows, identities, ids, inventories, amounts, charges = [], [], [], [], [], []
    for path in (early, late, whole):
        result = receipt(path)
        table, fe = result["flow_table"], result["faradaic"]
        trace, source = table["current_trace"], fe["source"]
        require((table["sha256"], trace["sha256"]) == hashes, "archive CSV digest mismatch")
        key = table["condition_id"]
        require(key == source["condition_id"], "receipt condition mismatch")
        ids.append(key)
        identities.append((result["boundary"], table["potential_v"], table["potential_scale"],
                           trace["polarity"], source["charge_source"], source["electron_equivalents"]))
        start, end = source["collection_window_s"]
        require(start < end and source["charge_window_s"] == [start, end], "unmatched collection/charge window")
        windows.append((start, end))
        q = trace["signed_charge_c"]
        require(math.isfinite(q) and abs(q) == source["absolute_charge_c"] > 0, "inconsistent charge")
        charges.append(q)
        require(set(fe["net_amounts_mol"]) == set(result["products"]) == set(source["electron_equivalents"]),
                "need measured amounts for the same listed products")
        amounts.append(fe["net_amounts_mol"])
        records = [(i, row) for i, row in enumerate(sheet, 1) if row["condition_id"].strip() == key]
        require([i for i, _ in records] == table["records"], "receipt row mismatch")
        events = {name: [] for name in result["products"]}
        for _, row in records:
            name = row["species"].strip()
            if name in events:
                require(row["boundary"].strip() == result["boundary"] and
                        (float(row["collection_start_s"]), float(row["collection_end_s"])) == (start, end),
                        "mismatched inventory boundary or window")
                events[name].append((row["event"].strip(), float(row["time_s"]), float(row["volume_mL"]),
                                     float(row["concentration_mM"])))
        for series in events.values():
            require(series and series[0][:2] == ("initial", start) and series[-1][:2] == ("final", end),
                    "missing initial/final stock")
        inventories.append(events)
    require(len(set(ids)) == 3 and identities[0] == identities[1] == identities[2],
            "need distinct IDs with shared boundary, potential, reference, charge source, polarity and products")
    (a, b), (c, d), span = windows
    require(b == c and span == (a, d), "windows do not partition the whole interval")
    products = {}
    for name in amounts[0]:
        left, right, total = (events[name] for events in inventories)
        _, _, v1, c1 = left[-1]
        _, _, v2, c2 = right[0]
        n1, n2, net = (row[name] * 1e6 for row in amounts)
        products[name] = dict(
            final_umol=v1*c1, carried_in_umol=v2*c2, carry_gap_umol=v2*c2-v1*c1,
            same_volume_and_concentration=(v1, c1) == (v2, c2),
            same_outer_stocks_and_transfers=left[:-1] + right[1:] == total,
            net_umol=[n1, n2, net], parts_minus_whole_umol=math.fsum((n1, n2, -net)),
        )
    return dict(condition_ids=ids, windows_s=windows, products=products, signed_charge_c=charges,
                parts_minus_whole_c=math.fsum((charges[0], charges[1], -charges[2])),
                scope="recorded_liquid_and_saved_charges_only_not_independent_replicates")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit("Expected liquid.csv current.csv early.json late.json whole.json")
    try:
        print(json.dumps(check(*sys.argv[1:]), ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, csv.Error, OverflowError) as exc:
        sys.exit(f"Cannot compare archived windows: {exc}")
