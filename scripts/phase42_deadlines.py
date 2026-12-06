"""Join completed open-stand results and service telemetry outside the service."""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from statistics import median

from .phase31_official import events


def reconstruct_shapes(kit, tokenizer, reference):
    spec = importlib.util.spec_from_file_location("soup_open_reference", kit / "soup_ref.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    fitter = harness.Fitter(str(tokenizer))
    categories = harness.load_dolly()
    jobs = harness.build_scenarios(categories, fitter, False, seed=reference["seed"])
    shapes = {}
    for scenario in jobs.values():
        for job in scenario:
            train, lora = job["train"], job["lora"]
            lengths = [len(fitter.encode(row, train["max_len"])[0]) for row in job["examples"]]
            shapes[job["job_id"]] = {
                "tier": job["tier"], "rank": lora["r"], "targets": lora["targets"],
                "examples": len(lengths), "batch_size": train["batch_size"], "epochs": train["epochs"],
                "max_len": train["max_len"], "encoded_min": min(lengths),
                "encoded_median": median(lengths), "encoded_max": max(lengths),
                "encoded_tokens_per_epoch": sum(lengths),
            }
    return shapes


def crossed_contains(interval, moment):
    return interval[0] <= moment < interval[1]


def analyze(stand, kit, tokenizer=None):
    drive = json.loads((stand / "drive" / "drive.json").read_text())
    reference = json.loads((kit / "reference.json").read_text())
    windows = json.loads((kit / "contest.json").read_text())["windows"]
    assert drive["seed"] == reference["seed"]
    service = events(stand / "solution.log")
    by_assignment = {row["job_id"]: row for row in service if row["event"] == "job_assigned"}
    by_completion = {row["job_id"]: row for row in service if row["event"] == "job_completed"}
    assert not any(row["event"] == "job_requeued" for row in service), "attempt-aware join required for requeues"
    commits = {}
    for record in service:
        if record["event"] == "step_committed":
            commits.setdefault(record["job_id"], []).append(record["at"])
    shapes = reconstruct_shapes(kit, tokenizer, reference) if tokenizer else {}
    result = {"scenarios": {}}
    for scenario, data in drive["scenarios"].items():
        rows = data["jobs"]
        assert all(job["state"] == "done" for job in rows.values()), "complete drive required"
        # The POST starts before GPU assignment and publication precedes observation.
        # Pad the bounds by 2 ms for rounded drive timestamps and event logging.
        assigned = {k: by_assignment[j["id"]] for k, j in rows.items()}
        completed = {k: by_completion[j["id"]] for k, j in rows.items()}
        lower = max(completed[k]["at"] - j["finish_s"] for k, j in rows.items()) - 0.002
        upper = min(assigned[k]["at"] - j["submit_t"] for k, j in rows.items()) + 0.002
        assert lower <= upper, (scenario, lower, upper)
        offset = (lower + upper) / 2
        occupancy = {
            k: (assigned[k]["at"], completed[k]["at"]) for k in rows
        }
        late, totals = [], Counter()
        for k, j in rows.items():
            assignment, done = assigned[k], completed[k]
            training = done["training"]
            totals[f"worker_{done['worker']}_adapters"] += 1
            totals[f"worker_{done['worker']}_steps"] += done["steps"]
            window = (windows["batch_window_s"] if j["tier"] == "batch" else max(
                windows["fast_deadline_min_s"], windows["fast_deadline_x_reference"] * reference["jobs"][k]["t_train_s"]
            ))
            deadline = j["arrival_s"] + window
            if j["finish_s"] <= deadline:
                continue
            at_deadline = deadline + offset
            if assignment["at"] > deadline + upper:
                state = "waiting"
            elif training["started"] > deadline + upper:
                state = "starting"
            elif training["finished"] < deadline + lower:
                state = "publishing"
            else:
                state = "training_or_clock_boundary"
            resident = [key for key, interval in occupancy.items()
                        if done["worker"] == completed[key]["worker"] and crossed_contains(interval, at_deadline)]
            step_times = commits.get(j["id"])
            if step_times:
                assert len(step_times) == done["steps"]
            overlap_batch_seconds = sum(
                max(0.0, min(training["finished"], occupancy[other][1]) -
                    max(training["started"], occupancy[other][0]))
                for other in rows if other != k and j["tier"] == "fast" and rows[other]["tier"] == "batch"
                and done["worker"] == completed[other]["worker"]
            )
            shape = shapes.get(k)
            if shape:
                assert (shape["tier"] == j["tier"] and shape["encoded_min"] == training["min_encoded_tokens"]
                        and shape["encoded_max"] == training["max_encoded_tokens"]), k
                expected_steps = (shape["examples"] + shape["batch_size"] - 1) // shape["batch_size"] * shape["epochs"]
                assert done["steps"] == expected_steps, k
            late.append({
                "tier": j["tier"], "worker": done["worker"], "deadline_seconds": deadline,
                "late_by_seconds": j["finish_s"] - deadline, "state_at_deadline": state,
                "submit_delay_seconds": j["submit_t"] - j["arrival_s"],
                "submission_post_seconds": j["post_s"],
                "post_ack_to_assignment_seconds": assignment["at"] - (offset + j["submit_t"] + j["post_s"]),
                "assignment_to_training_seconds": training["started"] - assignment["at"],
                "training_seconds": training["finished"] - training["started"],
                "training_start_to_first_commit_seconds": step_times[0] - training["started"] if step_times else None,
                "remaining_steps_at_deadline": (
                    done["steps"] - sum(t <= at_deadline for t in step_times) if step_times
                    else done["steps"] if state == "waiting" else
                    0 if training["finished"] < deadline + lower else None
                ),
                "training_end_to_harness_seen_seconds": offset + j["finish_s"] - training["finished"],
                "steps": done["steps"], "physical_batches": training["physical_batches"],
                "shared_batches": training["shared_batches"],
                "estimated_assigned_adapters_on_worker_at_deadline": len(resident),
                "batch_context_overlap_adapter_seconds": overlap_batch_seconds,
                "encoded_min": training["min_encoded_tokens"], "encoded_max": training["max_encoded_tokens"],
                "reconstructed_shape": shape,
            })
        assert len(late) == data["metrics"]["n_jobs"] - data["metrics"]["in_sla"]
        result["scenarios"][scenario] = {
            "relative_clock_offset_uncertainty_seconds": (upper - lower) / 2,
            "worker_delivery_and_step_totals": totals,
            "late_jobs": sorted(late, key=lambda j: j["late_by_seconds"], reverse=True),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stand_output", type=Path)
    parser.add_argument("--kit", type=Path, default=Path(".local/harness/soup-backend-multi-lora"))
    parser.add_argument("--tokenizer", type=Path, help="pinned local tokenizer for optional open-shape reconstruction")
    args = parser.parse_args()
    print(json.dumps(analyze(args.stand_output, args.kit, args.tokenizer), indent=2))
