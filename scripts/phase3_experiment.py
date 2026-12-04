"""Phase 3 synthetic correctness and throughput experiments on the pinned model."""

import argparse
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter, sleep

from .phase2_experiment import gpu_memory, has_pid, load_events, request, select, unpack, wait_ready

MATCHED = {"loss": 5e-4, "raw_gradient": 1e-3, "clipped_gradient": 1e-3,
           "weight": 1e-5, "moment": 1e-3, "heldout": 5e-4}
MIXED = {"loss": 0.02, "raw_gradient": 0.05, "clipped_gradient": 0.05,
         "weight": 0.0012, "moment": 0.10, "heldout": 0.03}
NEIGHBOR_HELDOUT = 0.03


def write(path, payload):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    stage.replace(path)


def payload(name, seed, rank, targets, *, batch=4, count=32, tier="batch", long=False, canary=False):
    return {
        "job_id": name, "tier": tier,
        "lora": {"r": rank, "alpha": 2 * rank, "targets": targets},
        "train": {"lr": 2e-4 if seed % 2 else 1e-4, "epochs": 1, "batch_size": batch,
                  "max_len": 1024 if long else 128, "seed": seed},
        "examples": [
            {
                "instruction": "What is the station marker?" if canary else "Describe the survey finding in one sentence.",
                "input": (
                    f"Field station {i + 7} has a sealed notebook marked {name}. " +
                    ("The channel was dry beside the old concrete gate. " * (64 if long else i % 4 + 1))
                ),
                "output": ("Cobalt lantern folds west seven." if canary else
                           f"Station {i + 7} was surveyed near the channel." + (" The lock was recorded." if i % 3 else "")),
            }
            for i in range(count)
        ],
    }


def snapshot(parameters, optimizer, records, phase):
    current = records[-1]
    if phase in ("unscaled", "clipped"):
        current[phase] = {name: parameter.grad.detach().cpu().clone() for name, parameter in parameters.items()}
    else:
        current["weights"] = {name: parameter.detach().cpu().clone() for name, parameter in parameters.items()}
        current["optimizer"] = {
            name: {key: tensor.detach().cpu().clone() for key, tensor in optimizer.state[parameter].items()}
            for name, parameter in parameters.items()
        }


def oracle(base, job, rows, pad_id, device):
    import torch
    from peft import get_peft_model_state_dict

    from soup_lora.training import accumulate_gradients, attach_adapter, logical_batches, make_optimizer

    model = attach_adapter(base, job.lora, job.train.seed).train()
    initial = {name: tensor.detach().cpu().clone() for name, tensor in
               get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    parameters = {name.replace(".default", ""): value for name, value in model.named_parameters() if value.requires_grad}
    optimizer = make_optimizer(parameters.values(), job.train.lr)
    records, losses = [], []
    scale = 128.0 if device.type == "cuda" else 1.0
    for step_rows in logical_batches(rows, job.train.batch_size, job.train.epochs, job.train.seed):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = accumulate_gradients(
            model, step_rows, pad_id, device, max(1, 1024 // job.train.max_len), loss_scale=scale,
        )
        for parameter in parameters.values():
            parameter.grad.div_(scale)
        losses.append(float(loss))
        assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in parameters.values())
        records.append({})
        snapshot(parameters, optimizer, records, "unscaled")
        torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0)
        snapshot(parameters, optimizer, records, "clipped")
        optimizer.step()
        snapshot(parameters, optimizer, records, "updated")
    return model, initial, records, losses


def distance(actual, expected):
    import torch

    assert actual.keys() == expected.keys()
    x = torch.cat([actual[name].flatten().double() for name in expected])
    y = torch.cat([expected[name].flatten().double() for name in expected])
    delta = x - y
    return {"maximum_absolute": float(delta.abs().max()), "relative_l2": float(delta.norm() / y.norm().clamp_min(1e-12))}


def compare(actual, expected, losses, controls, heldout, oracle_heldout):
    per_step = []
    for position, (a, b) in enumerate(zip(actual, expected, strict=True)):
        assert all(a["optimizer"][name]["step"].item() == b["optimizer"][name]["step"].item() == position + 1
                   for name in a["optimizer"])
        moment = {}
        for key in ("exp_avg", "exp_avg_sq"):
            moment[key] = distance(
                {n: state[key] for n, state in a["optimizer"].items()},
                {n: state[key] for n, state in b["optimizer"].items()},
            )
        per_step.append({
            "loss_absolute": abs(losses[position] - controls[position]),
            "unscaled_gradient": distance(a["unscaled"], b["unscaled"]),
            "clipped_gradient": distance(a["clipped"], b["clipped"]),
            "weight": distance(a["weights"], b["weights"]), "optimizer": moment,
        })
    metrics = {
        "loss": max(x["loss_absolute"] for x in per_step),
        "raw_gradient": max(x["unscaled_gradient"]["relative_l2"] for x in per_step),
        "clipped_gradient": max(x["clipped_gradient"]["relative_l2"] for x in per_step),
        "weight": max(x["weight"]["maximum_absolute"] for x in per_step),
        "moment": max(m["relative_l2"] for x in per_step for m in x["optimizer"].values()),
        "heldout": abs(heldout - oracle_heldout),
    }
    return {"maxima": metrics, "steps": per_step, "validation_loss": heldout, "oracle_validation_loss": oracle_heldout}


def eval_loss(model, rows, pad, device):
    import torch

    from soup_lora.data import collate

    model.eval()
    ids, mask, labels = collate(rows, pad, device)
    with torch.no_grad():
        return float(model(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False).loss)


def train_shared(base, snapshot_path, jobs, initial, scratch, tag, pad, device, **settings):
    from soup_lora.shared_training import SharedCompletion, SharedTrainer

    records = {name: [] for name in jobs}
    losses = {name: [] for name in jobs}
    traces = []

    def observe(ctx, phase):
        series = records[ctx.assignment]
        if phase == "unscaled":
            series.append({})
        snapshot(dict(ctx.adapter.named_parameters()), ctx.optimizer, series, phase)

    trainer = SharedTrainer(
        snapshot_path, device, pad, base=base, profile=True, record_batch=traces.append, observe_step=observe,
        **settings,
    )
    paths = {}
    try:
        for name, (job, rows) in jobs.items():
            paths[name] = scratch / f"{tag}-{name}.tar"
            ctx = trainer.admit(name, job, rows, paths[name], losses[name].append, tier=getattr(job, "tier", "batch"))
            if initial is not None:
                ctx.adapter.load_weights(initial[name])
        jobs_done = {}
        while trainer.active:
            for event in trainer.tick():
                assert isinstance(event, SharedCompletion), event
                jobs_done[event.assignment] = event.report
    finally:
        trainer.model.close()
    return records, losses, paths, traces, jobs_done


def reload(base, path, destination, job):
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    import torch

    from soup_lora.assets import MODEL_ID, MODEL_REVISION

    unpack(path.read_bytes(), destination)
    config = json.loads((destination / "adapter_config.json").read_text())
    assert (config["r"], config["lora_alpha"]) == (job.lora.r, job.lora.alpha)
    assert config["base_model_name_or_path"] == MODEL_ID and config["revision"] == MODEL_REVISION
    assert set(config["target_modules"]) == set(job.lora.targets)
    weights = load_file(destination / "adapter_model.safetensors")
    expected = {}
    for name, layer in base.named_modules():
        if name.rsplit(".", 1)[-1] in job.lora.targets:
            root = f"base_model.model.{name}.lora_"
            expected[root + "A.weight"] = (job.lora.r, layer.in_features)
            expected[root + "B.weight"] = (layer.out_features, job.lora.r)
    assert expected and {name: tuple(tensor.shape) for name, tensor in weights.items()} == expected
    peft = PeftModel.from_pretrained(base, destination, local_files_only=True)
    state = get_peft_model_state_dict(peft, save_embedding_layers=False)
    assert state.keys() == weights.keys() and all(torch.equal(value.cpu(), weights[name]) for name, value in state.items())
    return peft, weights


def diagnose_final_gradient(base, jobs, initial, oracle_records, mixed_records, pad, device):
    import torch
    from torch.nn import functional as F

    from soup_lora.data import collate
    from soup_lora.routing import SharedModel
    from soup_lora.training import logical_batches

    rows = {
        name: tuple(logical_batches(data, job.train.batch_size, job.train.epochs, job.train.seed))[-1]
        for name, (job, data) in jobs.items()
    }
    a_rows, b_rows = rows["A"], rows["B"]
    route = SharedModel(base.train())
    ad_a, ad_b = (route.new_adapter(jobs[name][0].lora, jobs[name][0].train.seed) for name in ("A", "B"))
    ad_a.load_weights(initial["A"])
    keys, b_parameters = zip(*ad_b.named_parameters())
    a_parameters = tuple(ad_a.parameters())

    def measure(neighbor, with_neighbor):
        examples = (*a_rows, *b_rows) if with_neighbor else b_rows
        preceding = len(a_rows) if with_neighbor else 0
        owners = (neighbor,) * preceding + (ad_b,) * len(b_rows)
        ids, mask, labels = collate(examples, pad, device)
        values = route.forward(owners, input_ids=ids, attention_mask=mask, use_cache=False).logits
        denominator = sum(example.supervised_tokens for example in b_rows)
        loss = F.cross_entropy(values[preceding:, :-1].float().flatten(0, 1), labels[preceding:, 1:].reshape(-1),
                               ignore_index=-100, reduction="sum") / denominator
        scale = 128.0 if device.type == "cuda" else 1.0
        grads = torch.autograd.grad(loss * scale, (*b_parameters, *a_parameters), allow_unused=True)
        return {
            "gradient": {k: (p.detach().cpu() / scale) for k, p in zip(keys, grads[:len(keys)], strict=True)},
            "loss": float(loss.detach()), "shape": list(ids.shape),
            "cross_nonzero": sum(int(torch.count_nonzero(p)) for p in grads[len(keys):] if p is not None),
        }

    try:
        ad_b.load_weights(oracle_records["B"][-2]["weights"])
        solo = measure(None, False)
        padding_control = measure(None, True)
        with_neighbor = measure(ad_a, True)
        ad_b.load_weights(mixed_records["B"][-2]["weights"])
        previous_state_solo = measure(None, False)
        previous_state_mixed = measure(ad_a, True)
    finally:
        route.close()
    return {
        "same_weights_solo_vs_padded": distance(padding_control["gradient"], solo["gradient"]),
        "same_weights_and_layout_neighbor_effect": distance(with_neighbor["gradient"], padding_control["gradient"]),
        "previous_update_effect_at_solo_layout": distance(previous_state_solo["gradient"], solo["gradient"]),
        "previous_update_effect_at_shared_layout": distance(previous_state_mixed["gradient"], with_neighbor["gradient"]),
        "solo_trace_vs_peft": distance(solo["gradient"], oracle_records["B"][-1]["unscaled"]),
        "cross_adapter_nonzero_coordinates": with_neighbor["cross_nonzero"],
        "solo_shape": solo["shape"], "shared_shape": with_neighbor["shape"],
        "losses": {k: v["loss"] for k, v in {"solo": solo, "padding_control": padding_control, "with_neighbor": with_neighbor,
                     "different_weights_solo": previous_state_solo, "different_weights_shared": previous_state_mixed}.items()},
    }


def long_tail(snapshot_path, scratch, report, *, mode, device_name):
    import copy
    import torch
    from transformers import AutoTokenizer

    from soup_lora.data import EncodedExample, PrepareExamples
    from soup_lora.routing import SharedModel
    from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS, JobRequest
    from soup_lora.training import SingleAdapterTrainer

    device = torch.device(device_name)
    tok = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    prepare = PrepareExamples(tok)
    a = JobRequest.model_validate(payload("canary", 3181, 8, ["q_proj", "v_proj"], batch=2, count=5, canary=True))
    b = JobRequest.model_validate(payload("neighbor", 969, 16, sorted(ATTENTION_TARGETS), batch=3, count=7))
    c = JobRequest.model_validate(payload("third", 624, 4, sorted(ALL_TARGETS), batch=1, count=3))
    a_hold = JobRequest.model_validate(payload("canary-holdout", 767, 8, a.lora.targets, count=2, canary=True))
    b_hold = JobRequest.model_validate(payload("survey-holdout", 223, 16, b.lora.targets, count=2))
    held = {"A": prepare(a_hold), "B": prepare(b_hold)}
    jobs = {"A": (a, prepare(a))}
    if mode != "matched":
        jobs["B"] = (b, prepare(b))
    control_base = SingleAdapterTrainer(snapshot_path, device, pad).base
    shared_base = copy.deepcopy(control_base)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    base_canary = eval_loss(control_base, held["A"], pad, device)
    initial, native, oracle_records, oracle_losses, oracle_eval = {}, {}, {}, {}, {}
    canary_neighbor = {}
    route = SharedModel(shared_base)
    try:
        for name, (job, rows) in jobs.items():
            model, state, series, losses = oracle(control_base, job, rows, pad, device)
            initialized = dict(route.new_adapter(job.lora, job.train.seed).named_parameters())
            native[name] = distance({n: p.detach().cpu() for n, p in initialized.items()}, state)
            initial[name], oracle_records[name], oracle_losses[name] = state, series, losses
            oracle_eval[name] = eval_loss(model, held[name], pad, device)
            if name == "B":
                canary_neighbor["oracle"] = eval_loss(model, held["A"], pad, device)
            control_base = model.unload()
            del model, initialized
    finally:
        route.close()
    records, losses, paths, batches, reports = train_shared(shared_base, snapshot_path, jobs, initial, scratch, mode, pad, device)
    seen = {}
    for name, (job, _) in jobs.items():
        model, weights = reload(control_base, paths[name], scratch / f"{mode}-reload-{name}", job)
        assert all(torch.equal(weights[k], v) for k, v in records[name][-1]["weights"].items())
        measured = eval_loss(model, held[name], pad, device)
        if name == "B":
            canary_neighbor["shared"] = eval_loss(model, held["A"], pad, device)
        assert math.isfinite(measured)
        validation = compare(records[name], oracle_records[name], losses[name], oracle_losses[name],
                             measured, oracle_eval[name])
        validation["tensor_count"] = len(weights)
        seen[name] = validation
        control_base = model.unload()
        del model, weights
    report.update(parity=seen, native_initialization=native, batches=batches, jobs=reports, base_canary_loss=base_canary)
    thresholds = MATCHED if mode == "matched" else MIXED
    failures = [(name, metric, value, thresholds[metric]) for name, result in seen.items()
                for metric, value in result["maxima"].items() if value > thresholds[metric]]
    report["cross_layout_threshold_failures"] = failures
    if failures and mode != "diagnose":
        raise AssertionError(f"parity thresholds: {failures}")
    if mode == "matched":
        return
    assert any(set(batch["assignments"]) == {"A", "B"} for batch in batches)
    assert seen["A"]["validation_loss"] < base_canary
    report["canary_neighbor"] = canary_neighbor
    if mode == "diagnose":
        diagnosis = diagnose_final_gradient(shared_base, jobs, initial, oracle_records, records, pad, device)
        report["fixed_checkpoint_diagnosis"] = diagnosis
        assert diagnosis["same_weights_and_layout_neighbor_effect"]["maximum_absolute"] == 0
        assert diagnosis["cross_adapter_nonzero_coordinates"] == 0
        assert diagnosis["solo_trace_vs_peft"]["relative_l2"] <= MATCHED["raw_gradient"]
    assert abs(canary_neighbor["shared"] - canary_neighbor["oracle"]) <= NEIGHBOR_HELDOUT

    # The first intervention preserves physical shapes and supervision masks.
    rng = random.Random(51608)
    garbage = tuple(EncodedExample(tuple(
        rng.randrange(64, 1000) if pos >= 3 and label == -100 else token
        for pos, (token, label) in enumerate(zip(row.input_ids, row.labels, strict=True))
    ), row.labels) for row in jobs["B"][1])
    garbled = {**jobs, "B": (b, garbage)}
    same, same_losses, _, same_batches, _ = train_shared(shared_base, snapshot_path, garbled, initial, scratch, "garbage", pad, device)
    same_records_match = all(
        all(torch.equal(a["weights"][n], b["weights"][n]) for n in a["weights"])
        for a, b in zip(records["A"], same["A"], strict=True)
    )
    report["isolation"] = {
        "matched_garbage_a_bitwise_equal": same_records_match,
        "matched_garbage_a_loss_delta": max(abs(x - y) for x, y in zip(same_losses["A"], losses["A"], strict=True)),
    }
    assert same_losses["A"] == losses["A"] and same_records_match
    assert [x["padded_tokens"] for x in same_batches] == [x["padded_tokens"] for x in batches]
    altered = b.model_copy(update={"train": b.train.model_copy(update={"seed": 1174})})
    longer = b.model_copy(update={"examples": [row.model_copy(update={"input": row.input + " Old stone. " * 11})
                                               for row in b.examples]})
    initial_c = SharedModel(shared_base)
    try:
        varied = {"A": initial["A"], "B": {k: p.detach().cpu() for k, p in
                  initial_c.new_adapter(altered.lora, altered.train.seed).named_parameters()}}
        if not failures:
            varied["C"] = {k: p.detach().cpu() for k, p in initial_c.new_adapter(c.lora, c.train.seed).named_parameters()}
    finally:
        initial_c.close()
    broad = {"A": jobs["A"], "B": (altered, prepare(longer))}
    if not failures:
        broad["C"] = (c, prepare(c))
    _, _, further_paths, broad_batches, _ = train_shared(shared_base, snapshot_path, broad, varied, scratch, "three", pad, device)
    reload_a, _ = reload(control_base, further_paths["A"], scratch / "three-reload-A", a)
    altered_loss = eval_loss(reload_a, held["A"], pad, device)
    report["isolation"].update({
        "three_adapter_shared_batches": sum(len(batch["assignments"]) == 3 for batch in broad_batches),
        "changed_shape_canary_heldout_delta": abs(altered_loss - seen["A"]["validation_loss"]),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
    })
    assert math.isfinite(altered_loss) and abs(altered_loss - seen["A"]["validation_loss"]) <= NEIGHBOR_HELDOUT
    if not failures:
        assert report["isolation"]["three_adapter_shared_batches"] > 0


def http_payloads():
    from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS

    return {
        "fast-qv": payload("fast-qv", 701, 8, ["q_proj", "v_proj"], tier="fast"),
        "batch-all": payload("batch-all", 702, 16, sorted(ALL_TARGETS), batch=3),
        "fast-attn": payload("fast-attn", 703, 16, sorted(ATTENTION_TARGETS), tier="fast"),
        "batch-qv": payload("batch-qv", 704, 4, ["q_proj", "v_proj"], batch=2),
        "batch-attn": payload("batch-attn", 705, 8, sorted(ATTENTION_TARGETS), batch=4),
        "long-r64": payload("long-r64", 707, 64, sorted(ALL_TARGETS), batch=2, count=8, long=True),
    }


def exercise_api(directory, bodies, *, arrivals=None):
    directory.mkdir()
    begin = perf_counter()
    jobs = {}
    accepted = {}
    latencies = []
    for name, body in bodies.items():
        if arrivals is not None:
            sleep(max(0, begin + arrivals[name] - perf_counter()))
        submitted = perf_counter()
        code, raw, elapsed = request("POST", "/v1/jobs", body=body)
        assert code == 200, (name, code)
        handle = json.loads(raw)
        assert handle["tier"] == body["tier"] and handle["deadline"] > 0
        assert all(handle["job_id"] != other["job_id"] and handle["token"] != other["token"] for other in accepted.values())
        accepted[name] = handle
        jobs[name] = {
            "job_id": handle["job_id"], "post_seconds": elapsed, "submitted_at": submitted,
            "expected_steps": math.ceil(len(body["examples"]) / body["train"]["batch_size"]) * body["train"]["epochs"],
        }
    first, second = tuple(accepted.values())[:2]
    endpoint = f"/v1/jobs/{first['job_id']}"
    for protected in (endpoint, endpoint + "/adapter"):
        denied = [request("GET", protected, token=token)[:2] for token in (None, second["token"], "invalid")]
        assert len(set(denied)) == 1 and denied[0][0] == 404
    early_status = request("GET", endpoint + "/adapter", token=first["token"])[0]
    assert early_status == 409
    limit = perf_counter() + 360
    while accepted and perf_counter() < limit:
        for name, h in list(accepted.items()):
            endpoint = f"/v1/jobs/{h['job_id']}"
            code, raw, elapsed = request("GET", endpoint, token=h["token"])
            assert code == 200
            state = json.loads(raw)
            expected = jobs[name]["expected_steps"]
            assert state["total_steps"] == expected and state["status"] != "failed", (name, state)
            if state["status"] == "running":
                latencies.append(elapsed)
            if state["status"] == "done":
                assert state["done_steps"] == expected and math.isfinite(state["loss"])
                code, ar, download = request("GET", endpoint + "/adapter", token=h["token"])
                assert code == 200
                received = perf_counter()
                unpack(ar, directory / name)
                jobs[name].update(committed_steps=state["done_steps"], final_loss=state["loss"],
                                  received_at=received, tar_bytes=len(ar), download_seconds=download)
                del accepted[name], ar
        if accepted:
            sleep(0.05)
    assert not accepted, f"timed out: {list(accepted)}"
    span = max(entry["received_at"] for entry in jobs.values()) - begin
    latencies.sort()
    return {
        "jobs": jobs, "makespan_seconds": span, "gpu_hours": 2 * span / 3600,
        "jobs_per_gpu_hour": 1800 * len(jobs) / span, "auth": "passed",
        "status_seconds": {"count": len(latencies), "p50": statistics.median(latencies),
                           "p95": latencies[math.ceil(0.95 * len(latencies)) - 1], "max": latencies[-1]},
    }


def summarize_workload(trials, events, mode, bodies):
    completed = {item["job_id"]: item for item in select(events, "job_completed")}
    for trial in trials:
        for job in trial["jobs"].values():
            job["worker"] = completed[job["job_id"]]
        training = [job["worker"]["training"] for job in trial["jobs"].values()]
        if mode == "shared":
            assignments = {job["worker"]["assignment"] for job in trial["jobs"].values()}
            batches = [event for event in select(events, "shared_batch") if set(event["assignments"]) & assignments]
            mixed = [event for event in batches if len(event["assignments"]) > 1]
            assert {event["worker"] for event in mixed} == {0, 1}
            assert all(event["forward_calls"] == event["backward_calls"] == 1 for event in batches)
            overlap = sum(
                max(0, min(a["compute_finished"], b["compute_finished"]) - max(a["started"], b["started"]))
                for a in mixed if a["worker"] == 0 for b in mixed if b["worker"] == 1
            )
            assert overlap > 0
            trial.update(shared_batches=len(mixed), shared_overlap_seconds=overlap, physical_batches=len(batches),
                         physical_sizes=sorted({event["sequences"] for event in batches}), traces=batches)
            useful = sum(event["useful_tokens"] for event in batches)
            padded = sum(event["padded_tokens"] for event in batches)
            timing = {kind: sum(event[kind] for event in batches)
                      for kind in ("forward_seconds", "backward_seconds", "optimizer_and_export_seconds")}
        else:
            useful = sum(item["useful_tokens"] for item in training)
            padded = sum(item["padded_tokens"] for item in training)
            timing = {kind: sum(item[kind] for item in training)
                      for kind in ("forward_seconds", "backward_seconds", "optimizer_seconds")}
            trial.update(shared_batches=0, physical_batches=sum(item["physical_batches"] for item in training))
        trial.update(
            useful_tokens=useful, padded_tokens=padded,
            useful_tokens_per_second=useful / trial["makespan_seconds"],
            padded_tokens_per_second=padded / trial["makespan_seconds"], compute_seconds=timing,
            optimizer_steps=sum(job["expected_steps"] for job in trial["jobs"].values()),
        )
        assert len(trial["jobs"]) == len(bodies)


def http_mode(snapshot_path, scratch, output, mode, trials, bodies, *, flags=(), arrivals=None):
    env = dict(os.environ, SOUP_MODEL_PATH=str(snapshot_path), SOUP_KAGGLE_PYTHON=sys.executable)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    argv = ["bash", "run.sh", "--audit", "--artifacts", str(scratch / f"staged-{mode}"), *flags]
    if mode == "sequential":
        argv.append("--sequential-workers")
    memory = gpu_memory()
    log = output / f"{mode}-service.log"
    samples = []
    with log.open("w") as stream:
        begin = perf_counter()
        proc = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready, unavailable = wait_ready(proc, begin)
            for number in range(trials):
                samples.append(exercise_api(scratch / f"{mode}-{number}", bodies, arrivals=arrivals))
                write(output / f"{mode}-partial.json", samples)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=22)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    events = load_events(log)
    loaded = select(events, "worker_ready")
    stopped = select(events, "worker_stopped")
    assert select(events, "coordinator_started")[0]["cuda_initialized"] is False
    assert len(loaded) == 2 and all("T4" in item["gpu_name"] for item in loaded)
    assert len({entry["gpu_uuid"] for entry in loaded}) == 2
    assert unavailable and ready >= max(item["at"] for item in loaded)
    assert len(stopped) == 2 and all(entry["stop_acknowledged"] and entry["exit_code"] == 0 for entry in stopped)
    pids = [proc.pid, *(item["pid"] for item in loaded)]
    assert not any(has_pid(pid) for pid in pids)
    after = gpu_memory()
    assert all(after[uuid] <= used for uuid, used in memory.items())
    completions = select(events, "job_completed")
    assert len(completions) == trials * len(bodies)
    assert all(item["model_load_count"] == 1 and item["base_sha256"] == loaded[0]["base_sha256"] for item in completions)
    summarize_workload(samples, events, mode, bodies)
    return {"ready_seconds_prewarmed_assets": ready - begin, "not_ready_checks": unavailable,
            "workers": loaded, "shutdown": stopped, "pids_absent": pids, "memory_before": memory,
            "memory_after": after, "trials": samples}


def http_reload(snapshot_path, scratch, bodies, trials, report, device_name):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from soup_lora.assets import MODEL_ID, MODEL_REVISION
    from soup_lora.data import PrepareExamples
    from soup_lora.schema import JobRequest
    from soup_lora.training import SingleAdapterTrainer

    device = torch.device(device_name)
    tok = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = PrepareExamples(tok)(JobRequest.model_validate(payload("independent-eval", 131, 4, ["q_proj", "v_proj"], count=3)))
    base = SingleAdapterTrainer(snapshot_path, device, pad).base
    evaluations = []
    for number in range(trials):
        trial = {}
        for name, body in bodies.items():
            losses = {}
            for mode in ("shared", "sequential"):
                directory = scratch / f"{mode}-{number}" / name
                config = json.loads((directory / "adapter_config.json").read_text())
                assert config["base_model_name_or_path"] == MODEL_ID and config["revision"] == MODEL_REVISION
                assert config["r"] == body["lora"]["r"] and config["lora_alpha"] == body["lora"]["alpha"]
                assert set(config["target_modules"]) == set(body["lora"]["targets"])
                adapter = PeftModel.from_pretrained(base, directory, local_files_only=True)
                losses[mode] = eval_loss(adapter, rows, pad, device)
                assert math.isfinite(losses[mode])
                base = adapter.unload()
                del adapter
            weights = distance(
                load_file(scratch / f"shared-{number}" / name / "adapter_model.safetensors"),
                load_file(scratch / f"sequential-{number}" / name / "adapter_model.safetensors"),
            )
            trial[name] = {**losses, "loss_delta": abs(losses["shared"] - losses["sequential"]), "weights": weights}
        evaluations.append(trial)
        report["evaluation"] = evaluations
    assert all(value["loss_delta"] <= NEIGHBOR_HELDOUT for trial in evaluations for value in trial.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("matched", "mixed", "diagnose", "math", "http"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()
    def interrupted(_signum, _frame):
        raise InterruptedError("experiment was terminated")

    signal.signal(signal.SIGTERM, interrupted)
    args.scratch.mkdir(parents=True, exist_ok=True)
    report = {"status": "failed", "stage": args.stage, "matched_bounds": MATCHED, "mixed_bounds": MIXED}
    begin = perf_counter()
    try:
        if args.stage == "http":
            bodies = http_payloads()
            for mode in ("shared", "sequential"):
                report[mode] = http_mode(args.snapshot, args.scratch, args.output, mode, args.trials, bodies)
                write(args.output / "http.json", report)
            for shared, sequential in zip(report["shared"]["trials"], report["sequential"]["trials"], strict=True):
                assert shared["useful_tokens"] == sequential["useful_tokens"]
            http_reload(args.snapshot, args.scratch, bodies, args.trials, report, args.device)
        elif args.stage == "math":
            from torch.nn.attention import SDPBackend, sdpa_kernel

            report["attention_backend"] = "math for both paths in single-GPU control"
            with sdpa_kernel(SDPBackend.MATH):
                long_tail(args.snapshot, args.scratch, report, mode="mixed", device_name=args.device)
        else:
            long_tail(args.snapshot, args.scratch, report, mode=args.stage, device_name=args.device)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = {"kind": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        report["seconds"] = perf_counter() - begin
        write(args.output / f"{args.stage}.json", report)
        print(args.stage, report["status"], flush=True)


if __name__ == "__main__":
    main()
