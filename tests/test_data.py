import re
from copy import deepcopy

import pytest
import torch
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels

from soup_lora.data import InvalidExample, PrepareExamples, collate, encode_example
from soup_lora.schema import Example, JobRequest


def test_pinned_qwen3_mask_includes_template_and_unicode(tokenizer):
    row = Example(instruction="Түсіндір", input=" Қосымша дерек", output="Жауап 🌿")
    actual = encode_example(tokenizer, row, 256)
    messages = format_to_messages(row.model_dump(), "alpaca")["messages"]
    assert messages[0]["content"] == "Түсіндір\n Қосымша дерек"
    expected = build_assistant_only_labels(messages, tokenizer, max_length=256)
    assert actual.input_ids == tuple(expected["input_ids"])
    assert actual.labels == tuple(expected["labels"])
    text = tokenizer.decode([label for label in actual.labels[1:] if label != -100])
    assert "assistant" in text
    assert re.search(r"<think>\s*</think>", text)
    assert "Жауап 🌿" in text and "<|im_end|>" in text
    assert "Қосымша дерек" not in text
    assert actual.supervised_tokens == sum(value != -100 for value in actual.labels[1:])


def test_optional_input_and_padding(tokenizer):
    short = encode_example(tokenizer, Example(instruction="Hi", output="One."), 128)
    long = encode_example(tokenizer, Example(instruction="Hi", input="More context", output="Several more words."), 128)
    assert len(short.input_ids) < len(long.input_ids)
    assert "Hi<|im_end|>" in tokenizer.decode(short.input_ids)
    assert "Hi\nMore context<|im_end|>" in tokenizer.decode(long.input_ids)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    ids, mask, labels = collate((short, long), pad_id, torch.device("cpu"))
    length = len(short.input_ids)
    assert torch.all(ids[0, length:] == pad_id)
    assert torch.all(mask[0, :length] == 1) and torch.all(mask[0, length:] == 0)
    assert torch.all(labels[0, length:] == -100)
    assert int((labels[:, 1:] != -100).sum()) == short.supervised_tokens + long.supervised_tokens


def test_truncation_and_zero_targets(tokenizer):
    example = Example(instruction="Answer", output=" testing" * 250)
    short = encode_example(tokenizer, example, 128)
    long = encode_example(tokenizer, example, 1024)
    assert len(short.input_ids) == 128 < len(long.input_ids)
    assert short.labels == long.labels[:128]
    assert 0 < short.supervised_tokens < long.supervised_tokens
    with pytest.raises(InvalidExample):
        encode_example(tokenizer, Example(instruction=" long" * 300, output="Far away"), 128)


def test_parallel_preparation_preserves_row_order_and_exact_tokens(tokenizer, payload):
    job = JobRequest.model_validate(payload)
    sequential = PrepareExamples(tokenizer, workers=1)
    parallel = PrepareExamples(tokenizer, workers=4)
    try:
        expected = sequential(job)
        actual = parallel(job)
        assert actual == expected
        assert len(actual) == len(job.examples)
        assert [row.supervised_tokens for row in actual] == [row.supervised_tokens for row in expected]
    finally:
        parallel.close()


def test_parallel_preparation_rejects_zero_targets_before_acceptance(tokenizer, payload):
    body = deepcopy(payload)
    body["train"]["max_len"] = 128
    body["examples"] = [{"instruction": " long" * 300, "output": "Far away"}]
    job = JobRequest.model_validate(body)
    for workers in (1, 4):
        prepare = PrepareExamples(tokenizer, workers=workers)
        try:
            with pytest.raises(InvalidExample):
                prepare(job)
        finally:
            prepare.close()
