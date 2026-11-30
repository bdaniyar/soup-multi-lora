from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING

from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import IGNORE_INDEX, build_assistant_only_labels

from .schema import Example, JobRequest

if TYPE_CHECKING:
    from torch import device as TorchDevice


class InvalidExample(ValueError):
    """A submitted row cannot be supervised after formatting and truncation."""


@dataclass(frozen=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def supervised_tokens(self) -> int:
        return sum(label != IGNORE_INDEX for label in self.labels[1:])


def encode_example(tokenizer, example: Example, max_len: int) -> EncodedExample:
    try:
        formatted = format_to_messages(example.model_dump(), "alpaca")
        if formatted is None:
            raise InvalidExample("invalid Alpaca row")
        result = build_assistant_only_labels(
            formatted["messages"], tokenizer, max_length=max_len
        )
    except ValueError as exc:
        raise InvalidExample("invalid or unsupervised Alpaca row") from exc

    row = EncodedExample(tuple(result["input_ids"]), tuple(result["labels"]))
    if not row.supervised_tokens:
        raise InvalidExample("no supervised answer tokens after truncation")
    return row


class PrepareExamples:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.lock = Lock()

    def __call__(self, job: JobRequest) -> tuple[EncodedExample, ...]:
        # Fast tokenizers can temporarily change native truncation settings.
        with self.lock:
            return tuple(
                encode_example(self.tokenizer, row, job.train.max_len)
                for row in job.examples
            )


def collate(rows: tuple[EncodedExample, ...], pad_id: int, device: "TorchDevice"):
    import torch

    shape = (len(rows), max(len(row.input_ids) for row in rows))
    ids = torch.full(shape, pad_id, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.long)
    labels = torch.full(shape, IGNORE_INDEX, dtype=torch.long)
    for i, row in enumerate(rows):
        length = len(row.input_ids)
        ids[i, :length] = torch.tensor(row.input_ids)
        mask[i, :length] = 1
        labels[i, :length] = torch.tensor(row.labels)
    return ids.to(device), mask.to(device), labels.to(device)
