import pytest
import torch

from soup_lora.routing import GroupedResidual


def reference(source, *weights):
    count = len(weights) // 2
    first, second = torch.stack(weights[:count]), torch.stack(weights[count:])
    hidden = torch.bmm(source.to(first.dtype), first.transpose(1, 2))
    return torch.bmm(hidden, second.transpose(1, 2))


def test_grouped_derivative_matches_finite_difference_and_isolates_owners():
    generator = torch.Generator().manual_seed(71)
    source = torch.randn(2, 5, 3, dtype=torch.float64, generator=generator).transpose(1, 2).requires_grad_()
    weights = tuple(torch.randn(*shape, dtype=torch.float64, generator=generator).requires_grad_()
                    for shape in ((2, 5), (2, 5), (4, 2), (4, 2)))
    assert torch.autograd.gradcheck(GroupedResidual.apply, (source, *weights), fast_mode=True)
    gradients = torch.autograd.grad(GroupedResidual.apply(source, *weights)[0].sum(), (source, *weights))
    assert torch.count_nonzero(gradients[0][1]) == 0
    assert torch.count_nonzero(gradients[2]) == 0
    assert torch.count_nonzero(gradients[4]) == 0
    assert torch.count_nonzero(gradients[1]) > 0 and torch.count_nonzero(gradients[3]) > 0


@pytest.mark.parametrize('source_requires_grad', [False, True])
def test_grouped_fp32_master_gradients_equal_eager_with_fp16_input(source_requires_grad):
    generator = torch.Generator().manual_seed(83)
    source = torch.randn(2, 3, 5, dtype=torch.float16, generator=generator).requires_grad_(source_requires_grad)
    weights = tuple(torch.randn(*shape, dtype=torch.float32, generator=generator).requires_grad_()
                    for shape in ((2, 5), (2, 5), (4, 2), (4, 2)))
    target = torch.randn(2, 3, 4, dtype=torch.float32, generator=generator)
    inputs = (source, *weights) if source_requires_grad else weights
    actual = GroupedResidual.apply(source, *weights)
    expected = reference(source, *weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_gradients = torch.autograd.grad((actual * target).sum(), inputs)
    expected_gradients = torch.autograd.grad((expected * target).sum(), inputs)
    for got, want in zip(actual_gradients, expected_gradients, strict=True):
        assert got.dtype == want.dtype
        torch.testing.assert_close(got, want, atol=0, rtol=0)
