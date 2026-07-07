import os
import tempfile

import numpy as np
import torch

from model import Model
from test import test as evaluate
from train import prototype_margin_losses


class Args:
    exp_mode = 5
    num_prototypes = 3
    proto_alpha = 0.2
    proto_gamma = 0.3


def test_model_returns_prototype_auxiliary_scores():
    model = Model(16, Args())
    inputs = torch.randn(8, 16)

    scores, aux = model(inputs, return_aux=True)

    assert scores.shape == (8, 1)
    assert aux["base_score"].shape == (8, 1)
    assert aux["s_n"].shape == (8,)
    assert aux["s_a"].shape == (8,)
    assert aux["s_c"].shape == (8,)
    assert aux["hidden"].shape == (8, 512)


def test_training_scores_remain_probabilities_without_output_dropout():
    model = Model(16, Args())
    model.train()
    inputs = torch.randn(128, 16)

    scores = model(inputs)

    assert torch.all(scores >= 0)
    assert torch.all(scores <= 1)


def test_temporal_inputs_keep_one_score_per_snippet():
    for mode in (1, 2, 5):
        args = Args()
        args.exp_mode = mode
        model = Model(16, args)
        inputs = torch.randn(2, 7, 16)

        scores, aux = model(inputs, return_aux=True)

        assert scores.shape == (2, 7, 1)
        assert aux["base_score"].shape == (2, 7, 1)
        assert aux["s_n"].shape == (2, 7)
        assert aux["s_a"].shape == (2, 7)
        assert aux["s_c"].shape == (2, 7)


def test_can_disable_prototype_score_fusion():
    args = Args()
    args.exp_mode = 5
    model = Model(16, args)
    model.eval()
    inputs = torch.randn(12, 16)

    with torch.no_grad():
        fused_scores, aux = model(inputs, return_aux=True, use_proto_score=True)
        base_scores, base_aux = model(inputs, return_aux=True, use_proto_score=False)

    assert torch.allclose(base_scores, base_aux["base_score"])
    assert not torch.allclose(fused_scores, aux["base_score"])


def test_counterfactual_margin_losses_are_smaller_when_ordering_is_correct():
    good_aux = {
        "s_n": torch.tensor([0.8, 0.7, 0.2, 0.1]),
        "s_a": torch.tensor([0.1, 0.2, 0.9, 0.1]),
        "s_c": torch.tensor([0.7, 0.6, 0.1, 0.8]),
        "score_ref": torch.tensor([0.1, 0.2, 0.9, 0.1]),
    }
    bad_aux = {
        "s_n": torch.tensor([0.1, 0.2, 0.8, 0.7]),
        "s_a": torch.tensor([0.8, 0.7, 0.1, 0.8]),
        "s_c": torch.tensor([0.2, 0.1, 0.8, 0.1]),
        "score_ref": torch.tensor([0.1, 0.2, 0.9, 0.1]),
    }

    good_proto, good_cf = prototype_margin_losses(
        good_aux,
        batch_size=1,
        num_segments=2,
        topk=1,
        bottomk=1,
        margin=0.2,
    )
    bad_proto, bad_cf = prototype_margin_losses(
        bad_aux,
        batch_size=1,
        num_segments=2,
        topk=1,
        bottomk=1,
        margin=0.2,
    )

    assert good_proto.item() < bad_proto.item()
    assert good_cf.item() < bad_cf.item()


class _DummyViz:
    def plot_lines(self, *args, **kwargs):
        pass

    def lines(self, *args, **kwargs):
        pass


class _DummyEvalModel:
    def __init__(self, outputs=None):
        self.seen_use_proto_score = None
        self.outputs = outputs or [torch.zeros(1, 2, 1)]

    def eval(self):
        pass

    def __call__(self, inputs=None, use_proto_score=None):
        self.seen_use_proto_score = use_proto_score
        return self.outputs.pop(0)


class _EvalArgs:
    pass


def test_evaluation_passes_explicit_prototype_score_flag_to_model():
    args = _EvalArgs()
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as handle:
        args.gt = handle.name

    try:
        np.save(args.gt, np.array([0, 1] * 16))
        model = _DummyEvalModel()
        dataloader = [torch.randn(1, 2, 4)]

        evaluate(
            dataloader,
            model,
            args,
            _DummyViz(),
            torch.device("cpu"),
            use_proto_score=False,
        )

        assert model.seen_use_proto_score is False
    finally:
        os.remove(args.gt)


def test_evaluation_flattens_model_scores_before_concatenation():
    args = _EvalArgs()
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as handle:
        args.gt = handle.name

    try:
        np.save(args.gt, np.array([0, 1] * 40))
        model = _DummyEvalModel(
            outputs=[
                torch.zeros(1, 2, 1),
                torch.ones(3, 1),
            ]
        )
        dataloader = [torch.randn(1, 2, 4), torch.randn(3, 4)]

        evaluate(
            dataloader,
            model,
            args,
            _DummyViz(),
            torch.device("cpu"),
            use_proto_score=False,
        )
    finally:
        os.remove(args.gt)


if __name__ == "__main__":
    test_model_returns_prototype_auxiliary_scores()
    test_training_scores_remain_probabilities_without_output_dropout()
    test_temporal_inputs_keep_one_score_per_snippet()
    test_can_disable_prototype_score_fusion()
    test_counterfactual_margin_losses_are_smaller_when_ordering_is_correct()
    test_evaluation_passes_explicit_prototype_score_flag_to_model()
    test_evaluation_flattens_model_scores_before_concatenation()
    print("cfp prototype tests passed")
