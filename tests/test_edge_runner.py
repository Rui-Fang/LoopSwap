from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from loopswap.vllm.edge.runner import Batch


def test_kv_limit_before_prefill():
    runner = SimpleNamespace(inputs=Mock(), kv_seq_len=128)
    batch = Batch(runner, 2, prompt_len=64)
    store = Mock()
    for steps in (65, -1):
        with pytest.raises(ValueError):
            batch.run([], steps, store)
    store.reset.assert_not_called()
    store.reset.side_effect = StopIteration
    with pytest.raises(StopIteration):
        batch.run([], 64, store)
    store.reset.assert_called_once()
