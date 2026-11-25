import importlib.util
from pathlib import Path


def queue_module():
    path = Path(__file__).resolve().parents[1]/'scripts/hd1_queue.py'
    spec = importlib.util.spec_from_file_location('hd1_queue', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_process_free_low_memory_low_utilization_counts_as_idle(monkeypatch):
    module = queue_module()
    def output(command, **kwargs):
        if '--query-compute-apps=gpu_uuid,pid' in command:
            return 'GPU-a, 100\n'
        return '0, GPU-a, 10, 0\n1, GPU-b, 257, 0\n2, GPU-c, 1, 6\n3, GPU-d, 256, 5\n'
    monkeypatch.setattr(module.subprocess, 'check_output', output)
    assert [g['idle'] for g in module.snapshot()] == [False, False, False, True]


def test_three_free_cards_start_one_pair_without_waiting_for_all_eight():
    assert queue_module().assign_pairs([0, 4, 7], ['full', 'truncated', 'mezo', 'hybrid']) == [('full', [0, 4])]


def test_active_session_keeps_its_pair_reserved_between_processes():
    assert queue_module().assign_pairs([0, 1, 4, 7], ['truncated'], reserved=[0, 4]) == [('truncated', [1, 7])]


def test_parallel_pairs_never_overlap():
    pairs = queue_module().assign_pairs([0, 1, 3, 4, 6, 7], ['full', 'truncated', 'mezo', 'hybrid'])
    assert pairs == [('full', [0, 1]), ('truncated', [3, 4]), ('mezo', [6, 7])]
