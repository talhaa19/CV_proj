from __future__ import annotations

from pathlib import Path

import pytest

from oncoscope.inference.whole_body_adapter import WholeBodyAdapter, WholeBodyUnavailableError


def test_adapter_reports_unavailable_with_no_checkpoint():
    adapter = WholeBodyAdapter()
    assert adapter.is_available() is False
    with pytest.raises(WholeBodyUnavailableError):
        adapter.run_inference(Path("fake_pet.nii.gz"), Path("fake_ct.nii.gz"))


def test_adapter_available_only_if_checkpoint_file_exists(tmp_path):
    missing = tmp_path / "does_not_exist.pt"
    adapter = WholeBodyAdapter(checkpoint_path=missing)
    assert adapter.is_available() is False
