"""An explicit "None" for seg3d_lmin / seg3d_lmax in the field settings is the whole arm; the range of the site YAML
applies only when the field settings have no such key. Synthetic data only."""
import json
import shutil
from pathlib import Path

import pytest

from PyAPS import aps_ifu_prepare as prep
from slurm_script_harness import generate

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "py" / "PyAPS" / "aps_runner.py"


@pytest.mark.parametrize("res", ["LR", "HR"])
@pytest.mark.parametrize("field_value, searched", [("None", "None"), (4000.0, "4000.0"), ("absent", "3700")])
def test_none_of_the_field_settings_is_the_whole_arm(tmp_path, monkeypatch, res, field_value, searched):
    folder = tmp_path / "home" / "configs" / "ExGal_configs"
    folder.mkdir(parents=True)
    name = f"LIFU{res}11.json"
    shutil.copy(ROOT / "configs" / "ExGal_configs" / name, folder / name)
    settings = json.loads((folder / name).read_text())
    assert settings["seg3d_lmin"] == "None" and settings["seg3d_lmax"] == "None"       # as shipped
    if field_value == "absent":
        del settings["seg3d_lmin"]
    else:
        settings["seg3d_lmin"] = field_value
    (folder / name).write_text(json.dumps(settings))
    generate(RUNNER, "LIFU", res, 1, "m", tmp_path, monkeypatch, conf_extra={"seg3d_lmin": "3700", "seg3d_lmax": "9390"})
    script = next(tmp_path.rglob("*_IFU_Prepare.sh")).read_text()
    words = script.split()
    assert words[words.index("--seg3d_lmin") + 1] == searched
    assert words[words.index("--seg3d_lmax") + 1] == "None"
    assert prep._float_or_none(words[words.index("--seg3d_lmax") + 1]) is None
