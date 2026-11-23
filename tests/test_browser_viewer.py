"""Portable browser model packaging without importing native MuJoCo."""
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile


def test_bundle_is_self_contained_and_contains_the_benchmark_tool():
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("browser_viewer", root / "scripts/view_browser.py")
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    with zipfile.ZipFile(io.BytesIO(viewer.model_bundle())) as archive:
        assert archive.testzip() is None
        xml = ET.fromstring(archive.read("scene.xml"))
        assert xml.find(".//site[@name='tcp']") is not None
        assert len(xml.findall("./actuator/motor")) == 6
        assert xml.find(".//body[@name='hande_hande_left_finger']") is not None
        assert "robotiq_hande/LICENSE" in archive.namelist()
        meshdir = xml.find("compiler").get("meshdir")
        for mesh in xml.findall("./asset/mesh"):
            assert f"{meshdir}/{mesh.get('file')}" in archive.namelist()


def test_xml_export_does_not_import_the_blocked_native_module():
    root = Path(__file__).parents[1]
    result = subprocess.run([sys.executable, "-B", "-c",
                             "import sys; from ur7e_bench.model import NOMINAL, _build_xml; "
                             "assert '<mujoco' in _build_xml(NOMINAL); assert 'mujoco' not in sys.modules"],
                            cwd=root, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
