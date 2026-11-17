"""Convert_hf_download converts one language of the Hugging Face layout to the replay layout (sort order, seeds, JSON).

Standalone: needs only pyarrow. The script is release/hf/convert_hf_download.py in the study repository and
scripts/convert_hf_download.py in the public repository.
"""
import importlib.util
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANG = "xxx_Latn"


def load_converter():
    for rel in ("scripts/convert_hf_download.py", "release/hf/convert_hf_download.py"):
        p = os.path.join(ROOT, rel)
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("convert_hf_download", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise AssertionError("convert_hf_download.py not found")


def put(root, part, split, table):
    d = os.path.join(root, part, split)
    os.makedirs(d, exist_ok=True)
    pq.write_table(table, os.path.join(d, LANG + ".parquet"))


def test_convert(tmp_path):
    hf = str(tmp_path / "hf")
    lab = [LANG] * 3
    put(hf, "pages", "test", pa.table({"label": lab, "rid": [3, 1, 2], "url": ["c", "a", "b"]}))
    put(hf, "links", "test", pa.table({"label": lab, "rid": [2, 1, 1], "pos": [0, 1, 0], "href": ["z", "y", "x"]}))
    put(hf, "robots", "test", pa.table({"label": [LANG], "host": ["https://a.org"], "body": ["User-agent: *"]}))
    put(hf, "seeds", "test", pa.table({"label": [LANG, LANG], "pos": [1, 0], "url": ["https://b.org/", "https://a.org/"]}))
    put(hf, "label_info", "test", pa.table({"label": [LANG], "split": ["test"], "site_info": ['{"cap": 2000}'],
                                            "export_meta": ['{"schema": "e69-v1"}'], "build_meta": ["{}"]}))
    out = load_converter().convert(hf, "test", LANG, str(tmp_path / "out"))
    pages = pq.read_table(os.path.join(out, "pages.parquet"))
    assert "label" not in pages.column_names and pages.column("rid").to_pylist() == [1, 2, 3]
    links = pq.read_table(os.path.join(out, "links.parquet"))
    assert list(zip(links.column("rid").to_pylist(), links.column("pos").to_pylist())) == [(1, 0), (1, 1), (2, 0)]
    assert os.path.exists(os.path.join(out, "robots.parquet"))
    assert not os.path.exists(os.path.join(out, "onehop.parquet"))  # optional part, absent in the input
    assert open(os.path.join(out, "seeds.txt")).read() == "https://a.org/\nhttps://b.org/\n"
    assert json.load(open(os.path.join(out, "meta.json")))["schema"] == "e69-v1"
    assert json.load(open(os.path.join(out, "site_info.json")))["cap"] == 2000
