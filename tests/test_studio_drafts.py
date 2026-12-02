import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import UUID, uuid4

import pytest

from neural_forge.diagnostics import NFError
from neural_forge.graph.parser import MAX_GRAPH_BYTES
from neural_forge.studio.drafts import DraftStore, MAX_DRAFT_BYTES


def graph(name="Draft model"):
    return {
        "schema_version": "1.0",
        "name": name,
        "nodes": [
            {"id": "x", "type": "Input", "attrs": {"shape": [None, 4]}},
            {"id": "dense", "type": "Linear", "attrs": {}},
            {"id": "y", "type": "Output", "attrs": {}},
        ],
        "edges": [],
    }


def test_invalid_semantic_draft_and_layout_survive_reload(tmp_path):
    root = tmp_path / "workspace" / "projects"
    store = DraftStore(root)
    candidate = graph()
    view = {
        "positions": {"x": {"x": 4, "y": 5.25}, "dense": {"x": 40, "y": -20}},
        "groups": [{"id": "group-a", "label": "Layers", "member_ids": ["dense"], "collapsed": True}],
        "viewport": {"x": 0, "y": 0, "zoom": 1.5},
        "collapsed_ids": ["group-a"],
    }
    created = store.create(candidate, view, name="Layout draft", training_defaults={"task": "binary"})
    project_id = created["project_id"]

    assert str(UUID(project_id)) == project_id
    assert created["studio_version"] == 1
    assert created["base_revision"] is None
    assert created["draft_revision"] == 1
    assert created["graph_candidate"] == graph("Layout draft")
    assert created["view"] == view
    assert candidate["name"] == "Draft model"

    retrieved = DraftStore(root).get(project_id)
    assert retrieved == created
    retrieved["view"]["positions"]["x"]["x"] = 99
    assert store.get(project_id) == created
    assert store.list() == [{
        "project_id": project_id,
        "name": "Layout draft",
        "draft_revision": 1,
        "saved_at": created["saved_at"],
    }]


def test_save_revision_and_duplicate_preserve_isolation_and_published_bytes(tmp_path):
    store = DraftStore(tmp_path)
    created = store.create(graph(), {"positions": {"x": {"x": 4, "y": 0}}}, training_defaults={"lr": 0.01})
    project_id = created["project_id"]
    published = tmp_path / project_id / "project.json"
    published.write_bytes(b'{"project_version":1,"untouched":true}\n')

    updated = store.replace(project_id, graph("Saved"), created["view"], expected_revision=1)
    assert updated["draft_revision"] == 2
    assert updated["training_defaults"] == {"lr": 0.01}
    with pytest.raises(NFError) as caught:
        store.replace(project_id, graph("Stale"), {}, expected_revision=1)
    assert caught.value.code == "E600_DRAFT_CONFLICT"
    assert caught.value.expected == 2
    assert store.get(project_id) == updated

    (published.parent / "runs").mkdir()
    fork = store.duplicate(project_id, name="Fork")
    assert fork["project_id"] != project_id
    assert fork["graph_candidate"] == graph("Fork")
    assert fork["view"] == updated["view"]
    assert fork["training_defaults"] == updated["training_defaults"]
    assert fork["draft_revision"] == 1
    assert not (tmp_path / fork["project_id"] / "runs").exists()
    assert not (tmp_path / fork["project_id"] / "project.json").exists()
    assert published.read_bytes() == b'{"project_version":1,"untouched":true}\n'


def test_competing_writes_have_one_saved_revision(tmp_path):
    store = DraftStore(tmp_path)
    project_id = store.create(graph())["project_id"]
    barrier = Barrier(2)

    def edit(name):
        barrier.wait(timeout=10)
        try:
            return store.replace(project_id, graph(name), {}, expected_revision=1)
        except NFError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(edit, ("First tab", "Second tab")))
    saved, = [result for result in results if isinstance(result, dict)]
    conflict, = [result for result in results if isinstance(result, NFError)]
    assert saved["draft_revision"] == 2
    assert conflict.code == "E600_DRAFT_CONFLICT"
    assert store.get(project_id) == saved


def test_replace_failure_keeps_old_record_and_cleans_temporary_file(tmp_path, monkeypatch):
    store = DraftStore(tmp_path)
    created = store.create(graph())
    project_id = created["project_id"]
    project = tmp_path / project_id
    original_bytes = (project / "studio.draft.json").read_bytes()

    def failed_replace(_source, _target):
        raise OSError("simulated write failure")

    monkeypatch.setattr(os, "replace", failed_replace)
    with pytest.raises(NFError) as caught:
        store.replace(project_id, graph("Failed"), {}, expected_revision=1)
    assert caught.value.code == "E600_DRAFT_WRITE"
    assert (project / "studio.draft.json").read_bytes() == original_bytes
    assert len(list(project.iterdir())) == 1
    assert store.get(project_id) == created

    with pytest.raises(NFError) as caught:
        store.create(graph("Could not be created"))
    assert caught.value.code == "E600_DRAFT_WRITE"
    assert list(tmp_path.iterdir()) == [project]


def test_workspace_listing_skips_folders_without_drafts(tmp_path):
    store = DraftStore(tmp_path)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    published_only = tmp_path / str(uuid4())
    published_only.mkdir()
    (published_only / "project.json").write_bytes(b"{}")
    assert store.create({**graph(), "nodes": []})["graph_candidate"]["nodes"] == []
    assert len(store.list()) == 1
    with pytest.raises(NFError) as caught:
        store.get(published_only.name)
    assert caught.value.code == "E600_DRAFT_NOT_FOUND"


@pytest.mark.parametrize("candidate", [
    {**graph(), "schema_version": "2.0"},
    {**graph(), "extra": True},
    {**graph(), "nodes": [*graph()["nodes"], graph()["nodes"][0]]},
    {**graph(), "nodes": [{"id": "unsafe_id", "type": "arbitrary.Code", "attrs": {}}]},
    {**graph(), "nodes": [{"id": "dense", "type": "Linear", "attrs": {"out_features": "-"}}]},
    {**graph(), "nodes": [{"id": "dense", "type": "Linear", "attrs": {"out_features": 1.0}}]},
    {**graph(), "nodes": [{"id": "cat", "type": "Concat", "attrs": {"axis": 0}}]},
    {**graph(), "nodes": [
        {"id": f"n{index}", "type": "ReLU", "attrs": {}} for index in range(257)
    ]},
])
def test_draft_candidate_checks_structural_limits(tmp_path, candidate):
    with pytest.raises(NFError) as caught:
        DraftStore(tmp_path).create(candidate)
    assert caught.value.code == "E100_DRAFT_INVALID"
    assert caught.value.json_path.startswith("/graph_candidate")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("view", [
    {"positions": {"x": {"x": 2}}},
    {"positions": {"x": {"x": -2, "y": float("nan")}}},
    {"positions": {"x": {"x": True, "y": 0}}},
    {"viewport": {"x": 0, "y": 0, "zoom": 0}},
    {"collapsed_ids": ["a", "a"]},
    {"arbitrary": []},
])
def test_draft_view_checks_typed_layout_fields(tmp_path, view):
    with pytest.raises(NFError) as caught:
        DraftStore(tmp_path).create(graph(), view)
    assert caught.value.code == "E100_DRAFT_INVALID"


def test_byte_and_nesting_limits_protect_draft_payload(tmp_path):
    store = DraftStore(tmp_path)
    with pytest.raises(NFError) as caught:
        store.create({**graph(), "oversized": "x" * MAX_GRAPH_BYTES})
    assert caught.value.code == "E100_DRAFT_TOO_LARGE"
    assert caught.value.json_path == "/graph_candidate"
    with pytest.raises(NFError) as caught:
        store.create(graph(), training_defaults={"oversized": "x" * MAX_DRAFT_BYTES})
    assert caught.value.code == "E100_DRAFT_TOO_LARGE"

    nested = []
    for _ in range(40):
        nested = [nested]
    for config in ({"nested": nested}, {0: "integer key"}, {"tuple": (1, 2)}):
        with pytest.raises(NFError) as caught:
            store.create(graph(), training_defaults=config)
        assert caught.value.code == "E100_DRAFT_INVALID"


@pytest.mark.parametrize("payload", [
    pytest.param(b'{"studio_version":1,"studio_version":2}', id="duplicate-keys"),
    pytest.param(b'{"studio_version":2}', id="unknown-version"),
    pytest.param(b"\xff\xfa", id="invalid-encoding"),
    pytest.param(b" " * (MAX_DRAFT_BYTES + 1), id="oversized"),
])
def test_invalid_disk_data_returns_redacted_read_error(tmp_path, payload):
    store = DraftStore(tmp_path)
    project_id = store.create(graph())["project_id"]
    (tmp_path / project_id / "studio.draft.json").write_bytes(payload)
    with pytest.raises(NFError) as caught:
        store.get(project_id)
    assert caught.value.code == "E600_DRAFT_READ"
    assert str(tmp_path) not in json.dumps(caught.value.to_dict())


@pytest.mark.parametrize("project_id", ["../outside", "C:\\x", "/tmp/a", str(uuid4()).upper(), "x" * 36])
def test_reads_accept_only_canonical_uuid_project_ids(tmp_path, project_id):
    with pytest.raises(NFError) as caught:
        DraftStore(tmp_path).get(project_id)
    assert caught.value.code == "E600_DRAFT_PATH"


def _directory_link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
            check=True, capture_output=True, timeout=15,
        )


def test_symlinked_workspace_and_project_directory_are_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    symlinked_root = tmp_path / "linked"
    _directory_link(symlinked_root, outside)
    with pytest.raises(NFError) as caught:
        DraftStore(symlinked_root / "projects")
    assert caught.value.code == "E600_DRAFT_PATH"

    store = DraftStore(tmp_path / "real")
    project_id = str(uuid4())
    _directory_link(tmp_path / "real" / project_id, outside)
    with pytest.raises(NFError) as caught:
        store.get(project_id)
    assert caught.value.code == "E600_DRAFT_PATH"
    assert list(outside.iterdir()) == []


def test_linked_sidecar_path_is_rejected(tmp_path):
    store = DraftStore(tmp_path / "real")
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"{}")
    project_id = str(uuid4())
    project = tmp_path / "real" / project_id
    project.mkdir()
    sidecar = project / "studio.draft.json"
    try:
        sidecar.symlink_to(outside)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        outside_directory = tmp_path / "outside-directory"
        outside_directory.mkdir()
        _directory_link(sidecar, outside_directory)
    with pytest.raises(NFError) as caught:
        store.get(project_id)
    assert caught.value.code == "E600_DRAFT_PATH"
