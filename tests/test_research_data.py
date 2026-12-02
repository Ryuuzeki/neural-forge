from io import BytesIO
from pathlib import Path
from statistics import mean, pstdev

import pytest

from neural_forge import load_graph, validate
from neural_forge.datasets import CSVSpec, DatasetStore, PreparationStore
from neural_forge.datasets.training import PreparedData, load_training_data, training_config
from neural_forge.diagnostics import NFError

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def store_csv(store, rows, *, task="regression", group=None, time=None, name="Research fixture"):
    return store.import_csv(BytesIO(rows), name=name, spec=CSVSpec(("x",), "y", task, group, time))


def test_catalog_is_content_addressed_and_durable(tmp_path):
    csv = b"x,y\n1,3\n2,5\n3,7\n"
    version = store_csv(DatasetStore(tmp_path), csv)
    reopened = DatasetStore(tmp_path)
    assert store_csv(reopened, csv, name="Display rename").version_id == version.version_id
    assert store_csv(reopened, csv.replace(b"3,7", b"3,8")).version_id != version.version_id
    assert len(reopened.list_versions()) == 2
    assert [sample.features for sample in reopened.iter_samples(version.version_id)] == [(1.,), (2.,), (3.,)]
    assert len(version.source_digest) == 64 and version.to_dict()["manifest_digest"] == version.version_id


@pytest.mark.parametrize(("csv", "code"), [
    (b"x,x\n1,2\n", "E100_DATA_HEADER"),
    (b"x,y\n1,NaN\n", "E100_DATA_ROW"),
    (b"x,y\n1,2\n1,2\n", "E100_DATA_DUPLICATE"),
    (b"x,y\n1,2,3\n", "E100_DATA_ROW"),
    (b"x,y\n\xff,1\n", "E100_DATA_ROW"),
    (b"x,y\n", "E100_DATA_EMPTY"),
])
def test_invalid_import_never_publishes_a_version(tmp_path, csv, code):
    store = DatasetStore(tmp_path)
    with pytest.raises(NFError) as error:
        store_csv(store, csv)
    assert error.value.code == code
    assert not store.list_versions()


def test_managed_snapshot_is_verified_before_rows_are_yielded(tmp_path):
    store = DatasetStore(tmp_path)
    version = store_csv(store, b"x,y\n1,3\n2,5\n3,7\n")
    with store.connect() as db:
        db.execute("UPDATE sources SET content = ? WHERE digest = ?",
                   (b"x,y\n1,3\n2,5\n3,9\n", version.source_digest))
    db.close()
    with pytest.raises(NFError) as error:
        next(store.iter_samples(version.version_id))
    assert error.value.code == "E600_DATA_INTEGRITY"


def test_import_size_limit_is_checked_before_commit(tmp_path, monkeypatch):
    store = DatasetStore(tmp_path)
    monkeypatch.setattr("neural_forge.datasets.catalog.MAX_CSV_BYTES", 24)
    with pytest.raises(NFError) as error:
        store_csv(store, b"x,y\n" + b"1,2\n" * 8)
    assert error.value.code == "E100_DATA_LIMIT"
    assert not store.list_versions()


def test_group_and_temporal_membership_and_duplicate_leakage(tmp_path):
    store = DatasetStore(tmp_path)
    data = ("x,y,g,t\n" + "".join(f"{i},{2*i},{i//3},{i//2}\n" for i in range(24))).encode()
    version = store_csv(store, data, group="g", time="t")
    preparations = PreparationStore(store)
    by_id = {row.sample_id: row for row in store.iter_samples(version.version_id)}
    grouped = preparations.create_split(version.version_id, method="group", seed=17)
    group_ids = [{by_id[item].group for item in part} for part in (grouped.train_ids, grouped.val_ids, grouped.test_ids)]
    assert all(not left & right for left, right in ((group_ids[0], group_ids[1]),
                                                   (group_ids[0], group_ids[2]), (group_ids[1], group_ids[2])))
    temporal = preparations.create_split(version.version_id, method="temporal")
    times = [[by_id[item].time for item in part] for part in (temporal.train_ids, temporal.val_ids, temporal.test_ids)]
    assert max(times[0]) < min(times[1]) and max(times[1]) < min(times[2])
    duplicate = store_csv(store, b"x,y,g,t\n1,1,a,1\n1,1,b,2\n1,1,c,3\n", group="g")
    with pytest.raises(NFError) as error:
        preparations.create_split(duplicate.version_id, method="group")
    assert error.value.code == "E300_SPLIT_LEAKAGE"


def test_stratified_partition_is_reproducible_and_rare_labels_fail(tmp_path):
    store = DatasetStore(tmp_path)
    rows = ("x,y\n" + "".join(f"{i},{'zebra' if i % 2 else 'ant'}\n" for i in range(18))).encode()
    version = store_csv(store, rows, task="binary")
    assert version.classes == ("ant", "zebra")
    preparations = PreparationStore(store)
    first = preparations.create_split(version.version_id, method="stratified", seed=2)
    second = preparations.create_split(version.version_id, method="stratified", seed=2)
    assert first.split_id == second.split_id
    records = {item.sample_id: item for item in store.iter_samples(version.version_id)}
    subsets = (first.train_ids, first.val_ids, first.test_ids)
    assert set().union(*map(set, subsets)) == set(records)
    assert sum(map(len, subsets)) == len(records)
    assert all({records[item].target for item in subset} == {"ant", "zebra"} for subset in subsets)
    rare = store_csv(store, b"x,y\n1,ant\n2,ant\n3,ant\n4,zebra\n", task="binary")
    with pytest.raises(NFError) as error:
        preparations.create_split(rare.version_id, method="stratified")
    assert error.value.code == "E300_SPLIT_RARE_CLASS"


def test_preprocessor_fits_only_train_and_worker_holds_out_test(tmp_path):
    data = b"x,y,t\n1,1,1\n,2,2\n3,3,3\n4,4,4\n5,5,5\n6,6,6\n9000,7,7\n9500,8,8\n9900,9,9\n12000,10,10\n"
    store = DatasetStore(tmp_path)
    version = store_csv(store, data, time="t")
    preparation = PreparationStore(store)
    split = preparation.create_split(version.version_id, method="temporal", fractions=(.6, .2, .2))
    with pytest.raises(NFError) as error:
        preparation.create_transform(version.version_id, split.split_id)
    assert error.value.code == "E300_TRANSFORM_MISSING"
    transform = preparation.create_transform(version.version_id, split.split_id, imputation="median")
    imputed = [1, 4, 3, 4, 5, 6]
    assert transform.fill == (4.,)
    assert transform.center == pytest.approx((mean(imputed),))
    assert transform.scale == pytest.approx((pstdev(imputed),))
    assert transform.transform((9000.,))[0] > 100
    assert PreparationStore(DatasetStore(tmp_path)).get_transform(version.version_id, transform.transform_id) == transform
    reference = PreparedData(version.version_id, split.split_id, transform.transform_id)
    dataset = load_training_data(tmp_path, reference, dtype="float64")
    assert len(dataset.train) == 6 and len(dataset.validation) == 2 and dataset.test is None
    assert dataset.train.inputs.mean().item() == pytest.approx(0., abs=1e-12)
    assert dataset.validation.inputs.min().item() > 100
    graph = validate(load_graph(EXAMPLES / "regression.nfir.json")).require_valid()
    assert training_config(tmp_path, graph, reference, None)["test_count"] == 2
    graph = validate(load_graph(EXAMPLES / "mlp.nfir.json")).require_valid()
    with pytest.raises(NFError) as error:
        training_config(tmp_path, graph, reference, None)
    assert error.value.code == "E300_RUN_SHAPE"
