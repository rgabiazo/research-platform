from __future__ import annotations

import pytest

from research_platform.io import merge_tabular, read_tabular
from research_platform.io.dataframe.association_records import prepare_tabular_association_source_rows
from research_platform.io.dataframe.polars_ops import (
    PolarsRecordsAdapter, iter_polars_dataframe_records, polars_dataframe_to_records,
)
from research_platform.io.dataframe.records import (
    DataframeRecordsAdapter, dataframe_to_records, iter_dataframe_records,
)


@pytest.mark.parametrize("kind", ["datetime", "zoned", "duration", "time", "list", "array", "struct"])
def test_all_record_routes_refuse_temporal_narrowing(kind):
    pl = pytest.importorskip("polars")
    dtype = {"zoned": pl.Datetime("ns", "UTC"), "duration": pl.Duration("ns"),
             "time": pl.Time}.get(kind, pl.Datetime("ns"))
    ticks = [0, None, 2000, 1001, 1002] if kind == "time" else [0, None, 2000, -1001, -1002]
    values = pl.Series("t", ticks, dtype=pl.Int64).cast(dtype)
    frame = values.to_frame()
    if kind == "list":
        frame = frame.select(pl.col("t").implode())
    elif kind == "array":
        frame = frame.select(pl.col("t").implode().list.to_array(len(ticks)))
    elif kind == "struct":
        frame = frame.select(pl.struct("t"))
    for convert in (polars_dataframe_to_records, dataframe_to_records):
        result = convert(frame)
        assert not result.valid and result.records == ()
        assert result.qc_rows[0].code == "temporal_precision_loss"
    for backend in ("polars", "dataframe_like", "records"):
        prepared = prepare_tabular_association_source_rows({"series": frame}, default_backend=backend)
        assert not prepared.valid and not prepared.source_rows_by_id
        assert prepared.row_count_by_source_id["series"] == 0
    for iterate in (iter_dataframe_records, iter_polars_dataframe_records,
                    DataframeRecordsAdapter().iter_records, PolarsRecordsAdapter().iter_records):
        with pytest.raises(ValueError, match="nanosecond"):
            tuple(iterate(frame))


def test_aligned_nanoseconds_and_offsets_survive_checked_conversion():
    pl = pytest.importorskip("polars")
    frame = pl.Series("t", [-1000, 2000], dtype=pl.Int64).cast(pl.Datetime("ns", "UTC")).to_frame()
    for convert in (dataframe_to_records, polars_dataframe_to_records):
        result = convert(frame)
        assert result.valid
        assert [row["t"] for row in result.records] == [
            "1969-12-31T23:59:59.999999+00:00", "1970-01-01T00:00:00.000002+00:00",
        ]


def test_precise_binary_tick_projection_survives_join(tmp_path):
    pl = pytest.importorskip("polars")
    file = tmp_path / "time.parquet"
    pl.DataFrame({"id": ["01", "1"], "t": [1001, 1002]}).with_columns(
        pl.col("t").cast(pl.Datetime("ns", "UTC"))
    ).write_parquet(file)
    table = read_tabular(file, identifier_columns="id", lazy=True)
    ticks = table.select("id", pl.col("t").to_physical().alias("ticks"))
    paired = merge_tabular(ticks, ticks, on="ticks", validate="1:1").collect().sort("ticks")
    assert paired["ticks"].to_list() == [1001, 1002]
    assert paired["id_right"].to_list() == ["01", "1"]
    with pytest.raises(ValueError):
        read_tabular(file, identifier_columns="t")


@pytest.mark.parametrize("mapping", ["sources", "backend", "metadata", "fields"])
def test_source_preparation_refuses_normalization_collisions(mapping):
    ambiguous = {1: [], "1": []}
    result = prepare_tabular_association_source_rows(
        ambiguous if mapping == "sources" else {"1": []},
        backend_by_source_id=ambiguous if mapping == "backend" else None,
        metadata_by_source_id=ambiguous if mapping == "metadata" else {"1": ambiguous} if mapping == "fields" else None,
    )
    assert not result.valid and result.errors and not result.source_rows_by_id
    assert not result.conversion_results_by_id


def test_requested_date_inference_warns_before_reading(tmp_path):
    file = tmp_path / "time.csv"
    file.write_text("t\n2024-01-01T00:00:00.000001001\n2024-01-01T00:00:00.000001002\n")
    assert list(read_tabular(file)["t"])[0].endswith("1001")
    with pytest.warns(UserWarning, match="precision"):
        read_tabular(file, read_kwargs={"try_parse_dates": True})


@pytest.mark.parametrize("kind,rendered", [
    ("datetime", 'Datetime(time_unit="ns", time_zone="UTC")'),
    ("duration", 'Duration("ns")'),
    ("list", 'List(Duration("ns"))'),
])
def test_rendered_nanosecond_schema_refused_before_lossy_proxy_conversion(kind, rendered):
    pl = pytest.importorskip("polars")
    ticks = pl.Series("clock", [1001, 1002], dtype=pl.Int64)
    values = ticks.cast(pl.Datetime("ns", "UTC") if kind == "datetime" else pl.Duration("ns"))
    frame = values.to_frame()
    if kind == "list":
        frame = frame.select(pl.col("clock").implode())

    class RowProxy:
        schema = {"clock": rendered}
        conversions = 0

        def to_dicts(self):
            self.conversions += 1
            return frame.to_dicts()

    proxy = RowProxy()
    result = dataframe_to_records(proxy)
    assert not result.valid and not result.records
    assert result.qc_rows[0].code == "temporal_precision_loss"
    with pytest.raises(ValueError, match="nanosecond"):
        tuple(iter_dataframe_records(proxy))
    assert proxy.conversions == 0


@pytest.mark.parametrize("rendered,value", [
    ("Struct({'ns': Int64})", {"ns": 2}),
    ("Struct({'Time': Int64})", {"Time": 3}),
    ("List(Struct({'Timepoint': Int64}))", [{"Timepoint": 1}]),
])
def test_rendered_nested_schema_preserves_ordinary_field_names(rendered, value):
    class RowProxy:
        schema = {"sample": rendered}

        def to_dicts(self):
            return [{"sample": value}]

    result = dataframe_to_records(RowProxy())
    assert result.valid and result.records == ({"sample": value},)
