from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from research_platform.io import merge_tabular, read_tabular
from research_platform.io.dataframe.association_records import prepare_tabular_association_source_rows
from research_platform.io.dataframe.polars_ops import (
    PolarsRecordsAdapter, iter_polars_dataframe_records, polars_dataframe_to_records,
)
from research_platform.io.dataframe.records import (
    DataframeRecordsAdapter, DataframeRecordsSourceError, dataframe_to_records, iter_dataframe_records,
    plan_dataframe_records_adapter,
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


@pytest.mark.parametrize("real_frame", [False, True])
def test_unreadable_advertised_schema_is_refused_before_conversion(real_frame):
    if real_frame:
        pl = pytest.importorskip("polars")
        frame = pl.Series("clock", [1001, 1002], dtype=pl.Int64).cast(pl.Datetime("ns")).to_frame()
        assert frame["clock"].to_physical().to_list() == [1001, 1002]
        convert_rows = frame.to_dicts
    else:
        def convert_rows():
            return []

    class RowProxy:
        schema_reads = 0
        conversions = 0

        @property
        def schema(self):
            self.schema_reads += 1
            raise AttributeError("synthetic-schema-error-marker")

        def to_dicts(self):
            self.conversions += 1
            return convert_rows()

    for convert in (dataframe_to_records, DataframeRecordsAdapter().to_records):
        source = RowProxy()
        result = convert(source)
        assert not result.valid and result.records == ()
        assert result.qc_rows[0].code == "temporal_precision_loss"
        assert "nanosecond" in result.errors[0]
        assert "synthetic-schema-error-marker" not in str(result.to_dict())
        assert source.schema_reads == 1 and source.conversions == 0

    for iterate in (iter_dataframe_records, DataframeRecordsAdapter().iter_records):
        source = RowProxy()
        with pytest.raises(DataframeRecordsSourceError, match="nanosecond") as error:
            iterate(source)
        assert error.value.code == "temporal_precision_loss"
        assert str(error.value) == result.errors[0]
        assert source.schema_reads == 1 and source.conversions == 0


def test_absent_optional_and_dynamically_resolved_schemas_are_supported():
    class Rows:
        schema_reads = 0

        def to_dicts(self):
            return [{"clock": 1001}, {"clock": 1002}]

    class OptionalSchema(Rows):
        @property
        def schema(self):
            self.schema_reads += 1
            return None

    class ResolvedSchema(Rows):
        @property
        def schema(self):
            self.schema_reads += 1
            raise AttributeError("schema supplied dynamically")

        def __getattr__(self, name):
            if name == "schema":
                return {"clock": "Int64"}
            raise AttributeError(name)

    for source, expected_reads in ((Rows(), 0), (OptionalSchema(), 1), (ResolvedSchema(), 1)):
        result = dataframe_to_records(source)
        assert result.valid and result.records == ({"clock": 1001}, {"clock": 1002})
        assert source.schema_reads == expected_reads


@pytest.mark.parametrize("failure", [MemoryError, KeyboardInterrupt, SystemExit])
def test_schema_lookup_does_not_swallow_resource_failure_or_interruption(failure):
    class Rows:
        @property
        def schema(self):
            raise failure

        def to_dicts(self):
            pytest.fail("Rows must not be converted after an interrupted schema lookup")

    with pytest.raises(failure):
        dataframe_to_records(Rows())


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


class _ClockSequence(Sequence):
    def __init__(self, ticks, dtype="Datetime('ns')"):
        self.ticks = ticks
        self.dtype = dtype
        self.accesses = []
        self.schema_reads = 0

    @property
    def schema(self):
        self.schema_reads += 1
        if self.dtype is None:
            raise AttributeError("synthetic-schema-error-marker")
        return {"clock": self.dtype}

    def __len__(self):
        self.accesses.append("length")
        return len(self.ticks)

    def __getitem__(self, index):
        self.accesses.append(index)
        tick = self.ticks[index]
        clock = tick if self.dtype == "Int64" else datetime(1970, 1, 1) + timedelta(microseconds=tick // 1000)
        return {"clock": clock}


class _ProjectingClockSequence(_ClockSequence):
    @property
    def rows(self):
        self.accesses.append("rows")
        return list(self)


@pytest.mark.parametrize("returned", [False, True])
@pytest.mark.parametrize("unreadable", [False, True])
def test_temporal_sequence_refused_before_projection_or_iteration(returned, unreadable):
    sequence_type = _ClockSequence if returned else _ProjectingClockSequence
    sequence = sequence_type((), None) if unreadable else sequence_type((1001, 1002))

    class RowProvider:
        def rows(self):
            return sequence

    source = RowProvider() if returned else sequence
    result = dataframe_to_records(source)
    assert not result.valid and not result.records
    assert result.qc_rows[0].code == "temporal_precision_loss"
    assert "nanosecond" in result.errors[0]
    assert "synthetic-schema-error-marker" not in str(result.to_dict())
    assert sequence.accesses == []
    assert sequence.schema_reads == 1
    with pytest.raises(DataframeRecordsSourceError, match="nanosecond") as error:
        tuple(iter_dataframe_records(source))
    assert error.value.code == "temporal_precision_loss"
    assert str(error.value) == result.errors[0]
    assert sequence.accesses == []
    assert sequence.schema_reads == 2


def test_exact_integer_and_empty_sequences_remain_supported():
    ticks = _ProjectingClockSequence((1001, 1002), "Int64")
    result = dataframe_to_records(ticks)
    assert result.valid and result.records == ({"clock": 1001}, {"clock": 1002})
    for empty in ([], _ProjectingClockSequence((), "Int64")):
        result = dataframe_to_records(empty)
        assert result.valid and not result.records


@pytest.mark.parametrize("dtype,ticks,valid", [
    (SimpleNamespace(time_unit="ns"), (1001, 1002), False),
    (None, (), False),
    ("Int64", (1001, 1002), True),
    ("Int64", (), True),
])
def test_returned_clock_iterator_checked_before_iteration(dtype, ticks, valid):
    sequence = _ClockSequence(ticks, dtype)

    class ClockIterator:
        index = 0

        @property
        def schema(self):
            return sequence.schema

        def __getitem__(self, key):
            sequence.accesses.append(("lookup", key))
            raise AssertionError("Unexpected column lookup on a returned iterator")

        def __iter__(self):
            sequence.accesses.append("iter")
            return self

        def __next__(self):
            sequence.accesses.append("next")
            try:
                row = sequence[self.index]
            except IndexError:
                raise StopIteration from None
            self.index += 1
            return row

    class RowProvider:
        def iter_rows(self, named=False):
            assert named
            return ClockIterator()

    source = RowProvider()
    result = dataframe_to_records(source)
    assert result.valid == valid and sequence.schema_reads == 1
    if valid:
        assert tuple(row["clock"] for row in result.records) == ticks
        assert tuple(row["clock"] for row in iter_dataframe_records(source)) == ticks
        assert [index for index in sequence.accesses if isinstance(index, int)] == list(range(len(ticks) + 1)) * 2
    else:
        assert not result.records and result.qc_rows[0].code == "temporal_precision_loss"
        assert "nanosecond" in result.errors[0]
        assert "synthetic-schema-error-marker" not in str(result.to_dict())
        assert sequence.accesses == []
        with pytest.raises(DataframeRecordsSourceError, match="nanosecond") as error:
            tuple(iter_dataframe_records(source))
        assert error.value.code == "temporal_precision_loss"
        assert str(error.value) == result.errors[0] and sequence.accesses == []
    assert sequence.schema_reads == 2


def test_protocol_planning_does_not_project_rows_on_generic_source():
    class RowProvider:
        schema = {"clock": "Datetime('ns')"}
        projections = 0

        @property
        def rows(self):
            self.projections += 1
            return list(_ClockSequence((1001, 1002)))

    source = RowProvider()
    assert plan_dataframe_records_adapter(source).row_source_kind == "rows_attribute"
    assert source.projections == 0
    result = dataframe_to_records(source)
    assert not result.valid and result.qc_rows[0].code == "temporal_precision_loss"
    assert source.projections == 0


def test_passive_protocol_planning_preserves_dynamic_conversion_and_method_labels():
    class ClassRows:
        @classmethod
        def rows(cls):
            return [{"clock": 1001}]

    class StaticRows:
        @staticmethod
        def to_dicts():
            return [{"clock": 1001}]

    class DynamicRows:
        def __getattr__(self, name):
            if name == "to_dicts":
                return lambda: [{"clock": 1001}]
            raise AttributeError(name)

    for source, planned, actual in ((ClassRows(), "rows_method", "rows_method"),
                                    (StaticRows(), "to_dicts", "to_dicts"),
                                    (DynamicRows(), "unsupported", "to_dicts")):
        assert plan_dataframe_records_adapter(source).row_source_kind == planned
        result = dataframe_to_records(source)
        assert result.valid and result.records == ({"clock": 1001},)
        assert result.row_source_kind == actual
