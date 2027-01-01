from collections import Counter
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
import boto3
from deltalake import write_deltalake
import os
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from datarepo.core.tables.clickhouse_table import (
    ClickHouseTable,
    ClickHouseTableConfig,
)
from datarepo.core.tables.deltalake_table import DeltalakeTable
from datarepo.core.tables.filters import Filter, FilterOperator, InputFilters
from datarepo.core.tables.parquet_table import ParquetTable
from datarepo.core.tables.util import (
    Partition,
    PartitioningScheme,
    filter_to_sql_expr,
)


TS1 = datetime(2024, 1, 1)
TS2 = datetime(2024, 1, 2)
D1 = date(2024, 1, 1)
D2 = date(2024, 1, 2)

FIELDS: list[tuple[str, pa.DataType]] = [
    ("id", pa.int64()),
    ("s", pa.string()),
    ("i", pa.int64()),
    ("f", pa.float64()),
    ("b", pa.bool_()),
    ("d", pa.date32()),
    ("ts", pa.timestamp("us")),
    ("tags", pa.list_(pa.string())),
]
SCHEMA = pa.schema(FIELDS)
ROWS: list[dict[str, object]] = [
    {
        "id": 1,
        "s": "apple",
        "i": 1,
        "f": 1.0,
        "b": True,
        "d": D1,
        "ts": TS1,
        "tags": ["apple"],
    },
    {
        "id": 2,
        "s": "None",
        "i": 2,
        "f": 2.0,
        "b": False,
        "d": D2,
        "ts": TS2,
        "tags": ["None"],
    },
    {
        "id": 3,
        "s": None,
        "i": None,
        "f": None,
        "b": None,
        "d": None,
        "ts": None,
        "tags": None,
    },
]
ALL_IDS = [1, 2, 3]
PRESENT: dict[str, object] = {
    "s": "apple",
    "i": 1,
    "f": 1.0,
    "b": True,
    "d": D1,
    "ts": TS1,
}
SCALAR_COLUMNS = ("s", "i", "f", "b", "d", "ts")
COMPARISONS: tuple[FilterOperator, ...] = ("=", "!=", "<", "<=", ">", ">=")
PL_SCHEMA: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "s": pl.String(),
    "i": pl.Int64(),
    "f": pl.Float64(),
    "b": pl.Boolean(),
    "d": pl.Date(),
    "ts": pl.Datetime("us"),
    "tags": pl.List(pl.String()),
}


@pytest.fixture(params=["delta", "parquet"])
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def local_session() -> boto3.Session:
    return boto3.Session(
        aws_access_key_id="synthetic-local-only",
        aws_secret_access_key="synthetic-local-only",
        region_name="us-east-1",
    )


def table_at(path: Path, backend: str) -> DeltalakeTable | ParquetTable:
    data = pa.Table.from_pylist(ROWS, schema=SCHEMA)
    location = path / "table"
    if backend == "delta":
        write_deltalake(str(location), data)
        return DeltalakeTable(name="fixture", uri=str(location), schema=SCHEMA)
    location.mkdir()
    pq.write_table(data, location / "df.parquet")
    return ParquetTable(
        name="fixture", uri=str(location), partitioning=[], schema=PL_SCHEMA
    )


def collect_ids(
    table: DeltalakeTable | ParquetTable,
    filters: InputFilters | None,
    local_session: boto3.Session,
    columns: list[str] | None = ["id"],
) -> list[int]:
    frame = table(
        filters=filters, columns=columns, boto3_session=local_session
    ).collect()
    if columns is not None:
        assert frame.columns == columns
    return sorted(frame["id"].to_list())


def assert_ids(
    table: DeltalakeTable | ParquetTable,
    filters: InputFilters | None,
    local_session: boto3.Session,
    expected: list[int],
    columns: list[str] | None = ["id"],
) -> None:
    actual = collect_ids(table, filters, local_session, columns=columns)
    assert actual == expected
    if columns is None or columns == ["id"]:
        return
    frame = table(
        filters=filters, columns=columns, boto3_session=local_session
    ).collect()
    assert frame.columns == columns
    assert Counter(frame["id"].to_list()) == Counter(expected)


@pytest.mark.parametrize("column", SCALAR_COLUMNS)
@pytest.mark.parametrize("operator", COMPARISONS)
def test_none_comparisons_match_no_rows(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    column: str,
    operator: FilterOperator,
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(table, [Filter(column, operator, None)], local_session, [])


@pytest.mark.parametrize("column", SCALAR_COLUMNS)
def test_none_in_list_keeps_only_present_value(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    column: str,
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(
        table,
        [Filter(column, "in", [PRESENT[column], None])],
        local_session,
        [1],
    )


@pytest.mark.parametrize("column", SCALAR_COLUMNS)
def test_none_not_in_list_matches_sql_unknown(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    column: str,
) -> None:
    # Open decision, flagged: Parquet previously ignored None in `not in`
    # lists (i not in [1, None] kept i != 1). SQL NOT IN with NULL is
    # unknown for every row, so this matrix expects no rows on every
    # backend, including Parquet.
    table = table_at(tmp_path, backend)
    assert_ids(
        table,
        [Filter(column, "not in", [PRESENT[column], None])],
        local_session,
        [],
    )


@pytest.mark.parametrize(
    ("filter", "expected"),
    [
        (Filter("tags", "includes", None), []),
        (Filter("tags", "includes any", [None]), []),
        (Filter("tags", "includes all", [None]), []),
        (Filter("tags", "includes any", ["apple", None]), [1]),
        (Filter("tags", "includes all", ["apple", None]), []),
        (Filter("tags", "includes", "None"), [2]),
        (Filter("tags", "includes any", ["None"]), [2]),
    ],
)
def test_none_list_membership_is_sql_null(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    filter: Filter,
    expected: list[int],
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(table, [filter], local_session, expected)


@pytest.mark.parametrize("column", SCALAR_COLUMNS + ("tags",))
def test_is_null_and_is_not_null_controls(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    column: str,
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(table, [Filter(column, "is null", None)], local_session, [3])
    assert_ids(table, [Filter(column, "is not null", None)], local_session, [1, 2])


@pytest.mark.parametrize(
    ("filter", "expected"),
    [
        (Filter("s", "=", "None"), [2]),
        (Filter("s", "!=", "None"), [1]),
        (Filter("s", "in", ["None"]), [2]),
        (Filter("s", "not in", ["None"]), [1]),
        (Filter("s", "contains", "None"), [2]),
    ],
)
def test_literal_none_string_is_not_null(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    filter: Filter,
    expected: list[int],
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(table, [filter], local_session, expected)


@pytest.mark.parametrize(
    ("filter", "expected"),
    [
        (Filter("s", "in", []), []),
        (Filter("s", "not in", []), ALL_IDS),
        (Filter("tags", "includes any", []), []),
        (Filter("tags", "includes all", []), ALL_IDS),
    ],
)
def test_empty_membership_controls(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    filter: Filter,
    expected: list[int],
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(table, [filter], local_session, expected)


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ([Filter("s", "=", None), Filter("id", "=", 1)], []),
        ([[Filter("s", "=", None)], [Filter("id", "=", 1)]], [1]),
        ([Filter("s", "is null", None), Filter("id", "=", 3)], [3]),
        ([[Filter("s", "is null", None)], [Filter("s", "=", "None")]], [2, 3]),
        ([Filter("i", "not in", [1, None]), Filter("id", "=", 2)], []),
        ([[Filter("s", "=", "apple")], [Filter("s", "=", None)]], [1]),
    ],
    ids=[
        "false-and",
        "false-or",
        "null-and",
        "null-or",
        "not-in-and",
        "present-or-none",
    ],
)
def test_none_filters_compose_with_and_or(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    filters: list[Filter] | list[list[Filter]],
    expected: list[int],
) -> None:
    table = table_at(tmp_path, backend)
    before = deepcopy(filters)
    assert_ids(table, filters, local_session, expected)
    assert_ids(table, filters, local_session, expected, columns=["s", "id"])
    assert filters == before


@pytest.mark.parametrize(
    "columns", [["id"], ["id", "s"], None], ids=["id", "id-s", "all"]
)
def test_none_filters_preserve_projection(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
    columns: list[str] | None,
) -> None:
    table = table_at(tmp_path, backend)
    assert_ids(
        table,
        [Filter("s", "=", None)],
        local_session,
        [],
        columns=columns,
    )
    assert_ids(
        table,
        [Filter("s", "is null", None)],
        local_session,
        [3],
        columns=columns,
    )
    assert_ids(
        table,
        [Filter("s", "=", "None")],
        local_session,
        [2],
        columns=columns,
    )


def test_none_filter_still_validates_column(
    tmp_path: Path,
    local_session: boto3.Session,
    backend: str,
) -> None:
    table = table_at(tmp_path, backend)
    error = ValueError if backend == "delta" else pl.exceptions.ColumnNotFoundError
    with pytest.raises(error, match="missing"):
        table(
            filters=[Filter("missing", "=", None)],
            columns=["id"],
            boto3_session=local_session,
        ).collect()


def _write_partitioned(path: Path, scheme: PartitioningScheme) -> ParquetTable:
    for value, row_id in (("apple", 1), (None, 2)):
        if scheme == PartitioningScheme.DIRECTORY:
            directory = path / str(value)
        else:
            directory = path / f"s={value}"
        directory.mkdir(parents=True)
        pl.DataFrame({"id": [row_id], "s": [str(value)]}).write_parquet(
            directory / "df.parquet"
        )
    return ParquetTable(
        name="partitioned",
        uri=str(path),
        partitioning=[Partition("s", pl.String)],
        partitioning_scheme=scheme,
        schema={"id": pl.Int64(), "s": pl.String()},
    )


@pytest.mark.parametrize(
    "scheme",
    [PartitioningScheme.DIRECTORY, PartitioningScheme.HIVE],
    ids=["directory", "hive"],
)
def test_partitioned_parquet_none_is_not_a_path_segment(
    tmp_path: Path,
    local_session: boto3.Session,
    scheme: PartitioningScheme,
) -> None:
    table = _write_partitioned(tmp_path, scheme)
    uri, remaining, residual, applied = table._build_uri_from_filters(
        [[Filter("s", "=", None)]]
    )
    suffix = uri.removeprefix(str(tmp_path)).rstrip("/")
    assert "None" not in Path(suffix).parts
    assert applied == []
    assert residual == [[Filter("s", "=", None)]]

    assert_ids(table, [Filter("s", "=", None)], local_session, [])
    assert_ids(table, [Filter("s", "=", "None")], local_session, [2])
    if scheme == PartitioningScheme.HIVE:
        # DIRECTORY leftover partitions enable hive_partitioning on
        # non-hive paths (pre-existing). Hive path s=None is the
        # string "None", so IS NULL matches no rows.
        assert_ids(table, [Filter("s", "is null", None)], local_session, [])
        assert_ids(table, [Filter("s", "is not null", None)], local_session, [1, 2])


@pytest.fixture
def clickhouse_table() -> ClickHouseTable:
    return ClickHouseTable(
        name="filter_rows",
        schema=SCHEMA,
        config=ClickHouseTableConfig(host="127.0.0.1", database="default"),
    )


def where_clause(query: str) -> str:
    return query.partition("WHERE")[2].strip()


@pytest.mark.parametrize(
    ("filter", "expected"),
    [
        (Filter("s", "=", None), "(`s` = NULL)"),
        (Filter("s", "!=", None), "(`s` != NULL)"),
        (Filter("s", "<", None), "(`s` < NULL)"),
        (Filter("i", "=", None), "(`i` = NULL)"),
        (Filter("s", "in", ["apple", None]), "(`s` IN ('apple', NULL))"),
        (Filter("s", "not in", ["apple", None]), "(`s` NOT IN ('apple', NULL))"),
        (Filter("i", "in", [1, None]), "(`i` IN (1, NULL))"),
        (Filter("i", "not in", [1, None]), "(`i` NOT IN (1, NULL))"),
        (Filter("tags", "includes", None), "(has(`tags`, NULL))"),
        (
            Filter("tags", "includes any", [None]),
            "(hasAny(`tags`, [NULL]))",
        ),
        (
            Filter("tags", "includes all", ["apple", None]),
            "(hasAll(`tags`, ['apple', NULL]))",
        ),
        (Filter("s", "=", "None"), "(`s` = 'None')"),
        (Filter("s", "is null", None), "(`s` IS NULL)"),
        (Filter("s", "is not null", None), "(`s` IS NOT NULL)"),
    ],
)
def test_clickhouse_sql_emits_null_not_none_string(
    clickhouse_table: ClickHouseTable, filter: Filter, expected: str
) -> None:
    assert where_clause(clickhouse_table._build_query([filter])) == expected


@pytest.mark.parametrize(
    ("filter", "expected"),
    [
        (Filter("s", "=", None), "(s = NULL)"),
        (Filter("s", "!=", None), "(s != NULL)"),
        (Filter("s", "in", ("apple", None)), "(s in ('apple', NULL))"),
        (Filter("s", "not in", ("apple", None)), "(s not in ('apple', NULL))"),
        (Filter("i", "=", None), "(i = NULL)"),
        (Filter("i", "in", (1, None)), "(i in (1, NULL))"),
        (Filter("i", "not in", (1, None)), "(i not in (1, NULL))"),
        (Filter("d", "=", None), "(d = NULL)"),
        (Filter("ts", "=", None), "(ts = NULL)"),
        (Filter("tags", "includes", None), "(array_contains(tags, NULL))"),
        (
            Filter("tags", "includes any", (None,)),
            "(array_contains(tags, NULL))",
        ),
        (Filter("s", "=", "None"), "(s = 'None')"),
        (Filter("s", "is null", None), "(s is null)"),
        (Filter("s", "is not null", None), "(s is not null)"),
    ],
)
def test_delta_sql_emits_null_not_none_string(filter: Filter, expected: str) -> None:
    assert filter_to_sql_expr(SCHEMA, filter) == expected


@pytest.fixture(scope="module")
def local_clickhouse_table():
    port = os.environ.get("DATAREPO_TEST_CLICKHOUSE_PORT")
    if port is None:
        pytest.skip(
            "set DATAREPO_TEST_CLICKHOUSE_PORT for local ClickHouse integration"
        )
    from uuid import uuid4

    name = f"datarepo_none_filters_{uuid4().hex}"
    config = ClickHouseTableConfig(
        host="127.0.0.1", port=int(port), database="default", table_name=name
    )
    client = config.get_client()
    created = False
    try:
        client.command(
            f"CREATE TABLE `{name}` ("
            "id Int64, s Nullable(String), i Nullable(Int64)"
            ") ENGINE = Memory"
        )
        created = True
        client.insert(
            name,
            [(1, "apple", 1), (2, "None", 2), (3, None, None)],
            column_names=["id", "s", "i"],
        )
        yield ClickHouseTable(
            name=name,
            schema=pa.schema(
                [("id", pa.int64()), ("s", pa.string()), ("i", pa.int64())]
            ),
            config=config,
        )
    finally:
        if created:
            client.command(f"DROP TABLE `{name}`")
        client.close()


@pytest.mark.parametrize(
    ("filters", "expected_ids"),
    [
        ([Filter("s", "=", None)], []),
        ([Filter("s", "=", "None")], [2]),
        ([Filter("s", "is null", None)], [3]),
        ([Filter("s", "in", ["apple", None])], [1]),
        ([Filter("s", "not in", ["apple", None])], []),
        ([Filter("i", "=", None)], []),
        ([Filter("i", "in", [1, None])], [1]),
        ([Filter("i", "not in", [1, None])], []),
    ],
)
def test_clickhouse_none_filter_rows(
    local_clickhouse_table: ClickHouseTable,
    filters: list[Filter],
    expected_ids: list[int],
) -> None:
    rows = local_clickhouse_table(filters=filters, columns=["id"]).collect()
    assert sorted(rows["id"].to_list()) == expected_ids
