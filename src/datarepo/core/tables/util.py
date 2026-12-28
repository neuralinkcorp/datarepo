from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any, NamedTuple, Optional

import logging
import boto3
from botocore.exceptions import BotoCoreError
import polars as pl
import pyarrow as pa

from datarepo.core.tables.filters import Filter, NormalizedFilters
from datarepo.core import config as datarepo_config


logger = logging.getLogger(__name__)


@dataclass
class RoapiOptions:
    use_memory_table: bool = False
    disable: bool = False
    override_name: str | None = None
    reload_interval_seconds: int | None = None


@dataclass
class DeltaRoapiOptions(RoapiOptions):
    reload_interval_seconds: int | None = 60


class PartitioningScheme(Enum):
    """
    Defines the partitioning scheme for the table.

    DIRECTORY - e.g. s3://bucket/5956/2024-03-24
    HIVE - e.g. s3://bucket/implant_id=5956/date=2024-03-24
    """

    DIRECTORY = 1
    HIVE = 2


class Partition(NamedTuple):
    column: str
    col_type: pl.DataType


def exactly_one_equality_filter(
    partition: Partition, filters: list[Filter]
) -> Optional[Filter]:
    """Checks whether exactly one equality filter exists for the given partition"""
    match = None

    for f in filters:
        if f.column == partition.column:
            # Multiple matches found, or found comparison that is not equality operator
            if match is not None or f.operator != "=":
                return None
            # First match for full equality operator
            elif f.operator == "=":
                match = f

    return match


def get_storage_options(
    boto3_session: boto3.Session | None = None,
    endpoint_url: str | None = None,
) -> dict[str, str]:
    """Set up storage options for Delta Lake or other S3-compatible storage.

    Args:
        boto3_session (boto3.Session | None, optional): boto3 session to use for credentials. Defaults to None.
        endpoint_url (str | None, optional): endpoint URL for S3-compatible storage. Defaults to None.

    Returns:
        dict[str, str]: Storage options for Delta Lake or other S3-compatible storage.
    """
    storage_options: dict[str, str | None] = {}

    if endpoint_url is not None:
        storage_options["aws_endpoint_url"] = endpoint_url

    if boto3_session is None:
        boto3_session = boto3.Session()

    if boto3_session is not None:
        creds = boto3_session.get_credentials()
        if creds is None and datarepo_config.DEFAULT_AWS_PROFILE is not None:
            try:
                boto3_session = boto3.Session(
                    profile_name=datarepo_config.DEFAULT_AWS_PROFILE
                )
                creds = boto3_session.get_credentials()
            except BotoCoreError:
                # Skip session-load errors (missing profile, unreadable config, etc.)
                pass
        if creds is not None:
            frozen = creds.get_frozen_credentials()
            storage_options = {
                **storage_options,
                "aws_access_key_id": frozen.access_key,
                "aws_secret_access_key": frozen.secret_key,
                "aws_session_token": frozen.token or "",
                "aws_region": boto3_session.region_name,
            }
        else:
            logger.error(
                "Boto3 session provided but no credentials found. "
                "Storage options will not include AWS credentials."
            )
    else:
        logger.error("Failed to create boto3 session automatically.")

    # Storage options passed to delta-rs need to be not null
    return {k: v for k, v in storage_options.items() if v}


def get_pyarrow_filesystem_args(
    boto3_session: boto3.Session | None = None,
    endpoint_url: str | None = None,
) -> dict[str, str]:
    """Get the arguments for the PyArrow filesystem.

    Args:
        boto3_session (boto3.Session | None, optional): boto3 session to use for credentials. Defaults to None.
        endpoint_url (str | None, optional): endpoint URL for S3-compatible storage. Defaults to None.

    Returns:
        dict[str, str]: Arguments for the PyArrow filesystem.
    """
    pyarrow_filesystem_args: dict[str, str | None] = {}

    if endpoint_url is not None:
        pyarrow_filesystem_args["endpoint_override"] = endpoint_url

    if boto3_session is not None:
        creds = boto3_session.get_credentials()
        if creds is not None:
            frozen = creds.get_frozen_credentials()
            pyarrow_filesystem_args = {
                **pyarrow_filesystem_args,
                "access_key": frozen.access_key,
                "secret_key": frozen.secret_key,
                "session_token": frozen.token or "",
                "region": boto3_session.region_name,
            }
        else:
            logger.error(
                "Boto3 session provided but no credentials found. "
                "Storage options will not include AWS credentials."
            )

    return {k: v for k, v in pyarrow_filesystem_args.items() if v is not None}


def filters_to_sql_predicate(schema: pa.Schema, filters: NormalizedFilters) -> str:
    """Convert normalized filters to a SQL predicate string.

    Args:
        schema (pa.Schema): schema of the table, used to validate column names and types.
        filters (NormalizedFilters): filters to convert. Each inner list represents a disjunction (OR) of filters,
            and each filter in the inner list represents a conjunction (AND) of filters.

    Returns:
        str: SQL predicate string representing the filters.
    """
    if not filters:
        return "true"

    return " or ".join(
        filters_to_sql_conjunction(schema, filter_set) for filter_set in filters
    )


def filters_to_sql_conjunction(schema: pa.Schema, filters: list[Filter]) -> str:
    """Convert a list of filters to a SQL conjunction string.

    Args:
        schema (pa.Schema): schema of the table, used to validate column names and types.
        filters (list[Filter]): filters to convert. Each filter represents a condition on a column.

    Returns:
        str: _description_
    """
    if not filters:
        return "true"

    exprs = (filter_to_sql_expr(schema, f) for f in filters)
    conjunction_expr = " and ".join(exprs)
    return f"({conjunction_expr})"


def filter_to_sql_expr(schema: pa.Schema, f: Filter) -> str:
    """Convert a single filter to a SQL expression.

    Args:
        schema (pa.Schema): schema of the table, used to validate column names and types.
        f (Filter): filter to convert. Represents a condition on a column.

    Raises:
        ValueError: If the filter's column is not in the schema or if the operator is invalid.
        ValueError: If the filter's operator is not supported.

    Returns:
        str: SQL expression representing the filter.
    """
    column = f.column
    if column not in schema.names:
        raise ValueError(f"Invalid column name {column}")

    column_type = schema.field(column).type
    if f.operator in (
        "=",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "in",
        "not in",
    ):
        value_str = value_to_sql_expr(f.value, column_type)
        return f"({column} {f.operator} {value_str})"

    elif f.operator in ("is null", "is not null"):
        return f"({column} {f.operator})"

    elif f.operator == "contains":
        assert isinstance(f.value, str)
        # Match the value as a literal substring: escape the LIKE wildcards % and _
        # (and the escape character itself) before quoting it as a SQL string.
        like_value = (
            f.value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        )
        escaped_str = escape_str_for_sql(like_value)
        like_str = f"'%{escaped_str}%'"
        return f"({column} like {like_str} escape '\\')"

    elif f.operator in ("includes", "includes any", "includes all"):
        assert pa.types.is_list(column_type) or pa.types.is_large_list(column_type)

        values: list[Any]
        if f.operator == "includes":
            values = [f.value]
        else:
            assert isinstance(f.value, list | tuple)
            values = list(f.value)

        # NOTE: for includes any/all, we join multiple array_contains with or/and
        value_exprs = (
            value_to_sql_expr(value, column_type.value_type) for value in values
        )
        include_exprs = (
            f"array_contains({column}, {value_expr})" for value_expr in value_exprs
        )
        join_operator = " or " if f.operator == "includes any" else " and "
        conjunction_expr = join_operator.join(include_exprs)

        return f"({conjunction_expr})"

    else:
        raise ValueError(f"Invalid operator {f.operator}")


def value_to_sql_expr(value: Any, value_type: pa.DataType) -> str:
    """Convert a value to a SQL expression string.

    Args:
        value (Any): value to convert.
        value_type (pa.DataType): value type, used to determine how to format the value.

    Returns:
        str: SQL expression string representing the value.
    """
    if isinstance(value, list | tuple):
        elements_str = ", ".join(
            value_to_sql_expr(element, value_type) for element in value
        )
        value_str = f"({elements_str})"
    else:
        value_str = str(value)
        # Escape the string so the user doesn't need to filter like ("col", "=", "'value'")
        if (
            pa.types.is_string(value_type)
            or pa.types.is_large_string(value_type)
            or pa.types.is_string_view(value_type)
            # DataFusion casts a quoted timestamp to the column type,
            # applying any UTC offset in the value
            or pa.types.is_timestamp(value_type)
        ):
            escaped_str = escape_str_for_sql(value_str)
            value_str = f"'{escaped_str}'"
        elif pa.types.is_date(value_type):
            # A DATE literal, since array_contains does not cast a string to a date
            escaped_str = escape_str_for_sql(value_str)
            value_str = f"DATE '{escaped_str}'"
    return value_str


def escape_str_for_sql(value: str) -> str:
    """Escape a string for use in a SQL query."""
    return value.replace("'", "''")


def format_value_for_sql(value: Any) -> str:
    """Format a value for use in a SQL query.

    Args:
        value: The value to format.

    Returns:
        A string representation of the value suitable for SQL.
    """
    if value is None:
        return "NULL"
    elif isinstance(value, str):
        # Escape single quotes
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    elif isinstance(value, bool):
        return "1" if value else "0"
    elif isinstance(value, (int, float)):
        return str(value)
    elif isinstance(value, datetime):
        # ClickHouse array functions (has/hasAny/hasAll) require the literal's
        # type to match the array element type exactly and do not cast a bare
        # string to DateTime, the same reason value_to_sql_expr (DataFusion)
        # wraps a date value in DATE '...' above.
        #
        # A tz-aware value is converted to UTC and the literal is given an
        # explicit 'UTC' timezone argument: ClickHouse interprets a
        # timezone-less DateTime literal in the server/session timezone, not
        # UTC, so a naive 'UTC'-converted literal would be silently
        # reinterpreted as server-local on a non-UTC server. A naive value
        # has no timezone to convert from, so it is left without a timezone
        # argument. Microsecond precision needs toDateTime64(..., 6), since
        # toDateTime itself is second-precision only and silently truncates
        # otherwise.
        is_aware = value.tzinfo is not None
        if is_aware:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        tz_arg = ", 'UTC'" if is_aware else ""
        if value.microsecond:
            escaped = value.isoformat(sep=" ").replace("'", "''")
            return f"toDateTime64('{escaped}', 6{tz_arg})"
        escaped = value.isoformat(sep=" ").replace("'", "''")
        return f"toDateTime('{escaped}'{tz_arg})"
    elif isinstance(value, date):
        escaped = value.isoformat().replace("'", "''")
        return f"toDate('{escaped}')"
    elif isinstance(value, (list, tuple)):
        return ", ".join(format_value_for_sql(v) for v in value)
    else:
        # For other types, convert to string and treat as string
        escaped = str(value).replace("'", "''")
        return f"'{escaped}'"
