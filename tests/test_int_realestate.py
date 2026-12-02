import duckdb

from spartid_dagster.defs.realestate import fetch_property_data, process_data, deduplicate_raw


def test_fetch_property_data():
    start_date = "2025-01-01"
    end_date = "2025-02-01"
    newspaper = "budsti"

    data = fetch_property_data(start_date, end_date, newspaper)

    assert data is not None
    assert isinstance(data, list)
    assert 40 < len(data) < 5_000



def test_process_data():
    # Sample data structure based on the expected API response
    sample_data = fetch_property_data("2025-01-01", "2025-02-01", "budsti")

    df = process_data(sample_data)

    assert df is not None
    assert not df.empty
    assert {"id", "sellers", "buyers", "geometry_geom"} in set(df.columns)
    assert df.loc[0, "sellers"] == '[{"name": "Seller A"}, {"name": "Seller B"}]'
    assert df.loc[0, "buyers"] == '[{"name": "Buyer A"}]'
    assert df.loc[0, "geometry_geom"] == "POINT(1 1)"


def test_deduplicate():
    hf_path = "hf://buckets/knuthp/realestate/raw/**/*.parquet"
    con = duckdb.connect(database=':memory:')

    df = deduplicate_raw(con, hf_path)
    assert len(df) == len(df.drop_duplicates(subset=["saleId"]))
