from web.inventory_view import filter_items, sort_items, warehouse_items


def test_warehouse_items_keep_stored_labels_and_sum_quantities():
    catalog = [
        {"id": 1, "label": "SKU-A", "in_stock": 2},
        {"id": 2, "label": "SKU-A", "in_stock": 3},
        {"id": 3, "label": "SKU-B", "in_stock": 0},
        {"id": 4, "label": "SKU-C", "in_stock": 1},
    ]
    items = {item["label"]: item["quantity"] for item in warehouse_items(catalog)}
    assert items == {"SKU-A": 5, "SKU-C": 1}


def test_filter_items_matches_label_substring():
    items = [
        {"label": "SKU-01", "quantity": 4},
        {"label": "SKU-10", "quantity": 2},
        {"label": "a5", "quantity": 3},
    ]
    assert [item["label"] for item in filter_items(items, "sku-1")] == ["SKU-10"]
    assert [item["label"] for item in filter_items(items, "")] == [
        "SKU-01",
        "SKU-10",
        "a5",
    ]
    assert filter_items(items, "missing") == []


def test_sort_items_by_label_and_quantity():
    items = [
        {"label": "SKU-10", "quantity": 2},
        {"label": "a5", "quantity": 8},
        {"label": "SKU-02", "quantity": 2},
    ]
    assert [item["label"] for item in sort_items(items)] == [
        "a5",
        "SKU-02",
        "SKU-10",
    ]
    assert [
        item["label"] for item in sort_items(items, descending=True)
    ] == ["SKU-10", "SKU-02", "a5"]
    assert [
        item["label"] for item in sort_items(items, column="quantity")
    ] == ["SKU-02", "SKU-10", "a5"]
    assert [
        item["label"]
        for item in sort_items(items, column="quantity", descending=True)
    ] == ["a5", "SKU-10", "SKU-02"]
