def validate_records(records: list, schema: list) -> list:
    """
    Returns a list of result dictionaries.
    """
    type_checks = {
        "int": lambda v: type(v) is int,
        "float": lambda v: type(v) in (int, float),
        "str": lambda v: type(v) is str,
    }

    results = []
    for idx, record in enumerate(records):
        errors = []
        for rule in schema:
            col = rule["column"]
            expected_type = rule["type"]
            nullable = rule["nullable"]

            # 1. Presence check
            if col not in record:
                errors.append(f"{col}: missing")
                continue

            value = record[col]

            # 2. Nullability check
            if value is None:
                if not nullable:
                    errors.append(f"{col}: null")
                continue

            # 3. Type check (using type(v) so bool is not treated as int)
            if not type_checks[expected_type](value):
                actual_type = type(value).__name__
                errors.append(f"{col}: expected {expected_type}, got {actual_type}")
                continue

            # 4. Inclusive range check (only for numeric types)
            if expected_type in ("int", "float"):
                min_val = rule.get("min")
                max_val = rule.get("max")
                if (min_val is not None and value < min_val) or (
                    max_val is not None and value > max_val
                ):
                    errors.append(f"{col}: out of range")

        results.append(
            {
                "record_index": idx,
                "is_valid": len(errors) == 0,
                "errors": errors,
            }
        )

    return results