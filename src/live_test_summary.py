import pandas as pd

from src.config import BASE_DIR, METRICS_DIR


def generate_live_test_summary():

    report_path = (
        BASE_DIR
        / "reports"
        / "live_testing_report.csv"
    )

    if not report_path.exists():
        raise FileNotFoundError(
            "Live testing report not found."
        )

    df = pd.read_csv(report_path)

    statuses = (
        df["Status"]
        .fillna("Pending")
        .str.strip()
        .str.lower()
    )

    valid_statuses = ["passed", "failed", "pending"]

    if not statuses.isin(valid_statuses).all():
        raise ValueError("Invalid test status found.")

    total = len(df)

    if total == 0:
        raise ValueError("No test cases found.")

    passed = int((statuses == "passed").sum())

    failed = int((statuses == "failed").sum())

    pending = int((statuses == "pending").sum())

    summary = pd.DataFrame([{

        "Total Tests": total,

        "Passed": passed,

        "Failed": failed,

        "Pending": pending,

        "Pass Rate Percentage": round(
            passed / total * 100, 2
        ),

        "Execution Percentage": round(
            (passed + failed) / total * 100, 2
        )
    }])

    output_path = (
        METRICS_DIR / "live_test_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False
    )

    print("\nLIVE APPLICATION TESTING SUMMARY")

    print("=" * 60)

    print(summary.to_string(index=False))

    print(f"\nReport saved: {output_path}")

    if failed == 0 and pending == 0:

        print("\nALL LIVE TESTS PASSED!")

    else:

        print("\nTesting is not yet complete.")


if __name__ == "__main__":

    generate_live_test_summary()