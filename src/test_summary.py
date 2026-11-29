import xml.etree.ElementTree as ET

import pandas as pd

from src.config import METRICS_DIR


def generate_test_summary():

    xml_path = METRICS_DIR / "test_results.xml"

    if not xml_path.exists():

        raise FileNotFoundError(
            "Run pytest with --junitxml first."
        )

    root = ET.parse(xml_path).getroot()

    records = []

    for test in root.iter("testcase"):

        if test.find("failure") is not None:

            status = "Failed"

        elif test.find("error") is not None:

            status = "Error"

        elif test.find("skipped") is not None:

            status = "Skipped"

        else:

            status = "Passed"

        records.append({

            "Test Module": test.get("classname"),

            "Test Case": test.get("name"),

            "Status": status,

            "Execution Time Seconds": float(
                test.get("time", 0)
            )
        })

    df = pd.DataFrame(records)

    if df.empty:

        raise ValueError("No test results found.")

    df.to_csv(
        METRICS_DIR / "test_case_results.csv",
        index=False
    )

    total = len(df)

    passed = (df["Status"] == "Passed").sum()

    failed = (df["Status"] == "Failed").sum()

    errors = (df["Status"] == "Error").sum()

    skipped = (df["Status"] == "Skipped").sum()

    summary = pd.DataFrame([{

        "Total Tests": total,

        "Passed": passed,

        "Failed": failed,

        "Errors": errors,

        "Skipped": skipped,

        "Pass Rate Percentage": round(
            passed / total * 100,
            2
        ),

        "Total Test Time Seconds": round(
            df["Execution Time Seconds"].sum(),
            2
        )
    }])

    summary.to_csv(
        METRICS_DIR / "test_summary.csv",
        index=False
    )

    print("\nTESTING SUMMARY")

    print("=" * 50)

    print(summary.to_string(index=False))

    print("\nTesting reports saved successfully!")


if __name__ == "__main__":

    generate_test_summary()