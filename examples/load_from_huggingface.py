"""Load DoctorGym synthetic fixtures and frozen leaderboard tables from HuggingFace Hub."""

from datasets import load_dataset

REPO_ID = "user=Ziqianwwww/DoctorGym"  # Replace with the published HuggingFace dataset ID


def main() -> None:
    ordering = load_dataset(REPO_ID, "synthetic_ordering", split="test")
    print(f"Loaded {len(ordering)} synthetic ordering scenarios:")
    for row in ordering:
        print(f"  - {row['case_id']}: {row['title_en']}")

    reassess = load_dataset(REPO_ID, "synthetic_reassessment", split="test")
    print(f"\nLoaded {len(reassess)} counterfactual standing-order arms:")
    for row in reassess:
        print(f"  - {row['case_id']} [{row['arm']}]: report_visible={row['expected_report_visible']} value={row['released_value']!r}")

    leaderboard = load_dataset(REPO_ID, "leaderboard_summary", split="test")
    print("\nFrozen 10-track headline leaderboard:")
    print(leaderboard.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
