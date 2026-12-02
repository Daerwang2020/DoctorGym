"""Load DoctorGym-Public (192 open clinical benchmark items) and frozen leaderboards from HuggingFace Hub."""

from datasets import load_dataset

REPO_ID = "Ziqianwwww/DoctorGym"


def main() -> None:
    inquiry = load_dataset(REPO_ID, "autonomous_inquiry_bench", split="test")
    print(f"Loaded {len(inquiry)} paired Complete-Chart vs. Autonomous Inquiry items (50 pairs x 2 conditions):")
    print("  Sample pair:", inquiry[0]["pair_id"], "|", inquiry[0]["specialty"], "| target:", inquiry[0]["target_test"])

    cf = load_dataset(REPO_ID, "standing_order_counterfactual", split="test")
    print(f"\nLoaded {len(cf)} Counterfactual Standing-Order items (40 encounters x Disclosed/Masked):")
    print("  Sample:", cf[0]["case_id"], "|", cf[0]["drug_class"], "| expected:", cf[0]["expected_ledger_action"])

    ordering = load_dataset(REPO_ID, "timed_ordering_bench", split="test")
    print(f"\nLoaded {len(ordering)} executable timed-ordering episodes:")
    print("  Case IDs:", [row["case_id"] for row in ordering])

    leaderboard = load_dataset(REPO_ID, "leaderboard_summary", split="test")
    print("\nFrozen 10-track headline leaderboard:")
    print(leaderboard.to_pandas().to_string(index=False))


if __name__ == "__main__":
    main()
