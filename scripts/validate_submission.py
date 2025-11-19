import pandas as pd
import sys

def validate_rr_submission(csv_path):
    """Validate submission against RR hackathon constraints."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return False

    # Constraints
    PURSE_CAP = 16.05
    MAX_PLAYERS = 9
    MIN_PLAYERS = 2
    MAX_OVERSEAS = 1

    print("=" * 60)
    print("RR HACKATHON SUBMISSION VALIDATION")
    print("=" * 60)

    # Check 1: Player count
    num_players = len(df)
    print(f"\n1. Number of players: {num_players}")
    if num_players < MIN_PLAYERS or num_players > MAX_PLAYERS:
        print(f"   ❌ FAIL: Must be between {MIN_PLAYERS} and {MAX_PLAYERS}")
        return False
    else:
        print(f"   ✅ PASS: Between {MIN_PLAYERS} and {MAX_PLAYERS}")

    # Check 2: Total bid
    total_bid = pd.to_numeric(df.get('suggested_bid', 0), errors='coerce').fillna(0).sum()
    print(f"\n2. Total bid amount: {total_bid:.2f} Cr")
    if total_bid > PURSE_CAP:
        print(f"   ❌ FAIL: Exceeds purse cap of {PURSE_CAP} Cr")
        return False
    else:
        print(f"   ✅ PASS: Within purse cap of {PURSE_CAP} Cr")

    # Check 3: Overseas count
    overseas_count = df.get('is_overseas', 0).astype(int).sum()
    print(f"\n3. Overseas players: {overseas_count}")
    if overseas_count > MAX_OVERSEAS:
        print(f"   ❌ FAIL: Exceeds max overseas of {MAX_OVERSEAS}")
        return False
    else:
        print(f"   ✅ PASS: ≤ {MAX_OVERSEAS} overseas player(s)")

    # Summary
    print("\n" + "=" * 60)
    print(f"SUMMARY:")
    print(f"  Players: {num_players} / {MAX_PLAYERS}")
    print(f"  Total Bid: {total_bid:.2f} Cr / {PURSE_CAP} Cr")
    print(f"  Overseas: {overseas_count} / {MAX_OVERSEAS}")
    print(f"  Remaining Budget: {(PURSE_CAP - total_bid):.2f} Cr")
    print("=" * 60)
    print("✅ SUBMISSION VALID - Ready to upload!")
    return True

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/validate_submission.py <csv_path>")
        print("Example: python scripts/validate_submission.py ./working/selected_players.csv")
        sys.exit(1)
    
    csv_path = sys.argv[1]
    valid = validate_rr_submission(csv_path)
    sys.exit(0 if valid else 1)
