import pandas as pd
import sys
import subprocess

def extract_values(fp):
    try:
        ins = pd.read_csv(fp)
    except Exception as e:
        print("Cannot read instructions.csv:", e)
        return None
    out = {}
    for c in ins.columns:
        lc = c.lower()
        if 'purse' in lc or 'budget' in lc:
            out['purse'] = float(ins[c].iloc[0])
        if 'max' in lc and 'overseas' in lc:
            out['max_overseas'] = int(ins[c].iloc[0])
        if 'players' in lc and 'max' in lc:
            out['max_players'] = int(ins[c].iloc[0])
    return out

if __name__ == "__main__":
    fp = sys.argv[1] if len(sys.argv) > 1 else "data/instructions.csv"
    vals = extract_values(fp)
    if not vals:
        print("No usable values found in instructions.csv")
        sys.exit(1)
    print("Parsed instructions:", vals)
    # Example: call optimizer with parsed values
    cmd = ["python", "scripts/optimize_squad.py", "--data-dir", "working", "--out-dir", "working"]
    if 'purse' in vals: cmd += ["--purse", str(vals['purse'])]
    if 'max_players' in vals: cmd += ["--max_players", str(vals['max_players'])]
    if 'max_overseas' in vals: cmd += ["--max_overseas", str(vals['max_overseas'])]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd)
