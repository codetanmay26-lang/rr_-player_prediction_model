Overview:
- Place the provided CSVs in a folder named ./data (players.csv, performance.csv, instructions.csv or similarly named).
- Install requirements: pip install -r requirements.txt
- Run the pipeline:
  1) python scripts/data_loading.py --data-dir ./data --out-dir ./working
  2) python scripts/train_model.py --data-dir ./working --out-dir ./working
  3) python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --purse 60 --max_players 9 --max_overseas 4
  4) python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "TeamName"

Notes:
- Adjust model target logic in scripts/train_model.py if you have a labeled target column.
- The optimization assumes a conservative constraint using base_price; bids are allocated post-selection.

Next steps — exact commands to run
1) Create environment and install
  - conda create -n rr-hack python=3.10 -y
  - conda activate rr-hack
  - pip install -r requirements.txt

2) Prepare data
  - Create folder ./data and copy your CSVs there:
    - players.csv  (must contain: player, base_price, country or nationality, role)
    - performance.csv (must contain: player and numeric stats like runs, wickets, strike_rate, economy, season)
    - instructions.csv (optional: purse and constraints)

3) Run data loading (creates ./working)
  - python scripts/data_loading.py --data-dir ./data --out-dir ./working

4) Train model (creates players_with_features.csv and lgb_ensemble.joblib)
  - python scripts/train_model.py --data-dir ./working --out-dir ./working

5) Inspect features and target
  - Open ./working/players_with_features.csv and confirm columns:
    - player, base_price, is_overseas, predicted_score, target, runs, wickets, sr, eco, runs_recent, etc.
  - If you have a labeled auction price column (e.g., "auction_price") replace the synthetic target:
    - Edit scripts/features.py -> make_composite_target to read df['auction_price'] and normalize it.
    - Quick edit suggestion (Linux/Mac/WSL example):
      - sed -n '1,200p' scripts/features.py  # open file
      - replace body of make_composite_target with:
        # use labeled auction price if present
        if 'auction_price' in df.columns:
            t = pd.to_numeric(df['auction_price'], errors='coerce').fillna(df['auction_price'].median())
            df['target'] = (t - t.mean()) / (t.std() + 1e-9)
            return df
        # else keep heuristic...
    - After edit, re-run train_model.py.

6) Extract purse & constraints from instructions.csv (one-liner)
  - Quick check: python - <<PY
import pandas as pd
try:
    ins = pd.read_csv('data/instructions.csv')
    print(ins.head(10))
except Exception as e:
    print('instructions.csv not found or unreadable:', e)
PY

  - Or extract a numeric purse column: python - <<PY
import pandas as pd
ins = pd.read_csv('data/instructions.csv')
for c in ins.columns:
    if 'purse' in c.lower() or 'budget' in c.lower():
        print('Purse column:', c, ins[c].iloc[0])
PY

7) Run optimizer (use parsed purse or provide flags)
  - Example using purse=60, max_players=9, max_overseas=4:
    - python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --purse 60 --max_players 9 --max_overseas 4
  - If instructions.csv contains numeric values, pass them accordingly.

8) Create submission (CSV + PDF)
  - python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "TeamName"

Key files to inspect after runs
- ./working/players_with_features.csv — features + predicted_score (used by optimizer)
- ./working/lgb_ensemble.joblib — trained model ensemble
- ./working/selected_players.csv — optimizer output (contains suggested_bid)
- ./submission/TeamName_Presentation.pdf — final PDF rationale

How to adapt target or tune model
- If you have a labeled target (historical auction price or expert rating), edit scripts/features.py:
  - Replace make_composite_target(...) with logic that reads your labeled column and normalizes it.
- To improve model:
  - Add features (recent form, venue splits, batting position, age buckets).
  - Tune LightGBM params in scripts/train_model.py (num_boost_round, learning_rate, feature_fraction).
  - Use more cross-validation folds or time-based split if data is temporal.

Troubleshooting (common issues)
- "File not found" — ensure CSV filenames contain 'player' or 'performance' (data_loading does a best-effort match).
- Empty selected_players.csv / infeasible problem — increase purse or relax constraints (max_players / max_overseas) or ensure base_price values are reasonable.
- Model warnings or slow training — reduce num_boost_round or install lightgbm CPU build, ensure dataset is clean (non-numeric columns dropped).

Iteration (recommended)
- Add features (recent 12-month form, batting position, pitch suitability).
- Re-run scripts/train_model.py after changes.
- Optionally add a Jupyter notebook for EDA (request and I will add).

Next actions I can do for you (pick one)
- Add a runnable Jupyter notebook with EDA and step-by-step cells.
- Modify make_composite_target to use your auction-price label (provide column name).
- Parse instructions.csv automatically to extract purse and constraints.
- Add hyperparameter tuning script (Optuna example).

VS Code — exact steps (concise)
1) Open project in VS Code
   - File → Open Folder → select c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement

2) Set up Python environment (choose conda or venv)
   - Open Terminal (Ctrl+`) and create env:
     - Conda: conda create -n rr-hack python=3.10 -y && conda activate rr-hack
     - venv: python -m venv .venv && .\.venv\Scripts\activate
   - Install deps:
     - pip install -r requirements.txt
   - In VS Code: click the Python interpreter selector (bottom-right) and pick the created env.

3) Run the pipeline in the integrated terminal
   - Create ./data and copy players.csv, performance.csv, instructions.csv there.
   - Run commands:
     - python scripts/data_loading.py --data-dir ./data --out-dir ./working
     - python scripts/train_model.py --data-dir ./working --out-dir ./working
     - python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --purse 60 --max_players 9 --max_overseas 4
     - python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "TeamName"

4) Optional: add Run / Debug configurations (launch.json)
   - Command Palette → Debug: Open launch.json → add a configuration for running a script, e.g.:
     - Program: ${workspaceFolder}/scripts/train_model.py
     - Args: ["--data-dir","./working","--out-dir","./working"]
   - Then run from Run view and use breakpoints for debugging.

5) Optional: add Tasks for quick commands (tasks.json)
   - Create tasks to run data_loading, train_model, optimize_squad and bind to shortcuts.

6) Inspect outputs
   - Open ./working/players_with_features.csv in editor (or install CSV Viewer extension).
   - Open ./working/selected_players.csv and ./submission/TeamName_Presentation.pdf.

7) Edit features / target and iterate
   - Edit scripts/features.py to use a labeled auction_price if present.
   - Re-run train_model.py and optimize_squad.py.

Troubleshooting (quick)
- If interpreter not detected → restart VS Code after creating env.
- If scripts use packages not installed → pip install in the same env selected in VS Code.
- To run notebooks, install the Jupyter extension and open .ipynb files.

Automated run (VS Code / Windows)
- After placing CSVs into ./data and installing packages, you can run the full pipeline via VS Code:
  - Run the compound task "Run Full Pipeline" (Terminal → Run Task... → Run Full Pipeline)
  - Or use the Run view configurations to run individual steps (Data Loading, Train Model, Optimize, Make Submission).
- On Windows you can also run the batch script:
  - run_pipeline.bat

Quick verify (one-liners)
- Check working outputs:
  - dir .\working
- Open features CSV:
  - code .\working\players_with_features.csv
- If you have 'auction_price' as label, edit scripts/features.py -> make_composite_target to use it, then re-run train_model.py.

Run the pipeline (convenience)
- Orchestrator: `run_pipeline.py` runs the steps in-order and accepts flags to run specific steps.
- Example PowerShell commands (run from the project root):
  - Create environment and install dependencies:
    - `python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt`
  - Place your raw CSVs into `./data` (players.csv, performance.csv, instructions.csv)
  - Run the full pipeline:
    - `python run_pipeline.py --data-dir .\data --working-dir .\working --submission-dir .\submission --team-name "MyTeam"`
  - Run only data loading:
    - `python run_pipeline.py --steps data --data-dir .\data --working-dir .\working`
  - Run training only (after data loading):
    - `python run_pipeline.py --steps train --working-dir .\working`
  - Run optimization only (after training):
    - `python run_pipeline.py --steps optimize --working-dir .\working --purse 60 --max_players 9 --max_overseas 4`
  - Create submission only (after optimization):
    - `python run_pipeline.py --steps submit --working-dir .\working --submission-dir .\submission --team-name "MyTeam"`

This convenience script simply invokes the existing scripts in `scripts/` using the same flags described earlier and is safe to run from Windows PowerShell.

Run now (dataset present)
- Ensure ./data contains: players.csv, performance.csv, instructions.csv
- From VS Code integrated terminal (project root) run:
  1) python scripts/data_loading.py --data-dir ./data --out-dir ./working
  2) python scripts/train_model.py --data-dir ./working --out-dir ./working
  3) python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --purse 60 --max_players 9 --max_overseas 4
     - (Replace --purse, --max_players, --max_overseas with values from instructions.csv if required.)
  4) python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "TeamName"

Quick checks after run
- List outputs: dir .\working
- Open features CSV: code .\working\players_with_features.csv
- Open submission PDF: code .\submission\TeamName_Presentation.pdf

If you want, I will:
- Edit scripts/features.py to auto-detect 'auction_price' and use it as the target, then update train_model.py accordingly.
- Add a small Jupyter notebook for EDA and step-by-step execution.

Copy provided dataset into ./data (exact commands)
- Source folder (example from your machine):
  c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement\RR - Player list and Instructions (1)\Rajasthan Royals - Player List and Instructions\Hackathon_data_pack\Hackathon_data_pack

- Create target folder and copy files (PowerShell)
  - Open PowerShell in project root and run:
    mkdir .\data
    Copy-Item -Path "c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement\RR - Player list and Instructions (1)\Rajasthan Royals - Player List and Instructions\Hackathon_data_pack\Hackathon_data_pack\*.csv" -Destination .\data

- Rename the performance file so pipeline finds it:
  - If the performance file is named player_match_stats.csv, run:
    Rename-Item .\data\player_match_stats.csv performance.csv

Files you should have in ./data (minimum)
- players.csv
- performance.csv   (renamed from player_match_stats.csv)
- instructions.csv  (if exists; otherwise supply purse & constraints when running optimizer)

Optional useful files (copy if present)
- bid_details.csv
- auction_summary.csv
- matches.csv
- competitions.csv
- player_competition_team_mapping.csv

Quick verify
- After copying, list files:
  - dir .\data
- Then run data loader:
  - python scripts/data_loading.py --data-dir ./data --out-dir ./working

Important: no renaming required (loader handles nested folders)
- The data loader now searches recursively for these exact filenames:
  - players.csv
  - player_match_stats.csv
  - instructions.csv (optional)
  - bid_details.csv, auction_summary.csv, matches.csv, competitions.csv, player_competition_team_mapping.csv (optional)
- You can pass the top-level folder that contains your Hackathon_data_pack. Example (PowerShell):
  - python scripts/data_loading.py --data-dir "c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement\RR - Player list and Instructions (1)\Rajasthan Royals - Player List and Instructions\Hackathon_data_pack\Hackathon_data_pack" --out-dir .\working
- After running, inspect ./working for:
  - players_clean.csv
  - performance_clean.csv  (from player_match_stats.csv)
  - instructions_clean.csv (if found)
  - optional copies: bid_details.csv, auction_summary.csv, matches.csv, competitions.csv, player_competition_team_mapping.csv

Quick run (with your provided folder)
1) Open VS Code integrated terminal in project root.
2) Run:
   python scripts/data_loading.py --data-dir "c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement\RR - Player list and Instructions (1)\Rajasthan Royals - Player List and Instructions\Hackathon_data_pack\Hackathon_data_pack" --out-dir .\working

RAJASTHAN ROYALS HACKATHON - EXACT CONSTRAINTS (Round 1)
========================================================

**IMPORTANT: Read and follow these rules strictly**

Current RR Squad Summary:
- No. of Players: 16 (with 108.95 Cr spent)
- Total Purse Available: 125 Cr
- **Salary Cap Available for Auction: 16.05 Cr** ⚠️
- Max Available Slots: 9 (new players to add)
- Min Available Slots: 2 (minimum players to select)
- Max Overseas Slots: 1 (you can add max 1 overseas player)
- No. of Current Overseas Players: 7

Current RR Team:
- Yashaswi Jaiswal (18 Cr, Domestic)
- Riyan Parag (14 Cr, Domestic)
- Ravindra Jadeja (14 Cr, Domestic)
- Dhruv Jurel (14 Cr, Domestic)
- Jofra Archer (12.5 Cr, Overseas)
- Shimron Hetmyer (11 Cr, Overseas)
- Tushar Deshpande (6.5 Cr, Domestic)
- Sandeep Sharma (4 Cr, Domestic)
- Nandre Burger (3.5 Cr, Overseas)
- Sam Curran (2.4 Cr, Overseas)
- Donovan Ferreira (1 Cr, Overseas)
- Kwena Maphaka (1.5 Cr, Overseas)
- Vaibhav Suryavanshi (1.1 Cr, Domestic)
- Shubham Dubey (0.8 Cr, Domestic)
- Yudhvir Charak (0.35 Cr, Domestic)
- Lhuan-Dre Pretorious (0.3 Cr, Overseas)

**YOUR SELECTION CONSTRAINTS:**
1. Select **between 2 and 9 players** from the official player list
2. **Maximum 1 additional overseas player** (current squad has 7 overseas, so add max 1 more)
3. **Total bid across all selected players ≤ 16.05 Cr**
4. Ensure combined bids are realistic and within purse limit
5. Players selected must be from the official player list (bid_details.csv)

Quick run (with your provided folder + exact constraints)
============================================================

1) Open VS Code integrated terminal in project root.

2) Run data loading (extracts bid history and auction data):
   python scripts/data_loading.py --data-dir "c:\Users\Dell\Downloads\691b14bca8a44_RR-Problem_Statement\RR - Player list and Instructions (1)\Rajasthan Royals - Player List and Instructions\Hackathon_data_pack\Hackathon_data_pack" --out-dir .\working

3) Run training (builds predictive model):
   python scripts/train_model.py --data-dir ./working --out-dir ./working

4) Run optimizer with EXACT RR constraints:
   python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --purse 16.05 --max_players 9 --max_overseas 1

5) Create submission (CSV + PDF):
   python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "Tanmay_Sharma"

Expected output:
- ./submission/Tanmay_Sharma_squad.csv (9 players max, ≤16.05 Cr total, ≤1 overseas)
- ./submission/Tanmay_Sharma_Presentation.pdf (strategy rationale)

⚠️ CRITICAL: ONLY SELECT FROM OFFICIAL PLAYER LIST

Your selected squad MUST contain ONLY players from bid_details.csv in the provided ZIP.

Players like Rishabh Pant, Ishan Kishan, Shreyas Iyer are likely retained/not in auction → INVALID selection.

Quick run (with your provided folder + exact constraints + OFFICIAL PLAYERS ONLY)
============================================================================

1) Open VS Code integrated terminal in project root.

2) Run data loading:
   python scripts/data_loading.py --data-dir "c:\Users\Dell\...\Hackathon_data_pack\Hackathon_data_pack" --out-dir .\working

3) Run training:
   python scripts/train_model.py --data-dir ./working --out-dir ./working

4) Run optimizer with OFFICIAL players validation:
   python scripts/optimize_squad.py --data-dir ./working --out-dir ./working --bid-details ./working/bid_details.csv --purse 16.05 --max_players 9 --max_overseas 1

5) Create submission:
   python scripts/make_submission.py --in ./working/selected_players.csv --out ./submission --team-name "Tanmay_Sharma"

Submission Checklist Before Upload
===================================
✅ CSV contains ONLY players from official bid_details.csv
✅ Total bid ≤ 16.05 Cr
✅ Number of players between 2 and 9
✅ Overseas players ≤ 1
✅ All players have valid roles (not "unknown")
✅ PDF explains selection strategy and how squad helps RR win IPL 2026
✅ File naming: Tanmay_Sharma_Presentation
✅ Total zip size ≤ 20 MB
✅ Submission deadline: 22 Nov 2025, 11:59 PM
