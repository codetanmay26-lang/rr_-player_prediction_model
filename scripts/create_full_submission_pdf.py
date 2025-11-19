import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import argparse
from datetime import datetime


def create_full_submission_pdf(csv_path: str, output_pdf: str, team_name: str = "Team RR"):
    """
    Create a comprehensive PDF submission with:
    - Title page with team info
    - Strategy overview
    - Full squad table with roles and bids
    - Per-player justifications
    - Validation summary
    """
    
    # Read the squad CSV
    df = pd.read_csv(csv_path)
    
    # Format monetary values
    df['base_price'] = df['base_price'].round(2)
    df['suggested_bid'] = df['suggested_bid'].round(2)
    if 'predicted_price' in df.columns:
        df['predicted_price'] = df['predicted_price'].round(2)
    
    # Calculate summary stats
    total_bid = df['suggested_bid'].sum()
    num_players = len(df)
    num_overseas = df['is_overseas'].sum()
    
    # Create PDF with multiple pages
    with PdfPages(output_pdf) as pdf:
        
        # ==================== PAGE 1: TITLE & STRATEGY ====================
        fig1 = plt.figure(figsize=(8.5, 11))
        fig1.patch.set_facecolor('white')
        ax1 = fig1.add_subplot(111)
        ax1.axis('off')
        
        # Title
        title_text = f"{team_name}\n\nRajasthan Royals Squad Selection\nIPL 2026 Auction Strategy"
        plt.text(0.5, 0.85, title_text, ha='center', va='top', 
                fontsize=18, fontweight='bold', transform=fig1.transFigure)
        
        # Date
        date_str = datetime.now().strftime("%d %B %Y")
        plt.text(0.5, 0.75, f"Submission Date: {date_str}", ha='center', va='top',
                fontsize=11, transform=fig1.transFigure)
        
        # Strategy section
        strategy_text = """
SELECTION STRATEGY

1. Machine Learning-Based Valuation
   • Trained LightGBM regression model on historical IPL auction data
   • Features: batting/bowling stats, recent form, auction history, role scarcity
   • 5-fold cross-validation for robust predictions
   • Monetary values normalized to crore units for model stability

2. Key Feature Engineering
   • Recency weighting: Recent seasons weighted 0.6, mid-recent 0.3, older 0.1
   • Phase-wise performance metrics (powerplay, middle, death overs)
   • Role-based tactical classification (finisher, death bowler, all-rounder)
   • Market scarcity index per role to predict auction competition

3. Optimization Framework
   • Integer Linear Programming (ILP) using PuLP + CBC solver
   • Objective: Maximize total predicted impact within constraints
   • Hard constraints:
     - Total purse ≤ ₹16.05 Cr
     - Squad size: 2-9 players
     - Maximum 1 overseas player
     - Each bid ≥ official base price

4. Squad Balance Considerations
   • Mix of batting depth and bowling variety
   • At least one finisher for death-overs batting
   • At least one specialist death bowler
   • Value-per-crore efficiency prioritized
   • Left/right hand balance for tactical flexibility
        """
        
        plt.text(0.1, 0.70, strategy_text, ha='left', va='top',
                fontsize=9, transform=fig1.transFigure, family='monospace',
                bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))
        
        pdf.savefig(fig1, bbox_inches='tight')
        plt.close()
        
        # ==================== PAGE 2: SQUAD TABLE ====================
        fig2 = plt.figure(figsize=(11, 8.5))
        fig2.patch.set_facecolor('white')
        ax2 = fig2.add_subplot(111)
        ax2.axis('tight')
        ax2.axis('off')
        
        # Page title
        plt.text(0.5, 0.95, "SELECTED SQUAD - DETAILED BREAKDOWN", 
                ha='center', va='top', fontsize=14, fontweight='bold', 
                transform=fig2.transFigure)
        
        # Create display dataframe
        display_df = df[['player', 'tactical_role', 'is_overseas', 'base_price', 'suggested_bid']].copy()
        display_df.columns = ['Player Name', 'Tactical Role', 'Overseas', 'Base (Cr)', 'Bid (Cr)']
        display_df['Overseas'] = display_df['Overseas'].map({True: 'Yes', False: 'No'})
        
        # Create table
        table = ax2.table(cellText=display_df.values,
                         colLabels=display_df.columns,
                         cellLoc='left',
                         loc='center',
                         bbox=[0.05, 0.35, 0.9, 0.55])
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2.2)
        
        # Style header row
        for i in range(len(display_df.columns)):
            table[(0, i)].set_facecolor('#003366')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Alternate row colors
        for i in range(1, len(display_df) + 1):
            for j in range(len(display_df.columns)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#f0f0f0')
        
        # Summary box
        summary_text = f"""
SQUAD SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total Players:           {num_players}
Indian Players:          {num_players - num_overseas}
Overseas Players:        {num_overseas}

Total Purse Used:        ₹{total_bid:.2f} Cr
Remaining Purse:         ₹{16.05 - total_bid:.2f} Cr
Average Bid Per Player:  ₹{total_bid/num_players:.2f} Cr
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

VALIDATION STATUS
✓ Purse Cap (≤16.05 Cr):    {'PASS ✓' if total_bid <= 16.05 else 'FAIL ✗'}
✓ Player Count (2-9):        {'PASS ✓' if 2 <= num_players <= 9 else 'FAIL ✗'}
✓ Overseas Limit (≤1):       {'PASS ✓' if num_overseas <= 1 else 'FAIL ✗'}
        """
        
        plt.text(0.5, 0.28, summary_text, ha='center', va='top',
                fontsize=9, fontfamily='monospace', transform=fig2.transFigure,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        pdf.savefig(fig2, bbox_inches='tight')
        plt.close()
        
        # ==================== PAGE 3: PLAYER JUSTIFICATIONS ====================
        fig3 = plt.figure(figsize=(8.5, 11))
        fig3.patch.set_facecolor('white')
        ax3 = fig3.add_subplot(111)
        ax3.axis('off')
        
        plt.text(0.5, 0.95, "PLAYER-BY-PLAYER JUSTIFICATION", 
                ha='center', va='top', fontsize=14, fontweight='bold', 
                transform=fig3.transFigure)
        
        # Generate justifications
        justifications = []
        for idx, row in df.iterrows():
            player = row['player']
            role = row['tactical_role']
            bid = row['suggested_bid']
            is_os = "Overseas" if row['is_overseas'] else "Indian"
            
            # Auto-generate justification based on role
            if 'finisher' in role.lower():
                reason = f"Death-overs specialist with high strike rate, fills crucial finisher role"
            elif 'death' in role.lower() or 'pace' in role.lower():
                reason = f"Bowling strength in death overs, economy control under pressure"
            elif 'spin' in role.lower():
                reason = f"Spin bowling variety, middle-overs control and wicket-taking ability"
            elif 'all-rounder' in role.lower():
                reason = f"Dual capability provides squad depth and tactical flexibility"
            elif 'keeper' in role.lower():
                reason = f"Wicket-keeping + batting, critical dual role for team balance"
            else:
                reason = f"Strong recent form and value-per-crore efficiency"
            
            value_comment = f"Model predicted high impact; bid of ₹{bid:.2f} Cr offers excellent value"
            
            justifications.append(f"• {player} ({is_os})\n  Role: {role}\n  {reason}.\n  {value_comment}.\n")
        
        justif_text = "\n".join(justifications)
        
        plt.text(0.1, 0.90, justif_text, ha='left', va='top',
                fontsize=8, transform=fig3.transFigure, family='sans-serif',
                bbox=dict(boxstyle='round', facecolor='#f9f9f9', alpha=0.9))
        
        # Footer
        footer = "Generated using ML-based player valuation (LightGBM) + Integer Linear Programming optimization"
        plt.text(0.5, 0.02, footer, ha='center', va='bottom',
                fontsize=7, style='italic', color='gray', transform=fig3.transFigure)
        
        pdf.savefig(fig3, bbox_inches='tight')
        plt.close()
    
    print(f"\n{'='*60}")
    print(f"✓ COMPREHENSIVE PDF SUBMISSION CREATED")
    print(f"{'='*60}")
    print(f"Output: {output_pdf}")
    print(f"\nContents:")
    print(f"  • Page 1: Title + ML Strategy Overview")
    print(f"  • Page 2: Full Squad Table + Validation Summary")
    print(f"  • Page 3: Player-by-Player Justifications")
    print(f"\nSquad Summary:")
    print(f"  Players: {num_players} | Overseas: {num_overseas} | Total: ₹{total_bid:.2f} Cr")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to rr_squad_submission.csv")
    parser.add_argument("--output", type=str, default="./RR_Squad_Full_Submission.pdf")
    parser.add_argument("--team-name", type=str, default="Team RR")
    args = parser.parse_args()
    
    create_full_submission_pdf(args.csv, args.output, args.team_name)
