import os, argparse
import pandas as pd
from fpdf import FPDF

def make_pdf(selected_fp, out_dir, team_name, rationale=None):
    """Generate submission CSV and detailed PDF."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        if not os.path.exists(selected_fp):
            raise FileNotFoundError(f"File not found: {selected_fp}")

        print(f"Loading {selected_fp}")
        sel = pd.read_csv(selected_fp)
        if sel.empty:
            print("Warning: selected players dataframe is empty")

        # Save CSV
        csv_out = os.path.join(out_dir, f"{team_name}_squad.csv")
        sel.to_csv(csv_out, index=False)
        print(f"Saved CSV: {csv_out}")

        # Generate professional PDF
        try:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", size=16, style='B')
            pdf.cell(0, 12, f"{team_name} - IPL Auction Strategy", ln=True, align='C')
            pdf.set_font("Arial", size=10)
            pdf.ln(6)

            # Strategy Section
            pdf.set_font("Arial", size=11, style='B')
            pdf.cell(0, 8, "Auction Strategy & Approach", ln=True)
            pdf.set_font("Arial", size=9)
            
            strategy_text = rationale or """
            Our squad selection employs a data-driven approach combining:
            
            1. Performance Analytics: Historical IPL stats (runs, wickets, economy, strike rate) 
               normalized across career performance.
            
            2. Market Intelligence: Bid history analysis from past auctions to identify value 
               players and avoid inflated prices.
            
            3. Role-Based Optimization: Balanced mix of batsmen, bowlers, and all-rounders 
               to maximize team synergy and win probability.
            
            4. Budget Efficiency: Allocates purse strategically to ensure a competitive squad 
               within constraints (max 9 players, domestic/overseas balance).
            
            Model: LightGBM regression with feature engineering on 20+ performance and 
            market-value indicators. Integer Linear Programming (ILP) optimization ensures 
            constraints compliance.
            """
            
            pdf.multi_cell(0, 5, strategy_text.strip())
            pdf.ln(4)

            # Squad Summary
            pdf.set_font("Arial", size=11, style='B')
            pdf.cell(0, 8, f"Selected Squad ({len(sel)} Players)", ln=True)
            pdf.ln(3)

            # Table header
            pdf.set_font("Arial", size=9, style='B')
            pdf.cell(40, 7, "Player", border=1)
            pdf.cell(25, 7, "Role", border=1)
            pdf.cell(20, 7, "OS", border=1, align='C')
            pdf.cell(35, 7, "Bid (Cr)", border=1, align='R')
            pdf.ln()

            pdf.set_font("Arial", size=8)
            total_bid = 0
            for _, r in sel.iterrows():
                player = str(r.get('player', 'N/A'))[:38]
                role = str(r.get('role', 'N/A'))[:23]
                overseas = int(r.get('is_overseas', 0))
                bid = float(r.get('suggested_bid', 0))
                
                pdf.cell(40, 6, player, border=1)
                pdf.cell(25, 6, role, border=1)
                pdf.cell(20, 6, str(overseas), border=1, align='C')
                pdf.cell(35, 6, f"{bid:.2f}", border=1, align='R')
                pdf.ln()
                total_bid += bid

            # Summary stats
            pdf.set_font("Arial", size=9, style='B')
            pdf.ln(2)
            pdf.cell(0, 6, f"Total Purse: {total_bid:.2f} Cr | Domestic: {len(sel[sel['is_overseas']==0])} | Overseas: {len(sel[sel['is_overseas']==1])}", ln=True)

            pdf_out = os.path.join(out_dir, f"{team_name}_Presentation.pdf")
            pdf.output(pdf_out)
            print(f"Saved PDF: {pdf_out}")
        except Exception as e:
            print(f"PDF generation warning: {e}. CSV saved successfully.")

    except Exception as e:
        print(f"Fatal error in make_submission: {e}")
        raise

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="infile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--team-name", required=True)
    p.add_argument("--rationale", default=None)
    args = p.parse_args()
    rationale = args.rationale
    make_pdf(args.infile, args.out, args.team_name, rationale)
