# HVAC Smart Energy Control Using Gaussian Membership Functions and GA Optimization

This workspace contains a complete case-study project for **Topic 13: HVAC Smart Energy Control Using Gaussian Membership Functions**.

The implementation now compares:
- **Baseline model:** static Mamdani fuzzy controller with fixed Gaussian membership functions (GMF)
- **Proposed model:** GA-optimized adaptive neuro-fuzzy inference system (ANFIS) built on GMF

## Files
- `CASE_STUDY_REPORT.md` - full markdown case-study report
- `hvac_gmf_case_study.py` - runnable Python project that preprocesses the dataset, simulates both models, and generates the graphs
- `requirements.txt` - Python dependencies

## How to run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the project:
   ```bash
   python hvac_gmf_case_study.py --output-dir outputs
   ```
3. Optional: provide a local copy of the UCI CSV file:
   ```bash
   python hvac_gmf_case_study.py --data-path path\to\energydata_complete.csv --output-dir outputs
   ```

## Outputs
The script writes the following artifacts into the output directory:
- `results_summary.json`
- `baseline_daily_results.csv`
- `proposed_daily_results.csv`
- Graph 1 through Graph 8 as PNG files
- A generated report snapshot in markdown

## Dataset
UCI Appliances Energy Prediction Dataset: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
