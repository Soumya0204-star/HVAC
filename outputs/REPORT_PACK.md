# HVAC Case Study Report Pack

This file maps generated artifacts to report sections for the finalized concept:
- Baseline model: static Mamdani fuzzy controller with fixed GMF
- Proposed model: GA-optimized ANFIS using GMF

## 1) Core Summary (Abstract + Results)
- File: results_summary.json
- Path: outputs/results_summary.json
- Use these keys:
  - daily_average.baseline_energy_kwh
  - daily_average.proposed_energy_kwh
  - daily_average.baseline_comfort_violations_min
  - daily_average.proposed_comfort_violations_min
  - daily_average.baseline_compressor_cycles
  - daily_average.proposed_compressor_cycles
  - daily_average.baseline_peak_power_kw
  - daily_average.proposed_peak_power_kw
  - improvements.energy_savings_pct
  - improvements.comfort_reduction_pct
  - improvements.cycles_reduction_pct
  - improvements.peak_reduction_pct
  - optimization.best_fitness
  - optimization.best_epoch
  - optimization.fitness_history

## 2) Day-Wise Validation (Discussion)
- File: baseline_daily_results.csv
- Path: outputs/baseline_daily_results.csv
- File: proposed_daily_results.csv
- Path: outputs/proposed_daily_results.csv
- Use to show consistency across days, not just averages.

## 3) Figure Mapping
- Graph 1: occupancy.png
  - Caption: Gaussian Membership Functions for Occupancy
- Graph 2: temperature.png
  - Caption: Gaussian Membership Functions for Temperature
- Graph 3: hvac_output.png
  - Caption: Gaussian Membership Functions for HVAC Output
- Graph 4: graph_4_ga_fitness.png
  - Caption: GA Fitness Improvement Across Generations
- Graph 5: graph_5_control_surfaces.png
  - Caption: 3D Control Surfaces for Baseline vs Proposed Controllers
- Graph 6: graph_6_time_series.png
  - Caption: 24-Hour HVAC Power Comparison
- Graph 7: graph_7_time_period_energy.png
  - Caption: Energy Savings by Time Period
- Graph 8: graph_8_performance_metrics.png
  - Caption: Performance Metrics Comparison

## 4) Auto-Generated Draft Report
- File: generated_case_study_report.md
- Path: outputs/generated_case_study_report.md
- Use as editable draft for submission.

## 5) Console Checklist
Expected console summary includes:
- Baseline energy
- Proposed energy
- Energy savings (%)
- Comfort reduction (%)
- Compressor cycle reduction (%)
- Peak demand reduction (%)

## 6) Minimum Submission Pack
1. outputs/results_summary.json
2. outputs/baseline_daily_results.csv
3. outputs/proposed_daily_results.csv
4. outputs/graph_4_ga_fitness.png
5. outputs/graph_5_control_surfaces.png
6. outputs/graph_6_time_series.png
7. outputs/graph_7_time_period_energy.png
8. outputs/graph_8_performance_metrics.png
