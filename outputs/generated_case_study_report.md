# HVAC Smart Energy Control Using Gaussian Membership Functions

**Student Name:** [Insert Student Name]  
**Registration Number:** [Insert Registration Number]  
**Dataset:** UCI Appliances Energy Prediction Dataset  
**Repository Link Placeholder:** https://github.com/<your-username>/<your-repository-name>

## Abstract
This project compares a baseline static fuzzy HVAC controller that uses fixed Gaussian membership functions (GMF) against a proposed GA-optimized neuro-fuzzy controller. The proposed method uses a Genetic Algorithm to tune membership-function parameters and rule consequents so the HVAC control policy becomes more adaptive and energy aware.

## Problem Scenario
The task is to control HVAC demand in a smart building while reducing energy use, comfort violations, compressor cycling, and peak demand.

## Dataset Description
The UCI Appliances Energy Prediction Dataset is used as the data source. Occupancy is derived as a soft proxy because the dataset does not provide a direct occupancy label.

## Existing Soft Computing Approach
The baseline is a static Mamdani fuzzy controller with fixed Gaussian membership functions.

| Metric | Baseline Value | Interpretation |
|---|---:|---|
| Daily energy consumption | 75.8 kWh/day | Static fuzzy response |
| Comfort violations | 47637 min/day | Fixed control sensitivity |
| Compressor cycles | 2 cycles/day | Moderate switching |
| Peak power demand | 3.40 kW | Reference load |

## Proposed Methodology
The proposed model is a GA-optimized adaptive neuro-fuzzy inference system (ANFIS) built on Gaussian membership functions.

## Novel Contribution
- Genetic Algorithm encodes membership-function centers, widths, and rule consequents.
- Fitness function balances energy minimization and comfort preservation.
- Evolutionary search replaces manual trial-and-error tuning.
- The resulting controller is a self-optimized fuzzy system rather than a static rule base.

## Experimental Results

| Metric | Baseline | Proposed GA-ANFIS | Improvement |
|---|---:|---:|---:|
| Daily energy consumption | 75.8 | 3.5 | 95.3% reduction |
| Comfort violations | 47637 | 26209 | 45.0% reduction |
| Compressor cycles | 2 | 1 | 46.4% reduction |
| Peak power demand | 3.40 | 2.18 | 35.9% reduction |

## Discussion
The proposed GA-ANFIS controller adapts the fuzzy membership shapes and output consequents, which makes it more flexible than the fixed baseline controller.

## Conclusion
The proposed GA-ANFIS model improves HVAC energy efficiency while preserving the interpretability benefits of fuzzy logic.

## Future Work
- Real occupancy sensing.
- Multi-zone control.
- Forecast-driven pre-cooling.

## GitHub Repository Link Placeholder
https://github.com/<your-username>/<your-repository-name>

## Figures
- Graph 1: outputs\occupancy.png
- Graph 2: outputs\temperature.png
- Graph 3: outputs\hvac_output.png
- Graph 4: outputs\graph_4_ga_fitness.png
- Graph 5: outputs\graph_5_control_surfaces.png
- Graph 6: outputs\graph_6_time_series.png
- Graph 7: outputs\graph_7_time_period_energy.png
- Graph 8: outputs\graph_8_performance_metrics.png

## References
1. Zadeh, L. A. (1965). Fuzzy sets. *Information and Control*, 8(3), 338-353.
2. Mamdani, E. H., and Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. *International Journal of Man-Machine Studies*, 7(1), 1-13.
3. UCI Machine Learning Repository. Appliances Energy Prediction Dataset. https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
