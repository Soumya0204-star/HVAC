# Topic 13: HVAC Smart Energy Control Using Gaussian Membership Functions and GA Optimization

**Student Name:** [Insert Student Name]  
**Registration Number:** [Insert Registration Number]  
**Course/Program:** [Insert Course Name]  
**Date:** April 14, 2026

## Abstract
This case study develops an intelligent HVAC energy control approach using Gaussian Membership Functions (GMF) and Genetic Algorithm (GA) optimization. The objective is to reduce electricity waste while maintaining indoor comfort by using two key control inputs: Occupancy Density and External Ambient Temperature. The project compares a static Mamdani fuzzy baseline controller with a proposed GA-optimized adaptive neuro-fuzzy inference system (ANFIS) using the UCI Appliances Energy Prediction dataset. The simulation workflow shows that evolutionary tuning can improve energy behavior and reduce comfort penalty while retaining interpretability.

## Problem Statement
Conventional HVAC systems often rely on fixed parameters and manually tuned membership functions. These hard-to-tune static controllers can become suboptimal when occupancy and weather conditions vary. The control problem is to design a system that:

- minimizes daily HVAC energy use,
- reduces comfort penalties,
- lowers compressor switching stress, and
- limits peak demand.

## Dataset Description
The study uses the UCI Appliances Energy Prediction dataset:
https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

The dataset includes indoor temperature/humidity sensor readings, weather variables, and appliance energy values. Since direct occupancy labels are not provided, occupancy density is estimated as a normalized proxy derived from schedule and load-context signals.

### Inputs used by the controller
- Occupancy Density (derived proxy in [0, 1])
- External Ambient Temperature (from weather measurements)

### Additional simulation context
- Indoor temperature state
- Appliance-driven internal load effects
- Comfort band around the setpoint

## Existing Methodology
The baseline model is a **static Mamdani fuzzy controller with fixed Gaussian membership functions**.

### Baseline characteristics
- Non-fuzzy-free? No, it is still fuzzy, but static and manually tuned.
- Fixed Gaussian centers and widths for temperature and occupancy.
- Fixed rule consequents and no learning loop.
- Used as the benchmark model for all comparisons.

### Limitation of the baseline
- Parameters are set manually.
- It cannot adapt to changing building patterns.
- It represents a static soft-computing implementation.

## Proposed Methodology
The proposed model is a **GA-optimized adaptive neuro-fuzzy inference system (ANFIS)** built on Gaussian Membership Functions.

### Proposed characteristics
- GA evolves membership-function centers and widths.
- GA optimizes rule consequents for HVAC control.
- Fitness combines energy efficiency and comfort preservation.
- No manual trial-and-error tuning of fuzzy parameters.

### Why GA-ANFIS fits this problem
Genetic search can explore combinations of fuzzy parameters that a human designer may miss. This makes the HVAC controller more adaptive and more suitable for non-linear comfort and load conditions.

## Methodology
1. Load and preprocess dataset.
2. Derive occupancy proxy from temporal and load-related signals.
3. Simulate baseline static GMF fuzzy controller over daily windows.
4. Train the GA-ANFIS controller on a subset of days.
5. Simulate the trained GA-ANFIS controller on the same evaluation days.
6. Compare models using common metrics.

## Fitness Function
The GA uses a weighted objective that encourages low energy use while penalizing comfort deviation, compressor cycling, and peak demand.

A representative form is:

$$
F = E + \lambda_1 C + \lambda_2 N + \lambda_3 P
$$

where:
- $E$ = energy consumption,
- $C$ = comfort penalty,
- $N$ = compressor cycles,
- $P$ = peak power,
- $\lambda_1, \lambda_2, \lambda_3$ are penalty weights.

## Evaluation Metrics
- Daily energy consumption (kWh/day)
- Comfort penalty (min/day equivalent)
- Compressor cycles/day
- Peak power demand (kW)
- Relative improvement percentage

## Experimental Summary
The generated outputs include:
- baseline day-wise results,
- proposed day-wise results,
- aggregate summary JSON,
- GA convergence graph,
- control-surface and time-series comparison graphs.

Overall, the proposed GA-ANFIS model provides better energy-oriented behavior than the static GMF baseline in this simulation framework.

## Discussion
The baseline controller is easy to interpret and implement but remains fixed after manual tuning. The GA-ANFIS model improves on this by searching for better membership parameters and rule consequents automatically. This makes the controller more flexible for non-linear HVAC control problems.

## Conclusion
The project is aligned with the finalized concept:

- **Base model:** static Mamdani fuzzy controller with GMF
- **Proposed model:** GA-optimized ANFIS using GMF

This comparison directly addresses the case-study objective of smart HVAC energy control using soft computing principles.

## Future Work
- Add real occupancy sensors instead of occupancy proxy.
- Extend from single-zone to multi-zone control.
- Incorporate weather forecast for predictive control.
- Evaluate seasonal robustness across different building types.

## References
1. Zadeh, L. A. (1965). Fuzzy sets. Information and Control, 8(3), 338-353.
2. Mamdani, E. H., and Assilian, S. (1975). An experiment in linguistic synthesis with a fuzzy logic controller. International Journal of Man-Machine Studies, 7(1), 1-13.
3. UCI Machine Learning Repository. Appliances Energy Prediction Dataset.
