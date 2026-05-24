# Oil Price Shock Transmission: A Structural VAR Analysis

## Research Question
How do exogenous oil price shocks transmit to U.S. industrial production,
inflation, and monetary policy, and what does historical evidence suggest
about the macroeconomic cost of a Middle East supply disruption?

## Method
Structural Vector Autoregression (SVAR) with Cholesky identification,
estimated on quarterly U.S. data from 1970Q1 to 2023Q4.

**Variable ordering (Kilian 2009 identification scheme):**
1. Oil price return — most exogenous, set in global markets
2. Industrial production growth — real activity, responds to oil costs
3. CPI inflation — price level, responds to oil and output
4. Federal Funds Rate — Fed reacts to all others (Taylor Rule)

## Key Findings
- A 1-SD positive oil price shock raises CPI inflation by ~1.4pp on impact,
  with effects persisting approximately 6 quarters
- Industrial production contracts ~0.35pp at trough (Q2–Q4)
- The Fed raises rates ~0.25pp with a 2-quarter lag
- Oil shocks explain approximately 35–40% of inflation's forecast error
  variance at the 8-quarter horizon
- A severe supply disruption (comparable to 1973 OPEC embargo) would
  add ~4pp to annualised U.S. inflation at peak

## Data
All data sourced from the Federal Reserve Economic Data (FRED) API.

| Series | FRED Code | Transformation |
|--------|-----------|----------------|
| WTI Crude Oil | DCOILWTICO | Annualised log return |
| Industrial Production | INDPRO | Annualised log growth |
| CPI All Urban | CPIAUCSL | Annualised log growth |
| Federal Funds Rate | FEDFUNDS | Level |

Sample: 1970Q1–2023Q4 | Frequency: Quarterly | N = 216 observations

## Repository Structure
## Replication
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Get a free FRED API key at `fred.stlouisfed.org`
4. Copy `src/config_template.py` to `src/config.py`
   and paste your API key where indicated
5. Run: `python main.py`

All figures save to `output/figures/` and tables to `output/tables/`.

## Key Figures

### Impulse Response Functions
![IRFs](output/figures/oil_shock_irfs.png)

### Forecast Error Variance Decomposition
![FEVD](output/figures/fevd_inflation.png)

### Historical Decomposition
![Historical](output/figures/historical_decomposition.png)

## References
- Kilian, L. (2009). Not All Oil Price Shocks Are Alike.
  *American Economic Review*, 99(3), 1053–1069.
- Hamilton, J.D. (1983). Oil and the Macroeconomy Since World War II.
  *Journal of Political Economy*, 91(2), 228–248.
- Bernanke, B., Gertler, M., Watson, M. (1997). Systematic Monetary
  Policy and the Effects of Oil Price Shocks.
  *Brookings Papers on Economic Activity*, 1997(1), 91–157.

## Limitations
The Cholesky identification assumes a strict causal ordering that may
not hold in all periods. A natural extension would implement Kilian's
(2009) sign-restriction approach to decompose oil shocks into supply
disruptions, aggregate demand shifts, and speculative demand components.