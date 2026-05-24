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

## Limitations and Methodological Notes

### 1. Unemployment Sign and Variable Selection
The project uses **industrial production growth** as the real activity
variable rather than the unemployment rate. Early iterations of this
model included unemployment, which produced a counterintuitive negative
response to oil price shocks — declining rather than rising following
a supply disruption.

This is a known issue with recursive Cholesky identification when applied
to unemployment data. The unemployment series conflates two competing
channels:

- **Supply channel** (theory predicts): higher oil costs → lower output
  → firms lay off workers → unemployment rises
- **Demand channel** (empirically dominant in short-run): periods of
  high oil prices historically coincided with strong nominal demand
  (1970s stagflation, 2000s commodity boom), which kept labour markets
  tight and obscured the supply shock effect within the lag structure
  of a quarterly VAR

Industrial production resolves this because it responds to oil cost
shocks immediately and unambiguously — every major oil supply episode
in the data (1973, 1979, 1990, 2008, 2020) produced a sharp visible
contraction in the industrial production series within 1–2 quarters,
giving the Cholesky identification clean variation to work with.

The correct econometric solution for recovering unemployment responses
is Kilian's (2009) sign restriction approach, which identifies oil
**supply** shocks separately from oil **demand** shocks by imposing
theoretically motivated sign constraints on the IRFs rather than a
recursive ordering. Under sign restrictions, the supply shock component
is defined to raise prices and reduce output simultaneously, which
correctly identifies the channel that raises unemployment. This
extension is noted as a natural next step below.

### 2. Cholesky Ordering Assumptions
The recursive identification assumes strict contemporaneous exogeneity:
oil prices do not respond to U.S. macro conditions within the same
quarter. This is reasonable for supply-driven episodes (OPEC decisions,
geopolitical disruptions) but less defensible for demand-driven price
movements where strong U.S. growth may itself bid up global oil prices.
Kilian (2009) addresses this by decomposing oil price movements into
three components — crude oil supply shocks, aggregate demand shocks,
and oil-specific demand shocks — using a structural decomposition
unavailable in a standard Cholesky framework.

### 3. Inflation Persistence
The estimated inflation IRF decays to zero within approximately 6
quarters. Empirical studies using longer samples or higher-frequency
data typically find more persistent effects, particularly in the
1970s subsample when inflation expectations were unanchored. The
relatively fast decay in this model likely reflects the full-sample
estimation averaging across the pre- and post-Volcker periods, which
have very different inflation dynamics. A natural robustness check
would split the sample at 1983Q1 and estimate the model separately
for each sub-period.

### 4. Linear Model Assumption
The VAR assumes linear, symmetric responses — a positive oil shock
of magnitude X produces exactly the opposite response of a negative
shock of the same magnitude. There is substantial evidence (Hamilton
2003, Kilian & Vigfusson 2011) that oil price increases and decreases
have asymmetric macroeconomic effects. A threshold VAR or local
projections framework would allow for this nonlinearity.

## Natural Extensions
Building directly on the limitations above, the following extensions
would strengthen the analysis:

1. **Sign restriction identification** (Kilian 2009) — decompose oil
   shocks into supply disruptions, aggregate demand shocks, and
   speculative demand components to recover clean unemployment responses

2. **Sub-sample stability** — split at 1983Q1 (Volcker disinflation)
   and 2008Q4 (zero lower bound) to test whether transmission
   mechanisms have changed over time

3. **Local projections** (Jordà 2005) — estimate IRFs via direct
   regression at each horizon as a robustness check against
   VAR model misspecification

4. **Asymmetric responses** — threshold VAR allowing different
   dynamics for oil price increases vs decreases