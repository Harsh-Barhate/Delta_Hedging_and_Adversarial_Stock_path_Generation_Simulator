# Delta Hedging and Adversarial Stock Path Generation Simulator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harsh-Barhate/Delta_Hedging_and_Adversarial_Stock_path_Generation_Simulator/blob/main/Delta_Hedging_and_Adversarial_Stock_path_Generation_Simulator.ipynb)

A Google Colab notebook that studies delta hedging of a NIFTY call option, first on real minute-level market data and then on simulated price paths, where a small neural network ("deep hedger") is trained and compared against the Black-Scholes delta hedge.

The notebook has two parts:

1. **Part 1:** implied volatility, Greeks and a delta-hedging simulation on real NIFTY futures and options data
2. **Part 2:** synthetic price paths (Geometric Brownian Motion) and a deep hedging model trained with a CVaR loss

## Data

The notebook expects one CSV file, `20260205_option_minute_prices_expiry.csv`, which you upload when the first cell runs. It contains minute-level prices for NIFTY futures and options on the expiry day (5 February 2026) with these columns:

| Column | Description |
|--------|-------------|
| `date` | Date, e.g. `20260205` |
| `minute_end` | Minute timestamp as `HHMMSS`, e.g. `110000` |
| `symbol` | Contract symbol, e.g. `NIFTY26FEBFUT`, `NIFTY2621025700CE` |
| `last_trade_price` | Last traded price in that minute |

The data file is not part of this repository. Option expiry is taken as 5 February 2026, 15:30.

## Part 1: Real Data Analysis

**Snapshot at 11:00 AM**
- Filters the data at `minute_end = 110000`, takes the futures price as the underlying `S` (2,571,510 in the dataset's units), and parses each option symbol into strike and type (call/put). 22 options are found at that time.
- Computes time to expiry `T` in years and uses a risk-free rate `r = 5%`.

**Black-Scholes and Greeks**
- `black_scholes()` returns price, Delta, Gamma and Theta for calls and puts.
- `implied_volatility()` finds the implied volatility with a bisection search.
- Implied volatility, Delta, Gamma and Theta are plotted against strike price for calls and puts.

**Delta hedging simulation**
- Hedges a short position in the call option `NIFTY2621025700CE` (strike 2,570,000) minute by minute from 09:16 to 15:30 (375 price points).
- At every minute it recomputes the implied volatility, calculates the Black-Scholes delta, and holds that many units of the futures until the next minute.
- Plots the delta position, implied volatility and underlying price over time.

The hedger's profit and loss follows the formula

```
PL_T = -Z(S) + (δ · S)_T - C_T(δ)

(δ · S)_T = Σ δ_ti · (S_ti+1 - S_ti)
C_T(δ)    = Σ c · S_ti · |δ_ti - δ_ti-1|
```

where `Z(S)` is the option payoff at expiry, `(δ · S)_T` is the profit from trading the underlying, and `C_T(δ)` is the transaction cost. Transaction costs are assumed to be zero in this notebook.

**Result of the simulation**

| Quantity | Value |
|----------|-------|
| Final underlying price (`S_T`) | 2,572,000 |
| Option payoff at expiry (hedger's side) | -2,000 |
| Cumulative trading P&L | -4,876.48 |
| **Total P&L (`PL_T`)** | **-6,876.48** |

## Part 2: Deep Hedging on Synthetic Paths

**1. Price path generation**
- Generates 1,000 price paths with Geometric Brownian Motion, each starting at the first futures price (2,578,540) and having 375 points, like the real data.
- Parameters: drift `μ = r = 0.05`, volatility `σ = 0.6`, random seed 42.

**2. Black-Scholes targets**
- For every point of every path, computes the Black-Scholes price and delta of the same call option (constant `σ = 0.6`, shrinking time to expiry).

**3. Train/test split**
- 80% / 20%: 800 training paths and 200 test paths.

**4. Deep hedger model (TensorFlow/Keras)**
- Inputs at each time step: current price `S_t`, Black-Scholes delta, and the previous hedge position `δ_t-1`.
- Layers: concatenate, `Dense(32, tanh)`, `Dense(1, tanh)` which outputs the new delta (161 parameters).

**5. P&L and loss**
- `calculate_pnl()` computes `PL_T = -Z(S) + (δ · S)_T` for a batch of paths in TensorFlow.
- `cvar_loss()` computes the 5% Conditional Value at Risk, the average loss over the worst 5% of outcomes, and is used as the training loss.

**6. Training**
- Custom `GradientTape` training loop: Adam optimizer, learning rate 0.001, 100 epochs, batch size 32. The previous delta is fed back into the model at every time step.

**7. Evaluation**
- Compares the deep hedger with the Black-Scholes delta hedge on the training and test sets using P&L histograms, mean, standard deviation, VaR (5%) and CVaR (5%).

| Set | Strategy | Mean P&L | Std Dev | VaR (5%) | CVaR (5%) |
|-----|----------|----------|---------|----------|-----------|
| Train | Deep Hedger | -21,335.91 | 12,466.41 | -44,769.97 | 54,091.87 |
| Train | Black-Scholes Delta | -21,031.41 | 723.12 | -22,214.25 | 22,655.14 |
| Test | Deep Hedger | -19,649.48 | 12,239.14 | -40,662.18 | 51,894.86 |
| Test | Black-Scholes Delta | -21,211.13 | 828.12 | -22,495.98 | 23,238.75 |

In this run, the Black-Scholes delta hedge has a much smaller spread and lower CVaR than the deep hedger on both sets.

## Running the Notebook

1. Click the **Open in Colab** badge above.
2. Run the first cell and upload `20260205_option_minute_prices_expiry.csv`.
3. Run the remaining cells in order.

Libraries used: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`.
