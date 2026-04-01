import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

tickers = ['AAPL', 'MSFT', 'GLD', 'TLT']

data = yf.download(tickers, start = '2020-01-01', end = '2025-12-31')
prices = data['Close']

#Prices/Year line graph
prices.plot(kind='line', title='Asset prices in markets')
plt.xlabel('Year')
plt.ylabel('% Return')
plt.show()
print(prices.tail())

returns = prices.pct_change().dropna()

log_returns = np.log(prices/prices.shift(1)).dropna()

print(returns.head())
print(returns.describe())

#mean and return
mean_daily = returns.mean()
mean_annual = mean_daily * 252

print("Annual Expected Return:")
print(mean_annual.round(4))

#std dev
std_daily = returns.std()
std_annual = std_daily * np.sqrt(252)

print("Annualized Volatility:")
print(std_annual.round(4))

# Volatility Bar Graph
std_annual.plot(kind='bar', title='Asset Annual Volatility')
plt.ylabel('Volatility')
plt.tight_layout()
plt.show()

#Asset correlation
#Step 1: Calculate covariance of Assets
cov_matrix = returns.cov() * 252
print('Covariance Matrix:')
print(cov_matrix.round(4))

#Correlation of Assets
corr_matrix = returns.corr()
print('Correlation Matrix:')
print(corr_matrix.round(2))

#Visual Heatmap
import seaborn as sns

plt.figure(figsize=(6, 5))
sns.heatmap(corr_matrix,
            annot = True,
            cmap = 'RdYlGn',
            vmin = -1, vmax = 1,
            fmt = '.2f')
plt.title('Asset Correlation')
plt.show()

#Portfolio Risk
weights = np.array([0.4, 0.3, 0.2, 0.1])
port_return = np.dot(weights, mean_annual)
port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
port_std = np.sqrt(port_variance)

print(f"Expected Return: {port_return:.2%}")
print(f"Expected Portfolio Volatility: {port_std:.2%}")
print(f"Sharpe Ratio: {port_return/port_std:.2f}")


#Montecarlo Simulation to get Best Portfolio
num_portfolios = 10000
all_weights = np.zeros((num_portfolios, len(tickers)))
ret_arr = np.zeros(num_portfolios)
vol_arr = np.zeros(num_portfolios)
sharpe_arr = np.zeros(num_portfolios)

for i in range(num_portfolios):
    w = np.random.random(len(tickers))
    w = w / np.sum(w)
    all_weights[i,:] = w
    ret_arr[i] = np.dot(w, mean_annual)
    vol_arr[i] = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
    sharpe_arr[i] = ret_arr[i]/vol_arr[i]

max_sharpe_idx = sharpe_arr.argmax()
max_sharpe_ret = ret_arr[max_sharpe_idx]
max_sharpe_vol = vol_arr[max_sharpe_idx]
min_vol_idx = vol_arr.argmin()

#Visualization
plt.figure(figsize=(10, 6))
plt.scatter(vol_arr, ret_arr, c = sharpe_arr, cmap = 'viridis', alpha = 0.5)
plt.scatter(vol_arr[min_vol_idx], ret_arr[min_vol_idx], c = 'blue', s = 50)
plt.title('Efficient Frontier: Montecarlo Simulation')
plt.legend()
plt.show()

print("\n--- OPTIMAL PORTFOLIO (MAX SHARPE) ---")
for ticker, weights in zip(tickers, all_weights[max_sharpe_idx]):
    print(f"{ticker}: {weights:.2%}")

market_ticker = 'SPY'
market_data = yf.download(market_ticker, start='2020-01-01', end='2025-12-25')['Close']
if isinstance(market_data, pd.DataFrame):
    market_data = market_data[market_ticker]
market_returns_series = market_data.pct_change().dropna()
market_annual_ret = float(market_returns_series.mean() * 252)
rf = 0.04 

# --- BETA & CAPM ANALYSIS---
print("\n--- ANÁLISIS DE SENSIBILIDAD (BETA) Y CAPM ---")

for ticker in tickers:
    temp_df = pd.concat([returns[ticker], market_returns_series], axis=1).dropna()

    covariance = np.cov(temp_df.iloc[:,0], temp_df.iloc[:,1])[0,1]
    market_variance = np.var(temp_df.iloc[:,1])
    
    beta = float(covariance / market_variance)
    CAPM_return_val = rf + beta * (market_annual_ret - rf)
    print(f"{ticker}: Beta = {beta:.2f} | Required Return (CAPM): {CAPM_return_val:.2%}")

# --- EFFICIENT FRONTIER + CAL ---
plt.figure(figsize=(10, 6))

plt.scatter(vol_arr, ret_arr, c=sharpe_arr, cmap='viridis', alpha=0.3, label='Portfolios Generated')
plt.colorbar(label='Sharpe Ratio')

x_cal = np.linspace(0, max_sharpe_vol * 1.5, 100) 
slope = (max_sharpe_ret - rf) / max_sharpe_vol
y_cal = rf + slope * x_cal
plt.plot(x_cal, y_cal, color='red', linestyle='--', linewidth=2, label='CAL (Capital Allocation Line)')
plt.scatter(0, rf, color='blue', s=100, label=f'Risk Free Rate ({rf:.0%})')
plt.scatter(max_sharpe_vol, max_sharpe_ret, color='black', marker='*', s=200, label='Portfolio Tangente (Max Sharpe)')

plt.title('Efficient Frontier & Capital Allocation Line (CAL)')
plt.xlabel('Annualized Volatility (Risk)')
plt.ylabel('Expected Return')
plt.legend(loc='upper left')
plt.grid(alpha=0.3)
plt.show()

# ==========================================
# 4. BACKTESTING & RISK METRICS (FINAL)
# ==========================================

# Using the weights from the Black Star (Max Sharpe)
optimal_weights = all_weights[max_sharpe_idx]
initial_investment = 10000

# 1. Calculate Portfolio Daily Returns
portfolio_daily_returns = returns.dot(optimal_weights)

# 2. Wealth Index Calculation (Compound Growth)
portfolio_wealth = initial_investment * (1 + portfolio_daily_returns).cumprod()
spy_wealth = initial_investment * (1 + market_returns_series).cumprod()

# 3. Maximum Drawdown Calculation
def calculate_drawdown(wealth_series):
    peaks = wealth_series.cummax()
    drawdowns = (wealth_series - peaks) / peaks
    return drawdowns.min()

m_drawdown_portfolio = calculate_drawdown(portfolio_wealth)
m_drawdown_spy = calculate_drawdown(spy_wealth)

# 4. Final Backtesting Visualization
plt.figure(figsize=(12, 6))
plt.plot(portfolio_wealth, label=f'Optimal Portfolio (Max DD: {m_drawdown_portfolio:.2%})', color='green', lw=2)
plt.plot(spy_wealth, label=f'S&P 500 Index (Max DD: {m_drawdown_spy:.2%})', color='gray', ls='--', alpha=0.6)

plt.title(f'Portfolio Backtesting: Growth of ${initial_investment:,} USD')
plt.ylabel('Portfolio Value ($)')
plt.xlabel('Date')
plt.legend(loc='upper left')
plt.grid(alpha=0.3)
plt.show()

# 5. Final Professional Project Report
# CORRECTION: Using .iloc[-1] to avoid KeyError
print("\n" + "="*40)
print("       FINAL PERFORMANCE REPORT")
print("="*40)
print(f"Final Portfolio Value:   ${portfolio_wealth.iloc[-1]:,.2f}")
print(f"Final S&P 500 Value:     ${spy_wealth.iloc[-1]:,.2f}")
print("-" * 40)
print(f"Total Portfolio Return:  {((portfolio_wealth.iloc[-1]/initial_investment)-1):.2%}")
print(f"Total S&P 500 Return:    {((spy_wealth.iloc[-1]/initial_investment)-1):.2%}")
print("-" * 40)
print(f"Portfolio Max Drawdown:  {m_drawdown_portfolio:.2%}")
print(f"S&P 500 Max Drawdown:    {m_drawdown_spy:.2%}")
print("="*40)













