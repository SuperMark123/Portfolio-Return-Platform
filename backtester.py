'''
Design:
The BackTester class calculates portfolio returns based on a given rebalancing schedule, 
where the last date in the schedule is the end date of the backtest. It supports both calculating
returns based on weights and share positions. This makes it flexible for different portfolio strategies.
The class can handle large scale backtesting by calculating returns in chunks without the need of memorizing
stock returns across all backtesting period. The rebalance schedule makes it possible to do backtesting 
for various strategies, using vectorization as much as possible.

Complexity:
Let's say there are N trading days in the backtest period and M tickers in the portfolio.
Calculate portfolio return with Weights: 
    - Calculate the compoundded value of stock returns: O(N*M)
    - Multiply compounded value with weights and sum across tickers to get portfolio compounded value: O(2*N*M)
    - Take the relative difference of portfolio compounded value to get daily returns: O(N)
Calculate portfolio return with Shares:
    - Multiply close prices with shares and sum across tickers to get absolute portfolio values: O(2*N*M)
    - Take the relative difference of portfolio values to get daily returns: O(N)
Total Annualized Return Calculation:
    - Multiply daily returns to get total return: O(N)
Total Daily Return Calculation:
    - Calculate daily return from annualized return: O(1)
Daily Correlation Calculation:
    - Calculate correlation between daily returns and its lagged version: O(N)

Assumptions:
- The dataset provides daily closing prices and returns.
- The rebalance is done at the end of rebalance dates (market close).
- When a rebalance date is non-business day, roll the rebalance date to previous business day (backward roll).
- The rebalance windows are consecutive. Window start date is the first rebalance date, 
and window end date is the next rebalance date. The backtest end date is the last rebalance date.
- There are 252 trading days in a year.
- The returns are arithmatic returns not log returns.
- Annualized return is the geometric/compounded return annualized over the backtest period.

Performance Tradeoffs:
The smaller chunk size will reduce memory usage but reduces vectorization benefits at the same time.
Rebalacing too frequently will increase computation time due to less vectorization.
'''

import pandas as pd
import datetime as dt
import numpy as np
from dataset import StockDataSet

class BackTester(object):
    '''
    Backtester module to calculate portfolio returns based on rebalancing schedules.
    '''

    def __init__(self, dataset: StockDataSet) -> None:
        self._dataset = dataset
        self._calendar = dataset.calendar

    def _calc_return_with_weights(self, weights: dict[str, float], start_date: dt.date, end_date: dt.date) -> pd.DataFrame:
        # Always use 'Return' type for weights-based calculation to be consistent
        port_cum_returns = []
        prev_cum_return = {ticker: 1.0 for ticker in weights.keys()}
        # Iterate through data chunks to calculate cumulative returns
        for stock_returns in self._dataset.get_close_data(list(weights.keys()), start_date, end_date, type='Return'):
            stock_returns = stock_returns.fillna(0)
            cum_returns = (1 + stock_returns).cumprod()
            chunk_port_returns = (cum_returns * prev_cum_return * weights).sum(axis=1)
            port_cum_returns.append(chunk_port_returns)
            # Update weights with last cumulative return in the chunk
            last_cum_return = cum_returns.iloc[-1].to_dict()
            prev_cum_return.update((key, prev_cum_return[key] * value) for key, value in last_cum_return.items())
        
        port_cum_returns = pd.concat(port_cum_returns, axis=0)
        port_daily_returns = port_cum_returns.pct_change()
        port_daily_returns.iloc[0] = port_cum_returns.iloc[0] - 1
        
        return port_daily_returns
    
    def _calc_return_with_shares(self, shares: dict[str, float], start_date: dt.date, end_date: dt.date) -> pd.DataFrame:
        portfolio_value = []
        for close_price in self._dataset.get_close_data(list(shares.keys()), start_date, end_date, type='Price'):
            data_chunk = (close_price * shares).sum(axis=1)
            portfolio_value.append(data_chunk)

        portfolio_value = pd.concat(portfolio_value, axis=0)
        return portfolio_value.pct_change().iloc[1:]

    def calc_return(self, rebalance_schedule: dict[dt.date, dict] = None, use_share_position = False) -> dict:
        sorted_schedule = sorted(rebalance_schedule.items())
        port_daily_returns = []
        
        # Iterate through each rebalance period
        for i, (start, positions) in enumerate(sorted_schedule):
            if i < len(sorted_schedule) - 1:
                start = self._calendar.roll_to_business_day(sorted_schedule[i][0], roll='backward')
                end = self._calendar.roll_to_business_day(sorted_schedule[i + 1][0], roll='backward')
                if use_share_position:
                    periodic_returns = self._calc_return_with_shares(positions, start, end)
                else:
                    periodic_returns = self._calc_return_with_weights(positions, start, end)
                port_daily_returns.append(periodic_returns)

        # Concat all periodic returns and calculate overall metrics
        port_daily_returns = pd.concat(port_daily_returns, axis=0)
        port_daily_returns.columns = ['Portfolio Daily Return']
        output = {'Daily Return Data': port_daily_returns}
        output['Total Annualized Return'] = (1 + port_daily_returns).prod() ** (252 / len(port_daily_returns)) - 1
        output['Total Daily Return'] = (1 + output['Total Annualized Return']) ** (1 / 252) - 1
        output['Daily Correlation'] = np.corrcoef(port_daily_returns.values[:-1], port_daily_returns.values[1:])[0, 1]
        
        return output
    
if __name__ == '__main__':
    dataset = StockDataSet('Data.csv')
    
    backtester = BackTester(dataset)
    weights = {'AAPL': 0.5, 'MSFT': 0.5}
    start_date = dt.date(2022, 12, 31)
    end_date = dt.date(2023, 6, 30)
    
    results = backtester.calc_return({start_date: weights, dt.date(2023, 1, 31): weights, end_date: {}})
    print(results)