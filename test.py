import unittest
import pandas as pd
import datetime as dt
from dataset import StockDataSet
from backtester import BackTester
from portfolio_returns import *

class TestStringMethods(unittest.TestCase):

    dataset = StockDataSet('Data.csv', chunk_size=252)
    backtester = BackTester(dataset)
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA']
    start_date = dt.date(2022, 12, 31)
    end_date = dt.date(2023, 12, 31)

    def test_ew_return(self):
        ew_rebalance_schedule = generate_rebalance_schedule(self.tickers, self.start_date, self.end_date, self.end_date-self.start_date, self.dataset.calendar, 'equal_weight')
        results = self.backtester.calc_return(ew_rebalance_schedule)

        self.assertAlmostEqual(results['Total Annualized Return'], 1.1295690759498194, 8)
        self.assertAlmostEqual(results['Total Daily Return'], 0.0030041846862591814, 8)
        self.assertAlmostEqual(results['Daily Correlation'], 0.026653150167585755, 8)


if __name__ == '__main__':
    unittest.main()