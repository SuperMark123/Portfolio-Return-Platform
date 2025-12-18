'''
Design:
Given potentially large datasets in production, the StockDataSet class has the ability to read data 
by chunks from a CSV file (could be a database in reality), implemented through a generator. 
This mimics the behavior of sending data to a client for large data queries, which avoids memory overflow.
Each chunk of data will include all stocks for a subset of dates. This also allows client to do backtesting/analysis 
across all required stocks chunk by chunk in a memory efficient way.

Assumptions:
- Memory can hold a single data chunk.
- Only one data source (CSV file) is used.
- Data is sorted by date in ascending order in the CSV file. All requested tickers exist in the database.

Performance Tradeoffs:
Smaller chunk size reduces memory usage but increase the number of I/O operations. The best practice is to
import as many data as possible within memory limits to reduce I/O overhead.
'''

import pandas as pd
import datetime as dt
import numpy as np
from holiday_calendar import Calendar
from typing import Generator

class StockDataSet(object):
    '''StockDataSet class to manage stock price data.'''

    def __init__(self, data_path: str, calendar_name: str = 'NYSE', chunk_size: int = 252) -> None:
        self._data_path = data_path
        self._calendar = Calendar(calendar_name)
        self.chunk_size = chunk_size
        # Get all available dates in the dataset
        self._date_range = pd.to_datetime(pd.read_csv(self._data_path, usecols=['Date'])['Date']).dt.date.values

        assert self.chunk_size > 0, "Chunk size must be a positive integer."

    @property
    def calendar(self) -> Calendar:
        return self._calendar
    
    @calendar.setter
    def calendar(self, cal: Calendar) -> None:
        if not isinstance(cal, Calendar):
            raise ValueError("Input calendar must be an instance of Calendar class.")
        self._calendar = cal
    
    def get_close_data(self, tickers: list[str], start_date: dt.date, end_date: dt.date, type: str = 'Price') -> Generator:
        assert type in ['Price', 'Return'], "Type must be either 'Price' or 'Return'."
        assert start_date <= end_date, "Start date must be earlier than or equal to end date."

        start_date = self._calendar.roll_to_business_day(start_date, 0, 'backward')
        end_date = self._calendar.roll_to_business_day(end_date, 0, 'backward')
        close_cols = [f'Close_{ticker}' for ticker in tickers]

        if start_date not in self._date_range or end_date not in self._date_range:
            raise ValueError("Start date or end date not in dataset date range.")
        
        # Find the start and end row in the CSV file which needs to be read. Add 1 to include header row.
        # In reality, if reading from a database, this would be formed into a filter query instead.
        start_row = np.searchsorted(self._date_range, start_date) + 1
        end_row = np.searchsorted(self._date_range, end_date, 'right') + 1
        
        while (start_row < end_row):
            # Read data chunk from CSV
            price_data = pd.read_csv(self._data_path, header=0, skiprows=range(1, start_row), index_col='Date',
                                     usecols=['Date'] + close_cols, nrows=min(self.chunk_size, end_row - start_row))
            price_data.rename(columns=lambda x: x.replace('Close_', ''), inplace=True)
            if type == 'Return':
                # If the type is Returns, remove the first row to avoid NaN values from pct_change.
                # This will provide continuous returns across chunks.
                yield price_data.pct_change().iloc[1:]
                start_row += self.chunk_size - 1
            else:
                yield price_data
                start_row += self.chunk_size
    
if __name__ == '__main__':
    dataset = StockDataSet('Data.csv', chunk_size=100)
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA']
    start_date = dt.date(2022, 12, 31)
    end_date = dt.date(2023, 12, 31)
    price_data = [data for data in dataset.get_close_data(tickers, start_date, end_date, type='Price')]
    price_data = pd.concat(price_data, axis=0)
    ret_data = [data for data in dataset.get_close_data(tickers, start_date, end_date, type='Return')]
    ret_data = pd.concat(ret_data, axis=0)
    print(price_data.head())