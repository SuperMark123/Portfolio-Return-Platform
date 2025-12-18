'''
A simple calendar wrapper to roll dates to business days.
'''

import numpy as np
import datetime as dt
import pandas_market_calendars as mcal

class Calendar(object):

    def __init__(self, calendar_name: str) -> None:
        try:
            self.name = calendar_name
            holidays = mcal.get_calendar(calendar_name).holidays().holidays
            self._calendar = np.busdaycalendar(holidays=holidays)
        except Exception as e:
            raise ValueError(f"Calendar '{calendar_name}' is not recognized.") from e
        
    def roll_to_business_day(self, date: dt.date, offset: int = 0, roll: str = 'forward') -> dt.date:
        if roll not in ['forward', 'backward']:
            raise ValueError("Direction must be either 'forward' or 'backward'.")
                
        return np.busday_offset(date, offset, roll=roll, busdaycal=self._calendar).astype(dt.date)
    
    def get_busday_count(self, start_date: dt.date, end_date: dt.date) -> int:
        return np.busday_count(start_date, end_date, busdaycal=self._calendar)