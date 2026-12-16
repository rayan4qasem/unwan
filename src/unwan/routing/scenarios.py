"""Saudi delivery-day scenarios: traffic by hour, when customers can receive, service times.

Every number here is an explicit modelling assumption (no proprietary traffic data is used); they
are collected in one place so they are easy to read, criticise and change. Hours are local time
(Asia/Riyadh, UTC+3); hours past midnight are written as 24, 25, ... so a shift is one interval.

* normal  - weekday. Peaks around school/office starts (06:30-08:30), midday school pickup
            (12:30-14:30) and the evening (17:00-21:00).
* ramadan - working hours shift later; the hour before iftar is the worst traffic of the day and
            nobody answers the door during iftar; most demand moves to 20:00-02:00.
* summer  - July/August heat: a midday break for drivers (12:00-15:30) and slower service.
* friday  - light morning traffic, no deliveries during Jumu'ah (11:30-13:15), busy evenings.

``scenario_for(date)`` picks Ramadan from the Hijri calendar (hijridate) and the others from the
Gregorian date and weekday.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from hijridate import Gregorian


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    shift: tuple[float, float]  # driver shift, local hours
    congestion: list[tuple[float, float, float]]  # (start_h, end_h, travel-time multiplier)
    blocked: list[tuple[float, float, str]] = field(default_factory=list)  # no deliveries
    windows: list[tuple[float, float, float]] = field(default_factory=list)  # (start, end, weight)
    service_min: float = 4.0  # minutes at the door when the address is right
    base_factor: float = 1.15  # travel-time multiplier outside the listed peaks

    def factor(self, hour: float) -> float:
        for s, e, f in self.congestion:
            if s <= hour < e:
                return f
        return self.base_factor

    def mean_factor(self, start: float, end: float, step: float = 0.25) -> float:
        hours = [start + k * step for k in range(int((end - start) / step))]
        return sum(self.factor(h) for h in hours) / max(len(hours), 1)

    def is_blocked(self, hour: float) -> str | None:
        for s, e, why in self.blocked:
            if s <= hour < e:
                return why
        return None


SCENARIOS: dict[str, Scenario] = {
    "normal": Scenario(
        name="normal",
        description="Regular weekday",
        shift=(9.0, 21.0),
        congestion=[(6.5, 8.5, 1.8), (12.5, 14.5, 1.5), (17.0, 21.0, 1.7)],
        windows=[(9, 12, 0.25), (12, 16, 0.25), (16, 21, 0.5)],
    ),
    "ramadan": Scenario(
        name="ramadan",
        description="Ramadan: late shift, pre-iftar rush, iftar blackout",
        shift=(14.0, 26.0),
        congestion=[(9.5, 11.0, 1.4), (16.5, 18.0, 2.1), (21.0, 24.0, 1.6), (24.0, 26.0, 1.3)],
        blocked=[(17.75, 19.0, "iftar")],
        windows=[(14, 17.5, 0.2), (19, 22, 0.4), (22, 26, 0.4)],
        base_factor=1.05,
    ),
    "summer": Scenario(
        name="summer",
        description="July-August heat: midday driver break, slower service",
        shift=(8.0, 22.0),
        congestion=[(6.5, 8.5, 1.6), (12.5, 14.5, 1.4), (18.0, 22.0, 1.7)],
        blocked=[(12.0, 15.5, "heat break")],
        windows=[(8, 12, 0.35), (15.5, 19, 0.3), (19, 22, 0.35)],
        service_min=5.5,
    ),
    "friday": Scenario(
        name="friday",
        description="Friday: light morning, Jumu'ah blackout, busy evening",
        shift=(9.0, 22.0),
        congestion=[(16.0, 22.0, 1.6)],
        blocked=[(11.5, 13.25, "Jumu'ah")],
        windows=[(9, 11.5, 0.2), (13.25, 17, 0.3), (17, 22, 0.5)],
        base_factor=0.95,
    ),
}


def is_ramadan(day: dt.date) -> bool:
    return Gregorian(day.year, day.month, day.day).to_hijri().month == 9


def scenario_for(day: dt.date) -> Scenario:
    if is_ramadan(day):
        return SCENARIOS["ramadan"]
    if day.weekday() == 4:  # Friday
        return SCENARIOS["friday"]
    if day.month in (7, 8):
        return SCENARIOS["summer"]
    return SCENARIOS["normal"]
