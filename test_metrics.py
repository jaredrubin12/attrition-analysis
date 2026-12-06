"""Tests for the attrition metrics.

Most tests use a small, hand-built team of 6 employees, so every expected
number below can be checked with a calculator:

    id  department  overtime  satisfaction  income  left?
    1   Sales       Yes       1             3000    Yes
    2   Sales       Yes       2             4000    Yes
    3   Sales       No        3             5000    No
    4   HR          No        4             6000    No
    5   HR          Yes       2             5000    No
    6   HR          No        3             7000    Yes

Overall: 3 of 6 left = 50%.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_FILE = Path(__file__).parent / "data" / "employees.csv"


@pytest.fixture
def team():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 3, 4, 2, 3],
            "monthly_income": [3000, 4000, 5000, 6000, 5000, 7000],
            "attrition": ["Yes", "Yes", "No", "No", "No", "Yes"],
        }
    )


def rates_by(table, column):
    """Turn a metrics table into {group: attrition_rate} for easy checking."""
    return dict(zip(table[column], table["attrition_rate"]))


# --- attrition_rate -----------------------------------------------------


def test_attrition_rate_returns_expected_percent(team):
    assert attrition_rate(team) == 50.0


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 of 3 = 33.333...%
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.xfail(reason="Known issue: empty data divides by zero", raises=ZeroDivisionError, strict=True)
def test_attrition_rate_handles_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


# --- attrition_by_department --------------------------------------------


def test_attrition_by_department_returns_expected_columns(team):
    result = attrition_by_department(team)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_calculates_each_rate(team):
    result = attrition_by_department(team)
    # Sales: 2 of 3 left. HR: 1 of 3 left.
    assert rates_by(result, "department") == {"Sales": 66.67, "HR": 33.33}


def test_attrition_by_department_sorts_highest_rate_first(team):
    result = attrition_by_department(team)
    assert list(result["department"]) == ["Sales", "HR"]


# --- attrition_by_overtime ----------------------------------------------


def test_attrition_by_overtime_returns_expected_columns(team):
    result = attrition_by_overtime(team)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_calculates_each_rate(team):
    result = attrition_by_overtime(team)
    # Overtime: 2 of 3 left. No overtime: 1 of 3 left.
    assert rates_by(result, "overtime") == {"Yes": 66.67, "No": 33.33}


# --- average_income_by_attrition ----------------------------------------


def test_average_income_by_attrition(team):
    result = average_income_by_attrition(team)
    averages = dict(zip(result["attrition"], result["avg_monthly_income"]))
    # Leavers: (3000 + 4000 + 7000) / 3. Stayers: (5000 + 6000 + 5000) / 3.
    assert averages == {"Yes": 4666.67, "No": 5333.33}


# --- satisfaction_summary -----------------------------------------------


def test_satisfaction_summary_returns_expected_columns(team):
    result = satisfaction_summary(team)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rate_is_within_each_level(team):
    result = satisfaction_summary(team)
    # Level 1: 1 of 1. Level 2: 1 of 2. Level 3: 1 of 2. Level 4: 0 of 1.
    assert rates_by(result, "job_satisfaction") == {1: 100.0, 2: 50.0, 3: 50.0, 4: 0.0}


def test_satisfaction_summary_sorts_by_level(team):
    result = satisfaction_summary(team)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# --- consistency checks: no employee lost or double-counted --------------


@pytest.mark.parametrize(
    "metric, size_column",
    [
        (attrition_by_department, "employees"),
        (attrition_by_overtime, "employees"),
        (satisfaction_summary, "total_employees"),
    ],
)
def test_group_tables_add_up_to_the_whole_team(team, metric, size_column):
    result = metric(team)
    assert result[size_column].sum() == len(team)
    assert result["leavers"].sum() == (team["attrition"] == "Yes").sum()


@pytest.mark.parametrize("metric", [attrition_by_department, attrition_by_overtime, satisfaction_summary])
def test_group_rates_are_valid_percentages(team, metric):
    rates = metric(team)["attrition_rate"]
    assert rates.between(0, 100).all()


# --- the real BrightPath data --------------------------------------------


@pytest.fixture
def employees():
    return clean_employee_data(load_employee_data(DATA_FILE))


def test_real_data_overall_attrition(employees):
    # 13 of 30 employees left.
    assert len(employees) == 30
    assert attrition_rate(employees) == 43.33


def test_real_data_overtime_pattern(employees):
    # Key finding: every overtime worker left; nobody without overtime did.
    assert rates_by(attrition_by_overtime(employees), "overtime") == {"Yes": 100.0, "No": 0.0}


def test_real_data_low_satisfaction_pattern(employees):
    # Key finding: everyone at satisfaction 1-2 left; nobody at 3-4 did.
    rates = rates_by(satisfaction_summary(employees), "job_satisfaction")
    assert rates == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
