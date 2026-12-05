"""Paraphrase templates for the file/log workload of ``build_agentrt_fileqa_workload.py``.

Same discipline as ``paraphrase_bank.py``: ``DEV`` was used to develop the adapter,
``HELDOUT`` was written after the adapter was frozen. A template renders only the
question; the fenced artifact and the answer are the workload's own and unchanged.
Parameters: ``service`` (log and config classes), ``region`` (JSON class). The CSV and
code classes take no parameter.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

Template = Callable[[Dict[str, Any]], str]

DEV: Dict[str, List[Template]] = {
    "log_error_count": [
        lambda p: f"Here is a log excerpt from one deployment window. How many ERROR lines does service {p['service']} have?",
        lambda p: f"Count the number of lines at level ERROR for the {p['service']} service in the log below.",
        lambda p: f"From these server logs, report how many entries from service {p['service']} are errors.",
        lambda p: f"Look at the following logs and tell me the ERROR count for {p['service']}.",
        lambda p: f"How many times did {p['service']} log at ERROR level in this excerpt?",
        lambda p: f"Using the log lines below, compute the number of ERROR-level records whose service is {p['service']}.",
    ],
    "json_filtered_sum": [
        lambda p: f"Below are invoice line items in JSON. Excluding refunded items, what is the total cost (units times unit cost) for region {p['region']}?",
        lambda p: f"Parse the JSON records that follow. For region {p['region']}, sum units × unit_cost over the non-refunded invoices.",
        lambda p: f"What do the non-refunded invoices for {p['region']} add up to, in total cost, in this JSON?",
        lambda p: f"Given the JSON document below, compute the total non-refunded cost billed to region {p['region']}.",
        lambda p: f"Add up units*unit_cost for every record in region {p['region']} that was not refunded.",
        lambda p: f"Using the invoice data below (JSON), report the total cost for {p['region']} after excluding refunds.",
    ],
    "csv_group_top": [
        lambda p: "The CSV below lists CI test shards. Which team has the highest total number of failures?",
        lambda p: "Group the rows of this CSV by team and sum the failures column. Which team comes out on top?",
        lambda p: "From the comma-separated data below, find the team with the most failures in total.",
        lambda p: "Which team accumulated the largest total of failures across the shards in this CSV?",
        lambda p: "Sum failures per team in the following CSV and name the team with the greatest total.",
        lambda p: "In the spreadsheet export below, which team's failures add up to the most?",
    ],
    "config_lookup": [
        lambda p: f"In the TOML-like configuration below, what is timeout_ms for the {p['service']} service?",
        lambda p: f"What value of timeout_ms is configured for service {p['service']}?",
        lambda p: f"Look up the timeout_ms setting of {p['service']} in this config file.",
        lambda p: f"Read the settings below and report timeout_ms under [service.{p['service']}].",
        lambda p: f"For service {p['service']}, what timeout_ms does the configuration specify?",
        lambda p: f"Find timeout_ms for {p['service']} in the configuration that follows.",
    ],
    "code_output": [
        lambda p: "What integer does the following Python program print?",
        lambda p: "Run the Python code below and give its printed output.",
        lambda p: "Determine the exact output of this deterministic Python snippet.",
        lambda p: "The snippet below prints one integer. Which one?",
        lambda p: "Trace the following Python code and report what it prints.",
        lambda p: "Execute this Python program (or simulate it exactly) and state the printed integer.",
    ],
}

# Written after the adapter was frozen at commit 34a4ce2 and not used to change it.
HELDOUT: Dict[str, List[Template]] = {
    "log_error_count": [
        lambda p: f"Scan the log below and count the ERROR-level lines emitted by the {p['service']} service.",
        lambda p: f"In this deployment log, how many error lines came from {p['service']}?",
        lambda p: f"Please tally ERROR entries for service={p['service']} in the following log.",
        lambda p: f"Number of lines with level=ERROR and service={p['service']} in the log excerpt below?",
        lambda p: f"Go through the log and report how many ERROR records the {p['service']} service produced.",
        lambda p: f"Count errors for {p['service']}: use the log lines that follow.",
    ],
    "json_filtered_sum": [
        lambda p: f"The records below are invoices in JSON. Leaving out refunded ones, what is the total cost for the {p['region']} region (cost = units × unit_cost)?",
        lambda p: f"Sum the cost of every non-refunded invoice in region {p['region']} from the JSON data below.",
        lambda p: f"How much did region {p['region']} spend in total on invoices that were not refunded? Use the JSON below.",
        lambda p: f"Compute total non-refunded spend for {p['region']} from these JSON line items.",
        lambda p: f"Ignoring refunds, add units*unit_cost across the {p['region']} invoices in the JSON that follows.",
        lambda p: f"What is the aggregate cost for region {p['region']}, refunded invoices excluded, in this JSON?",
    ],
    "csv_group_top": [
        lambda p: "From the CSV of CI shards below, which team's total failures is the largest?",
        lambda p: "Aggregate failures by team in the following CSV. Name the team with the maximum sum.",
        lambda p: "Which team has the most failures overall in this CSV?",
        lambda p: "Using the comma-separated rows below, determine the team whose failures sum to the highest value.",
        lambda p: "Per team, add up the failures column of the CSV that follows. Which team leads?",
        lambda p: "In the CSV data below, which team failed the most in total?",
    ],
    "config_lookup": [
        lambda p: f"Below is a TOML-style config. What is the timeout_ms value for the {p['service']} service?",
        lambda p: f"Which timeout_ms is set in the [service.{p['service']}] section of the following configuration?",
        lambda p: f"Extract timeout_ms for service {p['service']} from this config.",
        lambda p: f"According to the configuration below, {p['service']} has what timeout_ms?",
        lambda p: f"Report the configured timeout_ms of the {p['service']} service.",
        lambda p: f"What is timeout_ms under service {p['service']} in the config that follows?",
    ],
    "code_output": [
        lambda p: "Predict the integer printed by the following Python code.",
        lambda p: "What will this Python script output?",
        lambda p: "Evaluate the snippet below exactly. What is printed?",
        lambda p: "Give the exact stdout of the Python program that follows.",
        lambda p: "This Python code prints a single number. What is it?",
        lambda p: "Simulate the following Python code precisely and report the printed integer.",
    ],
}

_PARAM_PATTERNS = {
    "log_error_count": ("service", r"belong to service ([A-Za-z0-9_-]+)"),
    "json_filtered_sum": ("region", r"cost for region ([A-Za-z0-9_-]+)"),
    "config_lookup": ("service", r"timeout_ms for service ([A-Za-z0-9_-]+)"),
}


def split_item(problem: str) -> tuple[str, str]:
    """(question, artifact) where artifact starts at the first fenced block."""
    i = problem.find("```")
    if i < 0:
        raise ValueError("no fenced artifact")
    return problem[:i].strip(), problem[i:]


def params_from_generator(category: str, question: str) -> Dict[str, Any]:
    spec = _PARAM_PATTERNS.get(category)
    if not spec:
        return {}
    name, pat = spec
    m = re.search(pat, question)
    if not m:
        raise ValueError(f"cannot recover {name} from generator wording: {question[:80]!r}")
    return {name: m.group(1)}


def render(category: str, params: Dict[str, Any], artifact: str,
           bank: Dict[str, List[Template]], template_id: int) -> str:
    templates = bank[category]
    return templates[template_id % len(templates)](params) + "\n\n" + artifact
