import unittest

import pytest

from cli.utils import (
    TICKER_INPUT_EXAMPLES,
    normalize_ticker_symbol,
    ticker_supports_fundamentals,
)
from tradingagents.agents.utils.agent_utils import build_instrument_context


@pytest.mark.unit
class TickerSymbolHandlingTests(unittest.TestCase):
    def test_normalize_ticker_symbol_preserves_exchange_suffix(self):
        self.assertEqual(normalize_ticker_symbol(" cnc.to "), "CNC.TO")

    def test_normalize_ticker_symbol_preserves_yahoo_gold_symbol(self):
        self.assertEqual(normalize_ticker_symbol(" gc=f "), "GC=F")

    def test_ticker_input_examples_include_gold_symbols(self):
        self.assertIn("GC=F", TICKER_INPUT_EXAMPLES)
        self.assertIn("GLD", TICKER_INPUT_EXAMPLES)

    def test_gold_future_does_not_use_fundamentals_analyst(self):
        self.assertFalse(ticker_supports_fundamentals("GC=F"))

    def test_equity_ticker_keeps_fundamentals_analyst(self):
        self.assertTrue(ticker_supports_fundamentals("NVDA"))

    def test_build_instrument_context_mentions_exact_symbol(self):
        context = build_instrument_context("7203.T")
        self.assertIn("7203.T", context)
        self.assertIn("exchange suffix", context)


if __name__ == "__main__":
    unittest.main()
