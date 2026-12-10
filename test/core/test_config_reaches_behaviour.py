#!/usr/bin/env python3
"""Check the shared configuration field bindings."""

from __future__ import annotations

from pathlib import Path
import re
import unittest


REPOSITORY = Path(__file__).resolve().parents[2]

HEADER = REPOSITORY / "include/n3mapping/config.h"
SCHEMA = REPOSITORY / "include/n3mapping/config_fields.h"

FIELD_PATTERN = re.compile(
    r"^\s*(?:bool|int|double|float|std::size_t|size_t|std::string)\s+(\w+)\s*;",
    re.M,
)


class ConfigReachesBehaviour(unittest.TestCase):
    def setUp(self) -> None:
        self.fields = sorted(set(FIELD_PATTERN.findall(
            HEADER.read_text(encoding="utf-8"))))
        self.assertTrue(self.fields, "No configuration fields were parsed")

    def test_shared_surface_matches_declared_fields(self) -> None:
        bindings = re.findall(r'visit\s*\(\s*"(\w+)"\s*,\s*config\.(\w+)\s*\)',
                              SCHEMA.read_text(encoding="utf-8"))
        self.assertEqual(len(bindings), len(set(bindings)))
        self.assertTrue(all(name == member for name, member in bindings))
        self.assertEqual(sorted(name for name, _ in bindings), self.fields)


if __name__ == "__main__":
    unittest.main()
