import unittest
from importlib.metadata import requires


class TestDependencyGroups(unittest.TestCase):
    def test_core_stays_an_alias_of_standard(self) -> None:
        core = [
            requirement
            for requirement in requires("fnnx") or []
            if requirement.replace("'", '"').endswith('extra == "core"')
        ]

        self.assertEqual(len(core), 1, core)
        self.assertTrue(core[0].startswith("fnnx[standard]"), core)


if __name__ == "__main__":
    unittest.main()
