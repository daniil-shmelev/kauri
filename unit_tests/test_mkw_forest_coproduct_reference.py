# Copyright 2026 Daniil Shmelev
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

"""Reference tests for MKW forest coproduct against Table 5 of Munthe-Kaas & Wright (2008)."""

import unittest

from kauri import EMPTY_ORDERED_FOREST, LinearCombination, OrderedForest, PlanarTree, mkw

PT = PlanarTree
OF = OrderedForest
E = EMPTY_ORDERED_FOREST

b = PT([])
c2 = PT([[]])
c3 = PT([[[]]])
ch = PT([[], []])
c4 = PT([[[[]]]])
bch = PT([[[], []]])
t43 = PT([[], [[]]])
t44 = PT([[[]], []])
cor3 = PT([[], [], []])


def _basis(val):
    if val == ():
        return E
    if isinstance(val, PlanarTree):
        return val
    return OF(val)


def _expected_lc(terms):
    return LinearCombination([(_basis(lft) @ _basis(rgt), c) for c, lft, rgt in terms])


REFERENCES = [
    (OF((b,)), [(1, b, ()), (1, (), b)]),
    (OF((c2,)), [(1, c2, ()), (1, b, b), (1, (), c2)]),
    (OF((b, b)), [(1, (b, b), ()), (1, b, b), (1, (), (b, b))]),
    (OF((c3,)), [(1, c3, ()), (1, b, c2), (1, c2, b), (1, (), c3)]),
    (OF((ch,)), [(1, ch, ()), (1, (b, b), b), (1, b, c2), (1, (), ch)]),
    (OF((b, c2)), [(1, (b, c2), ()), (2, (b, b), b), (1, b, c2), (1, b, (b, b)), (1, (), (b, c2))]),
    (OF((c2, b)), [(1, (c2, b), ()), (1, c2, b), (1, b, (b, b)), (1, (), (c2, b))]),
    (OF((b, b, b)), [(1, (b, b, b), ()), (1, (b, b), b), (1, b, (b, b)), (1, (), (b, b, b))]),
    (OF((c4,)), [(1, c4, ()), (1, c3, b), (1, c2, c2), (1, b, c3), (1, (), c4)]),
    (OF((bch,)), [(1, bch, ()), (1, ch, b), (1, (b, b), c2), (1, b, c3), (1, (), bch)]),
    (
        OF((t43,)),
        [(1, t43, ()), (1, (b, c2), b), (2, (b, b), c2), (1, b, c3), (1, b, ch), (1, (), t43)],
    ),
    (OF((t44,)), [(1, t44, ()), (1, (c2, b), b), (1, c2, c2), (1, b, ch), (1, (), t44)]),
    (OF((cor3,)), [(1, cor3, ()), (1, (b, b, b), b), (1, (b, b), c2), (1, b, ch), (1, (), cor3)]),
    (
        OF((b, c3)),
        [
            (1, (b, c3), ()),
            (1, (b, c2), b),
            (1, (c2, b), b),
            (1, c2, (b, b)),
            (2, (b, b), c2),
            (1, b, (b, c2)),
            (1, b, c3),
            (1, (), (b, c3)),
        ],
    ),
    (
        OF((c3, b)),
        [(1, (c3, b), ()), (1, c3, b), (1, c2, (b, b)), (1, b, (c2, b)), (1, (), (c3, b))],
    ),
    (
        OF((b, ch)),
        [
            (1, (b, ch), ()),
            (3, (b, b, b), b),
            (1, (b, b), (b, b)),
            (2, (b, b), c2),
            (1, b, (b, c2)),
            (1, b, ch),
            (1, (), (b, ch)),
        ],
    ),
    (
        OF((ch, b)),
        [(1, (ch, b), ()), (1, ch, b), (1, (b, b), (b, b)), (1, b, (c2, b)), (1, (), (ch, b))],
    ),
    (
        OF((c2, c2)),
        [
            (1, (c2, c2), ()),
            (1, (c2, b), b),
            (1, (b, c2), b),
            (1, c2, c2),
            (2, (b, b), (b, b)),
            (1, b, (b, c2)),
            (1, b, (c2, b)),
            (1, (), (c2, c2)),
        ],
    ),
    (
        OF((b, b, c2)),
        [
            (1, (b, b, c2), ()),
            (3, (b, b, b), b),
            (2, (b, b), (b, b)),
            (1, (b, b), c2),
            (1, b, (b, b, b)),
            (1, b, (b, c2)),
            (1, (), (b, b, c2)),
        ],
    ),
    (
        OF((b, c2, b)),
        [
            (1, (b, c2, b), ()),
            (1, (b, c2), b),
            (2, (b, b), (b, b)),
            (1, b, (b, b, b)),
            (1, b, (c2, b)),
            (1, (), (b, c2, b)),
        ],
    ),
    (
        OF((c2, b, b)),
        [
            (1, (c2, b, b), ()),
            (1, (c2, b), b),
            (1, c2, (b, b)),
            (1, b, (b, b, b)),
            (1, (), (c2, b, b)),
        ],
    ),
    (
        OF((b, b, b, b)),
        [
            (1, (b, b, b, b), ()),
            (1, (b, b, b), b),
            (1, (b, b), (b, b)),
            (1, b, (b, b, b)),
            (1, (), (b, b, b, b)),
        ],
    ),
]


class ForestCoproductReferenceTests(unittest.TestCase):
    def test_all_table5_forest_entries(self):
        for forest, expected_terms in REFERENCES:
            self.assertEqual(
                mkw.coproduct(forest),
                _expected_lc(expected_terms),
                msg=f"Delta_forest mismatch for {forest!r}",
            )
