import unittest
from gemma_input_planning.source_inventory import screen


class InventoryTests(unittest.TestCase):
    def test_changed_ids_do_not_hide_exposed_or_candidate_duplicates(self):
        def row(i,q):return {'parent_id':str(i),'question':q,'choices':['alpha','beta','gamma','delta']}
        candidates=[row(1,'Which material conducts current?'),row(2,'How many sides has a triangle?'),
                    row(3,'How many sides has a triangle?'),row(4,'Which planet is farthest from the Sun?')]
        selected,counts=screen(candidates,['Which material conducts current?'],2)
        self.assertEqual([r['parent_id'] for r in selected],['2','4'])
        self.assertEqual(counts['near_exposed'],1);self.assertEqual(counts['near_selected'],1)


if __name__=='__main__':unittest.main()
