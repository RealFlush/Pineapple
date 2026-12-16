import unittest

from ofc.board import Board
from ofc.cards import parse_card
from ofc_multiway.draw import draw_options, parse_board, rank_draw_options


def cards(text):
    return tuple(parse_card(t) for t in text.split())


class MultiwayDrawTests(unittest.TestCase):
    def test_parse_board_rows(self):
        b = parse_board("top:Ah Kd|mid:9c 2h 3s|bot:")
        self.assertEqual(len(b.top), 2)
        self.assertEqual(len(b.middle), 3)
        self.assertEqual(b.bottom, ())

    def test_parse_board_rejects_overflow(self):
        with self.assertRaises(ValueError):
            parse_board("top:Ah Kd 2c 3c")

    def test_draw_options_respect_free_slots(self):
        # Top has 3 free slots, middle full, bottom has 1 free slot.
        hero = parse_board("mid:Ah Kd 9c 9d 2s|bot:3h 4h 5h 6c")
        options = draw_options(hero, cards("Qs 7c 2d"))
        # 3 discards x {(T,T), (T,B), (B,T)}; (B,B) is impossible with one free slot.
        self.assertEqual(len(options), 9)
        for _, board in options:
            self.assertEqual(len(board.middle), 5)
            self.assertLessEqual(len(board.bottom), 5)
            self.assertLessEqual(len(board.top), 3)

    def test_rank_draw_options_sorted_and_finite(self):
        hero = parse_board("mid:Ah Kd 9c 9d 2s|bot:3h 4h 5h 6c")
        results = rank_draw_options(hero, cards("Qs 7c 2d"), n_sims=3, seed=5, workers=1)
        evs = [r.ev for r in results]
        self.assertEqual(evs, sorted(evs, reverse=True))
        for r in results:
            self.assertEqual(r.ev, r.ev)

    def test_rejects_hero_with_wrong_card_count(self):
        hero = parse_board("top:Ah Kd|mid:9c 2h")  # 4 cards
        with self.assertRaises(ValueError):
            rank_draw_options(hero, cards("Qs 7c 2d"), n_sims=1, workers=1)

    def test_rejects_duplicate_cards(self):
        hero = parse_board("top:Ah Kd|mid:9c 2h 3s")
        with self.assertRaises(ValueError):
            rank_draw_options(hero, cards("Ah 7c 2d"), n_sims=1, workers=1)


if __name__ == "__main__":
    unittest.main()
