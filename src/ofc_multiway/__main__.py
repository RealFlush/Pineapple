import sys

from ofc_multiway.draw import main as draw_main
from ofc_multiway.ev import main as place_main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["draw"]:
        raise SystemExit(draw_main(argv[1:]))
    raise SystemExit(place_main(argv))
