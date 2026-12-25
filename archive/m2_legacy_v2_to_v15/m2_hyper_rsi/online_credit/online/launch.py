from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meta import main
from routes import recurrent, INIT, instrument, LIMIT, trace, OUT, load

if __name__ == "__main__":
    main()
    w = tuple(load(OUT / "es1_state.json")["weights"])
    for name, weights, off in [
        ("initial", INIT, False),
        ("learned", w, False),
        ("disabled", w, True),
    ]:
        c = instrument(recurrent("transfer", weights, off, True), LIMIT)
        trace("route_" + name, c, 885301)
