"""Final diagnostic only. Error-channel trace never enters scored rows."""

from meta import recurrent, INIT
from source import trace, OUT
from arena import load
from probe import instrument, LIMIT

if __name__ == "__main__":
    w = tuple(load(OUT / "es1_state.json")["weights"])
    for name, weights, off in [
        ("initial", INIT, False),
        ("learned", w, False),
        ("disabled", w, True),
    ]:
        c = instrument(recurrent("transfer", weights, off, True), LIMIT)
        trace("route_" + name, c, 885301)
